#include "bayer_tiler.h"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <thread>

#ifdef __ANDROID__
#include <sys/resource.h>
#endif

#if defined(__ARM_NEON) || defined(__aarch64__)
#include <arm_neon.h>
#define TILER_USE_NEON 1
#else
#define TILER_USE_NEON 0
#endif

namespace sm8650 {

namespace {

constexpr double kPi = 3.14159265358979323846;

// Matches numpy.pad(..., mode="reflect")
inline int reflect_idx(int i, int n) {
    if (n <= 1) return 0;
    while (i < 0 || i >= n) {
        if (i < 0) i = -i;
        if (i >= n) i = 2 * (n - 1) - i;
    }
    return i;
}

std::vector<float> make_cosine_window_2d(int tile_size, int overlap) {
    std::vector<float> w1d(tile_size, 1.0f);
    if (overlap > 0) {
        const int ov = std::min(overlap, tile_size / 2);
        for (int i = 0; i < ov; ++i) {
            float v = static_cast<float>(0.5 - 0.5 * std::cos(kPi * (i + 0.5) / overlap));
            w1d[i] = v;
            w1d[tile_size - 1 - i] = v;
        }
    }
    std::vector<float> win(static_cast<size_t>(tile_size) * tile_size);
    for (int y = 0; y < tile_size; ++y) {
        for (int x = 0; x < tile_size; ++x) {
            win[static_cast<size_t>(y) * tile_size + x] = std::max(1e-4f, w1d[y] * w1d[x]);
        }
    }
    return win;
}

inline void cfa_flip_flags(const std::string& cfa, bool& flip_y, bool& flip_x) {
    if (cfa == "GBRG") { flip_y = true; flip_x = false; }
    else if (cfa == "BGGR") { flip_y = true; flip_x = true; }
    else if (cfa == "GRBG") { flip_y = false; flip_x = true; }
    else { flip_y = false; flip_x = false; }  // RGGB
}

}  // namespace

TileGrid build_bayer_tile_grid(int img_h, int img_w, int tile_size, int overlap) {
    assert((tile_size % 2) == 0 && (overlap % 2) == 0);
    const int stride = tile_size - overlap;
    assert(stride > 0 && (stride % 2) == 0);

    int pad_h = (img_h > tile_size) ? ((stride - (img_h - tile_size) % stride) % stride) : (tile_size - img_h);
    int pad_w = (img_w > tile_size) ? ((stride - (img_w - tile_size) % stride) % stride) : (tile_size - img_w);
    if (pad_h & 1) ++pad_h;
    if (pad_w & 1) ++pad_w;

    TileGrid g;
    g.img_h = img_h;
    g.img_w = img_w;
    g.padded_h = img_h + pad_h;
    g.padded_w = img_w + pad_w;
    g.tile_size = tile_size;
    g.overlap = overlap;
    g.stride = stride;
    g.window_2d = make_cosine_window_2d(tile_size, overlap);

    for (int y = 0; y <= g.padded_h - tile_size; y += stride) {
        for (int x = 0; x <= g.padded_w - tile_size; x += stride) {
            assert((y % 2) == 0 && (x % 2) == 0);
            g.tiles.push_back({y, x});
        }
    }
    return g;
}

void pack_tile_to_nchw_u16(const float* bayer_01,
                           int img_h,
                           int img_w,
                           const std::string& cfa,
                           const TileCoord& coord,
                           int tile_size,
                           const KSigmaAffine& ksigma,
                           double q_in_scale,
                           int32_t q_in_offset,
                           uint16_t* out_nchw_u16) {
    const int h2 = tile_size / 2;
    const int w2 = tile_size / 2;
    const size_t plane = static_cast<size_t>(h2) * w2;
    bool flip_y = false, flip_x = false;
    cfa_flip_flags(cfa, flip_y, flip_x);

    // Fuse KSigma forward + uFxp_16 quantize into single float32 FMA:
    //   q = clamp(floor(v * q_mul + q_add + 0.5f), 0, 65535)
    const double inv_q_scale = 1.0 / q_in_scale;
    const float q_mul = static_cast<float>(static_cast<double>(ksigma.fwd_mul) * inv_q_scale);
    const float q_add = static_cast<float>(static_cast<double>(ksigma.fwd_add) * inv_q_scale -
                                           static_cast<double>(q_in_offset) + 0.5);

    uint16_t* p0 = out_nchw_u16;
    uint16_t* p1 = out_nchw_u16 + plane;
    uint16_t* p2 = out_nchw_u16 + 2 * plane;
    uint16_t* p3 = out_nchw_u16 + 3 * plane;

    const bool interior = (coord.y >= 0 && coord.x >= 0 &&
                           coord.y + tile_size <= img_h && coord.x + tile_size <= img_w);

    auto quant_u16 = [&](float v) -> uint16_t {
        float c = v < 0.0f ? 0.0f : (v > 1.0f ? 1.0f : v);
        float q = c * q_mul + q_add;
        if (q <= 0.0f) return 0u;
        if (q >= 65535.0f) return 65535u;
        return static_cast<uint16_t>(q);
    };

    if (interior && flip_y && !flip_x) {
        // Fast path for GBRG interior tiles (48/63 tiles on 4000x3000!)
#if TILER_USE_NEON
        const float32x4_t v_zero = vdupq_n_f32(0.0f);
        const float32x4_t v_one = vdupq_n_f32(1.0f);
        const float32x4_t v_max = vdupq_n_f32(65535.0f);
        const float32x4_t v_qmul = vdupq_n_f32(q_mul);
        const float32x4_t v_qadd = vdupq_n_f32(q_add);
        auto quant_u16x4 = [&](float32x4_t v) -> uint16x4_t {
            float32x4_t c = vminq_f32(v_one, vmaxq_f32(v_zero, v));
            float32x4_t q = vfmaq_f32(v_qadd, c, v_qmul);
            q = vminq_f32(v_max, vmaxq_f32(v_zero, q));
            return vqmovn_u32(vcvtq_u32_f32(q));
        };
#endif
        for (int ty2 = 0; ty2 < h2; ++ty2) {
            const int iy0 = coord.y + (tile_size - 1 - (ty2 * 2));
            const int iy1 = iy0 - 1;
            const float* row0 = bayer_01 + static_cast<size_t>(iy0) * img_w + coord.x;
            const float* row1 = bayer_01 + static_cast<size_t>(iy1) * img_w + coord.x;
            const size_t dst_row = static_cast<size_t>(ty2) * w2;
            int tx2 = 0;
#if TILER_USE_NEON
            for (; tx2 + 4 <= w2; tx2 += 4) {
                const int cx = tx2 * 2;
                float32x4x2_t r0p = vld2q_f32(row0 + cx);
                float32x4x2_t r1p = vld2q_f32(row1 + cx);
                vst1_u16(p0 + dst_row + tx2, quant_u16x4(r0p.val[0]));
                vst1_u16(p1 + dst_row + tx2, quant_u16x4(r0p.val[1]));
                vst1_u16(p2 + dst_row + tx2, quant_u16x4(r1p.val[0]));
                vst1_u16(p3 + dst_row + tx2, quant_u16x4(r1p.val[1]));
            }
#endif
            for (; tx2 < w2; ++tx2) {
                const int cx = tx2 * 2;
                p0[dst_row + tx2] = quant_u16(row0[cx]);
                p1[dst_row + tx2] = quant_u16(row0[cx + 1]);
                p2[dst_row + tx2] = quant_u16(row1[cx]);
                p3[dst_row + tx2] = quant_u16(row1[cx + 1]);
            }
        }
        return;
    }

    for (int ty2 = 0; ty2 < h2; ++ty2) {
        const int r0 = flip_y ? (tile_size - 1 - (ty2 * 2)) : (ty2 * 2);
        const int r1 = flip_y ? (tile_size - 1 - (ty2 * 2 + 1)) : (ty2 * 2 + 1);
        const int iy0 = interior ? (coord.y + r0) : reflect_idx(coord.y + r0, img_h);
        const int iy1 = interior ? (coord.y + r1) : reflect_idx(coord.y + r1, img_h);
        const float* row0 = bayer_01 + static_cast<size_t>(iy0) * img_w;
        const float* row1 = bayer_01 + static_cast<size_t>(iy1) * img_w;
        const size_t dst_row = static_cast<size_t>(ty2) * w2;

        for (int tx2 = 0; tx2 < w2; ++tx2) {
            const int c0 = flip_x ? (tile_size - 1 - (tx2 * 2)) : (tx2 * 2);
            const int c1 = flip_x ? (tile_size - 1 - (tx2 * 2 + 1)) : (tx2 * 2 + 1);
            const int ix0 = interior ? (coord.x + c0) : reflect_idx(coord.x + c0, img_w);
            const int ix1 = interior ? (coord.x + c1) : reflect_idx(coord.x + c1, img_w);

            p0[dst_row + tx2] = quant_u16(row0[ix0]);
            p1[dst_row + tx2] = quant_u16(row0[ix1]);
            p2[dst_row + tx2] = quant_u16(row1[ix0]);
            p3[dst_row + tx2] = quant_u16(row1[ix1]);
        }
    }
}

void unpack_nchw_u16_and_accumulate(const uint16_t* in_nchw_u16,
                                    const TileGrid& grid,
                                    const TileCoord& coord,
                                    const std::string& cfa,
                                    const KSigmaAffine& ksigma,
                                    double q_out_scale,
                                    int32_t q_out_offset,
                                    std::vector<float>& acc,
                                    std::vector<float>& wsum) {
    const int T = grid.tile_size;
    const int h2 = T / 2;
    const int w2 = T / 2;
    const size_t plane = static_cast<size_t>(h2) * w2;
    bool flip_y = false, flip_x = false;
    cfa_flip_flags(cfa, flip_y, flip_x);

    // Fuse uFxp_16 dequantize + inverse KSigma into a single float32 FMA:
    //   lin = clamp(float(u) * d_mul + d_add, 0, 1)
    const float d_mul = static_cast<float>(q_out_scale * static_cast<double>(ksigma.inv_mul));
    const float d_add = static_cast<float>(static_cast<double>(q_out_offset) * q_out_scale *
                                           static_cast<double>(ksigma.inv_mul) +
                                           static_cast<double>(ksigma.inv_add));

    const uint16_t* p0 = in_nchw_u16;
    const uint16_t* p1 = in_nchw_u16 + plane;
    const uint16_t* p2 = in_nchw_u16 + 2 * plane;
    const uint16_t* p3 = in_nchw_u16 + 3 * plane;

    auto deq_inv = [&](uint16_t u) -> float {
        float lin = static_cast<float>(u) * d_mul + d_add;
        return lin < 0.0f ? 0.0f : (lin > 1.0f ? 1.0f : lin);
    };

    for (int ty2 = 0; ty2 < h2; ++ty2) {
        const int r0 = flip_y ? (T - 1 - (ty2 * 2)) : (ty2 * 2);
        const int r1 = flip_y ? (T - 1 - (ty2 * 2 + 1)) : (ty2 * 2 + 1);
        const size_t src_row = static_cast<size_t>(ty2) * w2;
        const size_t dst_row0 = static_cast<size_t>(coord.y + r0) * grid.padded_w + coord.x;
        const size_t dst_row1 = static_cast<size_t>(coord.y + r1) * grid.padded_w + coord.x;
        const float* win_row0 = grid.window_2d.data() + static_cast<size_t>(r0) * T;
        const float* win_row1 = grid.window_2d.data() + static_cast<size_t>(r1) * T;

        if (!flip_x) {
            int tx2 = 0;
#if TILER_USE_NEON
            const float32x4_t v_zero = vdupq_n_f32(0.0f);
            const float32x4_t v_one = vdupq_n_f32(1.0f);
            const float32x4_t v_dmul = vdupq_n_f32(d_mul);
            const float32x4_t v_dadd = vdupq_n_f32(d_add);
            auto deq_inv_x4 = [&](const uint16_t* ptr) -> float32x4_t {
                float32x4_t uf = vcvtq_f32_u32(vmovl_u16(vld1_u16(ptr)));
                float32x4_t lin = vfmaq_f32(v_dadd, uf, v_dmul);
                return vminq_f32(v_one, vmaxq_f32(v_zero, lin));
            };
            float* acc0 = acc.data() + dst_row0;
            float* acc1 = acc.data() + dst_row1;
            float* wsm0 = wsum.data() + dst_row0;
            float* wsm1 = wsum.data() + dst_row1;
            for (; tx2 + 4 <= w2; tx2 += 4) {
                const int cx = tx2 * 2;
                float32x4_t v00 = deq_inv_x4(p0 + src_row + tx2);
                float32x4_t v01 = deq_inv_x4(p1 + src_row + tx2);
                float32x4_t v10 = deq_inv_x4(p2 + src_row + tx2);
                float32x4_t v11 = deq_inv_x4(p3 + src_row + tx2);

                float32x4x2_t z0 = vzipq_f32(v00, v01);
                float32x4x2_t z1 = vzipq_f32(v10, v11);

                float32x4_t w0a = vld1q_f32(win_row0 + cx);
                float32x4_t w0b = vld1q_f32(win_row0 + cx + 4);
                float32x4_t w1a = vld1q_f32(win_row1 + cx);
                float32x4_t w1b = vld1q_f32(win_row1 + cx + 4);

                vst1q_f32(acc0 + cx,     vfmaq_f32(vld1q_f32(acc0 + cx),     z0.val[0], w0a));
                vst1q_f32(acc0 + cx + 4, vfmaq_f32(vld1q_f32(acc0 + cx + 4), z0.val[1], w0b));
                vst1q_f32(wsm0 + cx,     vaddq_f32(vld1q_f32(wsm0 + cx),     w0a));
                vst1q_f32(wsm0 + cx + 4, vaddq_f32(vld1q_f32(wsm0 + cx + 4), w0b));

                vst1q_f32(acc1 + cx,     vfmaq_f32(vld1q_f32(acc1 + cx),     z1.val[0], w1a));
                vst1q_f32(acc1 + cx + 4, vfmaq_f32(vld1q_f32(acc1 + cx + 4), z1.val[1], w1b));
                vst1q_f32(wsm1 + cx,     vaddq_f32(vld1q_f32(wsm1 + cx),     w1a));
                vst1q_f32(wsm1 + cx + 4, vaddq_f32(vld1q_f32(wsm1 + cx + 4), w1b));
            }
#endif
            for (; tx2 < w2; ++tx2) {
                const int cx = tx2 * 2;
                const float v00 = deq_inv(p0[src_row + tx2]);
                const float v01 = deq_inv(p1[src_row + tx2]);
                const float v10 = deq_inv(p2[src_row + tx2]);
                const float v11 = deq_inv(p3[src_row + tx2]);

                const float w00 = win_row0[cx];
                const float w01 = win_row0[cx + 1];
                const float w10 = win_row1[cx];
                const float w11 = win_row1[cx + 1];

                acc[dst_row0 + cx]     += v00 * w00;
                wsum[dst_row0 + cx]    += w00;
                acc[dst_row0 + cx + 1] += v01 * w01;
                wsum[dst_row0 + cx + 1]+= w01;
                acc[dst_row1 + cx]     += v10 * w10;
                wsum[dst_row1 + cx]    += w10;
                acc[dst_row1 + cx + 1] += v11 * w11;
                wsum[dst_row1 + cx + 1]+= w11;
            }
        } else {
            for (int tx2 = 0; tx2 < w2; ++tx2) {
                const int c0 = T - 1 - (tx2 * 2);
                const int c1 = T - 1 - (tx2 * 2 + 1);
                const float v00 = deq_inv(p0[src_row + tx2]);
                const float v01 = deq_inv(p1[src_row + tx2]);
                const float v10 = deq_inv(p2[src_row + tx2]);
                const float v11 = deq_inv(p3[src_row + tx2]);

                const float w00 = win_row0[c0];
                const float w01 = win_row0[c1];
                const float w10 = win_row1[c0];
                const float w11 = win_row1[c1];

                acc[dst_row0 + c0] += v00 * w00;
                wsum[dst_row0 + c0] += w00;
                acc[dst_row0 + c1] += v01 * w01;
                wsum[dst_row0 + c1] += w01;
                acc[dst_row1 + c0] += v10 * w10;
                wsum[dst_row1 + c0] += w10;
                acc[dst_row1 + c1] += v11 * w11;
                wsum[dst_row1 + c1] += w11;
            }
        }
    }
}

void finalize_tiled_bayer(const TileGrid& grid,
                          const std::vector<float>& acc,
                          const std::vector<float>& wsum,
                          std::vector<float>& out_bayer) {
    out_bayer.resize(static_cast<size_t>(grid.img_h) * grid.img_w);
    for (int y = 0; y < grid.img_h; ++y) {
        const size_t src = static_cast<size_t>(y) * grid.padded_w;
        const size_t dst = static_cast<size_t>(y) * grid.img_w;
        for (int x = 0; x < grid.img_w; ++x) {
            float w = std::max(wsum[src + x], 1e-6f);
            out_bayer[dst + x] = std::min(1.0f, std::max(0.0f, acc[src + x] / w));
        }
    }
}

KSigmaSafeRange compute_ksigma_safe_range(const KSigmaAffine& ksigma,
                                          double q_in_scale,
                                          int32_t q_in_offset,
                                          double q_out_scale,
                                          int32_t q_out_offset,
                                          float start_frac,
                                          float end_frac) {
    KSigmaSafeRange r;
    const double fm = static_cast<double>(ksigma.fwd_mul);
    if (fm <= 1e-6 || q_in_scale <= 0.0 || q_out_scale <= 0.0) {
        return r;
    }
    const double q_in_max = (65535.0 + static_cast<double>(q_in_offset)) * q_in_scale;
    const double q_out_max = (65535.0 + static_cast<double>(q_out_offset)) * q_out_scale;
    const double x_k_max = std::min(q_in_max, q_out_max);
    if (x_k_max <= 0.0) {
        return r;
    }

    const double fa = static_cast<double>(ksigma.fwd_add);
    const double s_frac = std::min(1.0, std::max(0.0, static_cast<double>(start_frac)));
    const double e_frac = std::min(1.0, std::max(s_frac + 1e-4, static_cast<double>(end_frac)));

    const double ramp_start = (x_k_max * s_frac - fa) / fm;
    const double ramp_end = (x_k_max * e_frac - fa) / fm;
    r.ramp_start = static_cast<float>(ramp_start);
    r.ramp_end = static_cast<float>(ramp_end);
    r.enabled = (r.ramp_start < 1.0f);
    return r;
}

bool tile_needs_npu_under_ks_safe(const float* bayer_01,
                                  int img_h,
                                  int img_w,
                                  const TileCoord& coord,
                                  int tile_size,
                                  const KSigmaSafeRange& safe_range) {
    if (!safe_range.enabled) return true;
    if (safe_range.ramp_end <= 0.0f) return false;
    const float thr = safe_range.ramp_end;
    const int y_end = std::min(img_h, coord.y + tile_size);
    const int x_end = std::min(img_w, coord.x + tile_size);
    for (int y = std::max(0, coord.y); y + 1 < y_end; y += 2) {
        const float* r0 = bayer_01 + static_cast<size_t>(y) * img_w;
        const float* r1 = bayer_01 + static_cast<size_t>(y + 1) * img_w;
        for (int x = std::max(0, coord.x); x + 1 < x_end; x += 2) {
            float q_max = std::max(std::max(r0[x], r0[x + 1]), std::max(r1[x], r1[x + 1]));
            if (q_max < thr) return true;
        }
    }
    return false;
}

namespace {

inline float apply_ksigma_safe_guard(float alpha, float q_max, const KSigmaSafeRange* safe_range) {
    if (!safe_range || !safe_range->enabled) return alpha;
    if (q_max >= safe_range->ramp_end) return 0.0f;
    if (q_max <= safe_range->ramp_start) return alpha;
    const float span = std::max(1e-5f, safe_range->ramp_end - safe_range->ramp_start);
    const float ct = (q_max - safe_range->ramp_start) / span;
    const float guard = 1.0f - ct * ct * (3.0f - 2.0f * ct);  // C1 smooth fade to 0
    return alpha * guard;
}

}  // namespace

void finalize_and_blend_bayer(const TileGrid& grid,
                              const std::vector<float>& acc,
                              const std::vector<float>& wsum,
                              const float* merged_01,
                              float alpha_shadow,
                              float alpha_highlight,
                              float luma_low,
                              float luma_high,
                              float* out_01,
                              const KSigmaSafeRange* safe_range) {
    const int H = grid.img_h;
    const int W = grid.img_w;
    const int PW = grid.padded_w;
    const bool const_alpha = (std::fabs(alpha_shadow - alpha_highlight) < 1e-6f);
    const bool use_guard = (safe_range != nullptr && safe_range->enabled);
    const float inv_range = 1.0f / std::max(1e-5f, luma_high - luma_low);
    const int h2 = H / 2;
    const int n_threads = 4;

    auto worker = [&](int t_id) {
#ifdef __ANDROID__
        setpriority(PRIO_PROCESS, 0, 2);
#endif
        const int y2_start = (h2 * t_id) / n_threads;
        const int y2_end = (h2 * (t_id + 1)) / n_threads;
        for (int y2 = y2_start; y2 < y2_end; ++y2) {
            const int y = y2 * 2;
            const size_t s0 = static_cast<size_t>(y) * PW;
            const size_t s1 = static_cast<size_t>(y + 1) * PW;
            const size_t d0 = static_cast<size_t>(y) * W;
            const size_t d1 = static_cast<size_t>(y + 1) * W;
            for (int x = 0; x < W; x += 2) {
                const float m00 = merged_01[d0 + x];
                const float m01 = merged_01[d0 + x + 1];
                const float m10 = merged_01[d1 + x];
                const float m11 = merged_01[d1 + x + 1];

                float a = alpha_shadow;
                if (!const_alpha) {
                    const float luma = 0.25f * (m00 + m01 + m10 + m11);
                    const float t = std::min(1.0f, std::max(0.0f, (luma - luma_low) * inv_range));
                    a = alpha_shadow + (alpha_highlight - alpha_shadow) * t;
                }
                if (use_guard) {
                    const float q_max = std::max(std::max(m00, m01), std::max(m10, m11));
                    a = apply_ksigma_safe_guard(a, q_max, safe_range);
                }
                if (a <= 0.0f) {
                    out_01[d0 + x]     = m00 < 0.0f ? 0.0f : (m00 > 1.0f ? 1.0f : m00);
                    out_01[d0 + x + 1] = m01 < 0.0f ? 0.0f : (m01 > 1.0f ? 1.0f : m01);
                    out_01[d1 + x]     = m10 < 0.0f ? 0.0f : (m10 > 1.0f ? 1.0f : m10);
                    out_01[d1 + x + 1] = m11 < 0.0f ? 0.0f : (m11 > 1.0f ? 1.0f : m11);
                    continue;
                }

                float d00 = acc[s0 + x]     / std::max(wsum[s0 + x], 1e-6f);
                float d01 = acc[s0 + x + 1] / std::max(wsum[s0 + x + 1], 1e-6f);
                float d10 = acc[s1 + x]     / std::max(wsum[s1 + x], 1e-6f);
                float d11 = acc[s1 + x + 1] / std::max(wsum[s1 + x + 1], 1e-6f);
                d00 = d00 < 0.0f ? 0.0f : (d00 > 1.0f ? 1.0f : d00);
                d01 = d01 < 0.0f ? 0.0f : (d01 > 1.0f ? 1.0f : d01);
                d10 = d10 < 0.0f ? 0.0f : (d10 > 1.0f ? 1.0f : d10);
                d11 = d11 < 0.0f ? 0.0f : (d11 > 1.0f ? 1.0f : d11);

                const float ia = 1.0f - a;
                float o00 = ia * m00 + a * d00;
                float o01 = ia * m01 + a * d01;
                float o10 = ia * m10 + a * d10;
                float o11 = ia * m11 + a * d11;
                out_01[d0 + x]     = o00 < 0.0f ? 0.0f : (o00 > 1.0f ? 1.0f : o00);
                out_01[d0 + x + 1] = o01 < 0.0f ? 0.0f : (o01 > 1.0f ? 1.0f : o01);
                out_01[d1 + x]     = o10 < 0.0f ? 0.0f : (o10 > 1.0f ? 1.0f : o10);
                out_01[d1 + x + 1] = o11 < 0.0f ? 0.0f : (o11 > 1.0f ? 1.0f : o11);
            }
        }
    };

    std::vector<std::thread> threads;
    threads.reserve(n_threads);
    for (int t = 0; t < n_threads; ++t) threads.emplace_back(worker, t);
    for (auto& th : threads) th.join();
}

void residual_blend_bayer(const float* merged_01,
                          const float* denoised_01,
                          int img_h,
                          int img_w,
                          float alpha_shadow,
                          float alpha_highlight,
                          float luma_low,
                          float luma_high,
                          float* out_01,
                          const KSigmaSafeRange* safe_range) {
    const size_t n = static_cast<size_t>(img_h) * img_w;
    const bool use_guard = (safe_range != nullptr && safe_range->enabled);
    if (!use_guard && std::fabs(alpha_shadow - alpha_highlight) < 1e-6f) {
        const float a = alpha_shadow;
        const float ia = 1.0f - a;
        for (size_t i = 0; i < n; ++i) {
            out_01[i] = std::min(1.0f, std::max(0.0f, ia * merged_01[i] + a * denoised_01[i]));
        }
        return;
    }

    const float inv_range = 1.0f / std::max(1e-5f, luma_high - luma_low);
    for (int y = 0; y < img_h; y += 2) {
        const size_t r0 = static_cast<size_t>(y) * img_w;
        const size_t r1 = static_cast<size_t>(y + 1) * img_w;
        for (int x = 0; x < img_w; x += 2) {
            const float m00 = merged_01[r0 + x];
            const float m01 = merged_01[r0 + x + 1];
            const float m10 = merged_01[r1 + x];
            const float m11 = merged_01[r1 + x + 1];
            // Compute per-2x2-quad luma so all 4 CFA pixels share identical alpha (zero chroma shift)
            const float luma = 0.25f * (m00 + m01 + m10 + m11);
            const float t = std::min(1.0f, std::max(0.0f, (luma - luma_low) * inv_range));
            float a = alpha_shadow + (alpha_highlight - alpha_shadow) * t;
            if (use_guard) {
                const float q_max = std::max(std::max(m00, m01), std::max(m10, m11));
                a = apply_ksigma_safe_guard(a, q_max, safe_range);
            }
            const float ia = 1.0f - a;
            out_01[r0 + x]     = std::min(1.0f, std::max(0.0f, ia * m00 + a * denoised_01[r0 + x]));
            out_01[r0 + x + 1] = std::min(1.0f, std::max(0.0f, ia * m01 + a * denoised_01[r0 + x + 1]));
            out_01[r1 + x]     = std::min(1.0f, std::max(0.0f, ia * m10 + a * denoised_01[r1 + x]));
            out_01[r1 + x + 1] = std::min(1.0f, std::max(0.0f, ia * m11 + a * denoised_01[r1 + x + 1]));
        }
    }
}

}  // namespace sm8650
