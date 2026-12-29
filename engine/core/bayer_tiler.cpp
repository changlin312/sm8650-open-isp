#include "bayer_tiler.h"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstring>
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

inline float clampf_bt(float v, float lo, float hi) {
    return v < lo ? lo : (v > hi ? hi : v);
}

inline int clampi_bt(int v, int lo, int hi) {
    return v < lo ? lo : (v > hi ? hi : v);
}

inline float apply_ksigma_safe_guard(float alpha, float q_max, const KSigmaSafeRange* safe_range) {
    if (!safe_range || !safe_range->enabled) return alpha;
    if (q_max >= safe_range->ramp_end) return 0.0f;
    if (q_max <= safe_range->ramp_start) return alpha;
    const float span = std::max(1e-5f, safe_range->ramp_end - safe_range->ramp_start);
    const float ct = (q_max - safe_range->ramp_start) / span;
    const float guard = 1.0f - ct * ct * (3.0f - 2.0f * ct);  // C1 smooth fade to 0
    return alpha * guard;
}

inline void fill_quad_luma_row(const float* merged_01, int W, int H, int y2, float* dst_row) {
    const int y = clampi_bt(y2, 0, H / 2 - 1) * 2;
    const float* r0 = merged_01 + static_cast<size_t>(y) * W;
    const float* r1 = merged_01 + static_cast<size_t>(y + 1) * W;
    const int w2 = W / 2;
    int x2 = 0;
#if TILER_USE_NEON
    const float32x4_t v_qtr = vdupq_n_f32(0.25f);
    for (; x2 + 4 <= w2; x2 += 4) {
        const int x = x2 * 2;
        float32x4x2_t a = vld2q_f32(r0 + x);
        float32x4x2_t b = vld2q_f32(r1 + x);
        float32x4_t s = vaddq_f32(vaddq_f32(a.val[0], a.val[1]), vaddq_f32(b.val[0], b.val[1]));
        vst1q_f32(dst_row + x2, vmulq_f32(s, v_qtr));
    }
#endif
    for (; x2 < w2; ++x2) {
        const int x = x2 * 2;
        dst_row[x2] = 0.25f * (r0[x] + r0[x + 1] + r1[x] + r1[x + 1]);
    }
}

}  // namespace

void build_smoothed_neff_map(const float* ch_neff,
                             int ny,
                             int nx,
                             int tile_size,
                             int tile_stride,
                             int max_frames,
                             SpatialNeffMap& out_map) {
    out_map = {};
    if (!ch_neff || ny <= 0 || nx <= 0) return;
    const int nf = std::max(1, max_frames);
    const float max_f = static_cast<float>(nf);
    const size_t n_tiles = static_cast<size_t>(ny) * nx;

    std::vector<float> raw(n_tiles);
    double sum_neff = 0.0;
    for (size_t i = 0; i < n_tiles; ++i) {
        const float az_avg = 0.25f * (ch_neff[i * 4 + 0] + ch_neff[i * 4 + 1] +
                                      ch_neff[i * 4 + 2] + ch_neff[i * 4 + 3]);
        const float ne = clampf_bt(1.0f + az_avg, 1.0f, max_f);
        raw[i] = ne;
        sum_neff += static_cast<double>(ne);
    }

    // Separable 5-tap Gaussian [1, 4, 6, 4, 1]/16 removes tile-grid discontinuities
    // while preserving localized moving-object drops in N_eff.
    static constexpr float kW5[5] = {1.0f / 16.0f, 4.0f / 16.0f, 6.0f / 16.0f, 4.0f / 16.0f, 1.0f / 16.0f};
    std::vector<float> tmp(n_tiles);
    for (int r = 0; r < ny; ++r) {
        const size_t row = static_cast<size_t>(r) * nx;
        for (int c = 0; c < nx; ++c) {
            float acc = 0.0f;
            for (int k = -2; k <= 2; ++k) {
                acc += kW5[k + 2] * raw[row + clampi_bt(c + k, 0, nx - 1)];
            }
            tmp[row + c] = acc;
        }
    }

    out_map.ny = ny;
    out_map.nx = nx;
    out_map.tile_size = tile_size;
    out_map.tile_stride = tile_stride;
    out_map.max_frames = nf;
    out_map.mean_n_eff = static_cast<float>(sum_neff / std::max<size_t>(1, n_tiles));
    out_map.grid.resize(n_tiles);
    for (int r = 0; r < ny; ++r) {
        const size_t row = static_cast<size_t>(r) * nx;
        for (int c = 0; c < nx; ++c) {
            float acc = 0.0f;
            for (int k = -2; k <= 2; ++k) {
                acc += kW5[k + 2] * tmp[static_cast<size_t>(clampi_bt(r + k, 0, ny - 1)) * nx + c];
            }
            out_map.grid[row + c] = clampf_bt(acc, 1.0f, max_f);
        }
    }
}

float sample_spatial_neff(const SpatialNeffMap& map, int y2, int x2) {
    if (!map.valid()) return std::max(1.0f, map.mean_n_eff);
    const float inv_stride = 1.0f / static_cast<float>(std::max(1, map.tile_stride));
    const float half_t = 0.5f * static_cast<float>(map.tile_size);
    const float fy = clampf_bt((static_cast<float>(y2) + 0.5f - half_t) * inv_stride,
                               0.0f, static_cast<float>(map.ny - 1));
    const float fx = clampf_bt((static_cast<float>(x2) + 0.5f - half_t) * inv_stride,
                               0.0f, static_cast<float>(map.nx - 1));
    const int r0 = static_cast<int>(fy);
    const int c0 = static_cast<int>(fx);
    const int r1 = std::min(r0 + 1, map.ny - 1);
    const int c1 = std::min(c0 + 1, map.nx - 1);
    const float wy = fy - static_cast<float>(r0);
    const float wx = fx - static_cast<float>(c0);
    const float v00 = map.grid[static_cast<size_t>(r0) * map.nx + c0];
    const float v01 = map.grid[static_cast<size_t>(r0) * map.nx + c1];
    const float v10 = map.grid[static_cast<size_t>(r1) * map.nx + c0];
    const float v11 = map.grid[static_cast<size_t>(r1) * map.nx + c1];
    const float top = v00 + (v01 - v00) * wx;
    const float bot = v10 + (v11 - v10) * wx;
    return top + (bot - top) * wy;
}

SnrBlendConfig make_snr_blend_config(const HP3NoiseProfile& prof,
                                     double iso,
                                     const SpatialNeffMap* neff_map,
                                     float scalar_n_eff,
                                     float shadow_lift_bias) {
    double k_dn = 0.0, sr_dn = 0.0;
    hp3_get_params_dn(prof, std::max(50.0, iso), k_dn, sr_dn);
    const double inv_scale = 1.0 / std::max(1.0, prof.scale_dn);

    SnrBlendConfig cfg;
    cfg.enabled = true;
    cfg.k_shot = static_cast<float>(std::max(1e-9, k_dn * inv_scale));
    const double sr_norm = sr_dn * inv_scale;
    cfg.var_read = static_cast<float>(std::max(1e-12, sr_norm * sr_norm));
    cfg.shadow_lift_bias = clampf_bt(shadow_lift_bias, 0.0f, 1.0f);
    cfg.neff_map = (neff_map && neff_map->valid()) ? neff_map : nullptr;
    cfg.scalar_n_eff = std::max(1.0f, scalar_n_eff);
    return cfg;
}

struct SnrLuts {
    float log2_mant[1025];
    float sig[1025];
    SnrLuts() {
        for (int i = 0; i <= 1024; ++i) {
            log2_mant[i] = static_cast<float>(std::log2(1.0 + static_cast<double>(i) / 1024.0));
            const double z = -12.0 + 24.0 * (static_cast<double>(i) / 1024.0);
            sig[i] = static_cast<float>(1.0 / (1.0 + std::exp(z)));
        }
    }
};

inline const SnrLuts& get_snr_luts() {
    static const SnrLuts kLuts;
    return kLuts;
}

float compute_snr_adaptive_alpha(float luma_01, float n_eff, const SnrBlendConfig& cfg) {
    // Thread-safe L1-resident 1024-entry LUTs for strictly monotonic log2(mantissa) and sigmoid.
    const SnrLuts& luts = get_snr_luts();

    const float a_min = clampf_bt(cfg.alpha_min, 0.0f, 1.0f);
    const float a_max = clampf_bt(cfg.alpha_max, a_min, 1.0f);
    const float I = std::max(0.0f, luma_01);
    const float ne = std::max(1.0f, n_eff);
    const float var1 = std::max(cfg.k_shot * I + cfg.var_read, 1e-12f);
    const float snr2 = (I * I * ne) / var1;
    if (snr2 <= 1e-12f) return a_max;

    uint32_t bits = 0;
    std::memcpy(&bits, &snr2, sizeof(bits));
    const int exp2 = static_cast<int>((bits >> 23) & 0xFFu) - 127;
    const uint32_t mant = bits & 0x7FFFFFu;
    const uint32_t m_idx = mant >> 13;  // 0..1023
    const float m_frac = static_cast<float>(mant & 0x1FFFu) * (1.0f / 8192.0f);
    const float log2_snr2 = static_cast<float>(exp2) +
                            luts.log2_mant[m_idx] + (luts.log2_mant[m_idx + 1] - luts.log2_mant[m_idx]) * m_frac;
    const float log2_snr = 0.5f * log2_snr2;

    const float mid = cfg.log2_snr_mid + 0.30f * clampf_bt(cfg.shadow_lift_bias, 0.0f, 1.0f);
    const float z = clampf_bt(cfg.sigmoid_slope * (log2_snr - mid), -12.0f, 12.0f);
    const float sf = (z + 12.0f) * (1024.0f / 24.0f);
    const int s_idx = std::min(1023, std::max(0, static_cast<int>(sf)));
    const float s_frac = sf - static_cast<float>(s_idx);
    const float w = luts.sig[s_idx] + (luts.sig[s_idx + 1] - luts.sig[s_idx]) * s_frac;
    return a_min + (a_max - a_min) * w;
}

void finalize_and_blend_bayer(const TileGrid& grid,
                              const std::vector<float>& acc,
                              const std::vector<float>& wsum,
                              const float* merged_01,
                              float alpha_shadow,
                              float alpha_highlight,
                              float luma_low,
                              float luma_high,
                              float* out_01,
                              const KSigmaSafeRange* safe_range,
                              const SnrBlendConfig* snr_cfg) {
    const int H = grid.img_h;
    const int W = grid.img_w;
    const int PW = grid.padded_w;
    const bool const_alpha = (std::fabs(alpha_shadow - alpha_highlight) < 1e-6f);
    const bool use_snr = (!const_alpha && snr_cfg != nullptr && snr_cfg->enabled);
    const bool use_spatial_neff = (use_snr && snr_cfg->neff_map != nullptr && snr_cfg->neff_map->valid());
    const bool use_guard = (safe_range != nullptr && safe_range->enabled);
    const float inv_range = 1.0f / std::max(1e-5f, luma_high - luma_low);
    const int h2 = H / 2;
    const int w2 = W / 2;
    const int n_threads = 5;

    auto worker = [&](int t_id) {
#ifdef __ANDROID__
        setpriority(PRIO_PROCESS, 0, 2);
#endif
        const int y2_start = (h2 * t_id) / n_threads;
        const int y2_end = (h2 * (t_id + 1)) / n_threads;

        // 3-row rolling L1-resident quad-luma buffer for 3x3 box-guided I(x, y)
        std::vector<float> luma_ring;
        float* row_prev = nullptr;
        float* row_curr = nullptr;
        float* row_next = nullptr;
        if (use_snr && y2_start < y2_end) {
            luma_ring.resize(static_cast<size_t>(3) * w2);
            row_prev = luma_ring.data();
            row_curr = luma_ring.data() + w2;
            row_next = luma_ring.data() + static_cast<size_t>(2) * w2;
            fill_quad_luma_row(merged_01, W, H, y2_start - 1, row_prev);
            fill_quad_luma_row(merged_01, W, H, y2_start, row_curr);
        }

        const SpatialNeffMap* nmap = use_spatial_neff ? snr_cfg->neff_map : nullptr;
        const float nmap_inv_s = nmap ? (1.0f / static_cast<float>(std::max(1, nmap->tile_stride))) : 0.0f;
        const float nmap_half_t = nmap ? (0.5f * static_cast<float>(nmap->tile_size)) : 0.0f;

        for (int y2 = y2_start; y2 < y2_end; ++y2) {
            if (use_snr) {
                fill_quad_luma_row(merged_01, W, H, y2 + 1, row_next);
            }
            const int y = y2 * 2;
            const size_t s0 = static_cast<size_t>(y) * PW;
            const size_t s1 = static_cast<size_t>(y + 1) * PW;
            const size_t d0 = static_cast<size_t>(y) * W;
            const size_t d1 = static_cast<size_t>(y + 1) * W;

            const float* nr0 = nullptr;
            const float* nr1 = nullptr;
            float nwy = 0.0f;
            if (nmap) {
                const float fy = clampf_bt((static_cast<float>(y2) + 0.5f - nmap_half_t) * nmap_inv_s,
                                           0.0f, static_cast<float>(nmap->ny - 1));
                const int r0 = static_cast<int>(fy);
                const int r1 = std::min(r0 + 1, nmap->ny - 1);
                nwy = fy - static_cast<float>(r0);
                nr0 = nmap->grid.data() + static_cast<size_t>(r0) * nmap->nx;
                nr1 = nmap->grid.data() + static_cast<size_t>(r1) * nmap->nx;
            }

            for (int x2 = 0; x2 < w2; ++x2) {
                const int x = x2 * 2;
                const float m00 = merged_01[d0 + x];
                const float m01 = merged_01[d0 + x + 1];
                const float m10 = merged_01[d1 + x];
                const float m11 = merged_01[d1 + x + 1];

                float a = alpha_shadow;
                if (use_snr) {
                    const int xm = (x2 > 0) ? (x2 - 1) : 0;
                    const int xp = (x2 + 1 < w2) ? (x2 + 1) : (w2 - 1);
                    const float luma_lp = (row_prev[xm] + row_prev[x2] + row_prev[xp] +
                                           row_curr[xm] + row_curr[x2] + row_curr[xp] +
                                           row_next[xm] + row_next[x2] + row_next[xp]) * (1.0f / 9.0f);
                    float ne = snr_cfg->scalar_n_eff;
                    if (nmap) {
                        const float fx = clampf_bt((static_cast<float>(x2) + 0.5f - nmap_half_t) * nmap_inv_s,
                                                   0.0f, static_cast<float>(nmap->nx - 1));
                        const int c0 = static_cast<int>(fx);
                        const int c1 = std::min(c0 + 1, nmap->nx - 1);
                        const float nwx = fx - static_cast<float>(c0);
                        const float top = nr0[c0] + (nr0[c1] - nr0[c0]) * nwx;
                        const float bot = nr1[c0] + (nr1[c1] - nr1[c0]) * nwx;
                        ne = top + (bot - top) * nwy;
                    }
                    a = compute_snr_adaptive_alpha(luma_lp, ne, *snr_cfg);
                } else if (!const_alpha) {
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

            if (use_snr) {
                float* tmp_ptr = row_prev;
                row_prev = row_curr;
                row_curr = row_next;
                row_next = tmp_ptr;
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
                          const KSigmaSafeRange* safe_range,
                          const SnrBlendConfig* snr_cfg) {
    const size_t n = static_cast<size_t>(img_h) * img_w;
    const bool const_alpha = (std::fabs(alpha_shadow - alpha_highlight) < 1e-6f);
    const bool use_snr = (!const_alpha && snr_cfg != nullptr && snr_cfg->enabled);
    const bool use_guard = (safe_range != nullptr && safe_range->enabled);
    if (!use_guard && !use_snr && const_alpha) {
        const float a = alpha_shadow;
        const float ia = 1.0f - a;
        for (size_t i = 0; i < n; ++i) {
            out_01[i] = std::min(1.0f, std::max(0.0f, ia * merged_01[i] + a * denoised_01[i]));
        }
        return;
    }

    const int h2 = img_h / 2;
    const int w2 = img_w / 2;
    const float inv_range = 1.0f / std::max(1e-5f, luma_high - luma_low);
    std::vector<float> luma_ring;
    float* row_prev = nullptr;
    float* row_curr = nullptr;
    float* row_next = nullptr;
    if (use_snr && h2 > 0 && w2 > 0) {
        luma_ring.resize(static_cast<size_t>(3) * w2);
        row_prev = luma_ring.data();
        row_curr = luma_ring.data() + w2;
        row_next = luma_ring.data() + static_cast<size_t>(2) * w2;
        fill_quad_luma_row(merged_01, img_w, img_h, 0, row_prev);
        fill_quad_luma_row(merged_01, img_w, img_h, 0, row_curr);
    }

    for (int y2 = 0; y2 < h2; ++y2) {
        if (use_snr) {
            fill_quad_luma_row(merged_01, img_w, img_h, y2 + 1, row_next);
        }
        const int y = y2 * 2;
        const size_t r0 = static_cast<size_t>(y) * img_w;
        const size_t r1 = static_cast<size_t>(y + 1) * img_w;
        for (int x2 = 0; x2 < w2; ++x2) {
            const int x = x2 * 2;
            const float m00 = merged_01[r0 + x];
            const float m01 = merged_01[r0 + x + 1];
            const float m10 = merged_01[r1 + x];
            const float m11 = merged_01[r1 + x + 1];
            float a = alpha_shadow;
            if (use_snr) {
                const int xm = (x2 > 0) ? (x2 - 1) : 0;
                const int xp = (x2 + 1 < w2) ? (x2 + 1) : (w2 - 1);
                const float luma_lp = (row_prev[xm] + row_prev[x2] + row_prev[xp] +
                                       row_curr[xm] + row_curr[x2] + row_curr[xp] +
                                       row_next[xm] + row_next[x2] + row_next[xp]) * (1.0f / 9.0f);
                const float ne = (snr_cfg->neff_map && snr_cfg->neff_map->valid())
                                 ? sample_spatial_neff(*snr_cfg->neff_map, y2, x2)
                                 : snr_cfg->scalar_n_eff;
                a = compute_snr_adaptive_alpha(luma_lp, ne, *snr_cfg);
            } else if (!const_alpha) {
                const float luma = 0.25f * (m00 + m01 + m10 + m11);
                const float t = std::min(1.0f, std::max(0.0f, (luma - luma_low) * inv_range));
                a = alpha_shadow + (alpha_highlight - alpha_shadow) * t;
            }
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
        if (use_snr) {
            float* tmp_ptr = row_prev;
            row_prev = row_curr;
            row_curr = row_next;
            row_next = tmp_ptr;
        }
    }
}

void unpack_jdd_nchw_u16_and_accumulate(const uint16_t* in_nchw_u16,
                                        const TileGrid& grid,
                                        const TileCoord& coord,
                                        const std::string& cfa,
                                        const KSigmaAffine& ksigma,
                                        double q_out_scale,
                                        int32_t q_out_offset,
                                        std::vector<float>& acc_rgb,
                                        std::vector<float>& wsum) {
    const int T = grid.tile_size;
    const int pad_w = grid.padded_w;
    const size_t plane_sz = static_cast<size_t>(T) * static_cast<size_t>(T);

    const uint16_t* pR = in_nchw_u16;
    const uint16_t* pG = in_nchw_u16 + plane_sz;
    const uint16_t* pB = in_nchw_u16 + plane_sz * 2;

    const float deq_mul = static_cast<float>(q_out_scale) * ksigma.inv_mul;
    const float deq_add = static_cast<float>(q_out_scale * static_cast<double>(q_out_offset)) * ksigma.inv_mul + ksigma.inv_add;
    auto deq_inv = [&](uint16_t u) -> float {
        const float v = static_cast<float>(u) * deq_mul + deq_add;
        return v < 0.0f ? 0.0f : (v > 1.0f ? 1.0f : v);
    };

    const bool flip_y = (cfa == "GBRG" || cfa == "BGGR");
    const bool flip_x = (cfa == "GRBG" || cfa == "BGGR");

    for (int sy = 0; sy < T; ++sy) {
        const int dy = flip_y ? (T - 1 - sy) : sy;
        const size_t src_row = static_cast<size_t>(sy) * T;
        const size_t dst_row = static_cast<size_t>(coord.y + dy) * pad_w + static_cast<size_t>(coord.x);
        const float* win_row = grid.window_2d.data() + static_cast<size_t>(dy) * T;
        float* a_ptr = acc_rgb.data() + dst_row * 3;
        float* w_ptr = wsum.data() + dst_row;

        if (!flip_x) {
            for (int sx = 0; sx < T; ++sx) {
                const float w = win_row[sx];
                const float r = deq_inv(pR[src_row + sx]);
                const float g = deq_inv(pG[src_row + sx]);
                const float b = deq_inv(pB[src_row + sx]);
                const size_t o = static_cast<size_t>(sx) * 3;
                a_ptr[o]     += r * w;
                a_ptr[o + 1] += g * w;
                a_ptr[o + 2] += b * w;
                w_ptr[sx]    += w;
            }
        } else {
            for (int sx = 0; sx < T; ++sx) {
                const int dx = T - 1 - sx;
                const float w = win_row[dx];
                const float r = deq_inv(pR[src_row + sx]);
                const float g = deq_inv(pG[src_row + sx]);
                const float b = deq_inv(pB[src_row + sx]);
                const size_t o = static_cast<size_t>(dx) * 3;
                a_ptr[o]     += r * w;
                a_ptr[o + 1] += g * w;
                a_ptr[o + 2] += b * w;
                w_ptr[dx]    += w;
            }
        }
    }
}

namespace {

inline int cfa_color_id(int y, int x, int cfa_id) {
    // Returns 0=R, 1=G, 2=B
    const int idx = ((y & 1) << 1) | (x & 1);
    static const int kLut[4][4] = {
        {1, 2, 0, 1},  // 0: GBRG
        {0, 1, 1, 2},  // 1: RGGB
        {1, 0, 2, 1},  // 2: GRBG
        {2, 1, 1, 0},  // 3: BGGR
    };
    return kLut[cfa_id & 3][idx];
}

inline int cfa_str_to_id(const std::string& cfa) {
    if (cfa == "RGGB") return 1;
    if (cfa == "GRBG") return 2;
    if (cfa == "BGGR") return 3;
    return 0;  // GBRG
}

inline void bilinear_bayer_rgb_at(const float* bayer, int H, int W, int cfa_id,
                                  int y, int x, float& out_r, float& out_g, float& out_b) {
    auto s = [&](int yy, int xx) -> float {
        return bayer[static_cast<size_t>(clampi_bt(yy, 0, H - 1)) * W + clampi_bt(xx, 0, W - 1)];
    };
    const int col = cfa_color_id(y, x, cfa_id);
    const float c = s(y, x);
    if (col == 0) {  // R site
        out_r = c;
        out_g = 0.25f * (s(y - 1, x) + s(y + 1, x) + s(y, x - 1) + s(y, x + 1));
        out_b = 0.25f * (s(y - 1, x - 1) + s(y - 1, x + 1) + s(y + 1, x - 1) + s(y + 1, x + 1));
    } else if (col == 2) {  // B site
        out_b = c;
        out_g = 0.25f * (s(y - 1, x) + s(y + 1, x) + s(y, x - 1) + s(y, x + 1));
        out_r = 0.25f * (s(y - 1, x - 1) + s(y - 1, x + 1) + s(y + 1, x - 1) + s(y + 1, x + 1));
    } else {  // G site
        out_g = c;
        const int left_col = cfa_color_id(y, x - 1, cfa_id);
        const float h_avg = 0.5f * (s(y, x - 1) + s(y, x + 1));
        const float v_avg = 0.5f * (s(y - 1, x) + s(y + 1, x));
        if (left_col == 0) {
            out_r = h_avg;
            out_b = v_avg;
        } else {
            out_r = v_avg;
            out_b = h_avg;
        }
    }
}

}  // namespace

void finalize_and_blend_jdd_rgb(const TileGrid& grid,
                                const std::vector<float>& acc_rgb,
                                const std::vector<float>& wsum,
                                const float* merged_01,
                                const std::string& cfa,
                                float alpha_shadow,
                                float alpha_highlight,
                                float luma_low,
                                float luma_high,
                                float* out_rgb_01,
                                const KSigmaSafeRange* safe_range,
                                const SnrBlendConfig* snr_cfg) {
    const int H = grid.img_h;
    const int W = grid.img_w;
    const int pad_w = grid.padded_w;
    const int h2 = H / 2;
    const int w2 = W / 2;
    const int cfa_id = cfa_str_to_id(cfa);
    const bool const_alpha = (alpha_shadow == alpha_highlight);
    const bool use_snr = (snr_cfg != nullptr && snr_cfg->enabled && !const_alpha);
    const bool use_guard = (safe_range != nullptr && safe_range->enabled);
    const float inv_range = 1.0f / std::max(1e-5f, luma_high - luma_low);

    std::vector<float> buf0, buf1, buf2;
    float *row_prev = nullptr, *row_curr = nullptr, *row_next = nullptr;
    if (use_snr) {
        buf0.resize(static_cast<size_t>(w2));
        buf1.resize(static_cast<size_t>(w2));
        buf2.resize(static_cast<size_t>(w2));
        row_prev = buf0.data();
        row_curr = buf1.data();
        row_next = buf2.data();
        fill_quad_luma_row(merged_01, W, H, 0, row_prev);
        fill_quad_luma_row(merged_01, W, H, 0, row_curr);
    }

    for (int y2 = 0; y2 < h2; ++y2) {
        if (use_snr) {
            fill_quad_luma_row(merged_01, W, H, y2 + 1, row_next);
        }
        const int y = y2 * 2;
        const size_t mr0 = static_cast<size_t>(y) * W;
        const size_t mr1 = static_cast<size_t>(y + 1) * W;
        for (int x2 = 0; x2 < w2; ++x2) {
            const int x = x2 * 2;
            const float m00 = merged_01[mr0 + x];
            const float m01 = merged_01[mr0 + x + 1];
            const float m10 = merged_01[mr1 + x];
            const float m11 = merged_01[mr1 + x + 1];
            float a = alpha_shadow;
            if (use_snr) {
                const int xm = (x2 > 0) ? (x2 - 1) : 0;
                const int xp = (x2 + 1 < w2) ? (x2 + 1) : (w2 - 1);
                const float luma_lp = (row_prev[xm] + row_prev[x2] + row_prev[xp] +
                                       row_curr[xm] + row_curr[x2] + row_curr[xp] +
                                       row_next[xm] + row_next[x2] + row_next[xp]) * (1.0f / 9.0f);
                const float ne = (snr_cfg->neff_map && snr_cfg->neff_map->valid())
                                 ? sample_spatial_neff(*snr_cfg->neff_map, y2, x2)
                                 : snr_cfg->scalar_n_eff;
                a = compute_snr_adaptive_alpha(luma_lp, ne, *snr_cfg);
            } else if (!const_alpha) {
                const float luma = 0.25f * (m00 + m01 + m10 + m11);
                const float t = std::min(1.0f, std::max(0.0f, (luma - luma_low) * inv_range));
                a = alpha_shadow + (alpha_highlight - alpha_shadow) * t;
            }
            if (use_guard) {
                const float q_max = std::max(std::max(m00, m01), std::max(m10, m11));
                a = apply_ksigma_safe_guard(a, q_max, safe_range);
            }
            const float ia = 1.0f - a;

            for (int dy = 0; dy < 2; ++dy) {
                const int yy = y + dy;
                const size_t prow = static_cast<size_t>(yy) * pad_w + static_cast<size_t>(x);
                const size_t orow = (static_cast<size_t>(yy) * W + static_cast<size_t>(x)) * 3;
                for (int dx = 0; dx < 2; ++dx) {
                    const float ws = wsum[prow + dx];
                    float jr = 0.0f, jg = 0.0f, jb = 0.0f;
                    if (ws > 1e-6f && a > 1e-4f) {
                        const float inv_w = 1.0f / ws;
                        const size_t aidx = (prow + dx) * 3;
                        jr = clampf_bt(acc_rgb[aidx]     * inv_w, 0.0f, 1.0f);
                        jg = clampf_bt(acc_rgb[aidx + 1] * inv_w, 0.0f, 1.0f);
                        jb = clampf_bt(acc_rgb[aidx + 2] * inv_w, 0.0f, 1.0f);
                    }
                    const size_t oidx = orow + static_cast<size_t>(dx) * 3;
                    if (a >= 0.999f && ws > 1e-6f) {
                        out_rgb_01[oidx]     = jr;
                        out_rgb_01[oidx + 1] = jg;
                        out_rgb_01[oidx + 2] = jb;
                    } else {
                        float br = 0.0f, bg = 0.0f, bb = 0.0f;
                        bilinear_bayer_rgb_at(merged_01, H, W, cfa_id, yy, x + dx, br, bg, bb);
                        if (ws <= 1e-6f) {
                            out_rgb_01[oidx]     = br;
                            out_rgb_01[oidx + 1] = bg;
                            out_rgb_01[oidx + 2] = bb;
                        } else {
                            out_rgb_01[oidx]     = clampf_bt(ia * br + a * jr, 0.0f, 1.0f);
                            out_rgb_01[oidx + 1] = clampf_bt(ia * bg + a * jg, 0.0f, 1.0f);
                            out_rgb_01[oidx + 2] = clampf_bt(ia * bb + a * jb, 0.0f, 1.0f);
                        }
                    }
                }
            }
        }
        if (use_snr) {
            float* tmp_ptr = row_prev;
            row_prev = row_curr;
            row_curr = row_next;
            row_next = tmp_ptr;
        }
    }
}

}  // namespace sm8650
