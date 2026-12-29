#include "bayer_tiler.h"

#include <algorithm>
#include <atomic>
#include <cassert>
#include <cmath>
#include <condition_variable>
#include <cstring>
#include <mutex>
#include <thread>

#ifdef __ANDROID__
#include <cstdio>
#include <sched.h>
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

namespace {

inline void cpu_yield_hint() {
#if defined(__aarch64__)
    asm volatile("yield" ::: "memory");
#else
    std::this_thread::yield();
#endif
}

#ifdef __ANDROID__
inline bool read_4_perf_cores_no_prime(cpu_set_t& out_set) {
    struct CpuCap { int cap; int cpu; };
    std::vector<CpuCap> caps;
    caps.reserve(16);
    for (int i = 0; i < 16; ++i) {
        char path[64];
        std::snprintf(path, sizeof(path), "/sys/devices/system/cpu/cpu%d/cpu_capacity", i);
        FILE* fp = std::fopen(path, "r");
        if (!fp) continue;
        int cap = 0;
        if (std::fscanf(fp, "%d", &cap) == 1 && cap > 0) {
            caps.push_back({cap, i});
        }
        std::fclose(fp);
    }
    if (caps.size() < 4) return false;
    std::sort(caps.begin(), caps.end(), [](const CpuCap& a, const CpuCap& b) {
        return (a.cap != b.cap) ? (a.cap > b.cap) : (a.cpu > b.cpu);
    });
    // Skip caps[0] (Prime core, e.g. cpu7 Cortex-X4 on SM8650) so Android UI / RenderThread /
    // Camera HAL always have an uncontended Prime core during burst processing.
    const size_t start = (caps.size() >= 5) ? 1 : 0;
    CPU_ZERO(&out_set);
    for (size_t i = start; i < start + 4; ++i) {
        CPU_SET(caps[i].cpu, &out_set);
    }
    return true;
}
#endif

class TilerThreadPool {
public:
    static constexpr int kNumWorkers = 3;  // 3 workers + calling thread = 4 threads total
    static constexpr int kSpinIters = 256;

    static TilerThreadPool& instance() {
        static TilerThreadPool pool;
        return pool;
    }

    using TaskFn = void (*)(void*, int tid, int nthreads);

    void parallel_for(int n_threads, TaskFn fn, void* ctx) {
        if (n_threads <= 1 || !run_mtx_.try_lock()) {
            fn(ctx, 0, 1);
            return;
        }
        const int nt = std::min(n_threads, kNumWorkers + 1);
        fn_ = fn;
        ctx_ = ctx;
        nthreads_ = nt;
        active_workers_.store(nt - 1, std::memory_order_release);
        const uint64_t next_gen = gen_.load(std::memory_order_relaxed) + 1;
        {
            std::lock_guard<std::mutex> lk(mtx_);
            gen_.store(next_gen, std::memory_order_release);
        }
        cv_work_.notify_all();

        fn(ctx, 0, nt);

        while (active_workers_.load(std::memory_order_acquire) > 0) {
            cpu_yield_hint();
        }
        fn_ = nullptr;
        ctx_ = nullptr;
        run_mtx_.unlock();
    }

    ~TilerThreadPool() {
        {
            std::lock_guard<std::mutex> lk(mtx_);
            stop_.store(true, std::memory_order_release);
        }
        cv_work_.notify_all();
        for (int i = 0; i < kNumWorkers; ++i) {
            if (workers_[i].joinable()) workers_[i].join();
        }
    }

private:
    TilerThreadPool() {
#ifdef __ANDROID__
        cpu_set_t perf_set;
        const bool has_perf = read_4_perf_cores_no_prime(perf_set);
#endif
        for (int i = 0; i < kNumWorkers; ++i) {
            const int tid = i + 1;
            workers_[i] = std::thread([this, tid
#ifdef __ANDROID__
                                       , has_perf, perf_set
#endif
            ]() {
#ifdef __ANDROID__
                if (has_perf) {
                    sched_setaffinity(0, sizeof(cpu_set_t), &perf_set);
                }
                setpriority(PRIO_PROCESS, 0, 1);
#endif
                uint64_t local_gen = 0;
                while (true) {
                    bool woke = false;
                    for (int s = 0; s < kSpinIters; ++s) {
                        if (stop_.load(std::memory_order_acquire)) return;
                        if (gen_.load(std::memory_order_acquire) != local_gen) {
                            woke = true;
                            break;
                        }
                        cpu_yield_hint();
                    }
                    if (!woke) {
                        std::unique_lock<std::mutex> lk(mtx_);
                        cv_work_.wait(lk, [this, local_gen]() {
                            return stop_.load(std::memory_order_acquire) ||
                                   gen_.load(std::memory_order_acquire) != local_gen;
                        });
                        if (stop_.load(std::memory_order_acquire)) return;
                    }
                    local_gen = gen_.load(std::memory_order_acquire);
                    if (tid < nthreads_ && fn_) {
                        fn_(ctx_, tid, nthreads_);
                    }
                    active_workers_.fetch_sub(1, std::memory_order_release);
                }
            });
        }
    }

    std::mutex run_mtx_;
    std::mutex mtx_;
    std::condition_variable cv_work_;
    TaskFn fn_ = nullptr;
    void* ctx_ = nullptr;
    int nthreads_ = 1;
    std::atomic<int> active_workers_{0};
    std::atomic<uint64_t> gen_{0};
    std::atomic<bool> stop_{false};
    std::thread workers_[kNumWorkers];
};

#if TILER_USE_NEON
inline float32x4_t neon_rev4_f32(float32x4_t v) {
    return vcombine_f32(vrev64_f32(vget_high_f32(v)), vrev64_f32(vget_low_f32(v)));
}

inline float32x4_t neon_deq_clamp_u32(uint32x4_t u32,
                                      float32x4_t v_dmul,
                                      float32x4_t v_dadd,
                                      float32x4_t v_zero,
                                      float32x4_t v_one) {
    const float32x4_t v = vfmaq_f32(v_dadd, vcvtq_f32_u32(u32), v_dmul);
    return vminq_f32(v_one, vmaxq_f32(v_zero, v));
}

inline void neon_accum_jdd_4px(float* a_ptr,
                               float* w_ptr,
                               float32x4_t r,
                               float32x4_t g,
                               float32x4_t b,
                               float32x4_t w) {
    float32x4x3_t acc3 = vld3q_f32(a_ptr);
    acc3.val[0] = vfmaq_f32(acc3.val[0], r, w);
    acc3.val[1] = vfmaq_f32(acc3.val[1], g, w);
    acc3.val[2] = vfmaq_f32(acc3.val[2], b, w);
    vst3q_f32(a_ptr, acc3);
    vst1q_f32(w_ptr, vaddq_f32(vld1q_f32(w_ptr), w));
}

inline void neon_blend_jdd_4px(const float* acc_ptr,
                               const float* wsum_ptr,
                               float32x4_t br,
                               float32x4_t bg,
                               float32x4_t bb,
                               float32x4_t va,
                               float* out_ptr) {
    const float32x4_t v_zero = vdupq_n_f32(0.0f);
    const float32x4_t v_one = vdupq_n_f32(1.0f);
    const float32x4_t v_eps = vdupq_n_f32(1e-6f);
    const float32x4_t v_amin = vdupq_n_f32(1e-4f);
    const float32x4_t v_asnap = vdupq_n_f32(0.999f);

    const float32x4_t w = vld1q_f32(wsum_ptr);
    const uint32x4_t has_w = vcgtq_f32(w, v_eps);
    const uint32x4_t active_j = vcgtq_f32(va, v_amin);
    const float32x4_t inv_w = vdivq_f32(v_one, vmaxq_f32(w, v_eps));

    const float32x4x3_t acc3 = vld3q_f32(acc_ptr);
    float32x4_t jr = vminq_f32(v_one, vmaxq_f32(v_zero, vmulq_f32(acc3.val[0], inv_w)));
    float32x4_t jg = vminq_f32(v_one, vmaxq_f32(v_zero, vmulq_f32(acc3.val[1], inv_w)));
    float32x4_t jb = vminq_f32(v_one, vmaxq_f32(v_zero, vmulq_f32(acc3.val[2], inv_w)));
    jr = vbslq_f32(active_j, jr, v_zero);
    jg = vbslq_f32(active_j, jg, v_zero);
    jb = vbslq_f32(active_j, jb, v_zero);

    float32x4_t ea = vbslq_f32(vcgeq_f32(va, v_asnap), v_one, va);
    ea = vbslq_f32(has_w, ea, v_zero);
    const float32x4_t eia = vsubq_f32(v_one, ea);

    float32x4x3_t out3;
    out3.val[0] = vbslq_f32(has_w, vminq_f32(v_one, vmaxq_f32(v_zero, vfmaq_f32(vmulq_f32(eia, br), ea, jr))), br);
    out3.val[1] = vbslq_f32(has_w, vminq_f32(v_one, vmaxq_f32(v_zero, vfmaq_f32(vmulq_f32(eia, bg), ea, jg))), bg);
    out3.val[2] = vbslq_f32(has_w, vminq_f32(v_one, vmaxq_f32(v_zero, vfmaq_f32(vmulq_f32(eia, bb), ea, jb))), bb);
    vst3q_f32(out_ptr, out3);
}
#endif

struct UnpackJddCtx {
    const uint16_t* pR;
    const uint16_t* pG;
    const uint16_t* pB;
    const float* window_2d;
    float* acc_rgb;
    float* wsum;
    int T;
    int pad_w;
    int coord_y;
    int coord_x;
    float deq_mul;
    float deq_add;
    bool flip_y;
    bool flip_x;
};

void unpack_jdd_worker(void* raw_ctx, int tid, int nthreads) {
    const auto* c = static_cast<const UnpackJddCtx*>(raw_ctx);
    const int T = c->T;
    const int sy_start = (T * tid) / nthreads;
    const int sy_end = (T * (tid + 1)) / nthreads;
    const int pad_w = c->pad_w;
    const float deq_mul = c->deq_mul;
    const float deq_add = c->deq_add;
    const bool flip_y = c->flip_y;
    const bool flip_x = c->flip_x;

    auto deq_inv = [&](uint16_t u) -> float {
        const float v = static_cast<float>(u) * deq_mul + deq_add;
        return v < 0.0f ? 0.0f : (v > 1.0f ? 1.0f : v);
    };

#if TILER_USE_NEON
    const float32x4_t v_zero = vdupq_n_f32(0.0f);
    const float32x4_t v_one = vdupq_n_f32(1.0f);
    const float32x4_t v_dmul = vdupq_n_f32(deq_mul);
    const float32x4_t v_dadd = vdupq_n_f32(deq_add);
#endif

    for (int sy = sy_start; sy < sy_end; ++sy) {
        const int dy = flip_y ? (T - 1 - sy) : sy;
        const size_t src_row = static_cast<size_t>(sy) * T;
        const size_t dst_row = static_cast<size_t>(c->coord_y + dy) * pad_w + static_cast<size_t>(c->coord_x);
        const float* win_row = c->window_2d + static_cast<size_t>(dy) * T;
        float* a_ptr = c->acc_rgb + dst_row * 3;
        float* w_ptr = c->wsum + dst_row;

        int sx = 0;
        if (!flip_x) {
#if TILER_USE_NEON
            for (; sx + 8 <= T; sx += 8) {
                const uint16x8_t ur = vld1q_u16(c->pR + src_row + sx);
                const uint16x8_t ug = vld1q_u16(c->pG + src_row + sx);
                const uint16x8_t ub = vld1q_u16(c->pB + src_row + sx);

                const float32x4_t r0 = neon_deq_clamp_u32(vmovl_u16(vget_low_u16(ur)), v_dmul, v_dadd, v_zero, v_one);
                const float32x4_t g0 = neon_deq_clamp_u32(vmovl_u16(vget_low_u16(ug)), v_dmul, v_dadd, v_zero, v_one);
                const float32x4_t b0 = neon_deq_clamp_u32(vmovl_u16(vget_low_u16(ub)), v_dmul, v_dadd, v_zero, v_one);
                neon_accum_jdd_4px(a_ptr + static_cast<size_t>(sx) * 3, w_ptr + sx,
                                   r0, g0, b0, vld1q_f32(win_row + sx));

                const float32x4_t r1 = neon_deq_clamp_u32(vmovl_high_u16(ur), v_dmul, v_dadd, v_zero, v_one);
                const float32x4_t g1 = neon_deq_clamp_u32(vmovl_high_u16(ug), v_dmul, v_dadd, v_zero, v_one);
                const float32x4_t b1 = neon_deq_clamp_u32(vmovl_high_u16(ub), v_dmul, v_dadd, v_zero, v_one);
                neon_accum_jdd_4px(a_ptr + static_cast<size_t>(sx + 4) * 3, w_ptr + sx + 4,
                                   r1, g1, b1, vld1q_f32(win_row + sx + 4));
            }
#endif
            for (; sx < T; ++sx) {
                const float w = win_row[sx];
                const float r = deq_inv(c->pR[src_row + sx]);
                const float g = deq_inv(c->pG[src_row + sx]);
                const float b = deq_inv(c->pB[src_row + sx]);
                const size_t o = static_cast<size_t>(sx) * 3;
                a_ptr[o]     += r * w;
                a_ptr[o + 1] += g * w;
                a_ptr[o + 2] += b * w;
                w_ptr[sx]    += w;
            }
        } else {
#if TILER_USE_NEON
            for (; sx + 8 <= T; sx += 8) {
                const uint16x8_t ur = vld1q_u16(c->pR + src_row + sx);
                const uint16x8_t ug = vld1q_u16(c->pG + src_row + sx);
                const uint16x8_t ub = vld1q_u16(c->pB + src_row + sx);

                const int dx0 = T - 4 - sx;
                const float32x4_t r0 = neon_rev4_f32(neon_deq_clamp_u32(vmovl_u16(vget_low_u16(ur)), v_dmul, v_dadd, v_zero, v_one));
                const float32x4_t g0 = neon_rev4_f32(neon_deq_clamp_u32(vmovl_u16(vget_low_u16(ug)), v_dmul, v_dadd, v_zero, v_one));
                const float32x4_t b0 = neon_rev4_f32(neon_deq_clamp_u32(vmovl_u16(vget_low_u16(ub)), v_dmul, v_dadd, v_zero, v_one));
                neon_accum_jdd_4px(a_ptr + static_cast<size_t>(dx0) * 3, w_ptr + dx0,
                                   r0, g0, b0, vld1q_f32(win_row + dx0));

                const int dx1 = T - 8 - sx;
                const float32x4_t r1 = neon_rev4_f32(neon_deq_clamp_u32(vmovl_high_u16(ur), v_dmul, v_dadd, v_zero, v_one));
                const float32x4_t g1 = neon_rev4_f32(neon_deq_clamp_u32(vmovl_high_u16(ug), v_dmul, v_dadd, v_zero, v_one));
                const float32x4_t b1 = neon_rev4_f32(neon_deq_clamp_u32(vmovl_high_u16(ub), v_dmul, v_dadd, v_zero, v_one));
                neon_accum_jdd_4px(a_ptr + static_cast<size_t>(dx1) * 3, w_ptr + dx1,
                                   r1, g1, b1, vld1q_f32(win_row + dx1));
            }
#endif
            for (; sx < T; ++sx) {
                const int dx = T - 1 - sx;
                const float w = win_row[dx];
                const float r = deq_inv(c->pR[src_row + sx]);
                const float g = deq_inv(c->pG[src_row + sx]);
                const float b = deq_inv(c->pB[src_row + sx]);
                const size_t o = static_cast<size_t>(dx) * 3;
                a_ptr[o]     += r * w;
                a_ptr[o + 1] += g * w;
                a_ptr[o + 2] += b * w;
                w_ptr[dx]    += w;
            }
        }
    }
}

}  // namespace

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
    const size_t plane_sz = static_cast<size_t>(T) * static_cast<size_t>(T);

    UnpackJddCtx ctx;
    ctx.pR = in_nchw_u16;
    ctx.pG = in_nchw_u16 + plane_sz;
    ctx.pB = in_nchw_u16 + plane_sz * 2;
    ctx.window_2d = grid.window_2d.data();
    ctx.acc_rgb = acc_rgb.data();
    ctx.wsum = wsum.data();
    ctx.T = T;
    ctx.pad_w = grid.padded_w;
    ctx.coord_y = coord.y;
    ctx.coord_x = coord.x;
    ctx.deq_mul = static_cast<float>(q_out_scale) * ksigma.inv_mul;
    ctx.deq_add = static_cast<float>(q_out_scale * static_cast<double>(q_out_offset)) * ksigma.inv_mul + ksigma.inv_add;
    ctx.flip_y = (cfa == "GBRG" || cfa == "BGGR");
    ctx.flip_x = (cfa == "GRBG" || cfa == "BGGR");

    const int n_threads = (T >= 64) ? 4 : 1;
    TilerThreadPool::instance().parallel_for(n_threads, unpack_jdd_worker, &ctx);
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

struct FinalizeJddCtx {
    const float* acc_rgb;
    const float* wsum;
    const float* merged_01;
    float* out_rgb_01;
    const KSigmaSafeRange* safe_range;
    const SnrBlendConfig* snr_cfg;
    const SpatialNeffMap* nmap;
    int H;
    int W;
    int pad_w;
    int h2;
    int w2;
    int cfa_id;
    float alpha_shadow;
    float alpha_highlight;
    float luma_low;
    float inv_range;
    bool const_alpha;
    bool use_snr;
    bool use_guard;
};

void finalize_jdd_worker(void* raw_ctx, int tid, int nthreads) {
    const auto* c = static_cast<const FinalizeJddCtx*>(raw_ctx);
    const int H = c->H;
    const int W = c->W;
    const int pad_w = c->pad_w;
    const int h2 = c->h2;
    const int w2 = c->w2;
    const int cfa_id = c->cfa_id;
    const float* merged_01 = c->merged_01;
    const float* acc_rgb = c->acc_rgb;
    const float* wsum = c->wsum;
    float* out_rgb_01 = c->out_rgb_01;
    const bool const_alpha = c->const_alpha;
    const bool use_snr = c->use_snr;
    const bool use_guard = c->use_guard;
    const SpatialNeffMap* nmap = c->nmap;
    const float nmap_inv_s = nmap ? (1.0f / static_cast<float>(std::max(1, nmap->tile_stride))) : 0.0f;
    const float nmap_half_t = nmap ? (0.5f * static_cast<float>(nmap->tile_size)) : 0.0f;

    // Hoist SNR LUT & constants out of the inner pixel loop
    const SnrLuts& snr_luts = get_snr_luts();
    const float snr_a_min = use_snr ? clampf_bt(c->snr_cfg->alpha_min, 0.0f, 1.0f) : 0.0f;
    const float snr_a_max = use_snr ? clampf_bt(c->snr_cfg->alpha_max, snr_a_min, 1.0f) : 0.0f;
    const float snr_a_span = snr_a_max - snr_a_min;
    const float snr_k_shot = use_snr ? c->snr_cfg->k_shot : 0.0f;
    const float snr_var_read = use_snr ? c->snr_cfg->var_read : 0.0f;
    const float snr_mid = use_snr ? (c->snr_cfg->log2_snr_mid + 0.30f * clampf_bt(c->snr_cfg->shadow_lift_bias, 0.0f, 1.0f)) : 0.0f;
    const float snr_slope = use_snr ? c->snr_cfg->sigmoid_slope : 0.0f;
    const float snr_scalar_neff = use_snr ? c->snr_cfg->scalar_n_eff : 1.0f;

    auto eval_snr_fast = [&](float luma_01, float n_eff) -> float {
        const float I = luma_01 > 0.0f ? luma_01 : 0.0f;
        const float ne = n_eff > 1.0f ? n_eff : 1.0f;
        const float denom = snr_k_shot * I + snr_var_read;
        const float var1 = denom > 1e-12f ? denom : 1e-12f;
        const float snr2 = (I * I * ne) / var1;
        if (snr2 <= 1e-12f) return snr_a_max;
        uint32_t bits = 0;
        std::memcpy(&bits, &snr2, sizeof(bits));
        const int exp2 = static_cast<int>((bits >> 23) & 0xFFu) - 127;
        const uint32_t mant = bits & 0x7FFFFFu;
        const uint32_t m_idx = mant >> 13;
        const float m_frac = static_cast<float>(mant & 0x1FFFu) * (1.0f / 8192.0f);
        const float log2_snr2 = static_cast<float>(exp2) +
                                snr_luts.log2_mant[m_idx] +
                                (snr_luts.log2_mant[m_idx + 1] - snr_luts.log2_mant[m_idx]) * m_frac;
        const float z = clampf_bt(snr_slope * (0.5f * log2_snr2 - snr_mid), -12.0f, 12.0f);
        const float sf = (z + 12.0f) * (1024.0f / 24.0f);
        const int s_idx = std::min(1023, std::max(0, static_cast<int>(sf)));
        const float s_frac = sf - static_cast<float>(s_idx);
        const float w = snr_luts.sig[s_idx] + (snr_luts.sig[s_idx + 1] - snr_luts.sig[s_idx]) * s_frac;
        return snr_a_min + snr_a_span * w;
    };

    const int y2_start = (h2 * tid) / nthreads;
    const int y2_end = (h2 * (tid + 1)) / nthreads;
    if (y2_start >= y2_end) return;

    std::vector<float> luma_ring;
    float *row_prev = nullptr, *row_curr = nullptr, *row_next = nullptr;
    if (use_snr) {
        luma_ring.resize(static_cast<size_t>(3) * w2);
        row_prev = luma_ring.data();
        row_curr = luma_ring.data() + w2;
        row_next = luma_ring.data() + static_cast<size_t>(2) * w2;
        fill_quad_luma_row(merged_01, W, H, y2_start - 1, row_prev);
        fill_quad_luma_row(merged_01, W, H, y2_start, row_curr);
    }

    for (int y2 = y2_start; y2 < y2_end; ++y2) {
        if (use_snr) {
            fill_quad_luma_row(merged_01, W, H, y2 + 1, row_next);
        }
        const int y = y2 * 2;
        const size_t mr0 = static_cast<size_t>(y) * W;
        const size_t mr1 = static_cast<size_t>(y + 1) * W;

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

        auto eval_quad_alpha = [&](int x2, float m00, float m01, float m10, float m11) -> float {
            float a = c->alpha_shadow;
            if (use_snr) {
                const int xm = (x2 > 0) ? (x2 - 1) : 0;
                const int xp = (x2 + 1 < w2) ? (x2 + 1) : (w2 - 1);
                const float luma_lp = (row_prev[xm] + row_prev[x2] + row_prev[xp] +
                                       row_curr[xm] + row_curr[x2] + row_curr[xp] +
                                       row_next[xm] + row_next[x2] + row_next[xp]) * (1.0f / 9.0f);
                float ne = snr_scalar_neff;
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
                a = eval_snr_fast(luma_lp, ne);
            } else if (!const_alpha) {
                const float luma = 0.25f * (m00 + m01 + m10 + m11);
                const float t = std::min(1.0f, std::max(0.0f, (luma - c->luma_low) * c->inv_range));
                a = c->alpha_shadow + (c->alpha_highlight - c->alpha_shadow) * t;
            }
            if (use_guard) {
                const float q_max = std::max(std::max(m00, m01), std::max(m10, m11));
                a = apply_ksigma_safe_guard(a, q_max, c->safe_range);
            }
            return a;
        };

        auto do_scalar_quad = [&](int x2) {
            const int x = x2 * 2;
            const float m00 = merged_01[mr0 + x];
            const float m01 = merged_01[mr0 + x + 1];
            const float m10 = merged_01[mr1 + x];
            const float m11 = merged_01[mr1 + x + 1];
            const float a = eval_quad_alpha(x2, m00, m01, m10, m11);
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
        };

#if TILER_USE_NEON
        if (y2 > 0 && y2 + 1 < h2 && w2 >= 6) {
            do_scalar_quad(0);
            const float* rm1 = merged_01 + static_cast<size_t>(y - 1) * W;
            const float* r0  = merged_01 + mr0;
            const float* r1  = merged_01 + mr1;
            const float* r2  = merged_01 + static_cast<size_t>(y + 2) * W;
            const size_t prow0 = static_cast<size_t>(y) * pad_w;
            const size_t prow1 = static_cast<size_t>(y + 1) * pad_w;
            const float32x4_t v_half = vdupq_n_f32(0.5f);
            const float32x4_t v_qtr  = vdupq_n_f32(0.25f);

            int x2 = 1;
            for (; x2 + 4 <= w2 - 1; x2 += 4) {
                const int x = x2 * 2;
                float a_quad[4];
                for (int k = 0; k < 4; ++k) {
                    const int kx = x + k * 2;
                    a_quad[k] = eval_quad_alpha(x2 + k, r0[kx], r0[kx + 1], r1[kx], r1[kx + 1]);
                }
                const float32x4_t va_q = vld1q_f32(a_quad);
                const float32x4x2_t va_px = vzipq_f32(va_q, va_q);

                const float32x4x2_t pm1 = vld2q_f32(rm1 + x);
                const float32x4x2_t p0  = vld2q_f32(r0  + x);
                const float32x4x2_t p1  = vld2q_f32(r1  + x);
                const float32x4x2_t p2  = vld2q_f32(r2  + x);

                const float32x4_t em1 = pm1.val[0], om1 = pm1.val[1];
                const float32x4_t e0  = p0.val[0],  o0  = p0.val[1];
                const float32x4_t e1  = p1.val[0],  o1  = p1.val[1];
                const float32x4_t e2  = p2.val[0],  o2  = p2.val[1];

                float32x4_t br_tl, bg_tl, bb_tl;
                float32x4_t br_tr, bg_tr, bb_tr;
                float32x4_t br_bl, bg_bl, bb_bl;
                float32x4_t br_br, bg_br, bb_br;

                if (cfa_id == 0 || cfa_id == 2) {
                    // GBRG (0) or GRBG (2, swap R/B)
                    const float32x4_t o0_prev  = vextq_f32(vdupq_n_f32(r0[x - 1]), o0, 3);
                    const float32x4_t o1_prev  = vextq_f32(vdupq_n_f32(r1[x - 1]), o1, 3);
                    const float32x4_t o2_prev  = vextq_f32(vdupq_n_f32(r2[x - 1]), o2, 3);
                    const float32x4_t em1_next = vextq_f32(em1, vdupq_n_f32(rm1[x + 8]), 1);
                    const float32x4_t e0_next  = vextq_f32(e0,  vdupq_n_f32(r0[x + 8]),  1);
                    const float32x4_t e1_next  = vextq_f32(e1,  vdupq_n_f32(r1[x + 8]),  1);

                    const float32x4_t tl_c0 = vmulq_f32(vaddq_f32(em1, e1), v_half);
                    const float32x4_t tl_g  = e0;
                    const float32x4_t tl_c2 = vmulq_f32(vaddq_f32(o0_prev, o0), v_half);

                    const float32x4_t tr_c0 = vmulq_f32(vaddq_f32(vaddq_f32(em1, em1_next), vaddq_f32(e1, e1_next)), v_qtr);
                    const float32x4_t tr_g  = vmulq_f32(vaddq_f32(vaddq_f32(om1, o1), vaddq_f32(e0, e0_next)), v_qtr);
                    const float32x4_t tr_c2 = o0;

                    const float32x4_t bl_c0 = e1;
                    const float32x4_t bl_g  = vmulq_f32(vaddq_f32(vaddq_f32(e0, e2), vaddq_f32(o1_prev, o1)), v_qtr);
                    const float32x4_t bl_c2 = vmulq_f32(vaddq_f32(vaddq_f32(o0_prev, o0), vaddq_f32(o2_prev, o2)), v_qtr);

                    const float32x4_t br_c0 = vmulq_f32(vaddq_f32(e1, e1_next), v_half);
                    const float32x4_t br_g  = o1;
                    const float32x4_t br_c2 = vmulq_f32(vaddq_f32(o0, o2), v_half);

                    if (cfa_id == 0) {
                        br_tl = tl_c0; bg_tl = tl_g; bb_tl = tl_c2;
                        br_tr = tr_c0; bg_tr = tr_g; bb_tr = tr_c2;
                        br_bl = bl_c0; bg_bl = bl_g; bb_bl = bl_c2;
                        br_br = br_c0; bg_br = br_g; bb_br = br_c2;
                    } else {
                        br_tl = tl_c2; bg_tl = tl_g; bb_tl = tl_c0;
                        br_tr = tr_c2; bg_tr = tr_g; bb_tr = tr_c0;
                        br_bl = bl_c2; bg_bl = bl_g; bb_bl = bl_c0;
                        br_br = br_c2; bg_br = br_g; bb_br = br_c0;
                    }
                } else {
                    // RGGB (1) or BGGR (3, swap R/B)
                    const float32x4_t om1_prev = vextq_f32(vdupq_n_f32(rm1[x - 1]), om1, 3);
                    const float32x4_t o0_prev  = vextq_f32(vdupq_n_f32(r0[x - 1]),  o0,  3);
                    const float32x4_t o1_prev  = vextq_f32(vdupq_n_f32(r1[x - 1]),  o1,  3);
                    const float32x4_t e0_next  = vextq_f32(e0, vdupq_n_f32(r0[x + 8]), 1);
                    const float32x4_t e1_next  = vextq_f32(e1, vdupq_n_f32(r1[x + 8]), 1);
                    const float32x4_t e2_next  = vextq_f32(e2, vdupq_n_f32(r2[x + 8]), 1);

                    const float32x4_t tl_c0 = e0;
                    const float32x4_t tl_g  = vmulq_f32(vaddq_f32(vaddq_f32(em1, e1), vaddq_f32(o0_prev, o0)), v_qtr);
                    const float32x4_t tl_c2 = vmulq_f32(vaddq_f32(vaddq_f32(om1_prev, om1), vaddq_f32(o1_prev, o1)), v_qtr);

                    const float32x4_t tr_c0 = vmulq_f32(vaddq_f32(e0, e0_next), v_half);
                    const float32x4_t tr_g  = o0;
                    const float32x4_t tr_c2 = vmulq_f32(vaddq_f32(om1, o1), v_half);

                    const float32x4_t bl_c0 = vmulq_f32(vaddq_f32(e0, e2), v_half);
                    const float32x4_t bl_g  = e1;
                    const float32x4_t bl_c2 = vmulq_f32(vaddq_f32(o1_prev, o1), v_half);

                    const float32x4_t br_c0 = vmulq_f32(vaddq_f32(vaddq_f32(e0, e0_next), vaddq_f32(e2, e2_next)), v_qtr);
                    const float32x4_t br_g  = vmulq_f32(vaddq_f32(vaddq_f32(o0, o2), vaddq_f32(e1, e1_next)), v_qtr);
                    const float32x4_t br_c2 = o1;

                    if (cfa_id == 1) {
                        br_tl = tl_c0; bg_tl = tl_g; bb_tl = tl_c2;
                        br_tr = tr_c0; bg_tr = tr_g; bb_tr = tr_c2;
                        br_bl = bl_c0; bg_bl = bl_g; bb_bl = bl_c2;
                        br_br = br_c0; bg_br = br_g; bb_br = br_c2;
                    } else {
                        br_tl = tl_c2; bg_tl = tl_g; bb_tl = tl_c0;
                        br_tr = tr_c2; bg_tr = tr_g; bb_tr = tr_c0;
                        br_bl = bl_c2; bg_bl = bl_g; bb_bl = bl_c0;
                        br_br = br_c2; bg_br = br_g; bb_br = br_c0;
                    }
                }

                const float32x4x2_t top_r = vzipq_f32(br_tl, br_tr);
                const float32x4x2_t top_g = vzipq_f32(bg_tl, bg_tr);
                const float32x4x2_t top_b = vzipq_f32(bb_tl, bb_tr);
                const float32x4x2_t bot_r = vzipq_f32(br_bl, br_br);
                const float32x4x2_t bot_g = vzipq_f32(bg_bl, bg_br);
                const float32x4x2_t bot_b = vzipq_f32(bb_bl, bb_br);

                const size_t px0 = static_cast<size_t>(x);
                const size_t px1 = px0 + 4;
                neon_blend_jdd_4px(acc_rgb + (prow0 + px0) * 3, wsum + prow0 + px0,
                                   top_r.val[0], top_g.val[0], top_b.val[0], va_px.val[0],
                                   out_rgb_01 + (mr0 + px0) * 3);
                neon_blend_jdd_4px(acc_rgb + (prow0 + px1) * 3, wsum + prow0 + px1,
                                   top_r.val[1], top_g.val[1], top_b.val[1], va_px.val[1],
                                   out_rgb_01 + (mr0 + px1) * 3);
                neon_blend_jdd_4px(acc_rgb + (prow1 + px0) * 3, wsum + prow1 + px0,
                                   bot_r.val[0], bot_g.val[0], bot_b.val[0], va_px.val[0],
                                   out_rgb_01 + (mr1 + px0) * 3);
                neon_blend_jdd_4px(acc_rgb + (prow1 + px1) * 3, wsum + prow1 + px1,
                                   bot_r.val[1], bot_g.val[1], bot_b.val[1], va_px.val[1],
                                   out_rgb_01 + (mr1 + px1) * 3);
            }
            for (; x2 < w2; ++x2) {
                do_scalar_quad(x2);
            }
        } else
#endif
        {
            for (int x2 = 0; x2 < w2; ++x2) {
                do_scalar_quad(x2);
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
    const int h2 = H / 2;
    const int w2 = W / 2;
    const bool const_alpha = (alpha_shadow == alpha_highlight);
    const bool use_snr = (snr_cfg != nullptr && snr_cfg->enabled && !const_alpha);

    FinalizeJddCtx ctx;
    ctx.acc_rgb = acc_rgb.data();
    ctx.wsum = wsum.data();
    ctx.merged_01 = merged_01;
    ctx.out_rgb_01 = out_rgb_01;
    ctx.safe_range = safe_range;
    ctx.snr_cfg = snr_cfg;
    ctx.nmap = (use_snr && snr_cfg->neff_map && snr_cfg->neff_map->valid()) ? snr_cfg->neff_map : nullptr;
    ctx.H = H;
    ctx.W = W;
    ctx.pad_w = grid.padded_w;
    ctx.h2 = h2;
    ctx.w2 = w2;
    ctx.cfa_id = cfa_str_to_id(cfa);
    ctx.alpha_shadow = alpha_shadow;
    ctx.alpha_highlight = alpha_highlight;
    ctx.luma_low = luma_low;
    ctx.inv_range = 1.0f / std::max(1e-5f, luma_high - luma_low);
    ctx.const_alpha = const_alpha;
    ctx.use_snr = use_snr;
    ctx.use_guard = (safe_range != nullptr && safe_range->enabled);

    const int n_threads = (h2 >= 32) ? 4 : 1;
    TilerThreadPool::instance().parallel_for(n_threads, finalize_jdd_worker, &ctx);
}

}  // namespace sm8650
