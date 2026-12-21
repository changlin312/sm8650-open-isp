#include "bayer_tiler.h"

#include <algorithm>
#include <cassert>
#include <cmath>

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

    const double inv_q_scale = 1.0 / q_in_scale;
    const double q_off = static_cast<double>(q_in_offset);

    uint16_t* p0 = out_nchw_u16;
    uint16_t* p1 = out_nchw_u16 + plane;
    uint16_t* p2 = out_nchw_u16 + 2 * plane;
    uint16_t* p3 = out_nchw_u16 + 3 * plane;

    for (int ty2 = 0; ty2 < h2; ++ty2) {
        const int r0 = flip_y ? (tile_size - 1 - (ty2 * 2)) : (ty2 * 2);
        const int r1 = flip_y ? (tile_size - 1 - (ty2 * 2 + 1)) : (ty2 * 2 + 1);
        const int iy0 = reflect_idx(coord.y + r0, img_h);
        const int iy1 = reflect_idx(coord.y + r1, img_h);
        const float* row0 = bayer_01 + static_cast<size_t>(iy0) * img_w;
        const float* row1 = bayer_01 + static_cast<size_t>(iy1) * img_w;
        const size_t dst_row = static_cast<size_t>(ty2) * w2;

        for (int tx2 = 0; tx2 < w2; ++tx2) {
            const int c0 = flip_x ? (tile_size - 1 - (tx2 * 2)) : (tx2 * 2);
            const int c1 = flip_x ? (tile_size - 1 - (tx2 * 2 + 1)) : (tx2 * 2 + 1);
            const int ix0 = reflect_idx(coord.x + c0, img_w);
            const int ix1 = reflect_idx(coord.x + c1, img_w);

            const float vals[4] = {row0[ix0], row0[ix1], row1[ix0], row1[ix1]};
            uint16_t* dsts[4] = {p0 + dst_row + tx2, p1 + dst_row + tx2,
                                 p2 + dst_row + tx2, p3 + dst_row + tx2};
            for (int ch = 0; ch < 4; ++ch) {
                float v = std::min(1.0f, std::max(0.0f, vals[ch]));
                float k_val = v * ksigma.fwd_mul + ksigma.fwd_add;
                double q = std::nearbyint(static_cast<double>(k_val) * inv_q_scale - q_off);
                if (q < 0.0) q = 0.0;
                else if (q > 65535.0) q = 65535.0;
                *dsts[ch] = static_cast<uint16_t>(q);
            }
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

    const float deq_scale = static_cast<float>(q_out_scale);
    const float deq_off = static_cast<float>(q_out_offset);

    const uint16_t* p0 = in_nchw_u16;
    const uint16_t* p1 = in_nchw_u16 + plane;
    const uint16_t* p2 = in_nchw_u16 + 2 * plane;
    const uint16_t* p3 = in_nchw_u16 + 3 * plane;

    for (int ty2 = 0; ty2 < h2; ++ty2) {
        const int r0 = flip_y ? (T - 1 - (ty2 * 2)) : (ty2 * 2);
        const int r1 = flip_y ? (T - 1 - (ty2 * 2 + 1)) : (ty2 * 2 + 1);
        const size_t src_row = static_cast<size_t>(ty2) * w2;
        const size_t dst_row0 = static_cast<size_t>(coord.y + r0) * grid.padded_w;
        const size_t dst_row1 = static_cast<size_t>(coord.y + r1) * grid.padded_w;
        const float* win_row0 = grid.window_2d.data() + static_cast<size_t>(r0) * T;
        const float* win_row1 = grid.window_2d.data() + static_cast<size_t>(r1) * T;

        for (int tx2 = 0; tx2 < w2; ++tx2) {
            const int c0 = flip_x ? (T - 1 - (tx2 * 2)) : (tx2 * 2);
            const int c1 = flip_x ? (T - 1 - (tx2 * 2 + 1)) : (tx2 * 2 + 1);

            auto deq_inv = [&](uint16_t u) -> float {
                float k_val = (static_cast<float>(u) + deq_off) * deq_scale;
                float lin = k_val * ksigma.inv_mul + ksigma.inv_add;
                return std::min(1.0f, std::max(0.0f, lin));
            };

            const float v00 = deq_inv(p0[src_row + tx2]);
            const float v01 = deq_inv(p1[src_row + tx2]);
            const float v10 = deq_inv(p2[src_row + tx2]);
            const float v11 = deq_inv(p3[src_row + tx2]);

            const float w00 = win_row0[c0];
            const float w01 = win_row0[c1];
            const float w10 = win_row1[c0];
            const float w11 = win_row1[c1];

            acc[dst_row0 + coord.x + c0] += v00 * w00;
            wsum[dst_row0 + coord.x + c0] += w00;
            acc[dst_row0 + coord.x + c1] += v01 * w01;
            wsum[dst_row0 + coord.x + c1] += w01;
            acc[dst_row1 + coord.x + c0] += v10 * w10;
            wsum[dst_row1 + coord.x + c0] += w10;
            acc[dst_row1 + coord.x + c1] += v11 * w11;
            wsum[dst_row1 + coord.x + c1] += w11;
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

void residual_blend_bayer(const float* merged_01,
                          const float* denoised_01,
                          int img_h,
                          int img_w,
                          float alpha_shadow,
                          float alpha_highlight,
                          float luma_low,
                          float luma_high,
                          float* out_01) {
    const size_t n = static_cast<size_t>(img_h) * img_w;
    if (std::fabs(alpha_shadow - alpha_highlight) < 1e-6f) {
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
            // Compute per-2x2-quad luma so all 4 CFA pixels share identical alpha (zero chroma shift)
            const float luma = 0.25f * (merged_01[r0 + x] + merged_01[r0 + x + 1] +
                                        merged_01[r1 + x] + merged_01[r1 + x + 1]);
            const float t = std::min(1.0f, std::max(0.0f, (luma - luma_low) * inv_range));
            const float a = alpha_shadow + (alpha_highlight - alpha_shadow) * t;
            const float ia = 1.0f - a;
            out_01[r0 + x]     = std::min(1.0f, std::max(0.0f, ia * merged_01[r0 + x]     + a * denoised_01[r0 + x]));
            out_01[r0 + x + 1] = std::min(1.0f, std::max(0.0f, ia * merged_01[r0 + x + 1] + a * denoised_01[r0 + x + 1]));
            out_01[r1 + x]     = std::min(1.0f, std::max(0.0f, ia * merged_01[r1 + x]     + a * denoised_01[r1 + x]));
            out_01[r1 + x + 1] = std::min(1.0f, std::max(0.0f, ia * merged_01[r1 + x + 1] + a * denoised_01[r1 + x + 1]));
        }
    }
}

}  // namespace sm8650
