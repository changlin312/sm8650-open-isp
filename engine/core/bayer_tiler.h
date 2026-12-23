#pragma once

#include "hp3_ksigma.h"

#include <cstdint>
#include <string>
#include <vector>

namespace sm8650 {

struct TileCoord {
    int y = 0;  // always even
    int x = 0;  // always even
};

struct TileGrid {
    int img_h = 0;
    int img_w = 0;
    int padded_h = 0;
    int padded_w = 0;
    int tile_size = 512;
    int overlap = 32;
    int stride = 480;
    std::vector<TileCoord> tiles;
    std::vector<float> window_2d;  // tile_size * tile_size raised-cosine feather window
};

// Build even-aligned overlap-tile grid matching research/src/tile_runner.py.
// For 4000x3000 with tile_size=512, overlap=32 -> 7 x 9 = 63 tiles.
TileGrid build_bayer_tile_grid(int img_h, int img_w, int tile_size = 512, int overlap = 32);

// Extract Bayer tile at (coord.y, coord.x) using numpy mode="reflect" padding,
// convert CFA -> RGGB (GBRG: vertical flip), pack to [4, tile_size/2, tile_size/2] NCHW,
// apply HP3 KSigma forward transform, and quantize to QNN uFxp_16.
void pack_tile_to_nchw_u16(const float* bayer_01,
                           int img_h,
                           int img_w,
                           const std::string& cfa,
                           const TileCoord& coord,
                           int tile_size,
                           const KSigmaAffine& ksigma,
                           double q_in_scale,
                           int32_t q_in_offset,
                           uint16_t* out_nchw_u16);

// Dequantize QNN uFxp_16 [4, tile_size/2, tile_size/2] NCHW, apply HP3 KSigma inverse
// + clamp [0, 1], unpack RGGB -> target CFA, and accumulate with feather window.
void unpack_nchw_u16_and_accumulate(const uint16_t* in_nchw_u16,
                                    const TileGrid& grid,
                                    const TileCoord& coord,
                                    const std::string& cfa,
                                    const KSigmaAffine& ksigma,
                                    double q_out_scale,
                                    int32_t q_out_offset,
                                    std::vector<float>& acc,
                                    std::vector<float>& wsum);

// Normalize accumulated buffer and crop to (img_h, img_w).
void finalize_tiled_bayer(const TileGrid& grid,
                          const std::vector<float>& acc,
                          const std::vector<float>& wsum,
                          std::vector<float>& out_bayer);

// Valid linear [0, 1] upper bound that fits inside both input & output uFxp_16 tensors
// without hitting quantization saturation under the given KSigmaAffine transform.
struct KSigmaSafeRange {
    float ramp_start = 1.0f;  // alpha starts decaying toward 0 above this 2x2-quad max
    float ramp_end = 1.0f;    // alpha reaches 0.0 at/above this 2x2-quad max
    bool enabled = false;
};

// Compute the linear [0, 1] safe ceiling for Stage 2 NPU blending from KSigmaAffine and
// QNN uFxp_16 quantization parameters (scale, offset). Uses [start_frac, end_frac] of the
// combined input/output uFxp_16 upper ceiling to leave headroom for noise and residuals.
KSigmaSafeRange compute_ksigma_safe_range(const KSigmaAffine& ksigma,
                                          double q_in_scale,
                                          int32_t q_in_offset,
                                          double q_out_scale,
                                          int32_t q_out_offset,
                                          float start_frac = 0.78f,
                                          float end_frac = 0.94f);

// Returns false if every 2x2 quad in the tile has quad_max >= safe_range.ramp_end
// (meaning alpha == 0.0 everywhere in this tile, so NPU inference can be skipped bit-exactly).
bool tile_needs_npu_under_ks_safe(const float* bayer_01,
                                  int img_h,
                                  int img_w,
                                  const TileCoord& coord,
                                  int tile_size,
                                  const KSigmaSafeRange& safe_range);

// Fused multi-threaded normalize (acc/wsum) + 2x2 quad luma-adaptive residual blend.
// Eliminates the intermediate 48 MB denoised buffer and halves memory bandwidth.
// When safe_range is non-NULL and enabled, smoothly attenuates alpha to 0 per 2x2 quad
// as quad_max approaches the uFxp_16 quantization ceiling (zero chroma shift).
void finalize_and_blend_bayer(const TileGrid& grid,
                              const std::vector<float>& acc,
                              const std::vector<float>& wsum,
                              const float* merged_01,
                              float alpha_shadow,
                              float alpha_highlight,
                              float luma_low,
                              float luma_high,
                              float* out_01,
                              const KSigmaSafeRange* safe_range = nullptr);

// Anti-plastic luma-adaptive residual blending (AGENTS.md Pitfall #5).
// Uses 2x2 quad mean luma so all 4 Bayer pixels inside a quad share the same alpha.
void residual_blend_bayer(const float* merged_01,
                          const float* denoised_01,
                          int img_h,
                          int img_w,
                          float alpha_shadow,
                          float alpha_highlight,
                          float luma_low,
                          float luma_high,
                          float* out_01,
                          const KSigmaSafeRange* safe_range = nullptr);

}  // namespace sm8650
