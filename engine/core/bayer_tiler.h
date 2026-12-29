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

// Smoothed per-tile effective frame count map N_eff(r, c) in [1.0, max_frames]
// produced by Stage 1 HDR+ Wiener merge (in 4ch half-resolution tile coordinates).
struct SpatialNeffMap {
    int ny = 0;
    int nx = 0;
    int tile_size = 32;
    int tile_stride = 16;
    int max_frames = 1;
    float mean_n_eff = 1.0f;
    std::vector<float> grid;  // [ny * nx], smoothed N_eff in [1.0, max_frames]

    bool valid() const {
        return ny > 0 && nx > 0 && grid.size() == static_cast<size_t>(ny) * nx;
    }
};

// Build a spatially smoothed SpatialNeffMap from per-tile 4ch Wiener alpha_z sums
// (ch_neff layout: [ny * nx * 4], each entry in [0, max_frames - 1]).
void build_smoothed_neff_map(const float* ch_neff,
                             int ny,
                             int nx,
                             int tile_size,
                             int tile_stride,
                             int max_frames,
                             SpatialNeffMap& out_map);

// Bilinearly sample smoothed N_eff at 4ch half-resolution quad coordinate (y2, x2).
float sample_spatial_neff(const SpatialNeffMap& map, int y2, int x2);

// ELD-calibrated SNR_eff(x, y) -> alpha(x, y) adaptive blending parameters.
// Noise terms (k_shot, var_read) are strictly in pre-G_ettr linear [0, 1] domain.
struct SnrBlendConfig {
    bool enabled = false;
    float k_shot = 0.0f;            // K_dn / scale_dn (linear [0, 1] shot noise gain)
    float var_read = 0.0f;          // (sigma_read_dn / scale_dn)^2 (linear [0, 1] read variance)
    float log2_snr_mid = 4.6f;      // logistic midpoint in log2(SNR_eff)
    float sigmoid_slope = 1.15f;    // logistic steepness
    float alpha_min = 0.12f;        // high-SNR floor (bright static: 0.10-0.25)
    float alpha_max = 0.96f;        // low-SNR ceiling (dark moving: 0.85-1.00)
    float shadow_lift_bias = 0.0f;  // [0, 1] optional coupling with Stage 3 local shadow lift / ETTR
    const SpatialNeffMap* neff_map = nullptr;  // optional spatial N_eff(x, y)
    float scalar_n_eff = 1.0f;      // fallback when neff_map is null/invalid
};

// Build SnrBlendConfig from calibrated ELD profile & ISO (strictly pre-G_ettr linear [0, 1] domain).
SnrBlendConfig make_snr_blend_config(const HP3NoiseProfile& prof,
                                     double iso,
                                     const SpatialNeffMap* neff_map,
                                     float scalar_n_eff,
                                     float shadow_lift_bias = 0.0f);

// Evaluate SNR_eff(luma_01, n_eff) -> alpha in [cfg.alpha_min, cfg.alpha_max].
float compute_snr_adaptive_alpha(float luma_01, float n_eff, const SnrBlendConfig& cfg);

// Fused multi-threaded normalize (acc/wsum) + 2x2 quad adaptive residual blend.
// Eliminates the intermediate 48 MB denoised buffer and halves memory bandwidth.
// When snr_cfg is non-NULL and enabled (and alpha_shadow != alpha_highlight), uses
// 3x3-guided 2x2 quad luma + spatial N_eff(x, y) + ELD SNR_eff sigmoid mapping.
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
                              const KSigmaSafeRange* safe_range = nullptr,
                              const SnrBlendConfig* snr_cfg = nullptr);

// Anti-plastic adaptive residual blending (AGENTS.md Pitfall #5).
// Uses 2x2 quad luma so all 4 Bayer pixels inside a quad share the same alpha.
void residual_blend_bayer(const float* merged_01,
                          const float* denoised_01,
                          int img_h,
                          int img_w,
                          float alpha_shadow,
                          float alpha_highlight,
                          float luma_low,
                          float luma_high,
                          float* out_01,
                          const KSigmaSafeRange* safe_range = nullptr,
                          const SnrBlendConfig* snr_cfg = nullptr);

// --- JDD (Joint Denoise + Demosaic, [1, 3, T, T] NCHW uFxp_16 Linear Camera RGB) ---

// Dequantize QNN uFxp_16 [3, tile_size, tile_size] NCHW Linear Camera RGB,
// apply HP3 KSigma inverse + clamp [0, 1], flip RGGB -> target CFA, and
// accumulate into acc_rgb [pad_h * pad_w * 3] + wsum [pad_h * pad_w].
void unpack_jdd_nchw_u16_and_accumulate(const uint16_t* in_nchw_u16,
                                        const TileGrid& grid,
                                        const TileCoord& coord,
                                        const std::string& cfa,
                                        const KSigmaAffine& ksigma,
                                        double q_out_scale,
                                        int32_t q_out_offset,
                                        std::vector<float>& acc_rgb,
                                        std::vector<float>& wsum);

// Normalize JDD acc_rgb / wsum and blend with fast bilinear demosaic of merged_01
// using the exact same SNR_eff / KSigmaSafeRange alpha schedule as Bayer mode.
// Output: out_rgb_01 [img_h * img_w * 3] interleaved RGB in linear camera [0, 1].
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
                                const KSigmaSafeRange* safe_range = nullptr,
                                const SnrBlendConfig* snr_cfg = nullptr);

}  // namespace sm8650
