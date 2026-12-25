#pragma once

#include <cstdint>

namespace sm8650 {

struct HdrDevelopParams {
    int width = 0;
    int height = 0;
    int cfa_id = 0;                 // 0=GBRG, 1=RGGB, 2=GRBG, 3=BGGR
    float as_shot_neutral[3] = {0.5f, 1.0f, 0.6f};
    float color_matrix1[9] = {};    // DNG ColorMatrix1 (XYZ_D50 -> Camera, D65)
    float color_matrix2[9] = {};    // DNG ColorMatrix2 (XYZ_D50 -> Camera, StdA)
    float color_correction_transform[9] = {}; // Dynamic Camera2 COLOR_CORRECTION_TRANSFORM (WB_Cam -> Linear sRGB)
    const float* lsc_map = nullptr; // optional [lsc_h * lsc_w * 4] in [R, G_even, G_odd, B]
    int lsc_w = 0;
    int lsc_h = 0;
    int orientation_deg = 0;        // 0, 90, 180, 270 clockwise
    float hdr_headroom_stops = 2.3f; // 0.0f = SDR-only; default 2.3f (~4.92x max linear highlight)
    float exposure_scale = 1.18f;   // clamp(post_raw_boost * 1.18f, 1.0f, 4.0f) — includes Auto-ETTR lift
    float digital_zoom = 1.0f;      // > 1.01f applies centered native-pixel crop (multiple of 4)
    float fcs_strength = 0.0f;      // [0,1] post-RCD luma-invariant chroma false-color suppression
    float fcs_sigma_uv = 0.08f;     // relative chromaticity edge-preservation sigma in sqrt-WB space
    float defringe_strength = 0.75f; // [0,1] highlight-edge purple/CA defringe (luma-preserving)
    float local_shadow_lift = 1.0f; // [0,1] adaptive halo-free local shadow recovery in high-DR scenes
    float iso = 0.0f;               // > 800 smoothly converges local_shadow_lift to protect night contrast
    const int16_t* mfsr_detail_y_q14 = nullptr; // optional 1.5x [mfsr_h * mfsr_w] signed fixed-point (1/16384)
    const uint8_t* mfsr_gate_u8 = nullptr;      // optional 1.5x [mfsr_h * mfsr_w] SNR+robustness gate [0..255]
    int mfsr_w = 0;
    int mfsr_h = 0;
};

struct HdrGainMapMeta {
    int gainmap_w = 0;
    int gainmap_h = 0;
    float ratio_min = 1.0f;
    float ratio_max = 1.0f;
    float gamma = 1.0f;
    float eps_sdr = 1.0f / 64.0f;
    float eps_hdr = 1.0f / 64.0f;
    float headroom_stops = 0.0f;
    int ccm_mode_used = 0;          // 1=DYNAMIC_CCT, 2=DNG_CM1_CM2_BRADFORD, 0=IDENTITY
    float resolved_p3_matrix[9] = {};
};

// Stage 3A — Pure objective Linear Display P3 (D65) digital negative (zero look/tone curve).
// Consumed directly by Phase 3C SpectraLab film simulation & offline grading pipelines.
// Writes unrotated W * H * 3 float32 RGB values.
bool develop_linear_display_p3_f32(const float* bayer_01,
                                   const HdrDevelopParams& p,
                                   float* out_p3_rgb_f32,
                                   int* out_ccm_mode = nullptr,
                                   float* out_resolved_p3_matrix = nullptr);

// Stage 3B — STANDARD reference develop:
//   Unclamped bilinear LSC -> RCD (Ratio Corrected Demosaicing) in WB domain
//   -> Optional centered even-aligned digital zoom crop (matches preview FoV)
//   -> Highlight-preserving WB with smooth green-clip magenta guard
//   -> Camera -> Linear Display P3 (D65)
//   -> Subsampled scene analysis (gentle black-point anchor + adaptive ratio_max)
//   -> HNCS-inspired natural tone curve + organic color harmony (Display P3 OETF RGBA8)
//   -> Half-res ISO 21496-1 linear-ratio highlight Gain Map (R8, zero fake midtone HDR)
bool develop_stage3_hncs_hdr(const float* bayer_01,
                             const HdrDevelopParams& p,
                             uint8_t* out_rgba8,
                             int& out_w,
                             int& out_h,
                             uint8_t* out_gainmap_r8,
                             HdrGainMapMeta& out_gm);

}  // namespace sm8650
