#pragma once

#include <cstdint>

namespace sm8650 {

enum SubjectRoiType : int {
    ROI_CENTER = 0, // Default center 35% Gaussian-weighted region
    ROI_TAP    = 1, // User tap-to-focus / meter window (~22%)
    ROI_FACE   = 2, // Detected primary face (or multi-face weighted union)
};

enum WbAtmosphereMode : int {
    WB_MODE_RESTORE    = 0, // 100% original AWB (legacy default for unit test compat)
    WB_MODE_ATMOSPHERE = 1, // Mired incomplete chromatic adaptation + BV branching + 100% Tint preserve
    WB_MODE_DAYLIGHT   = 2, // Fixed 5200K + 100% original Tint preserve
};

struct AtmosphereWbResult {
    float awb_cct_k = 5200.0f;
    float awb_duv = 0.0f;
    float final_cct_k = 5200.0f;
    float final_duv = 0.0f;
    float beta_used = 0.0f;
    float max_delta_mired = 0.0f;
    float final_neutral[3] = {0.5f, 1.0f, 0.6f};
};

struct Stage3PostRcdGpuArgs {
    const float* bayer_01 = nullptr;      // optional [H * W] linear Bayer (if set, GPU runs full RCD+FCS+Defringe!)
    const uint16_t* rcd_rgb_h4 = nullptr; // optional [ch * cw * 4] IEEE-754 FP16 RGBA (A=0) if CPU ran RCD
    int W = 0, H = 0, cfa_id = 0, cx0 = 0, cy0 = 0, cw = 0, ch = 0;
    float wb_r = 1.0f, wb_g = 1.0f, wb_b = 1.0f;
    float fcs_strength = 0.0f, fcs_sigma_uv = 0.08f, defringe_strength = 0.0f;
    int dev_w = 0, dev_h = 0, out_w = 0, out_h = 0, rot = 0;
    bool use_mfsr_1_5x = false;
    int mfsr_cx0 = 0, mfsr_cy0 = 0, mfsr_w = 0, mfsr_h = 0;
    const float* lsc_map = nullptr;
    int lsc_w = 0, lsc_h = 0;
    float inv_wb_r = 1.0f, inv_wb_g = 1.0f, inv_wb_b = 1.0f, hl_pre_thresh = 0.92f;
    float mfsr_wb_ratio_r = 1.0f, mfsr_wb_ratio_g = 1.0f, mfsr_wb_ratio_b = 1.0f;
    const float* ccm9 = nullptr;
    float black_floor = 0.0f, inv_bf = 1.0f, exp_scale = 1.0f;
    const float* base_x_grid = nullptr;
    int grid_w = 0, grid_h = 0;
    float shadow_lift_max_gain = 1.0f;
    float sat_boost_scale = 0.25f, vibrance = 0.0f;
    bool hdr_on = false;
    bool yuv420_out = false; // true = output planar BT.601 YUV420 + 1/4-res GainMap
    bool ldc_enable = false;
    float ldc_params[11] = {}; // {fx, fy, cx, cy, k1, k2, k3, k4, k5, k6, s}
    float max_hdr = 1.0f, inv_log2_rmax = 0.0f;
    uint8_t* out_rgba8 = nullptr;
    uint8_t* out_gainmap_r8 = nullptr;
};

using Stage3PostRcdGpuFn = bool (*)(const Stage3PostRcdGpuArgs& args, void* ctx);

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
    float exposure_scale = 1.18f;   // Base ETTR / post-raw linear scale (1.0f..8.0f)
    float digital_zoom = 1.0f;      // > 1.01f applies centered native-pixel crop (multiple of 4)
    float fcs_strength = 0.0f;      // [0,1] post-RCD luma-invariant chroma false-color suppression
    float fcs_sigma_uv = 0.08f;     // relative chromaticity edge-preservation sigma in sqrt-WB space
    float defringe_strength = 0.75f; // [0,1] highlight-edge purple/CA defringe (luma-preserving)
    float local_shadow_lift = 1.0f; // [0,1] legacy local shadow lift (0.0f under pure global mode)
    float iso = 0.0f;               // > 800 smoothly converges local_shadow_lift to protect night contrast
    // Global subject-anchored metering & atmosphere WB
    bool enable_global_roi_exposure = false;
    int roi_type = ROI_CENTER;      // SubjectRoiType
    float roi_rect[4] = {0.325f, 0.325f, 0.675f, 0.675f}; // normalized [left, top, right, bottom] in cropped frame
    float scene_bv = 6.0f;          // Pre-ETTR metered Brightness Value: log2(N^2 / t) - log2(ISO / 100)
    float global_ev_min = -0.3f;    // Safety clamp lower bound (EV)
    float global_ev_max = 1.0f;     // Safety clamp upper bound (EV)
    float roi_target_luma = 0.0f;   // 0.0f = auto (0.21 FACE, 0.18 TAP/CENTER)
    int wb_mode = WB_MODE_RESTORE;  // WbAtmosphereMode
    float wb_natural_strength = 0.50f; // [0.0, 1.0] natural WB retention strength (0.50 = default v3 calibration)
    float sat_boost_scale = 1.0f;   // [0,1] scale on extra midtone saturation boost (0.25f = natural restrained)
    float vibrance = 0.0f;          // [0.0, 1.0] global hue-preserving gamut-safe natural vibrance
    const int16_t* mfsr_detail_y_q14 = nullptr; // optional 1.5x [mfsr_h * mfsr_w] signed fixed-point (1/16384)
    const uint8_t* mfsr_gate_u8 = nullptr;      // optional 1.5x [mfsr_h * mfsr_w] SNR+robustness gate [0..255]
    int mfsr_w = 0;
    int mfsr_h = 0;
    bool mfsr_on_gpu_only = false;              // true when MFSR buffers stay resident on GPU (zero 81MB readback)
    bool yuv420_out = false;                    // true = request GPU planar YUV420 + 1/4-res GainMap output
    bool ldc_enable = false;                    // true = apply calibrated Full Rational LDC (0.7x UW)
    float ldc_params[11] = {};                  // {fx, fy, cx, cy, k1, k2, k3, k4, k5, k6, s}
    const float* pre_demosaiced_rgb_01 = nullptr; // optional [H * W * 3] linear camera RGB from JDD NPU (skips RCD)
    Stage3PostRcdGpuFn gpu_post_rcd_fn = nullptr;
    void* gpu_post_rcd_ctx = nullptr;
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
    float metered_roi_luma = 0.0f;
    float applied_global_ev = 0.0f;
    float awb_cct_k = 0.0f;
    float awb_duv = 0.0f;
    float final_cct_k = 0.0f;
    float final_wb_neutral[3] = {0.0f, 0.0f, 0.0f};
    bool yuv420_used = false;
};

// Pure helpers exposed for deterministic unit testing and offline diagnostics.
void xyz_to_cct_duv(const double xyz[3], double& out_cct_k, double& out_duv);
void cct_duv_to_xyz(double cct_k, double duv, double out_xyz[3]);
AtmosphereWbResult resolve_atmosphere_wb(const float as_shot_neutral[3],
                                         const float color_matrix1[9],
                                         const float color_matrix2[9],
                                         int wb_mode,
                                         float scene_bv,
                                         bool has_face,
                                         float wb_natural_strength = 0.50f);
float compute_global_roi_ev(const float* x_grid,
                            int grid_w,
                            int grid_h,
                            int roi_type,
                            const float roi_rect[4],
                            float scene_bv,
                            float ev_min,
                            float ev_max,
                            float target_luma_override,
                            bool hdr_on,
                            float* out_roi_luma = nullptr,
                            float* out_p99_luma = nullptr);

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
