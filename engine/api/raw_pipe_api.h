#pragma once

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct RawPipeHandle RawPipeHandle;

typedef enum {
    RAW_PIPE_MODE_STANDARD_HDR = 0,
    RAW_PIPE_MODE_FILM_SIM     = 1,
    RAW_PIPE_MODE_RAW_ONLY     = 2
} RawPipeMode;

typedef struct {
    const char* native_lib_dir;     // applicationInfo.nativeLibraryDir
    const char* model_bin_path;     // filesDir/pmrid_hp3_eld_v1_w8a16_v75.bin
    const char* noise_profile_path;     // filesDir/hp3_eld_noise_profile_1.0x.json (anchor + 1.0x)
    int32_t enable_opencl;              // 1 = Adreno 750 OpenCL HDR+
    int32_t enable_ion;                 // 1 = rpcmem/ION zero-copy (2-slot)
    const char* noise_profile_isz_path; // optional: filesDir/hp3_eld_noise_profile_2.0x.json
    const char* noise_profile_uw_path;  // optional: filesDir/uw_eld_noise_profile_0.7x.json
    const char* model_bin_isz_path;     // optional: filesDir/pmrid_hp3_isz_v1_w8a16_v75.bin
} RawPipeInitConfig;

typedef struct {
    const uint16_t* data;           // RAW_SENSOR plane pointer (zero-copy from DirectByteBuffer)
    int32_t width;                  // 4000
    int32_t height;                 // 3000
    int32_t row_stride_bytes;       // Image.Plane.getRowStride()
    float black_level[4];           // dynamic per-frame CFA black level
    float white_level;              // 1023.0f
    float noise_profile[6];         // DNG NoiseProfile [a0,b0,a1,b1,a2,b2]
} RawBurstFrameView;

typedef struct {
    RawPipeMode mode;
    int32_t cfa_id;                 // 0=GBRG, 1=RGGB, 2=GRBG, 3=BGGR
    float iso;
    float as_shot_neutral[3];
    float color_matrix1[9];
    float color_matrix2[9];
    float color_correction_transform[9]; // dynamic Camera2 COLOR_CORRECTION_TRANSFORM (WB_Cam -> Linear sRGB)
    const float* lsc_map;           // optional (lsc_w * lsc_h * 4), NULL if unused
    int32_t lsc_w, lsc_h;
    int32_t orientation_deg;        // 0 / 90 / 180 / 270
    float alpha_shadow;             // default 0.85f
    float alpha_highlight;          // default 0.15f
    float hdr_headroom_stops;       // 0.0f = SDR-only; default 1.8f (Phase 3B HNCS ISO 21496-1)
    float post_raw_boost;           // Camera2 CONTROL_POST_RAW_SENSITIVITY_BOOST / 100.0f (0 -> 1.0f)
    int32_t save_dng;               // 1 = fill stage2 linear 16-bit bayer output
    // Film mode (Phase 3C SpectraLab LookPreset overrides)
    const char* film_preset_id;
    const char* lut_cube_path;
    float halation_strength;
    float grain_strength;
    float vignette_strength;
    float zoom_ratio;               // >= 1.99f selects 2.0x ISZ noise profile if loaded (when isz_mode==0)
    int32_t isz_mode;               // 0 = auto (zoom_ratio >= 1.99f), 1 = force 1.0x, 2 = force 2.0x ISZ
    float digital_zoom;             // remaining digital crop zoom (>= 1.0f); Stage 3 JPEG/GainMap only
    int32_t profile_slot;           // 0 = 1.0x main (default), 1 = 2.0x ISZ, 2 = 0.7x UW (Cam 3)
    int32_t mfsr_1_5x;              // 1 = enable 1.5x (27MP) OpenCL MFSR detail + Stage 3 upsample
    uint8_t* ext_rgba8_out;         // optional caller-owned output buffer (eliminates malloc+memcpy)
    size_t ext_rgba8_cap;
    uint8_t* ext_gainmap_out;       // optional caller-owned gainmap buffer (eliminates 3 MB malloc+memcpy)
    size_t ext_gainmap_cap;
    // Global subject-anchored metering & atmosphere WB
    int32_t wb_mode;                // 0 = ATMOSPHERE (default), 1 = RESTORE (100% AWB), 2 = DAYLIGHT (5200K)
    int32_t has_wb_strength;        // 1 = use wb_natural_strength ([0,1]); 0 = default 0.50f
    float wb_natural_strength;      // [0.0, 1.0], step 0.05 (0.50 = default)
    int32_t exposure_policy;        // 0 = GLOBAL_ROI (default, pure global), 1 = LEGACY_BASELINE, 2 = MANUAL_LOCK
    int32_t roi_type;               // 0 = CENTER, 1 = TAP, 2 = FACE
    float roi_rect[4];              // normalized [left, top, right, bottom] in cropped frame
    float scene_bv;                 // pre-ETTR metered BV; <= -90.0f means unknown (fallback 6.0)
    float vibrance;                 // [0.0, 1.0], step 0.05; hue-preserving gamut-safe natural vibrance (0.0 = default)
    int32_t yuv420_out;             // 1 = request GPU planar YUV420 + 1/4-res GainMap (for native libultrahdr JPEG)
} PipelineConfig;

typedef struct {
    double cl_alloc_ms;
    double load_pack_ms;
    double hdrplus_align_ms;
    double hdrplus_wiener_ms;
    double hdrplus_dl_ms;
    double stage2_wall_ms;
    double stage2_npu_ms;
    double stage3_develop_ms;
    double total_ms;
    float n_eff;
} RawPipeTimings;

typedef struct {
    int32_t width;                  // rotated sdr_rgba8_out width
    int32_t height;                 // rotated sdr_rgba8_out height
    int32_t raw_width;              // unrotated bayer_u16_out width
    int32_t raw_height;             // unrotated bayer_u16_out height
    uint16_t* bayer_u16_out;        // non-NULL if save_dng=1 (0..65535 full-range linear)
    uint8_t* sdr_rgba8_out;         // non-NULL for STANDARD_HDR / FILM_SIM
    uint8_t* gainmap_r8_out;        // non-NULL in Phase 3B
    int32_t gainmap_w, gainmap_h;
    float gm_ratio_min, gm_ratio_max;
    float gm_gamma, gm_offset_sdr, gm_offset_hdr, gm_headroom_stops;
    RawPipeTimings timings;
    int32_t ext_rgba8_used;         // 1 if sdr_rgba8_out points to caller's ext_rgba8_out (do not free)
    int32_t ext_gainmap_used;       // 1 if gainmap_r8_out points to caller's ext_gainmap_out (do not free)
    float metered_roi_luma;
    float applied_global_ev;
    float awb_cct_k;
    float final_cct_k;
    int32_t yuv420_used;            // 1 if sdr_rgba8_out holds planar YUV420 (w*h*3/2) & gainmap is 1/4-res
} RawPipeOutput;

RawPipeHandle* raw_pipe_create(const RawPipeInitConfig* cfg, char* err_buf, int err_len);

int raw_pipe_self_test(RawPipeHandle* handle, char* report_buf, int report_len);

int raw_pipe_process_burst(RawPipeHandle* handle,
                           const RawBurstFrameView* frames,
                           int num_frames,
                           const PipelineConfig* cfg,
                           RawPipeOutput* out,
                           char* err_buf,
                           int err_len);

// Patch an in-memory DNG template (e.g. from Android DngCreator) with linear full-range u16 pixels.
// Allocates *out_dng via malloc(); caller must free with raw_pipe_free_buffer().
int raw_pipe_patch_dng_mem(const uint8_t* template_dng,
                           size_t template_size,
                           const uint16_t* bayer_u16,
                           int width,
                           int height,
                           uint8_t** out_dng,
                           size_t* out_size,
                           char* err_buf,
                           int err_len);

void raw_pipe_free_output(RawPipeOutput* out);
void raw_pipe_free_buffer(void* ptr);
void raw_pipe_destroy(RawPipeHandle* handle);

#ifdef __cplusplus
}
#endif
