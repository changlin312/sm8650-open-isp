#pragma once

#include <cstdint>

namespace sm8650 {

struct Stage3Params {
    int width = 0;
    int height = 0;
    int cfa_id = 0;                 // 0=GBRG, 1=RGGB, 2=GRBG, 3=BGGR
    float as_shot_neutral[3] = {0.5f, 1.0f, 0.6f};
    float color_matrix1[9] = {};    // DNG ColorMatrix1 (XYZ_D50 -> Camera); all zeros = identity
    const float* lsc_map = nullptr; // optional [lsc_h * lsc_w * 4] in [R, G_even, G_odd, B]
    int lsc_w = 0;
    int lsc_h = 0;
    int orientation_deg = 0;        // 0, 90, 180, 270 clockwise
};

// Minimal Phase 3A Stage 3 develop:
//   Optional bilinear LSC -> Malvar-He-Cutler 5x5 demosaic (exact green phase)
//   -> Highlight-safe WB clip -> DNG ColorMatrix1 (Camera -> Linear sRGB)
//   -> 4096-entry sRGB OETF LUT -> rotated RGBA8 output.
bool develop_stage3_srgb(const float* bayer_01,
                         const Stage3Params& p,
                         uint8_t* out_rgba8,
                         int& out_w,
                         int& out_h);

}  // namespace sm8650
