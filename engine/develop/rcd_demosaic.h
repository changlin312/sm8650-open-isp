#pragma once

namespace sm8650 {

// Compute WB-scaled linear camera RGB (unclamped, >= 0) for a horizontal band
// [y0, y1) and horizontal crop [x0, x1) of an LSC-corrected Bayer image (W x H).
// Uses Luis Sanz Rodriguez's Ratio Corrected Demosaicing (RCD) in WB domain
// (eliminating neutral-edge color fringing) with an 8px border halo inside the
// full W x H image so crop boundaries have zero edge artifacts and peak RAM stays tiny.
// Writes (y1 - y0) * (x1 - x0) * 3 float32 values in [R_wb, G_wb, B_wb] order.
// When fcs_strength > 0, applies luma-invariant, exposure-invariant chroma
// false-color suppression (3x3 exact median + separable 5-tap rational chroma
// bilateral) in sqrt-WB relative chromaticity space prior to CCM/saturation.
// When defringe_strength > 0, suppresses purple/magenta and CA fringes along
// high-contrast highlight edges while preserving luma sharpness and uniform colors.
void rcd_demosaic_wb_band(const float* src_bayer,
                          int W, int H, int cfa_id,
                          float wb_r, float wb_g, float wb_b,
                          int y0, int y1, int x0, int x1,
                          float* out_rgb_wb,
                          float fcs_strength = 0.0f,
                          float fcs_sigma_uv = 0.08f,
                          float defringe_strength = 0.0f);

}  // namespace sm8650
