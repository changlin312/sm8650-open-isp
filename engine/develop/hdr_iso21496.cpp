#include "hdr_iso21496.h"
#include "rcd_demosaic.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <thread>
#include <vector>

#ifdef __ANDROID__
#include <sys/resource.h>
#endif

#if defined(__ARM_NEON) || defined(__aarch64__)
#include <arm_neon.h>
#define STAGE3_USE_NEON 1
#else
#define STAGE3_USE_NEON 0
#endif

namespace sm8650 {

namespace {

inline float clampf(float v, float lo, float hi) {
    return v < lo ? lo : (v > hi ? hi : v);
}

inline float clamp01(float v) {
    return v < 0.0f ? 0.0f : (v > 1.0f ? 1.0f : v);
}

inline int clamp_i(int v, int lo, int hi) {
    return v < lo ? lo : (v > hi ? hi : v);
}

inline float smoothstep(float e0, float e1, float x) {
    float t = clamp01((x - e0) / std::max(1e-6f, e1 - e0));
    return t * t * (3.0f - 2.0f * t);
}

inline float lerpf(float a, float b, float t) {
    return a + (b - a) * t;
}

const uint8_t* get_p3_srgb_lut() {
    static const std::array<uint8_t, 4096> lut = []() {
        std::array<uint8_t, 4096> table{};
        for (int i = 0; i < 4096; ++i) {
            double x = static_cast<double>(i) / 4095.0;
            double y = (x <= 0.0031308) ? (12.92 * x)
                                        : (1.055 * std::pow(x, 1.0 / 2.4) - 0.055);
            int q = static_cast<int>(std::llround(std::min(1.0, std::max(0.0, y)) * 255.0));
            table[static_cast<size_t>(i)] = static_cast<uint8_t>(clamp_i(q, 0, 255));
        }
        return table;
    }();
    return lut.data();
}

bool invert_3x3(const double m[9], double inv[9]) {
    const double a = m[0], b = m[1], c = m[2];
    const double d = m[3], e = m[4], f = m[5];
    const double g = m[6], h = m[7], i = m[8];

    const double A = (e * i - f * h);
    const double B = -(d * i - f * g);
    const double C = (d * h - e * g);
    const double D = -(b * i - c * h);
    const double E = (a * i - c * g);
    const double F = -(a * h - b * g);
    const double G = (b * f - c * e);
    const double H = -(a * f - c * d);
    const double I = (a * e - b * d);

    const double det = a * A + b * B + c * C;
    if (std::fabs(det) < 1e-6) return false;
    const double idet = 1.0 / det;

    inv[0] = A * idet; inv[1] = D * idet; inv[2] = G * idet;
    inv[3] = B * idet; inv[4] = E * idet; inv[5] = H * idet;
    inv[6] = C * idet; inv[7] = F * idet; inv[8] = I * idet;
    return true;
}

void mat3_mul(const double a[9], const double b[9], double out[9]) {
    for (int r = 0; r < 3; ++r) {
        for (int c = 0; c < 3; ++c) {
            double s = 0.0;
            for (int k = 0; k < 3; ++k) {
                s += a[r * 3 + k] * b[k * 3 + c];
            }
            out[r * 3 + c] = s;
        }
    }
}

// Krystek (1985) rational approximation for CIE 1960 UCS Planckian locus (u, v) over 1000K..15000K
void planckian_uv(double T, double& u, double& v) {
    T = std::min(15000.0, std::max(1000.0, T));
    const double T2 = T * T;
    u = (0.860117757 + 1.54118254e-4 * T + 1.28641212e-7 * T2) /
        (1.0 + 8.42420235e-4 * T + 7.08145163e-7 * T2);
    v = (0.317398726 + 4.22806245e-5 * T + 4.20481691e-8 * T2) /
        (1.0 - 2.89741816e-5 * T + 1.61456053e-7 * T2);
}

// Unit normal to Planckian locus at temperature T pointing toward +v (above locus = greenish, Duv > 0)
void planckian_normal(double T, double& nx, double& ny) {
    const double dT = std::max(1.0, T * 0.001);
    double u0, v0, u1, v1;
    planckian_uv(T - dT, u0, v0);
    planckian_uv(T + dT, u1, v1);
    const double tx = u1 - u0;
    const double ty = v1 - v0;
    const double len = std::hypot(tx, ty);
    if (len < 1e-12) {
        nx = 0.0;
        ny = 1.0;
        return;
    }
    // As T increases, tx < 0, so (ty, -tx) has ny = -tx > 0 (+v direction).
    nx = ty / len;
    ny = -tx / len;
}

double xyz_to_cct_mccamy(const double xyz[3]) {
    const double sum = xyz[0] + xyz[1] + xyz[2];
    if (sum < 1e-8) return 5000.0;
    const double x = xyz[0] / sum;
    const double y = xyz[1] / sum;
    const double denom = 0.1858 - y;
    if (std::fabs(denom) < 1e-6) return 5000.0;
    const double n = (x - 0.3320) / denom;
    double cct = 449.0 * n * n * n + 3525.0 * n * n + 6823.3 * n + 5520.33;
    return std::min(15000.0, std::max(1800.0, cct));
}

bool solve_cm_for_asn(const double cm1[9], bool has_cm1,
                      const double cm2[9], bool has_cm2,
                      const double asn[3],
                      double out_cm[9], double out_cm_inv[9],
                      double out_xyz[3], double& out_cct_k) {
    static const double kXyzD50ToSrgbD65[9] = {
         3.1338561, -1.6168667, -0.4906146,
        -0.9787684,  1.9161415,  0.0334540,
         0.0719453, -0.2289914,  1.4052427
    };
    if (!has_cm1) {
        std::memcpy(out_cm, kXyzD50ToSrgbD65, sizeof(kXyzD50ToSrgbD65));
        if (!invert_3x3(out_cm, out_cm_inv)) return false;
        out_xyz[0] = out_cm_inv[0] * asn[0] + out_cm_inv[1] * asn[1] + out_cm_inv[2] * asn[2];
        out_xyz[1] = out_cm_inv[3] * asn[0] + out_cm_inv[4] * asn[1] + out_cm_inv[5] * asn[2];
        out_xyz[2] = out_cm_inv[6] * asn[0] + out_cm_inv[7] * asn[1] + out_cm_inv[8] * asn[2];
        double duv_unused = 0.0;
        xyz_to_cct_duv(out_xyz, out_cct_k, duv_unused);
        return true;
    }

    std::memcpy(out_cm, cm1, 9 * sizeof(double));
    double T = 5000.0;
    if (has_cm2) {
        const double inv_T1 = 1.0 / 6504.0;  // D65
        const double inv_T2 = 1.0 / 2856.0;  // StdA
        for (int it = 0; it < 8; ++it) {
            double g = ((1.0 / T) - inv_T1) / (inv_T2 - inv_T1);
            g = std::min(1.0, std::max(0.0, g));
            for (int i = 0; i < 9; ++i) {
                out_cm[i] = (1.0 - g) * cm1[i] + g * cm2[i];
            }
            if (!invert_3x3(out_cm, out_cm_inv)) break;
            double xyz_w[3] = {
                out_cm_inv[0] * asn[0] + out_cm_inv[1] * asn[1] + out_cm_inv[2] * asn[2],
                out_cm_inv[3] * asn[0] + out_cm_inv[4] * asn[1] + out_cm_inv[5] * asn[2],
                out_cm_inv[6] * asn[0] + out_cm_inv[7] * asn[1] + out_cm_inv[8] * asn[2]
            };
            T = xyz_to_cct_mccamy(xyz_w);
        }
    }
    if (!invert_3x3(out_cm, out_cm_inv)) return false;
    out_xyz[0] = out_cm_inv[0] * asn[0] + out_cm_inv[1] * asn[1] + out_cm_inv[2] * asn[2];
    out_xyz[1] = out_cm_inv[3] * asn[0] + out_cm_inv[4] * asn[1] + out_cm_inv[5] * asn[2];
    out_xyz[2] = out_cm_inv[6] * asn[0] + out_cm_inv[7] * asn[1] + out_cm_inv[8] * asn[2];
    double duv_unused = 0.0;
    xyz_to_cct_duv(out_xyz, out_cct_k, duv_unused);
    return true;
}

// Resolve WB_Camera -> Linear Display P3 (D65) matrix.
// Priority 1 (DYNAMIC_CCT=1): Camera2 dynamic COLOR_CORRECTION_TRANSFORM (WB_Cam -> Linear sRGB)
//   left-multiplied by exact M_sRGB_to_DisplayP3 (preserves wide gamut without premature sRGB clip).
// Priority 2 (DNG_CM1_CM2_BRADFORD=2): DNG Ch.6 CM1<->CM2 inverse-CCT interpolation (at true scene
//   illuminant scene_awb_cct_k) + Bradford chromatic adaptation from XYZ(wb_neutral) -> D50 +
//   right-multiply diag(wb_neutral), scaled by a single scalar (no row-norm hack).
// Priority 3 (IDENTITY=0): Fallback M_sRGB_to_DisplayP3.
int build_wb_cam_to_display_p3_matrix(const HdrDevelopParams& p,
                                      const float wb_neutral_f[3],
                                      double scene_awb_cct_k,
                                      float out_m[9]) {
    static const double kSrgbToDisplayP3[9] = {
        0.8224621, 0.1775380, 0.0000000,
        0.0331941, 0.9668058, 0.0000000,
        0.0170827, 0.0723974, 0.9105199
    };
    static const double kXyzD50ToDisplayP3[9] = {
         2.4041230, -0.9898427, -0.3976370,
        -0.8422146,  1.7988147,  0.0160547,
         0.0481762, -0.0973554,  1.2732340
    };
    static const double kBradford[9] = {
         0.8951,  0.2664, -0.1614,
        -0.7502,  1.7135,  0.0367,
         0.0389, -0.0685,  1.0296
    };
    static const double kBradfordInv[9] = {
         0.9869929, -0.1470543,  0.1599627,
         0.4323053,  0.5183603,  0.0492912,
        -0.0085287,  0.0400428,  0.9684867
    };

    // Priority 1: Dynamic COLOR_CORRECTION_TRANSFORM (WB_Cam -> Linear sRGB)
    bool cct_finite = true;
    double l1_from_id = 0.0;
    double cct_row_sums[3] = {};
    double cct[9];
    for (int i = 0; i < 9; ++i) {
        cct[i] = static_cast<double>(p.color_correction_transform[i]);
        if (!std::isfinite(cct[i])) cct_finite = false;
    }
    if (cct_finite) {
        for (int r = 0; r < 3; ++r) {
            double rs = cct[r * 3 + 0] + cct[r * 3 + 1] + cct[r * 3 + 2];
            cct_row_sums[r] = rs;
            for (int c = 0; c < 3; ++c) {
                double id = (r == c) ? 1.0 : 0.0;
                l1_from_id += std::fabs(cct[r * 3 + c] - id);
            }
        }
        bool valid_rows = (cct_row_sums[0] >= 0.80 && cct_row_sums[0] <= 1.20 &&
                           cct_row_sums[1] >= 0.80 && cct_row_sums[1] <= 1.20 &&
                           cct_row_sums[2] >= 0.80 && cct_row_sums[2] <= 1.20);
        if (valid_rows && l1_from_id > 0.05) {
            double cct_n[9];
            for (int r = 0; r < 3; ++r) {
                double irs = 1.0 / cct_row_sums[r];
                cct_n[r * 3 + 0] = cct[r * 3 + 0] * irs;
                cct_n[r * 3 + 1] = cct[r * 3 + 1] * irs;
                cct_n[r * 3 + 2] = cct[r * 3 + 2] * irs;
            }
            double prod[9];
            mat3_mul(kSrgbToDisplayP3, cct_n, prod);
            for (int i = 0; i < 9; ++i) out_m[i] = static_cast<float>(prod[i]);
            return 1;
        }
    }

    // Priority 2: DNG Ch.6 CM1 <-> CM2 CCT interpolation + Bradford + diag(ASN)
    bool has_cm1 = false, has_cm2 = false;
    double cm1[9], cm2[9];
    for (int i = 0; i < 9; ++i) {
        cm1[i] = static_cast<double>(p.color_matrix1[i]);
        cm2[i] = static_cast<double>(p.color_matrix2[i]);
        if (std::fabs(cm1[i]) > 1e-6) has_cm1 = true;
        if (std::fabs(cm2[i]) > 1e-6) has_cm2 = true;
    }
    if (has_cm1) {
        const double asn[3] = {
            std::max(1e-4, static_cast<double>(wb_neutral_f[0])),
            std::max(1e-4, static_cast<double>(wb_neutral_f[1])),
            std::max(1e-4, static_cast<double>(wb_neutral_f[2]))
        };
        double cm[9];
        double cm_inv[9];
        std::memcpy(cm, cm1, sizeof(cm));
        if (has_cm2) {
            const double inv_T1 = 1.0 / 6504.0;  // D65
            const double inv_T2 = 1.0 / 2856.0;  // StdA
            if (scene_awb_cct_k >= 1500.0 && scene_awb_cct_k <= 20000.0) {
                double g = ((1.0 / scene_awb_cct_k) - inv_T1) / (inv_T2 - inv_T1);
                g = std::min(1.0, std::max(0.0, g));
                for (int i = 0; i < 9; ++i) {
                    cm[i] = (1.0 - g) * cm1[i] + g * cm2[i];
                }
            } else {
                double T = 5000.0;
                for (int it = 0; it < 8; ++it) {
                    double g = ((1.0 / T) - inv_T1) / (inv_T2 - inv_T1);
                    g = std::min(1.0, std::max(0.0, g));
                    for (int i = 0; i < 9; ++i) {
                        cm[i] = (1.0 - g) * cm1[i] + g * cm2[i];
                    }
                    if (!invert_3x3(cm, cm_inv)) break;
                    double xyz_w[3] = {
                        cm_inv[0] * asn[0] + cm_inv[1] * asn[1] + cm_inv[2] * asn[2],
                        cm_inv[3] * asn[0] + cm_inv[4] * asn[1] + cm_inv[5] * asn[2],
                        cm_inv[6] * asn[0] + cm_inv[7] * asn[1] + cm_inv[8] * asn[2]
                    };
                    T = xyz_to_cct_mccamy(xyz_w);
                }
            }
        }
        if (invert_3x3(cm, cm_inv)) {
            double xyz_w[3] = {
                cm_inv[0] * asn[0] + cm_inv[1] * asn[1] + cm_inv[2] * asn[2],
                cm_inv[3] * asn[0] + cm_inv[4] * asn[1] + cm_inv[5] * asn[2],
                cm_inv[6] * asn[0] + cm_inv[7] * asn[1] + cm_inv[8] * asn[2]
            };
            if (std::fabs(xyz_w[1]) > 1e-6) {
                xyz_w[0] /= xyz_w[1];
                xyz_w[2] /= xyz_w[1];
                xyz_w[1] = 1.0;

                static const double kD50[3] = {0.96422, 1.0, 0.82521};
                double src_c[3], dst_c[3];
                for (int r = 0; r < 3; ++r) {
                    src_c[r] = kBradford[r * 3 + 0] * xyz_w[0] +
                               kBradford[r * 3 + 1] * xyz_w[1] +
                               kBradford[r * 3 + 2] * xyz_w[2];
                    dst_c[r] = kBradford[r * 3 + 0] * kD50[0] +
                               kBradford[r * 3 + 1] * kD50[1] +
                               kBradford[r * 3 + 2] * kD50[2];
                }
                if (std::fabs(src_c[0]) > 1e-6 && std::fabs(src_c[1]) > 1e-6 && std::fabs(src_c[2]) > 1e-6) {
                    double diag_b[9] = {
                        (dst_c[0] / src_c[0]) * kBradford[0], (dst_c[0] / src_c[0]) * kBradford[1], (dst_c[0] / src_c[0]) * kBradford[2],
                        (dst_c[1] / src_c[1]) * kBradford[3], (dst_c[1] / src_c[1]) * kBradford[4], (dst_c[1] / src_c[1]) * kBradford[5],
                        (dst_c[2] / src_c[2]) * kBradford[6], (dst_c[2] / src_c[2]) * kBradford[7], (dst_c[2] / src_c[2]) * kBradford[8]
                    };
                    double m_ca[9], m_cam_d50[9], m_p3_unwb[9];
                    mat3_mul(kBradfordInv, diag_b, m_ca);
                    mat3_mul(m_ca, cm_inv, m_cam_d50);
                    mat3_mul(kXyzD50ToDisplayP3, m_cam_d50, m_p3_unwb);
                    // Right-multiply by diag(ASN) to cancel pre-applied WB diag(1/ASN)
                    double prod[9];
                    for (int r = 0; r < 3; ++r) {
                        prod[r * 3 + 0] = m_p3_unwb[r * 3 + 0] * asn[0];
                        prod[r * 3 + 1] = m_p3_unwb[r * 3 + 1] * asn[1];
                        prod[r * 3 + 2] = m_p3_unwb[r * 3 + 2] * asn[2];
                    }
                    double mean_rs = ((prod[0] + prod[1] + prod[2]) +
                                      (prod[3] + prod[4] + prod[5]) +
                                      (prod[6] + prod[7] + prod[8])) / 3.0;
                    if (std::fabs(mean_rs) > 1e-6) {
                        double scale = 1.0 / mean_rs;
                        for (int i = 0; i < 9; ++i) out_m[i] = static_cast<float>(prod[i] * scale);
                        return 2;
                    }
                }
            }
        }
    }

    // Priority 3: Identity sRGB -> Display P3
    for (int i = 0; i < 9; ++i) out_m[i] = static_cast<float>(kSrgbToDisplayP3[i]);
    return 0;
}

inline int cfa_phase(int y, int x, int cfa_id) {
    const int idx = ((y & 1) << 1) | (x & 1);
    static const int kLut[4][4] = {
        {2, 3, 0, 1},  // cfa_id=0 GBRG: (0,0)=G_B, (0,1)=B,   (1,0)=R,   (1,1)=G_R
        {0, 1, 2, 3},  // cfa_id=1 RGGB: (0,0)=R,   (0,1)=G_R, (1,0)=G_B, (1,1)=B
        {1, 0, 3, 2},  // cfa_id=2 GRBG: (0,0)=G_R, (0,1)=R,   (1,0)=B,   (1,1)=G_B
        {3, 2, 1, 0},  // cfa_id=3 BGGR: (0,0)=B,   (0,1)=G_B, (1,0)=G_R, (1,1)=R
    };
    return kLut[cfa_id & 3][idx];
}

inline int lsc_channel_for_phase(int phase) {
    switch (phase) {
        case 0: return 0;  // R
        case 1: return 1;  // G_R / G_even
        case 2: return 2;  // G_B / G_odd
        default: return 3; // B
    }
}

inline float sample_lsc_gain(const float* lsc_map, int lsc_w, int lsc_h,
                             float u, float v, int ch) {
    float fx = u * static_cast<float>(lsc_w - 1);
    float fy = v * static_cast<float>(lsc_h - 1);
    int x0 = clamp_i(static_cast<int>(fx), 0, lsc_w - 2);
    int y0 = clamp_i(static_cast<int>(fy), 0, lsc_h - 2);
    float tx = fx - static_cast<float>(x0);
    float ty = fy - static_cast<float>(y0);

    float g00 = lsc_map[(y0 * lsc_w + x0) * 4 + ch];
    float g10 = lsc_map[(y0 * lsc_w + x0 + 1) * 4 + ch];
    float g01 = lsc_map[((y0 + 1) * lsc_w + x0) * 4 + ch];
    float g11 = lsc_map[((y0 + 1) * lsc_w + x0 + 1) * 4 + ch];

    float g0 = g00 + (g10 - g00) * tx;
    float g1 = g01 + (g11 - g01) * tx;
    return g0 + (g1 - g0) * ty;
}

inline void sample_rgb_lsc_gains(const HdrDevelopParams& p, int gy, int gx,
                                 float inv_wm1, float inv_hm1,
                                 float& out_r, float& out_g, float& out_b) {
    if (!(p.lsc_map != nullptr && p.lsc_w >= 2 && p.lsc_h >= 2)) {
        out_r = out_g = out_b = 1.0f;
        return;
    }
    const float u = static_cast<float>(gx) * inv_wm1;
    const float v = static_cast<float>(gy) * inv_hm1;
    out_r = std::max(0.25f, sample_lsc_gain(p.lsc_map, p.lsc_w, p.lsc_h, u, v, 0));
    const float g1 = sample_lsc_gain(p.lsc_map, p.lsc_w, p.lsc_h, u, v, 1);
    const float g2 = sample_lsc_gain(p.lsc_map, p.lsc_w, p.lsc_h, u, v, 2);
    out_g = std::max(0.25f, 0.5f * (g1 + g2));
    out_b = std::max(0.25f, sample_lsc_gain(p.lsc_map, p.lsc_w, p.lsc_h, u, v, 3));
}

// Chroma-aware highlight reconstruction in WB camera RGB space:
// - 0 channels clipped: untouched.
// - Single-channel clip (e.g. G clipped while R/B unsaturated): extrapolates the clipped
//   channel upward from unsaturated channels (>= 0.5*(rw+bw) for G), preserving +0.6~1.0 EV
//   highlight detail & sky/sunset hue while mathematically preventing G < min(R,B) magenta.
// - All 3 channels clipped: smoothly converges to neutral (max_ch, max_ch, max_ch) with
//   full linear headroom preserved for HNCS shoulder & ISO 21496-1 Gain Map.
inline void reconstruct_highlight_wb(float& rw, float& gw, float& bw,
                                     float inv_wb_r, float inv_wb_g, float inv_wb_b,
                                     float inv_r_lsc, float inv_g_lsc, float inv_b_lsc) {
    const float r_pre = rw * inv_wb_r * inv_r_lsc;
    const float g_pre = gw * inv_wb_g * inv_g_lsc;
    const float b_pre = bw * inv_wb_b * inv_b_lsc;

    constexpr float kClipLo = 0.92f;
    constexpr float kClipHi = 0.985f;
    const float cr = smoothstep(kClipLo, kClipHi, r_pre);
    const float cg = smoothstep(kClipLo, kClipHi, g_pre);
    const float cb = smoothstep(kClipLo, kClipHi, b_pre);
    if (cr <= 0.0f && cg <= 0.0f && cb <= 0.0f) return;

    const float max_ch = std::max(rw, std::max(gw, bw));
    const float c_all = std::min(cr, std::min(cg, cb));

    float r_rec = rw;
    float g_rec = gw;
    float b_rec = bw;

    if (cg > 0.0f) {
        const float g_mid = std::max(gw, 0.5f * (rw + bw));
        const float g_target = lerpf(g_mid, max_ch, std::max(cr, cb));
        g_rec = lerpf(gw, g_target, cg);
    }
    if (cr > 0.0f) {
        const float r_target = std::max(rw, lerpf(std::max(g_rec, bw), max_ch, cb));
        r_rec = lerpf(rw, r_target, cr);
    }
    if (cb > 0.0f) {
        const float b_target = std::max(bw, lerpf(std::max(g_rec, rw), max_ch, cr));
        b_rec = lerpf(bw, b_target, cb);
    }
    if (c_all > 0.0f) {
        const float white_lvl = std::max(r_rec, std::max(g_rec, b_rec));
        r_rec = lerpf(r_rec, white_lvl, c_all);
        g_rec = lerpf(g_rec, white_lvl, c_all);
        b_rec = lerpf(b_rec, white_lvl, c_all);
    }
    rw = r_rec;
    gw = g_rec;
    bw = b_rec;
}

inline void malvar_demosaic_pixel(const float* src, int W, int H, int y, int x, int cfa_id,
                                  float& r_cam, float& g_cam, float& b_cam) {
    const int ym2 = clamp_i(y - 2, 0, H - 1);
    const int ym1 = clamp_i(y - 1, 0, H - 1);
    const int yp1 = clamp_i(y + 1, 0, H - 1);
    const int yp2 = clamp_i(y + 2, 0, H - 1);
    const int xm2 = clamp_i(x - 2, 0, W - 1);
    const int xm1 = clamp_i(x - 1, 0, W - 1);
    const int xp1 = clamp_i(x + 1, 0, W - 1);
    const int xp2 = clamp_i(x + 2, 0, W - 1);

    const float* rm2 = src + static_cast<size_t>(ym2) * W;
    const float* rm1 = src + static_cast<size_t>(ym1) * W;
    const float* r0  = src + static_cast<size_t>(y)   * W;
    const float* rp1 = src + static_cast<size_t>(yp1) * W;
    const float* rp2 = src + static_cast<size_t>(yp2) * W;

    const float C  = r0[x];
    const float N  = rm1[x];
    const float S  = rp1[x];
    const float Wp = r0[xm1];
    const float E  = r0[xp1];
    const float NN = rm2[x];
    const float SS = rp2[x];
    const float WW = r0[xm2];
    const float EE = r0[xp2];
    const float NW = rm1[xm1];
    const float NE = rm1[xp1];
    const float SW = rp1[xm1];
    const float SE = rp1[xp1];

    const int ph = cfa_phase(y, x, cfa_id);
    if (ph == 0) {
        r_cam = C;
        g_cam = (4.0f * C + 2.0f * (N + S + E + Wp) - (NN + SS + EE + WW)) * 0.125f;
        b_cam = (12.0f * C + 4.0f * (NW + NE + SW + SE) - 3.0f * (NN + SS + EE + WW)) * 0.0625f;
    } else if (ph == 1) {
        g_cam = C;
        r_cam = (10.0f * C + 8.0f * (Wp + E) - 2.0f * (NW + NE + SW + SE + WW + EE) + (NN + SS)) * 0.0625f;
        b_cam = (10.0f * C + 8.0f * (N + S) - 2.0f * (NW + NE + SW + SE + NN + SS) + (WW + EE)) * 0.0625f;
    } else if (ph == 2) {
        g_cam = C;
        r_cam = (10.0f * C + 8.0f * (N + S) - 2.0f * (NW + NE + SW + SE + NN + SS) + (WW + EE)) * 0.0625f;
        b_cam = (10.0f * C + 8.0f * (Wp + E) - 2.0f * (NW + NE + SW + SE + WW + EE) + (NN + SS)) * 0.0625f;
    } else {
        b_cam = C;
        g_cam = (4.0f * C + 2.0f * (N + S + E + Wp) - (NN + SS + EE + WW)) * 0.125f;
        r_cam = (12.0f * C + 4.0f * (NW + NE + SW + SE) - 3.0f * (NN + SS + EE + WW)) * 0.0625f;
    }
}

inline void set_bg_thread_priority() {
#ifdef __ANDROID__
    // nice(+2) stays on SM8650 A720 performance cores while yielding to UI (-4) & Camera2 (-1)
    setpriority(PRIO_PROCESS, 0, 2);
#endif
}

// HNCS-inspired C1 continuous photographic S-curve (P2 soft-shoulder tuned):
//   - Grounded power-law toe/midtone contrast around x_ref=0.22 (gamma_s=1.20)
//   - Exact C1-matched rational shoulder above knee k=0.46 (gentler bright cloud roll-off)
inline float hncs_sdr_curve_exact(float x) {
    constexpr float x_ref = 0.22f;
    constexpr float gamma_s = 1.20f;
    constexpr float k = 0.46f;
    constexpr float head = 1.0f - k; // 0.54
    if (x <= 0.0f) return 0.0f;
    const float x_s = x_ref * std::pow(x / x_ref, gamma_s);
    if (x_s <= k) return x_s;
    const float t = x_s - k;
    return k + head * t / (t + head);
}

// 4096-entry piecewise-linear LUT for hncs_sdr_curve over [0, 4.0] (max err < 1e-6; eliminates 48M powf/shot)
inline float hncs_sdr_curve(float x) {
    if (x <= 0.0f) return 0.0f;
    constexpr int kN = 4096;
    constexpr float kXMax = 4.0f;
    constexpr float kScale = static_cast<float>(kN) / kXMax;
    static const std::array<float, kN + 1> lut = []() {
        std::array<float, kN + 1> table{};
        for (int i = 0; i <= kN; ++i) {
            table[static_cast<size_t>(i)] =
                hncs_sdr_curve_exact(static_cast<float>(i) * (kXMax / static_cast<float>(kN)));
        }
        return table;
    }();
    if (x >= kXMax) return hncs_sdr_curve_exact(x);
    const float f = x * kScale;
    const int idx = static_cast<int>(f);
    const float frac = f - static_cast<float>(idx);
    return lut[static_cast<size_t>(idx)] +
           (lut[static_cast<size_t>(idx + 1)] - lut[static_cast<size_t>(idx)]) * frac;
}

float compute_min_lsc_gain(const HdrDevelopParams& p) {
    if (!(p.lsc_map != nullptr && p.lsc_w >= 2 && p.lsc_h >= 2)) return 1.0f;
    const size_t n = static_cast<size_t>(p.lsc_w) * static_cast<size_t>(p.lsc_h) * 4;
    float mn = 1e9f;
    for (size_t i = 0; i < n; ++i) {
        if (p.lsc_map[i] < mn) mn = p.lsc_map[i];
    }
    return std::max(0.25f, mn);
}

// HDR highlight extension curve (zero fake midtone/shadow lift; keeps 2.3 EV total headroom):
// Smooth C1 physical-linear highlight release above k_hdr=0.58 with gentler soft-knee rolloff
// u / sqrt(1 + u^2) so Auto-ETTR preserved highlights transition organically on HDR OLED displays.
inline float hncs_hdr_curve(float x, float y_sdr, float max_hdr) {
    constexpr float k_hdr = 0.58f;
    if (x <= k_hdr || max_hdr <= 1.01f) return y_sdr;
    const float y0 = hncs_sdr_curve(k_hdr);
    const float span = std::max(0.05f, max_hdr - y0);
    const float u = 1.22f * (x - k_hdr) / span;
    return y0 + span * (u / std::sqrt(1.0f + u * u));
}

const float* apply_unclamped_lsc_if_enabled(const float* bayer_01,
                                            const HdrDevelopParams& p,
                                            std::vector<float>& lsc_buf) {
    const int W = p.width;
    const int H = p.height;
    const int cfa_id = p.cfa_id & 3;
    if (!(p.lsc_map != nullptr && p.lsc_w >= 2 && p.lsc_h >= 2)) {
        return bayer_01;
    }
    lsc_buf.resize(static_cast<size_t>(H) * W);
    const float inv_wm1 = 1.0f / static_cast<float>(W - 1);
    const float inv_hm1 = 1.0f / static_cast<float>(H - 1);
    const int n_threads = std::min<int>(5, std::max<int>(1, H / 256));
    auto lsc_worker = [&](int t) {
        set_bg_thread_priority();
        int y0 = (H * t) / n_threads;
        int y1 = (H * (t + 1)) / n_threads;
        for (int y = y0; y < y1; ++y) {
            float v = static_cast<float>(y) * inv_hm1;
            size_t row_off = static_cast<size_t>(y) * W;
            for (int x = 0; x < W; ++x) {
                float u = static_cast<float>(x) * inv_wm1;
                int ch = lsc_channel_for_phase(cfa_phase(y, x, cfa_id));
                float g = sample_lsc_gain(p.lsc_map, p.lsc_w, p.lsc_h, u, v, ch);
                lsc_buf[row_off + x] = std::max(0.0f, bayer_01[row_off + x] * g);
            }
        }
    };
    if (n_threads <= 1) {
        lsc_worker(0);
    } else {
        std::vector<std::thread> ths;
        ths.reserve(n_threads);
        for (int t = 0; t < n_threads; ++t) ths.emplace_back(lsc_worker, t);
        for (auto& th : ths) th.join();
    }
    return lsc_buf.data();
}

void compute_normalized_wb_gains(const float as_shot_neutral[3],
                                 float& wb_r, float& wb_g, float& wb_b) {
    wb_r = 1.0f / std::max(as_shot_neutral[0], 1e-4f);
    wb_g = 1.0f / std::max(as_shot_neutral[1], 1e-4f);
    wb_b = 1.0f / std::max(as_shot_neutral[2], 1e-4f);
    const float wb_min = std::min(wb_r, std::min(wb_g, wb_b));
    if (wb_min > 1e-6f) {
        wb_r /= wb_min;
        wb_g /= wb_min;
        wb_b /= wb_min;
    }
}

void compute_centered_crop(int W, int H, float digital_zoom,
                           int& cx0, int& cy0, int& cw, int& ch) {
    if (digital_zoom <= 1.01f || W < 64 || H < 64) {
        cx0 = 0;
        cy0 = 0;
        cw = W;
        ch = H;
        return;
    }
    const float dz = clampf(digital_zoom, 1.0f, 8.0f);
    cw = clamp_i((static_cast<int>(std::lround(W / dz)) / 4) * 4, 16, W);
    ch = clamp_i((static_cast<int>(std::lround(H / dz)) / 4) * 4, 16, H);
    cx0 = ((W - cw) / 4) * 2;
    cy0 = ((H - ch) / 4) * 2;
}

}  // namespace

void xyz_to_cct_duv(const double xyz[3], double& out_cct_k, double& out_duv) {
    const double denom = xyz[0] + 15.0 * xyz[1] + 3.0 * xyz[2];
    if (denom < 1e-10) {
        out_cct_k = 5200.0;
        out_duv = 0.0;
        return;
    }
    const double u = 4.0 * xyz[0] / denom;
    const double v = 6.0 * xyz[1] / denom;

    auto dist2_mired = [&](double mired) -> double {
        double up, vp;
        planckian_uv(1e6 / mired, up, vp);
        const double du = u - up;
        const double dv = v - vp;
        return du * du + dv * dv;
    };

    // Golden-section search in Mired space [1e6/15000, 1e6/1800] (globally unimodal along locus)
    double a = 1e6 / 15000.0;
    double b = 1e6 / 1800.0;
    constexpr double kPhi = 0.6180339887498949;
    double c = b - kPhi * (b - a);
    double d = a + kPhi * (b - a);
    double fc = dist2_mired(c);
    double fd = dist2_mired(d);
    for (int it = 0; it < 36; ++it) {
        if (fc < fd) {
            b = d;
            d = c;
            fd = fc;
            c = b - kPhi * (b - a);
            fc = dist2_mired(c);
        } else {
            a = c;
            c = d;
            fc = fd;
            d = a + kPhi * (b - a);
            fd = dist2_mired(d);
        }
    }
    const double best_m = 0.5 * (a + b);
    const double T = std::min(15000.0, std::max(1800.0, 1e6 / best_m));
    double up, vp, nx, ny;
    planckian_uv(T, up, vp);
    planckian_normal(T, nx, ny);
    out_cct_k = T;
    out_duv = (u - up) * nx + (v - vp) * ny;
}

void cct_duv_to_xyz(double cct_k, double duv, double out_xyz[3]) {
    const double T = std::min(15000.0, std::max(1800.0, cct_k));
    double up, vp, nx, ny;
    planckian_uv(T, up, vp);
    planckian_normal(T, nx, ny);
    const double u = up + duv * nx;
    const double v = vp + duv * ny;
    const double d = 2.0 * u - 8.0 * v + 4.0;
    const double x = (std::fabs(d) > 1e-8) ? (3.0 * u / d) : 0.3127;
    const double y = (std::fabs(d) > 1e-8) ? (2.0 * v / d) : 0.3290;
    const double y_safe = std::max(1e-6, y);
    out_xyz[0] = x / y_safe;
    out_xyz[1] = 1.0;
    out_xyz[2] = std::max(0.0, (1.0 - x - y) / y_safe);
}

AtmosphereWbResult resolve_atmosphere_wb(const float as_shot_neutral[3],
                                         const float color_matrix1[9],
                                         const float color_matrix2[9],
                                         int wb_mode,
                                         float scene_bv,
                                         bool has_face,
                                         float wb_natural_strength) {
    AtmosphereWbResult res;
    res.final_neutral[0] = std::max(1e-4f, as_shot_neutral[0]);
    res.final_neutral[1] = std::max(1e-4f, as_shot_neutral[1]);
    res.final_neutral[2] = std::max(1e-4f, as_shot_neutral[2]);

    double cm1[9], cm2[9];
    bool has_cm1 = false, has_cm2 = false;
    for (int i = 0; i < 9; ++i) {
        cm1[i] = static_cast<double>(color_matrix1[i]);
        cm2[i] = static_cast<double>(color_matrix2[i]);
        if (std::fabs(cm1[i]) > 1e-6) has_cm1 = true;
        if (std::fabs(cm2[i]) > 1e-6) has_cm2 = true;
    }

    const double asn[3] = {
        static_cast<double>(res.final_neutral[0]),
        static_cast<double>(res.final_neutral[1]),
        static_cast<double>(res.final_neutral[2])
    };
    double cm[9], cm_inv[9], xyz_awb[3];
    double awb_cct = 5200.0;
    if (!solve_cm_for_asn(cm1, has_cm1, cm2, has_cm2, asn, cm, cm_inv, xyz_awb, awb_cct)) {
        return res;
    }
    double cct_awb = 5200.0, duv_awb = 0.0;
    xyz_to_cct_duv(xyz_awb, cct_awb, duv_awb);
    res.awb_cct_k = static_cast<float>(cct_awb);
    res.awb_duv = static_cast<float>(duv_awb);
    res.final_cct_k = res.awb_cct_k;
    res.final_duv = res.awb_duv;

    if (wb_mode == WB_MODE_RESTORE) {
        return res;
    }

    constexpr double kAnchorT = 5200.0;
    constexpr double kAnchorM = 1e6 / kAnchorT;
    double final_T = cct_awb;

    if (wb_mode == WB_MODE_DAYLIGHT) {
        final_T = kAnchorT;
        res.beta_used = 1.0f;
        res.max_delta_mired = 1000.0f;
    } else {
        // WB_MODE_ATMOSPHERE ("自然"): Soft-saturating (tanh) human incomplete chromatic adaptation.
        // wb_natural_strength in [0.0, 1.0]: 0.0 = 100% AWB restore, 0.50 = default v3 (1.0x), 1.00 = 2.0x rich atmosphere.
        const float str_scale = clampf(wb_natural_strength, 0.0f, 1.0f) * 2.0f;
        if (str_scale <= 1e-4f) {
            return res;
        }
        const float bv = (scene_bv > -90.0f) ? scene_bv : 6.0f;
        const double m_awb = 1e6 / std::min(15000.0, std::max(1800.0, cct_awb));
        const double diff_m = kAnchorM - m_awb;
        double beta0 = 0.0;
        double dm_sat = 1.0;

        if (m_awb >= kAnchorM) {
            // Warm illuminant (T_awb <= 5200K): conservative residual warmth + soft saturation
            const float w_outdoor = smoothstep(5.5f, 8.5f, bv);
            float b = lerpf(0.16f, 0.36f, w_outdoor) * str_scale;
            float s = lerpf(22.0f, 55.0f, w_outdoor) * str_scale;
            if (has_face) {
                b *= 0.72f;
                s *= lerpf(0.75f, 0.80f, w_outdoor);
            }
            beta0 = static_cast<double>(b);
            dm_sat = static_cast<double>(s);
        } else {
            // Cool illuminant (T_awb > 5200K)
            const float w_cool = smoothstep(5600.0f, 6600.0f, static_cast<float>(cct_awb));
            float b = 0.10f * (has_face ? 0.72f : 1.0f) * str_scale;
            beta0 = static_cast<double>(b * w_cool);
            dm_sat = 16.0 * static_cast<double>(str_scale);
        }

        const double dm = (dm_sat > 1e-4)
            ? (dm_sat * std::tanh((beta0 * diff_m) / dm_sat))
            : 0.0;
        const double m_final = m_awb + dm;
        final_T = std::min(15000.0, std::max(1800.0, 1e6 / m_final));
        res.beta_used = static_cast<float>(beta0);
        res.max_delta_mired = static_cast<float>(dm_sat);
        // Anti-green warm-amber locus compensation proportional to retained warm mired shift
        if (dm < 0.0) {
            const double duv_cap = 0.0022 * std::max(1.0, static_cast<double>(str_scale));
            const double amber_duv = std::min(duv_cap, 0.000075 * (-dm));
            res.final_duv = static_cast<float>(duv_awb + amber_duv);
        }
    }

    res.final_cct_k = static_cast<float>(final_T);
    // Reconstruct XYZ_final with original Duv + subtle anti-green warm-amber compensation
    double xyz_final[3];
    cct_duv_to_xyz(final_T, static_cast<double>(res.final_duv), xyz_final);

    // Map XYZ_final -> camera neutral through the true illuminant matrix CM(T_awb)
    double n_cam[3] = {
        cm[0] * xyz_final[0] + cm[1] * xyz_final[1] + cm[2] * xyz_final[2],
        cm[3] * xyz_final[0] + cm[4] * xyz_final[1] + cm[5] * xyz_final[2],
        cm[6] * xyz_final[0] + cm[7] * xyz_final[1] + cm[8] * xyz_final[2]
    };
    if (n_cam[0] > 1e-5 && n_cam[1] > 1e-5 && n_cam[2] > 1e-5) {
        const double g_scale = asn[1] / n_cam[1];
        res.final_neutral[0] = static_cast<float>(n_cam[0] * g_scale);
        res.final_neutral[1] = static_cast<float>(n_cam[1] * g_scale);
        res.final_neutral[2] = static_cast<float>(n_cam[2] * g_scale);
    }
    return res;
}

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
                            float* out_roi_luma,
                            float* out_p99_luma) {
    if (!x_grid || grid_w <= 0 || grid_h <= 0) {
        if (out_roi_luma) *out_roi_luma = 0.0f;
        if (out_p99_luma) *out_p99_luma = 0.0f;
        return 0.0f;
    }

    const size_t n_cells = static_cast<size_t>(grid_w) * static_cast<size_t>(grid_h);
    std::vector<float> all_vals(x_grid, x_grid + n_cells);
    std::sort(all_vals.begin(), all_vals.end());
    const float x_p99 = all_vals[std::min(n_cells - 1, static_cast<size_t>(n_cells * 0.990))];
    if (out_p99_luma) *out_p99_luma = x_p99;

    float l_roi = 0.18f;
    const float inv_gw = 1.0f / static_cast<float>(grid_w);
    const float inv_gh = 1.0f / static_cast<float>(grid_h);

    if (roi_type == ROI_CENTER) {
        // Smooth full-frame center-weighted Gaussian geometric mean (sigma=0.36, DSLR/Hasselblad style).
        // Clamping each cell at x_p99 preserves <1% spotlight immunity while eliminating sudden
        // median-flip brightness jumps when panning slightly across high-contrast boundaries.
        constexpr float kInv2Sig2 = 0.5f / (0.36f * 0.36f);
        const float hi_cap = std::max(1e-4f, x_p99);
        double log_sum = 0.0;
        double w_sum = 0.0;
        for (int gy = 0; gy < grid_h; ++gy) {
            const float dv = (static_cast<float>(gy) + 0.5f) * inv_gh - 0.5f;
            for (int gx = 0; gx < grid_w; ++gx) {
                const float du = (static_cast<float>(gx) + 0.5f) * inv_gw - 0.5f;
                const double w = std::exp(-static_cast<double>(du * du + dv * dv) * kInv2Sig2);
                const float v = std::min(hi_cap, std::max(1e-4f, x_grid[static_cast<size_t>(gy) * grid_w + gx]));
                log_sum += w * std::log(static_cast<double>(v));
                w_sum += w;
            }
        }
        l_roi = (w_sum > 1e-9) ? static_cast<float>(std::exp(log_sum / w_sum)) : 0.18f;
    } else {
        // Explicit subject ROI (FACE or TAP): weighted median inside the target box
        float rl = 0.325f, rt = 0.325f, rr = 0.675f, rb = 0.675f;
        if (roi_rect != nullptr) {
            float l = clamp01(roi_rect[0]);
            float t = clamp01(roi_rect[1]);
            float r = clamp01(roi_rect[2]);
            float b = clamp01(roi_rect[3]);
            if (r > l + 0.02f && b > t + 0.02f) {
                rl = l; rt = t; rr = r; rb = b;
            }
        }
        const float cx = 0.5f * (rl + rr);
        const float cy = 0.5f * (rt + rb);
        const float sx = std::max(0.05f, 0.5f * (rr - rl));
        const float sy = std::max(0.05f, 0.5f * (rb - rt));

        struct WeightedVal {
            float v;
            float w;
        };
        std::vector<WeightedVal> roi_vals;
        roi_vals.reserve(n_cells / 4 + 16);
        float w_total = 0.0f;

        for (int gy = 0; gy < grid_h; ++gy) {
            const float v = (static_cast<float>(gy) + 0.5f) * inv_gh;
            if (v < rt || v > rb) continue;
            const float dy = (v - cy) / sy;
            for (int gx = 0; gx < grid_w; ++gx) {
                const float u = (static_cast<float>(gx) + 0.5f) * inv_gw;
                if (u < rl || u > rr) continue;
                const float dx = (u - cx) / sx;
                const float w = std::exp(-0.5f * (dx * dx + dy * dy));
                roi_vals.push_back({x_grid[static_cast<size_t>(gy) * grid_w + gx], w});
                w_total += w;
            }
        }

        if (roi_vals.empty() || w_total <= 1e-6f) {
            const int gx = clamp_i(static_cast<int>(cx * grid_w), 0, grid_w - 1);
            const int gy = clamp_i(static_cast<int>(cy * grid_h), 0, grid_h - 1);
            roi_vals.push_back({x_grid[static_cast<size_t>(gy) * grid_w + gx], 1.0f});
            w_total = 1.0f;
        }

        std::sort(roi_vals.begin(), roi_vals.end(),
                  [](const WeightedVal& a, const WeightedVal& b) { return a.v < b.v; });
        float w_acc = 0.0f;
        l_roi = roi_vals.back().v;
        const float w_half = 0.5f * w_total;
        for (const auto& item : roi_vals) {
            w_acc += item.w;
            if (w_acc >= w_half) {
                l_roi = item.v;
                break;
            }
        }
    }
    if (out_roi_luma) *out_roi_luma = l_roi;

    const float bv = (scene_bv > -90.0f) ? scene_bv : 6.0f;
    const float night_t = smoothstep(0.0f, 3.5f, bv);
    const float base_target = (target_luma_override > 1e-3f)
        ? target_luma_override
        : ((roi_type == ROI_FACE) ? 0.21f : 0.18f);
    const float l_target = base_target * lerpf(0.60f, 1.0f, night_t);
    const float ev_max_eff = std::min(ev_max, lerpf(0.35f, ev_max, night_t));

    float ev = std::log2(l_target / std::max(l_roi, 1e-4f));

    // P99.0 highlight ceiling guard (ignores <1% spotlights; prevents blowing out bright skies/snow)
    if (ev > 0.0f && x_p99 > 0.05f) {
        const float hl_limit = hdr_on ? 2.80f : 1.35f;
        const float ev_hl_cap = std::max(0.0f, std::log2(hl_limit / x_p99));
        if (ev_hl_cap < ev_max_eff) {
            const float soft_cap = lerpf(ev_hl_cap, ev_max_eff, 0.25f);
            ev = std::min(ev, soft_cap);
        }
    }

    return clampf(ev, ev_min, std::max(ev_min, ev_max_eff));
}

bool develop_linear_display_p3_f32(const float* bayer_01,
                                   const HdrDevelopParams& p,
                                   float* out_p3_rgb_f32,
                                   int* out_ccm_mode,
                                   float* out_resolved_p3_matrix) {
    if (!bayer_01 || !out_p3_rgb_f32 || p.width < 4 || p.height < 4) return false;
    const int W = p.width;
    const int H = p.height;
    const int cfa_id = p.cfa_id & 3;

    int cx0 = 0, cy0 = 0, cw = W, ch = H;
    compute_centered_crop(W, H, p.digital_zoom, cx0, cy0, cw, ch);

    std::vector<float> lsc_buf;
    const float* src = apply_unclamped_lsc_if_enabled(bayer_01, p, lsc_buf);

    float wb_r, wb_g, wb_b;
    const AtmosphereWbResult wb_res = resolve_atmosphere_wb(
        p.as_shot_neutral, p.color_matrix1, p.color_matrix2,
        p.wb_mode, p.scene_bv, p.roi_type == ROI_FACE, p.wb_natural_strength);
    compute_normalized_wb_gains(wb_res.final_neutral, wb_r, wb_g, wb_b);
    const float inv_wb_r = 1.0f / std::max(wb_r, 1e-4f);
    const float inv_wb_g = 1.0f / std::max(wb_g, 1e-4f);
    const float inv_wb_b = 1.0f / std::max(wb_b, 1e-4f);

    float ccm[9];
    const int ccm_mode = build_wb_cam_to_display_p3_matrix(
        p, wb_res.final_neutral, static_cast<double>(wb_res.awb_cct_k), ccm);
    if (out_ccm_mode) *out_ccm_mode = ccm_mode;
    if (out_resolved_p3_matrix) std::memcpy(out_resolved_p3_matrix, ccm, sizeof(ccm));

    const float inv_wm1 = (W > 1) ? (1.0f / static_cast<float>(W - 1)) : 0.0f;
    const float inv_hm1 = (H > 1) ? (1.0f / static_cast<float>(H - 1)) : 0.0f;
    const bool has_lsc = (p.lsc_map != nullptr && p.lsc_w >= 2 && p.lsc_h >= 2);
    const float hl_pre_thresh = 0.92f * compute_min_lsc_gain(p);

    const int n_threads = std::min<int>(5, std::max<int>(1, ch / 128));
    auto worker = [&](int t) {
        set_bg_thread_priority();
        const int ly_start = (ch * t) / n_threads;
        const int ly_end = (ch * (t + 1)) / n_threads;
        std::vector<float> chunk_rgb(static_cast<size_t>(64) * cw * 3);
        for (int ly0 = ly_start; ly0 < ly_end; ly0 += 64) {
            const int ly1 = std::min(ly_end, ly0 + 64);
            const int chunk_h = ly1 - ly0;
            rcd_demosaic_wb_band(src, W, H, cfa_id, wb_r, wb_g, wb_b,
                                 cy0 + ly0, cy0 + ly1, cx0, cx0 + cw,
                                 chunk_rgb.data(),
                                 p.fcs_strength, p.fcs_sigma_uv, p.defringe_strength);
            for (int r = 0; r < chunk_h; ++r) {
                const int gy = cy0 + ly0 + r;
                const float* srow = chunk_rgb.data() + static_cast<size_t>(r) * cw * 3;
                float* dst = out_p3_rgb_f32 + static_cast<size_t>(ly0 + r) * cw * 3;
                for (int x = 0; x < cw; ++x) {
                    float rw = srow[x * 3 + 0];
                    float gw = srow[x * 3 + 1];
                    float bw = srow[x * 3 + 2];
                    if (rw * inv_wb_r >= hl_pre_thresh || gw * inv_wb_g >= hl_pre_thresh || bw * inv_wb_b >= hl_pre_thresh) {
                        float lr = 1.0f, lg = 1.0f, lb = 1.0f;
                        if (has_lsc) sample_rgb_lsc_gains(p, gy, cx0 + x, inv_wm1, inv_hm1, lr, lg, lb);
                        reconstruct_highlight_wb(rw, gw, bw, inv_wb_r, inv_wb_g, inv_wb_b,
                                                 1.0f / lr, 1.0f / lg, 1.0f / lb);
                    }
                    dst[x * 3 + 0] = std::max(0.0f, ccm[0] * rw + ccm[1] * gw + ccm[2] * bw);
                    dst[x * 3 + 1] = std::max(0.0f, ccm[3] * rw + ccm[4] * gw + ccm[5] * bw);
                    dst[x * 3 + 2] = std::max(0.0f, ccm[6] * rw + ccm[7] * gw + ccm[8] * bw);
                }
            }
        }
    };
    if (n_threads <= 1) {
        worker(0);
    } else {
        std::vector<std::thread> ths;
        ths.reserve(n_threads);
        for (int t = 0; t < n_threads; ++t) ths.emplace_back(worker, t);
        for (auto& th : ths) th.join();
    }
    return true;
}

bool develop_stage3_hncs_hdr(const float* bayer_01,
                             const HdrDevelopParams& p,
                             uint8_t* out_rgba8,
                             int& out_w,
                             int& out_h,
                             uint8_t* out_gainmap_r8,
                             HdrGainMapMeta& out_gm) {
    out_gm = {};
    if (!bayer_01 || !out_rgba8 || p.width < 4 || p.height < 4) return false;

    const int W = p.width;
    const int H = p.height;
    const int cfa_id = p.cfa_id & 3;
    int cx0 = 0, cy0 = 0, cw = W, ch = H;
    compute_centered_crop(W, H, p.digital_zoom, cx0, cy0, cw, ch);

    const int rot = ((p.orientation_deg % 360) + 360) % 360;
    const bool has_mfsr_src = (p.mfsr_on_gpu_only && p.gpu_post_rcd_fn != nullptr) ||
                              (p.mfsr_detail_y_q14 != nullptr && p.mfsr_gate_u8 != nullptr);
    const bool use_mfsr_1_5x = (has_mfsr_src &&
                                p.mfsr_w == (((W * 3) / 2) & ~1) &&
                                p.mfsr_h == (((H * 3) / 2) & ~1) &&
                                cw >= 16 && ch >= 16);
    const int dev_w = use_mfsr_1_5x ? (((cw * 3) / 2) & ~3) : cw;
    const int dev_h = use_mfsr_1_5x ? (((ch * 3) / 2) & ~3) : ch;
    const int mfsr_cx0 = (cx0 * 3) / 2;
    const int mfsr_cy0 = (cy0 * 3) / 2;

    if (rot == 90 || rot == 270) {
        out_w = dev_h;
        out_h = dev_w;
    } else {
        out_w = dev_w;
        out_h = dev_h;
    }

    const bool hdr_on = (out_gainmap_r8 != nullptr && p.hdr_headroom_stops > 0.01f);
    const float max_hdr = hdr_on ? std::exp2(clampf(p.hdr_headroom_stops, 0.2f, 3.0f)) : 1.0f;
    float exp_scale = clampf(p.exposure_scale, 0.5f, 8.0f);
    constexpr float kEpsSdr = 1.0f / 64.0f;
    constexpr float kEpsHdr = 1.0f / 64.0f;

    // 1. Skip 12MP CPU LSC (96 MB DRAM traffic) when GPU Stage-3 is active; GPU s3_rcd_wb_lsc applies
    // unclamped bilinear LSC inline, and Pass-1 metering applies LSC inline on its 18k samples.
    std::vector<float> lsc_buf;
    const bool defer_lsc_to_gpu = (p.gpu_post_rcd_fn != nullptr);
    const float* src = defer_lsc_to_gpu ? bayer_01 : apply_unclamped_lsc_if_enabled(bayer_01, p, lsc_buf);

    // Global atmosphere-preserving WB (100% original Tint / Duv preserved; Mired CCT damping)
    const AtmosphereWbResult wb_res = resolve_atmosphere_wb(
        p.as_shot_neutral, p.color_matrix1, p.color_matrix2,
        p.wb_mode, p.scene_bv, p.roi_type == ROI_FACE, p.wb_natural_strength);
    out_gm.awb_cct_k = wb_res.awb_cct_k;
    out_gm.awb_duv = wb_res.awb_duv;
    out_gm.final_cct_k = wb_res.final_cct_k;
    std::memcpy(out_gm.final_wb_neutral, wb_res.final_neutral, sizeof(wb_res.final_neutral));

    // Highlight-safe WB gains normalized by min(wb) (G=1.0 on HP3)
    float wb_r, wb_g, wb_b;
    compute_normalized_wb_gains(wb_res.final_neutral, wb_r, wb_g, wb_b);
    const float inv_wb_r = 1.0f / std::max(wb_r, 1e-4f);
    const float inv_wb_g = 1.0f / std::max(wb_g, 1e-4f);
    const float inv_wb_b = 1.0f / std::max(wb_b, 1e-4f);
    // Stage 1 mfsr_splat_1_5x uses unnormalized 1/as_shot_neutral[c]; Stage 3 uses normalized Atmosphere WB.
    const float wb1_r = 1.0f / std::max(1e-4f, p.as_shot_neutral[0]);
    const float wb1_g = 1.0f / std::max(1e-4f, p.as_shot_neutral[1]);
    const float wb1_b = 1.0f / std::max(1e-4f, p.as_shot_neutral[2]);
    const float mfsr_wb_ratio_r = wb_r / wb1_r;
    const float mfsr_wb_ratio_g = wb_g / wb1_g;
    const float mfsr_wb_ratio_b = wb_b / wb1_b;

    float ccm[9];
    const int ccm_mode_used = build_wb_cam_to_display_p3_matrix(
        p, wb_res.final_neutral, static_cast<double>(wb_res.awb_cct_k), ccm);
    out_gm.ccm_mode_used = ccm_mode_used;
    std::memcpy(out_gm.resolved_p3_matrix, ccm, sizeof(ccm));

    const float inv_wm1 = (W > 1) ? (1.0f / static_cast<float>(W - 1)) : 0.0f;
    const float inv_hm1 = (H > 1) ? (1.0f / static_cast<float>(H - 1)) : 0.0f;
    const bool has_lsc = (p.lsc_map != nullptr && p.lsc_w >= 2 && p.lsc_h >= 2);
    const float hl_pre_thresh = 0.92f * compute_min_lsc_gain(p);

    auto wb_to_p3_luma = [&](int gy, int gx, float rw, float gw, float bw,
                             float& pr, float& pg, float& pb, float& y_p3) {
        if (rw * inv_wb_r >= hl_pre_thresh || gw * inv_wb_g >= hl_pre_thresh || bw * inv_wb_b >= hl_pre_thresh) {
            float lr = 1.0f, lg = 1.0f, lb = 1.0f;
            if (has_lsc) sample_rgb_lsc_gains(p, gy, gx, inv_wm1, inv_hm1, lr, lg, lb);
            reconstruct_highlight_wb(rw, gw, bw, inv_wb_r, inv_wb_g, inv_wb_b,
                                     1.0f / lr, 1.0f / lg, 1.0f / lb);
        }
        pr = std::max(0.0f, ccm[0] * rw + ccm[1] * gw + ccm[2] * bw);
        pg = std::max(0.0f, ccm[3] * rw + ccm[4] * gw + ccm[5] * bw);
        pb = std::max(0.0f, ccm[6] * rw + ccm[7] * gw + ccm[8] * bw);
        y_p3 = 0.2289746f * pr + 0.6917385f * pg + 0.0792869f * pb;
    };

    // 2. Pass 1: Anti-aliased 2x2-subsampled cell analysis + edge-aware base luminance grid
    const int step_y = std::max(1, ch / 64);
    const int step_x = std::max(1, cw / 72);
    const int grid_h = (ch + step_y - 1) / step_y;
    const int grid_w = (cw + step_x - 1) / step_x;
    std::vector<float> base_grid(static_cast<size_t>(grid_h) * grid_w, 0.0f);
    std::vector<float> samples;
    std::vector<float> cell_peaks;
    samples.reserve(static_cast<size_t>(grid_h) * grid_w);
    cell_peaks.reserve(static_cast<size_t>(grid_h) * grid_w);
    const int sub_dy = std::max(1, step_y / 3);
    const int sub_dx = std::max(1, step_x / 3);
    for (int gy_i = 0; gy_i < grid_h; ++gy_i) {
        const int ly0 = std::min(ch - 1, gy_i * step_y);
        for (int gx_i = 0; gx_i < grid_w; ++gx_i) {
            const int lx0 = std::min(cw - 1, gx_i * step_x);
            float y_sum = 0.0f;
            float y_pk = 0.0f;
            for (int sy = 0; sy < 2; ++sy) {
                const int ly = std::min(ch - 1, ly0 + sy * sub_dy);
                for (int sx = 0; sx < 2; ++sx) {
                    const int lx = std::min(cw - 1, lx0 + sx * sub_dx);
                    float rc, gc, bc, pr, pg, pb, yp;
                    malvar_demosaic_pixel(src, W, H, cy0 + ly, cx0 + lx, cfa_id, rc, gc, bc);
                    if (defer_lsc_to_gpu && has_lsc) {
                        float lr = 1.0f, lg = 1.0f, lb = 1.0f;
                        sample_rgb_lsc_gains(p, cy0 + ly, cx0 + lx, inv_wm1, inv_hm1, lr, lg, lb);
                        rc *= lr;
                        gc *= lg;
                        bc *= lb;
                    }
                    wb_to_p3_luma(cy0 + ly, cx0 + lx,
                                  std::max(0.0f, rc) * wb_r,
                                  std::max(0.0f, gc) * wb_g,
                                  std::max(0.0f, bc) * wb_b,
                                  pr, pg, pb, yp);
                    y_sum += yp;
                    if (yp > y_pk) y_pk = yp;
                }
            }
            const float y_avg = 0.25f * y_sum;
            base_grid[static_cast<size_t>(gy_i) * grid_w + gx_i] = y_avg;
            samples.push_back(y_avg);
            cell_peaks.push_back(y_pk);
        }
    }
    std::sort(samples.begin(), samples.end());
    float y_p05 = samples.empty() ? 0.0f
                                  : samples[static_cast<size_t>(samples.size() * 0.005)];
    float y_p10 = samples.empty() ? 0.0f
                                  : samples[static_cast<size_t>(samples.size() * 0.10)];
    float y_p98 = samples.empty() ? 0.0f
                                  : samples[static_cast<size_t>(samples.size() * 0.98)];
    const float black_floor = clampf(y_p05 * 0.55f, 0.0f, 0.008f);
    const float inv_bf = 1.0f / std::max(1e-4f, 1.0f - black_floor);

    auto luminance_to_x = [&](float y_in) -> float {
        float y_clean = std::max(0.0f, (y_in - black_floor) * inv_bf);
        float y_toe = (y_clean * y_clean) / (y_clean + 0.0035f);
        return y_toe * exp_scale;
    };

    // Pass 1a: Uniform Global ROI Exposure Anchoring (zero local masking; preserves natural light ratio)
    if (p.enable_global_roi_exposure && !base_grid.empty()) {
        std::vector<float> pre_x_grid(base_grid.size());
        for (size_t i = 0; i < base_grid.size(); ++i) {
            pre_x_grid[i] = luminance_to_x(base_grid[i]);
        }
        float roi_luma = 0.0f;
        float p99_luma = 0.0f;
        const float delta_ev = compute_global_roi_ev(
            pre_x_grid.data(), grid_w, grid_h,
            p.roi_type, p.roi_rect, p.scene_bv,
            p.global_ev_min, p.global_ev_max, p.roi_target_luma, hdr_on,
            &roi_luma, &p99_luma);
        out_gm.metered_roi_luma = roi_luma;
        out_gm.applied_global_ev = delta_ev;
        exp_scale = clampf(exp_scale * std::exp2(delta_ev), 0.5f, 10.0f);
    }

    // Pass 1b: Adaptive edge-aware local shadow recovery (disabled when local_shadow_lift == 0)
    const float x_p10 = std::max(1e-4f, luminance_to_x(y_p10));
    const float x_p98 = std::max(x_p10, luminance_to_x(y_p98));
    const float dr_stops = std::log2(x_p98 / x_p10);
    const float dr_gate = smoothstep(3.0f, 5.2f, dr_stops);
    const float ettr_gate = smoothstep(1.30f, 2.20f, exp_scale);
    // P2: High-ISO night contrast protection — gently converge local shadow lift to prevent milky blacks
    const float night_iso_damp = (p.iso > 800.0f)
        ? lerpf(1.0f, 0.45f, smoothstep(800.0f, 3200.0f, p.iso))
        : 1.0f;
    const float shadow_lift_strength = clamp01(p.local_shadow_lift) *
                                       std::max(dr_gate, 0.65f * ettr_gate) *
                                       night_iso_damp;
    // Max shadow gain ~ +0.54 EV (1.45x) in deep shadows, 1.0x in midtones/highlights
    const float shadow_lift_max_gain = 1.0f + 0.45f * shadow_lift_strength;

    std::vector<float> base_x_grid;
    if (shadow_lift_strength > 1e-3f && grid_w >= 4 && grid_h >= 4) {
        base_x_grid.resize(static_cast<size_t>(grid_h) * grid_w);
        for (size_t i = 0; i < base_grid.size(); ++i) {
            base_x_grid[i] = std::log2(std::max(1e-4f, luminance_to_x(base_grid[i])));
        }
        // 2-pass separable 5-tap edge-aware bilateral blur in log2-luminance space (sigma_r = 1.6 EV)
        // Smooths intra-region foliage/texture while preventing bright-sky bleed across 3+ EV boundaries.
        std::vector<float> tmp_g(base_x_grid.size());
        static constexpr float kG5[5] = {0.0625f, 0.25f, 0.375f, 0.25f, 0.0625f};
        constexpr float kInv2Sig2 = 0.5f / (1.6f * 1.6f);
        for (int pass = 0; pass < 2; ++pass) {
            for (int y = 0; y < grid_h; ++y) {
                const size_t row = static_cast<size_t>(y) * grid_w;
                for (int x = 0; x < grid_w; ++x) {
                    const float vc = base_x_grid[row + x];
                    float acc = 0.0f, wsum = 0.0f;
                    for (int dx = -2; dx <= 2; ++dx) {
                        const float vn = base_x_grid[row + clamp_i(x + dx, 0, grid_w - 1)];
                        const float d = vn - vc;
                        const float w = kG5[dx + 2] * std::exp(-(d * d) * kInv2Sig2);
                        acc += w * vn;
                        wsum += w;
                    }
                    tmp_g[row + x] = acc / std::max(wsum, 1e-6f);
                }
            }
            for (int y = 0; y < grid_h; ++y) {
                const size_t row = static_cast<size_t>(y) * grid_w;
                for (int x = 0; x < grid_w; ++x) {
                    const float vc = tmp_g[row + x];
                    float acc = 0.0f, wsum = 0.0f;
                    for (int dy = -2; dy <= 2; ++dy) {
                        const float vn = tmp_g[static_cast<size_t>(clamp_i(y + dy, 0, grid_h - 1)) * grid_w + x];
                        const float d = vn - vc;
                        const float w = kG5[dy + 2] * std::exp(-(d * d) * kInv2Sig2);
                        acc += w * vn;
                        wsum += w;
                    }
                    base_x_grid[row + x] = acc / std::max(wsum, 1e-6f);
                }
            }
        }
        for (float& v : base_x_grid) {
            v = std::exp2(v);
        }
    }

    auto sample_local_shadow_gain = [&](int ly, int lx, float x_val) -> float {
        // C1-smooth, strictly monotonic rolloff: at x_val <= 0.0015 or x_val >= 0.60, w_sh == 0.0f
        // exactly (zero discontinuity, strictly decoupled from HDR k_hdr=0.62).
        // For G_max <= 1.45 over [0.12, 0.60], d(x*g(x))/dx >= 0.72 > 0 everywhere.
        if (base_x_grid.empty() || x_val <= 0.0015f || x_val >= 0.60f) return 1.0f;
        const float fu = static_cast<float>(lx) * static_cast<float>(grid_w - 1) / static_cast<float>(std::max(1, cw - 1));
        const float fv = static_cast<float>(ly) * static_cast<float>(grid_h - 1) / static_cast<float>(std::max(1, ch - 1));
        const int gx0 = clamp_i(static_cast<int>(fu), 0, grid_w - 2);
        const int gy0 = clamp_i(static_cast<int>(fv), 0, grid_h - 2);
        const float tx = fu - static_cast<float>(gx0);
        const float ty = fv - static_cast<float>(gy0);
        const float b00 = base_x_grid[static_cast<size_t>(gy0) * grid_w + gx0];
        const float b10 = base_x_grid[static_cast<size_t>(gy0) * grid_w + gx0 + 1];
        const float b01 = base_x_grid[static_cast<size_t>(gy0 + 1) * grid_w + gx0];
        const float b11 = base_x_grid[static_cast<size_t>(gy0 + 1) * grid_w + gx0 + 1];
        const float bx = lerpf(lerpf(b00, b10, tx), lerpf(b01, b11, tx), ty);
        const float w_toe = smoothstep(0.0015f, 0.012f, x_val);
        const float w_base = 1.0f - smoothstep(0.05f, 0.24f, bx);
        const float w_hi = 1.0f - smoothstep(0.12f, 0.60f, x_val);
        const float w_sh = w_toe * w_base * w_hi;
        float g = lerpf(1.0f, shadow_lift_max_gain, w_sh);
        // Subtle Base-Detail micro-contrast preservation inside lifted shadows (prevents flat/milky look)
        if (g > 1.02f) {
            const float detail_ratio = clampf(x_val / std::max(bx, 0.008f), 0.55f, 1.85f);
            const float mc_exp = 0.12f * (g - 1.0f) / 0.45f;
            g *= std::pow(detail_ratio, mc_exp);
        }
        return g;
    };

    float ratio_max = 1.0f;
    if (hdr_on) {
        // Robust 99.5th-percentile highlight ratio (avoids single hot pixel wasting 8-bit Gain Map precision)
        std::vector<float> ratios;
        ratios.reserve(cell_peaks.size());
        for (float yp : cell_peaks) {
            float x = luminance_to_x(yp);
            float ys = hncs_sdr_curve(x);
            float yh = hncs_hdr_curve(x, ys, max_hdr);
            ratios.push_back((yh + kEpsHdr) / (ys + kEpsSdr));
        }
        float p995_ratio = 1.0f;
        if (!ratios.empty()) {
            std::sort(ratios.begin(), ratios.end());
            size_t idx = std::min(ratios.size() - 1, static_cast<size_t>(ratios.size() * 0.995));
            p995_ratio = ratios[idx];
        }
        ratio_max = clampf(p995_ratio, 1.25f, max_hdr);
    }
    const float inv_log2_rmax = hdr_on ? (1.0f / std::max(1e-5f, std::log2(ratio_max))) : 0.0f;

    // 3. Pass 2: 5-thread strip-tiled RCD demosaic + optional 1.5x MFSR + HNCS Display P3 + Gain Map
    const uint8_t* lut = get_p3_srgb_lut();
    const int ow = out_w;
    const int gm_raw_w = dev_w / 2;
    const int gm_raw_h = dev_h / 2;
    const int gm_ow = out_w / 2;
    const int gm_oh = out_h / 2;

    if (hdr_on) {
        out_gm.gainmap_w = gm_ow;
        out_gm.gainmap_h = gm_oh;
        out_gm.ratio_min = 1.0f;
        out_gm.ratio_max = ratio_max;
        out_gm.gamma = 1.0f;
        out_gm.eps_sdr = kEpsSdr;
        out_gm.eps_hdr = kEpsHdr;
        out_gm.headroom_stops = std::log2(ratio_max);
    }

    // Fast Full-GPU Stage-3 path (Adreno 750 OpenCL):
    // When p.pre_demosaiced_rgb_01 is provided (JDD-HP3-v2 NPU direct RGB output), pack
    // WB-scaled FP16 RGBA directly into gargs.rcd_rgb_h4 and skip GPU RCD completely!
    // Otherwise upload linear Bayer -> OpenCL executes full RCD + FCS + Defringe + Develop.
    if (p.gpu_post_rcd_fn != nullptr) {
        std::vector<uint16_t> jdd_rgb_h4;
        Stage3PostRcdGpuArgs gargs;
        if (p.pre_demosaiced_rgb_01 != nullptr) {
            jdd_rgb_h4.resize(static_cast<size_t>(ch) * static_cast<size_t>(cw) * 4);
            auto f32_to_f16 = [](float f) -> uint16_t {
                uint32_t x;
                std::memcpy(&x, &f, sizeof(x));
                uint32_t sign = (x >> 16) & 0x8000u;
                int32_t exp = static_cast<int32_t>((x >> 23) & 0xffu) - 127 + 15;
                uint32_t mant = x & 0x007fffffu;
                if (exp <= 0) return static_cast<uint16_t>(sign);
                if (exp >= 31) return static_cast<uint16_t>(sign | 0x7bffu);
                return static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp) << 10) | (mant >> 13));
            };
            struct LscXTap { int x0; float tx; };
            std::vector<LscXTap> x_lut;
            if (has_lsc) {
                x_lut.resize(static_cast<size_t>(cw));
                const float lsc_wm1 = static_cast<float>(p.lsc_w - 1);
                const int lsc_x_max = p.lsc_w - 2;
                for (int lx = 0; lx < cw; ++lx) {
                    const float fx = static_cast<float>(cx0 + lx) * inv_wm1 * lsc_wm1;
                    const int x0 = clamp_i(static_cast<int>(fx), 0, lsc_x_max);
                    x_lut[lx] = {x0, fx - static_cast<float>(x0)};
                }
            }
            const int n_pack_th = std::min(4, std::max(1, ch / 256));
            auto pack_worker = [&](int t) {
                const int y_beg = (ch * t) / n_pack_th;
                const int y_end = (ch * (t + 1)) / n_pack_th;
                if (has_lsc) {
                    const int lsc_w = p.lsc_w;
                    const float lsc_hm1 = static_cast<float>(p.lsc_h - 1);
                    const int lsc_y_max = p.lsc_h - 2;
                    const size_t lsc_row_stride = static_cast<size_t>(lsc_w) * 4;
                    std::vector<float> row_rgb(static_cast<size_t>(lsc_w) * 3);
                    for (int ly = y_beg; ly < y_end; ++ly) {
                        const float fy = static_cast<float>(cy0 + ly) * inv_hm1 * lsc_hm1;
                        const int y0 = clamp_i(static_cast<int>(fy), 0, lsc_y_max);
                        const float ty = fy - static_cast<float>(y0);
                        const float* lrow0 = p.lsc_map + static_cast<size_t>(y0) * lsc_row_stride;
                        const float* lrow1 = lrow0 + lsc_row_stride;
                        for (int k = 0; k < lsc_w; ++k) {
                            const int si = k * 4;
                            const int di = k * 3;
                            const float r  = lrow0[si + 0] + (lrow1[si + 0] - lrow0[si + 0]) * ty;
                            const float g1 = lrow0[si + 1] + (lrow1[si + 1] - lrow0[si + 1]) * ty;
                            const float g2 = lrow0[si + 2] + (lrow1[si + 2] - lrow0[si + 2]) * ty;
                            const float b  = lrow0[si + 3] + (lrow1[si + 3] - lrow0[si + 3]) * ty;
                            row_rgb[di + 0] = r;
                            row_rgb[di + 1] = 0.5f * (g1 + g2);
                            row_rgb[di + 2] = b;
                        }
                        const float* srow = p.pre_demosaiced_rgb_01 + (static_cast<size_t>(cy0 + ly) * W + cx0) * 3;
                        uint16_t* drow = jdd_rgb_h4.data() + static_cast<size_t>(ly) * cw * 4;
                        for (int lx = 0; lx < cw; ++lx) {
                            const LscXTap xt = x_lut[lx];
                            const float* p0 = row_rgb.data() + static_cast<size_t>(xt.x0) * 3;
                            const float lr = std::max(0.25f, p0[0] + (p0[3] - p0[0]) * xt.tx);
                            const float lg = std::max(0.25f, p0[1] + (p0[4] - p0[1]) * xt.tx);
                            const float lb = std::max(0.25f, p0[2] + (p0[5] - p0[2]) * xt.tx);
                            const float rw = std::max(0.0f, srow[lx * 3]     * lr * wb_r);
                            const float gw = std::max(0.0f, srow[lx * 3 + 1] * lg * wb_g);
                            const float bw = std::max(0.0f, srow[lx * 3 + 2] * lb * wb_b);
                            drow[lx * 4]     = f32_to_f16(rw);
                            drow[lx * 4 + 1] = f32_to_f16(gw);
                            drow[lx * 4 + 2] = f32_to_f16(bw);
                            drow[lx * 4 + 3] = 0;
                        }
                    }
                } else {
                    for (int ly = y_beg; ly < y_end; ++ly) {
                        const float* srow = p.pre_demosaiced_rgb_01 + (static_cast<size_t>(cy0 + ly) * W + cx0) * 3;
                        uint16_t* drow = jdd_rgb_h4.data() + static_cast<size_t>(ly) * cw * 4;
                        for (int lx = 0; lx < cw; ++lx) {
                            const float rw = std::max(0.0f, srow[lx * 3]     * wb_r);
                            const float gw = std::max(0.0f, srow[lx * 3 + 1] * wb_g);
                            const float bw = std::max(0.0f, srow[lx * 3 + 2] * wb_b);
                            drow[lx * 4]     = f32_to_f16(rw);
                            drow[lx * 4 + 1] = f32_to_f16(gw);
                            drow[lx * 4 + 2] = f32_to_f16(bw);
                            drow[lx * 4 + 3] = 0;
                        }
                    }
                }
            };
            if (n_pack_th <= 1) {
                pack_worker(0);
            } else {
                std::vector<std::thread> ths;
                ths.reserve(n_pack_th);
                for (int t = 0; t < n_pack_th; ++t) ths.emplace_back(pack_worker, t);
                for (auto& th : ths) th.join();
            }
            gargs.bayer_01 = nullptr;
            gargs.rcd_rgb_h4 = jdd_rgb_h4.data();
        } else {
            gargs.bayer_01 = src;
            gargs.rcd_rgb_h4 = nullptr;
        }
        gargs.W = W; gargs.H = H; gargs.cfa_id = cfa_id;
        gargs.cx0 = cx0; gargs.cy0 = cy0; gargs.cw = cw; gargs.ch = ch;
        gargs.wb_r = wb_r; gargs.wb_g = wb_g; gargs.wb_b = wb_b;
        gargs.fcs_strength = p.fcs_strength;
        gargs.fcs_sigma_uv = p.fcs_sigma_uv;
        gargs.defringe_strength = p.defringe_strength;
        gargs.dev_w = dev_w; gargs.dev_h = dev_h;
        gargs.out_w = out_w; gargs.out_h = out_h; gargs.rot = rot;
        gargs.use_mfsr_1_5x = use_mfsr_1_5x;
        gargs.mfsr_cx0 = mfsr_cx0; gargs.mfsr_cy0 = mfsr_cy0;
        gargs.mfsr_w = p.mfsr_w; gargs.mfsr_h = p.mfsr_h;
        gargs.lsc_map = p.lsc_map; gargs.lsc_w = p.lsc_w; gargs.lsc_h = p.lsc_h;
        gargs.inv_wb_r = inv_wb_r; gargs.inv_wb_g = inv_wb_g; gargs.inv_wb_b = inv_wb_b;
        gargs.hl_pre_thresh = hl_pre_thresh;
        gargs.mfsr_wb_ratio_r = mfsr_wb_ratio_r;
        gargs.mfsr_wb_ratio_g = mfsr_wb_ratio_g;
        gargs.mfsr_wb_ratio_b = mfsr_wb_ratio_b;
        gargs.ccm9 = ccm;
        gargs.black_floor = black_floor; gargs.inv_bf = inv_bf; gargs.exp_scale = exp_scale;
        gargs.base_x_grid = base_x_grid.empty() ? nullptr : base_x_grid.data();
        gargs.grid_w = base_x_grid.empty() ? 0 : grid_w;
        gargs.grid_h = base_x_grid.empty() ? 0 : grid_h;
        gargs.shadow_lift_max_gain = shadow_lift_max_gain;
        gargs.sat_boost_scale = p.sat_boost_scale;
        gargs.vibrance = p.vibrance;
        gargs.hdr_on = hdr_on;
        gargs.yuv420_out = p.yuv420_out && ((out_w & 3) == 0) && ((out_h & 3) == 0);
        gargs.ldc_enable = p.ldc_enable;
        std::memcpy(gargs.ldc_params, p.ldc_params, sizeof(gargs.ldc_params));
        gargs.max_hdr = max_hdr;
        gargs.inv_log2_rmax = inv_log2_rmax;
        gargs.out_rgba8 = out_rgba8;
        gargs.out_gainmap_r8 = out_gainmap_r8;

        if (p.gpu_post_rcd_fn(gargs, p.gpu_post_rcd_ctx)) {
            out_gm.yuv420_used = gargs.yuv420_out;
            if (hdr_on && gargs.yuv420_out) {
                out_gm.gainmap_w = out_w / 4;
                out_gm.gainmap_h = out_h / 4;
            }
            return true;
        }
        // Fallback to CPU if GPU path failed (requires CPU MFSR buffers if use_mfsr_1_5x)
        if (use_mfsr_1_5x && (!p.mfsr_detail_y_q14 || !p.mfsr_gate_u8)) {
            return false;
        }
        if (defer_lsc_to_gpu) {
            src = apply_unclamped_lsc_if_enabled(bayer_01, p, lsc_buf);
        }
    }

    auto eval_wb_pixel = [&](int ly_crop, int lx_crop,
                             float rw, float gw, float bw,
                             float& out_gnorm) -> uint32_t {
        float pr, pg, pb, yp;
        wb_to_p3_luma(cy0 + ly_crop, cx0 + lx_crop, rw, gw, bw, pr, pg, pb, yp);

        const float xv_raw = luminance_to_x(yp);
        const float sh_gain = sample_local_shadow_gain(ly_crop, lx_crop, xv_raw);
        const float xv = xv_raw * sh_gain;
        const float y_sdr = hncs_sdr_curve(xv);
        const float gain = (yp > 1e-6f) ? (y_sdr / yp) : 0.0f;

        // Hybrid 70% luminance-preserving + 30% per-channel filmic contrast
        const float r_lum = pr * gain;
        const float g_lum = pg * gain;
        const float b_lum = pb * gain;
        const float r_ch = hncs_sdr_curve(luminance_to_x(pr) * sh_gain);
        const float g_ch = hncs_sdr_curve(luminance_to_x(pg) * sh_gain);
        const float b_ch = hncs_sdr_curve(luminance_to_x(pb) * sh_gain);

        float r = lerpf(r_lum, r_ch, 0.30f);
        float g = lerpf(g_lum, g_ch, 0.30f);
        float b = lerpf(b_lum, b_ch, 0.30f);

        // Subtle organic foliage separation (strict g > 1.06*r guard so pale yellow wood never shifts green)
        const float sat_scale = clampf(p.sat_boost_scale, 0.0f, 1.5f);
        if (sat_scale > 1e-3f && g > r * 1.06f && g > b && r > b) {
            const float fol_scale = std::min(1.0f, sat_scale);
            float sat_g = (g - b) / std::max(1e-4f, g);
            float w = smoothstep(0.10f, 0.35f, sat_g) * smoothstep(0.04f, 0.16f, y_sdr) *
                      (1.0f - smoothstep(0.70f, 0.95f, y_sdr)) * fol_scale;
            float delta = g - b;
            r = std::max(0.0f, r - 0.035f * w * delta);
            b = std::max(0.0f, b + 0.015f * w * delta);
        }

        // Natural midtone saturation + adaptive vibrance with gentle skin-tone restraint
        if (sat_scale > 1e-3f) {
            const float y_cur = 0.2289746f * r + 0.6917385f * g + 0.0792869f * b;
            const float mx = std::max(r, std::max(g, b));
            const float mn = std::min(r, std::min(g, b));
            const float chroma = (mx > 1e-4f) ? ((mx - mn) / mx) : 0.0f;
            const float tone_gate = smoothstep(0.03f, 0.14f, y_cur) * (1.0f - smoothstep(0.76f, 0.96f, y_cur));
            float sat_boost = (0.14f + 0.14f * (1.0f - smoothstep(0.45f, 0.88f, chroma))) * tone_gate * sat_scale;
            if (r > g && g > b && chroma < 0.55f) {
                float hue_rg = (r - g) / std::max(1e-4f, r - b);
                if (hue_rg >= 0.25f && hue_rg <= 0.55f) {
                    sat_boost *= 0.78f;  // Protect skin tones from turning orange
                }
            }
            if (sat_boost > 0.0f) {
                const float s = 1.0f + sat_boost;
                r = std::max(0.0f, y_cur + (r - y_cur) * s);
                g = std::max(0.0f, y_cur + (g - y_cur) * s);
                b = std::max(0.0f, y_cur + (b - y_cur) * s);
            }
        }

        // Global hue-preserving, gamut-safe Natural Vibrance ([0.0, 1.0]):
        // Boosts muted/flat colors more than already-vivid colors, protects skin tones,
        // and clamps scalar s_safe so ALL 3 channels stay inside [0, 1] with ZERO hue shift.
        const float vib_user = clampf(p.vibrance, 0.0f, 1.0f);
        if (vib_user > 1e-3f) {
            const float yv = 0.2289746f * r + 0.6917385f * g + 0.0792869f * b;
            const float mxv = std::max(r, std::max(g, b));
            const float mnv = std::min(r, std::min(g, b));
            const float chv = (mxv > 1e-4f) ? ((mxv - mnv) / mxv) : 0.0f;
            const float muted_w = 1.0f - smoothstep(0.15f, 0.85f, chv);
            const float tone_w = smoothstep(0.02f, 0.12f, yv) * (1.0f - smoothstep(0.75f, 0.96f, yv));
            float skin_guard = 1.0f;
            if (r > g && g > b && chv < 0.58f) {
                const float hue_rg = (r - g) / std::max(1e-4f, r - b);
                if (hue_rg >= 0.22f && hue_rg <= 0.58f) skin_guard = 0.55f;
            }
            float s_max = 1.0f + vib_user * 0.65f * (0.35f + 0.65f * muted_w) * tone_w * skin_guard;
            if (r < yv - 1e-5f) s_max = std::min(s_max, yv / (yv - r));
            else if (r > yv + 1e-5f) s_max = std::min(s_max, (1.0f - yv) / (r - yv));
            if (g < yv - 1e-5f) s_max = std::min(s_max, yv / (yv - g));
            else if (g > yv + 1e-5f) s_max = std::min(s_max, (1.0f - yv) / (g - yv));
            if (b < yv - 1e-5f) s_max = std::min(s_max, yv / (yv - b));
            else if (b > yv + 1e-5f) s_max = std::min(s_max, (1.0f - yv) / (b - yv));
            const float s_safe = std::max(1.0f, s_max);
            r = yv + (r - yv) * s_safe;
            g = yv + (g - yv) * s_safe;
            b = yv + (b - yv) * s_safe;
        }

        // Restrained yellow-wood purity (removes subtle greenish tint in pale-to-mid yellow wood grain)
        if (r > b && g > b) {
            const float yw = 0.2289746f * r + 0.6917385f * g + 0.0792869f * b;
            const float mxw = std::max(r, g);
            const float chw = (mxw > 1e-4f) ? ((mxw - b) / mxw) : 0.0f;
            const float gr_ratio = g / std::max(r, 1e-4f);
            // Narrow band centered on pale/warm yellow (g/r in 0.88..1.08), untouched on green leaves & skin
            const float w_hue = smoothstep(0.86f, 0.94f, gr_ratio) * (1.0f - smoothstep(1.02f, 1.10f, gr_ratio));
            const float w_ch = smoothstep(0.06f, 0.16f, chw) * (1.0f - smoothstep(0.45f, 0.65f, chw));
            const float w_tone = smoothstep(0.06f, 0.16f, yw) * (1.0f - smoothstep(0.80f, 0.96f, yw));
            const float w_wood = w_hue * w_ch * w_tone;
            if (w_wood > 1e-4f) {
                const float y_chroma = std::min(r, g) - b;
                g = std::max(b, g - 0.022f * w_wood * y_chroma);
            }
        }

        // Restrained light cyan-blue clarity + targeted aqua hue rotation (blue-cyan -> turquoise/green-cyan)
        if (b > r && g > r) {
            const float yc = 0.2289746f * r + 0.6917385f * g + 0.0792869f * b;
            const float mxc = std::max(g, b);
            const float chc = (mxc > 1e-4f) ? ((mxc - r) / mxc) : 0.0f;
            const float cb_bal = std::min(g - r, b - r) / std::max(mxc - r, 1e-4f);
            const float w_cyan = smoothstep(0.08f, 0.22f, chc) * (1.0f - smoothstep(0.75f, 0.95f, chc))
                               * smoothstep(0.12f, 0.45f, cb_bal)
                               * smoothstep(0.10f, 0.24f, yc) * (1.0f - smoothstep(0.80f, 0.96f, yc));
            if (w_cyan > 1e-4f) {
                // Calibrated aqua hue shift (0.30 -> +0.084 G / -0.114 B, Color Science v4.0)
                const float bg_ratio = b / std::max(g, 1e-4f);
                const float w_aqua = w_cyan * smoothstep(0.80f, 1.02f, bg_ratio);
                if (w_aqua > 1e-4f) {
                    const float span = b - r;
                    g = std::min(1.0f, g + 0.084f * w_aqua * span);
                    b = std::max(r, b - 0.114f * w_aqua * span);
                }
                const float mxc2 = std::max(g, b);
                const float lift = 1.0f + (0.045f + 0.035f * vib_user) * w_cyan;
                const float safe_lift = std::min(lift, 1.0f / std::max(mxc2, 1e-4f));
                r *= safe_lift;
                g *= safe_lift;
                b *= safe_lift;
            }
        }

        // Gentle highlight desaturation (preserves warm wood, skin tones, and highlights)
        if (y_sdr > 0.82f) {
            float desat = 0.18f * smoothstep(0.82f, 0.99f, y_sdr);
            r = lerpf(r, y_sdr, desat);
            g = lerpf(g, y_sdr, desat);
            b = lerpf(b, y_sdr, desat);
        }

        if (hdr_on && xv > 0.58f) {
            const float y_hdr = hncs_hdr_curve(xv, y_sdr, max_hdr);
            const float ratio = (y_hdr + kEpsHdr) / (y_sdr + kEpsSdr);
            out_gnorm = (ratio > 1.0f) ? clamp01(std::log2(ratio) * inv_log2_rmax) : 0.0f;
        } else {
            out_gnorm = 0.0f;
        }

        uint32_t sr = lut[static_cast<int>(clamp01(r) * 4095.0f + 0.5f)];
        uint32_t sg = lut[static_cast<int>(clamp01(g) * 4095.0f + 0.5f)];
        uint32_t sb = lut[static_cast<int>(clamp01(b) * 4095.0f + 0.5f)];
        return sr | (sg << 8) | (sb << 16) | 0xFF000000u;
    };

    const bool cpu_convert_to_yuv420 = p.yuv420_out && ((out_w & 3) == 0) && ((out_h & 3) == 0);
    std::vector<uint8_t> tmp_rgba;
    std::vector<uint8_t> tmp_gm;
    uint8_t* rgba_work = out_rgba8;
    uint8_t* gm_work = out_gainmap_r8;
    if (cpu_convert_to_yuv420) {
        tmp_rgba.resize(static_cast<size_t>(out_w) * static_cast<size_t>(out_h) * 4);
        rgba_work = tmp_rgba.data();
        if (hdr_on && out_gainmap_r8) {
            tmp_gm.resize(static_cast<size_t>(gm_ow) * static_cast<size_t>(gm_oh));
            gm_work = tmp_gm.data();
        }
    }

    auto* dst_u32 = reinterpret_cast<uint32_t*>(rgba_work);
    // Precompute 1.5x -> 1x X coordinate lookup table once (eliminates 27M std::floor/shot)
    std::vector<int> x1_lut;
    if (use_mfsr_1_5x) {
        x1_lut.resize(static_cast<size_t>(dev_w));
        const float inv_sx_lut = static_cast<float>(cw) / static_cast<float>(dev_w);
        for (int ox = 0; ox < dev_w; ++ox) {
            x1_lut[ox] = clamp_i(static_cast<int>(std::floor((ox + 0.5f) * inv_sx_lut)), 0, cw - 1);
        }
    }
    // Align thread bands to even rows so 2x2 gainmap blocks never straddle threads;
    // use 5 nice(+2) threads (matches SM8650 5x A720, keeping X4 prime core free for UI/Camera2).
    const int n_half_rows = dev_h / 2;
    const int n_threads = std::min<int>(5, std::max<int>(1, n_half_rows / 128));

    auto run_band = [&](int hy_start, int hy_end) {
        set_bg_thread_priority();
        const int y_start = hy_start * 2;
        const int y_end = (hy_end == n_half_rows) ? dev_h : (hy_end * 2);

        auto write_chunk_rotated = [&](int oy_blk, int ochunk_h,
                                       const float* rgb_ptr, int src_w, bool map_to_1x) {
            const float inv_s_y = map_to_1x ? (static_cast<float>(ch) / static_cast<float>(dev_h)) : 1.0f;
            const int* x1_ptr = map_to_1x ? x1_lut.data() : nullptr;
            if (rot == 90 || rot == 270) {
                uint32_t blk[32][32];
                float gblk[32][32];
                for (int r0 = 0; r0 < ochunk_h; r0 += 32) {
                    const int bh = std::min(32, ochunk_h - r0);
                    const int by = oy_blk + r0;
                    for (int bx = 0; bx < dev_w; bx += 32) {
                        const int bw = std::min(32, dev_w - bx);
                        for (int ly = 0; ly < bh; ++ly) {
                            const float* srow = rgb_ptr + static_cast<size_t>(r0 + ly) * src_w * 3;
                            const int ly1 = map_to_1x
                                ? clamp_i(static_cast<int>(std::floor((by + ly + 0.5f) * inv_s_y)), 0, ch - 1)
                                : (by + ly);
                            for (int lx = 0; lx < bw; ++lx) {
                                const int lx1 = x1_ptr ? x1_ptr[bx + lx] : (bx + lx);
                                const size_t si = static_cast<size_t>(bx + lx) * 3;
                                blk[ly][lx] = eval_wb_pixel(ly1, lx1,
                                                            srow[si], srow[si + 1], srow[si + 2],
                                                            gblk[ly][lx]);
                            }
                        }
                        if (rot == 90) {
                            for (int lx = 0; lx < bw; ++lx) {
                                uint32_t* drow = dst_u32 + static_cast<size_t>(bx + lx) * ow;
                                for (int ly = bh - 1; ly >= 0; --ly) {
                                    drow[dev_h - 1 - (by + ly)] = blk[ly][lx];
                                }
                            }
                            if (hdr_on) {
                                const int gh = bh / 2;
                                const int gw = bw / 2;
                                for (int lx = 0; lx < gw; ++lx) {
                                    uint8_t* grow = gm_work + static_cast<size_t>((bx / 2) + lx) * gm_ow;
                                    for (int ly = gh - 1; ly >= 0; --ly) {
                                        float gavg = 0.25f * (gblk[ly * 2][lx * 2] + gblk[ly * 2][lx * 2 + 1] +
                                                              gblk[ly * 2 + 1][lx * 2] + gblk[ly * 2 + 1][lx * 2 + 1]);
                                        grow[gm_raw_h - 1 - ((by / 2) + ly)] =
                                            static_cast<uint8_t>(clamp_i(static_cast<int>(std::llround(gavg * 255.0f)), 0, 255));
                                    }
                                }
                            }
                        } else {
                            for (int lx = 0; lx < bw; ++lx) {
                                uint32_t* drow = dst_u32 + static_cast<size_t>(dev_w - 1 - (bx + lx)) * ow;
                                for (int ly = 0; ly < bh; ++ly) {
                                    drow[by + ly] = blk[ly][lx];
                                }
                            }
                            if (hdr_on) {
                                const int gh = bh / 2;
                                const int gw = bw / 2;
                                for (int lx = 0; lx < gw; ++lx) {
                                    uint8_t* grow = gm_work + static_cast<size_t>(gm_raw_w - 1 - ((bx / 2) + lx)) * gm_ow;
                                    for (int ly = gh - 1; ly >= 0; --ly) {
                                        float gavg = 0.25f * (gblk[ly * 2][lx * 2] + gblk[ly * 2][lx * 2 + 1] +
                                                              gblk[ly * 2 + 1][lx * 2] + gblk[ly * 2 + 1][lx * 2 + 1]);
                                        grow[(by / 2) + ly] =
                                            static_cast<uint8_t>(clamp_i(static_cast<int>(std::llround(gavg * 255.0f)), 0, 255));
                                    }
                                }
                            }
                        }
                    }
                }
            } else if (rot == 180) {
                std::vector<float> gr0(dev_w), gr1(dev_w);
                for (int r = 0; r + 1 < ochunk_h; r += 2) {
                    const int y = oy_blk + r;
                    const int y1_0 = map_to_1x ? clamp_i(static_cast<int>(std::floor((y + 0.5f) * inv_s_y)), 0, ch - 1) : y;
                    const int y1_1 = map_to_1x ? clamp_i(static_cast<int>(std::floor((y + 1.5f) * inv_s_y)), 0, ch - 1) : (y + 1);
                    const float* s0 = rgb_ptr + static_cast<size_t>(r) * src_w * 3;
                    const float* s1 = rgb_ptr + static_cast<size_t>(r + 1) * src_w * 3;
                    uint32_t* d0 = dst_u32 + static_cast<size_t>(dev_h - 1 - y) * ow;
                    uint32_t* d1 = dst_u32 + static_cast<size_t>(dev_h - 2 - y) * ow;
                    for (int x = 0; x < dev_w; ++x) {
                        const int x1 = x1_ptr ? x1_ptr[x] : x;
                        const size_t si = static_cast<size_t>(x) * 3;
                        d0[dev_w - 1 - x] = eval_wb_pixel(y1_0, x1, s0[si], s0[si + 1], s0[si + 2], gr0[x]);
                        d1[dev_w - 1 - x] = eval_wb_pixel(y1_1, x1, s1[si], s1[si + 1], s1[si + 2], gr1[x]);
                    }
                    if (hdr_on) {
                        uint8_t* grow = gm_work + static_cast<size_t>(gm_raw_h - 1 - (y / 2)) * gm_ow;
                        for (int x = 0; x < gm_raw_w; ++x) {
                            float gavg = 0.25f * (gr0[x * 2] + gr0[x * 2 + 1] + gr1[x * 2] + gr1[x * 2 + 1]);
                            grow[gm_raw_w - 1 - x] =
                                static_cast<uint8_t>(clamp_i(static_cast<int>(std::llround(gavg * 255.0f)), 0, 255));
                        }
                    }
                }
            } else {
                std::vector<float> gr0(dev_w), gr1(dev_w);
                for (int r = 0; r + 1 < ochunk_h; r += 2) {
                    const int y = oy_blk + r;
                    const int y1_0 = map_to_1x ? clamp_i(static_cast<int>(std::floor((y + 0.5f) * inv_s_y)), 0, ch - 1) : y;
                    const int y1_1 = map_to_1x ? clamp_i(static_cast<int>(std::floor((y + 1.5f) * inv_s_y)), 0, ch - 1) : (y + 1);
                    const float* s0 = rgb_ptr + static_cast<size_t>(r) * src_w * 3;
                    const float* s1 = rgb_ptr + static_cast<size_t>(r + 1) * src_w * 3;
                    uint32_t* d0 = dst_u32 + static_cast<size_t>(y) * ow;
                    uint32_t* d1 = dst_u32 + static_cast<size_t>(y + 1) * ow;
                    for (int x = 0; x < dev_w; ++x) {
                        const int x1 = x1_ptr ? x1_ptr[x] : x;
                        const size_t si = static_cast<size_t>(x) * 3;
                        d0[x] = eval_wb_pixel(y1_0, x1, s0[si], s0[si + 1], s0[si + 2], gr0[x]);
                        d1[x] = eval_wb_pixel(y1_1, x1, s1[si], s1[si + 1], s1[si + 2], gr1[x]);
                    }
                    if (hdr_on) {
                        uint8_t* grow = gm_work + static_cast<size_t>(y / 2) * gm_ow;
                        for (int x = 0; x < gm_raw_w; ++x) {
                            float gavg = 0.25f * (gr0[x * 2] + gr0[x * 2 + 1] + gr1[x * 2] + gr1[x * 2 + 1]);
                            grow[x] =
                                static_cast<uint8_t>(clamp_i(static_cast<int>(std::llround(gavg * 255.0f)), 0, 255));
                        }
                    }
                }
            }
        };

        if (!use_mfsr_1_5x) {
            if (p.ldc_enable && p.pre_demosaiced_rgb_01 != nullptr) {
                // CPU fallback Full Rational LDC bilinear sample directly from pre_demosaiced_rgb_01
                const float lfx = p.ldc_params[0], lfy = p.ldc_params[1];
                const float lcx = p.ldc_params[2], lcy = p.ldc_params[3];
                const float k1 = p.ldc_params[4], k2 = p.ldc_params[5], k3 = p.ldc_params[6];
                const float k4 = p.ldc_params[7], k5 = p.ldc_params[8], k6 = p.ldc_params[9];
                const float s_ldc = p.ldc_params[10];
                constexpr int kChunkRows = 64;
                std::vector<float> chunk_rgb(static_cast<size_t>(kChunkRows) * cw * 3);
                for (int cy_blk = y_start; cy_blk < y_end; cy_blk += kChunkRows) {
                    const int cy_blk_end = std::min(y_end, cy_blk + kChunkRows);
                    const int chunk_h = cy_blk_end - cy_blk;
                    for (int ly = 0; ly < chunk_h; ++ly) {
                        const float uy = static_cast<float>(cy0 + cy_blk + ly);
                        const float yn = (uy - lcy) / (s_ldc * lfy);
                        const float yn2 = yn * yn;
                        float* drow = chunk_rgb.data() + static_cast<size_t>(ly) * cw * 3;
                        for (int lx = 0; lx < cw; ++lx) {
                            const float ux = static_cast<float>(cx0 + lx);
                            const float xn = (ux - lcx) / (s_ldc * lfx);
                            const float r2 = xn * xn + yn2;
                            const float r4 = r2 * r2;
                            const float r6 = r4 * r2;
                            const float num = 1.0f + k1 * r2 + k2 * r4 + k3 * r6;
                            const float den = std::max(0.1f, 1.0f + k4 * r2 + k5 * r4 + k6 * r6);
                            const float rad = num / den;
                            const float sx = clampf(lcx + lfx * xn * rad, 0.0f, static_cast<float>(W - 1));
                            const float sy = clampf(lcy + lfy * yn * rad, 0.0f, static_cast<float>(H - 1));
                            const int x0 = clamp_i(static_cast<int>(sx), 0, W - 2);
                            const int y0 = clamp_i(static_cast<int>(sy), 0, H - 2);
                            const float tx = sx - static_cast<float>(x0);
                            const float ty = sy - static_cast<float>(y0);
                            const float* p00 = p.pre_demosaiced_rgb_01 + (static_cast<size_t>(y0) * W + x0) * 3;
                            const float* p10 = p00 + 3;
                            const float* p01 = p00 + static_cast<size_t>(W) * 3;
                            const float* p11 = p01 + 3;
                            float sr = lerpf(lerpf(p00[0], p10[0], tx), lerpf(p01[0], p11[0], tx), ty);
                            float sg = lerpf(lerpf(p00[1], p10[1], tx), lerpf(p01[1], p11[1], tx), ty);
                            float sb = lerpf(lerpf(p00[2], p10[2], tx), lerpf(p01[2], p11[2], tx), ty);
                            if (has_lsc) {
                                float lr = 1.0f, lg = 1.0f, lb = 1.0f;
                                sample_rgb_lsc_gains(p, y0, x0, inv_wm1, inv_hm1, lr, lg, lb);
                                sr *= lr; sg *= lg; sb *= lb;
                            }
                            drow[lx * 3]     = std::max(0.0f, sr * wb_r);
                            drow[lx * 3 + 1] = std::max(0.0f, sg * wb_g);
                            drow[lx * 3 + 2] = std::max(0.0f, sb * wb_b);
                        }
                    }
                    write_chunk_rotated(cy_blk, chunk_h, chunk_rgb.data(), cw, false);
                }
                return;
            }
            constexpr int kChunkRows = 64;  // even & multiple of 32
            std::vector<float> chunk_rgb(static_cast<size_t>(kChunkRows) * cw * 3);
            for (int cy_blk = y_start; cy_blk < y_end; cy_blk += kChunkRows) {
                const int cy_blk_end = std::min(y_end, cy_blk + kChunkRows);
                const int chunk_h = cy_blk_end - cy_blk;
                if (p.pre_demosaiced_rgb_01 != nullptr) {
                    for (int ly = 0; ly < chunk_h; ++ly) {
                        const int gy = cy0 + cy_blk + ly;
                        const float* srow = p.pre_demosaiced_rgb_01 + (static_cast<size_t>(gy) * W + cx0) * 3;
                        float* drow = chunk_rgb.data() + static_cast<size_t>(ly) * cw * 3;
                        if (has_lsc) {
                            for (int lx = 0; lx < cw; ++lx) {
                                float lr = 1.0f, lg = 1.0f, lb = 1.0f;
                                sample_rgb_lsc_gains(p, gy, cx0 + lx, inv_wm1, inv_hm1, lr, lg, lb);
                                drow[lx * 3]     = std::max(0.0f, srow[lx * 3]     * lr * wb_r);
                                drow[lx * 3 + 1] = std::max(0.0f, srow[lx * 3 + 1] * lg * wb_g);
                                drow[lx * 3 + 2] = std::max(0.0f, srow[lx * 3 + 2] * lb * wb_b);
                            }
                        } else {
                            for (int lx = 0; lx < cw; ++lx) {
                                drow[lx * 3]     = std::max(0.0f, srow[lx * 3]     * wb_r);
                                drow[lx * 3 + 1] = std::max(0.0f, srow[lx * 3 + 1] * wb_g);
                                drow[lx * 3 + 2] = std::max(0.0f, srow[lx * 3 + 2] * wb_b);
                            }
                        }
                    }
                } else {
                    rcd_demosaic_wb_band(src, W, H, cfa_id, wb_r, wb_g, wb_b,
                                         cy0 + cy_blk, cy0 + cy_blk_end, cx0, cx0 + cw,
                                         chunk_rgb.data(),
                                         p.fcs_strength, p.fcs_sigma_uv, p.defringe_strength);
                }
                write_chunk_rotated(cy_blk, chunk_h, chunk_rgb.data(), cw, false);
            }
            return;
        }

        // 1.5x MFSR strip-tiled SEPARABLE Catmull-Rom upsampling + SEPARABLE 5-tap Gaussian + NEON
        constexpr int kOutChunk = 192; // even & multiple of 32 (halves redundant RCD border overlap)
        const float inv_s = static_cast<float>(cw) / static_cast<float>(dev_w);
        const float inv_sy = static_cast<float>(ch) / static_cast<float>(dev_h);
        auto catmull_weights = [](float t, float w[4]) {
            const float t2 = t * t;
            const float t3 = t2 * t;
            w[0] = -0.5f * t + t2 - 0.5f * t3;
            w[1] = 1.0f - 2.5f * t2 + 1.5f * t3;
            w[2] = 0.5f * t + 2.0f * t2 - 1.5f * t3;
            w[3] = -0.5f * t2 + 0.5f * t3;
        };

        // Precompute horizontal Catmull-Rom tap indices & weights once per band
        struct HorizTap { int s0, s1, s2, s3; float w0, w1, w2, w3; };
        std::vector<HorizTap> h_taps(static_cast<size_t>(dev_w));
        for (int ox = 0; ox < dev_w; ++ox) {
            const float fx = (ox + 0.5f) * inv_s - 0.5f;
            const int ix = static_cast<int>(std::floor(fx));
            float wx[4];
            catmull_weights(fx - static_cast<float>(ix), wx);
            h_taps[ox] = {
                clamp_i(ix - 1, 0, cw - 1) * 3,
                clamp_i(ix + 0, 0, cw - 1) * 3,
                clamp_i(ix + 1, 0, cw - 1) * 3,
                clamp_i(ix + 2, 0, cw - 1) * 3,
                wx[0], wx[1], wx[2], wx[3]
            };
        }

        std::vector<float> src_pad_rgb;
        std::vector<float> horiz_rgb;
        std::vector<float> up_pad_rgb;
        std::vector<float> up_pad_y;
        std::vector<float> y_blur_h;
        std::vector<float> out_chunk_rgb;

        for (int oy_blk = y_start; oy_blk < y_end; oy_blk += kOutChunk) {
            const int oy_end = std::min(y_end, oy_blk + kOutChunk);
            const int ochunk_h = oy_end - oy_blk;
            const int oy_pad0 = std::max(0, oy_blk - 2);
            const int oy_pad1 = std::min(dev_h, oy_end + 2);
            const int opad_h = oy_pad1 - oy_pad0;

            const int sy_min = clamp_i(static_cast<int>(std::floor((oy_pad0 + 0.5f) * inv_sy - 0.5f)) - 1, 0, ch - 1);
            const int sy_max = clamp_i(static_cast<int>(std::floor((oy_pad1 - 0.5f) * inv_sy - 0.5f)) + 2, 0, ch - 1);
            const int sp_h = sy_max - sy_min + 1;
            src_pad_rgb.resize(static_cast<size_t>(sp_h) * cw * 3);
            rcd_demosaic_wb_band(src, W, H, cfa_id, wb_r, wb_g, wb_b,
                                 cy0 + sy_min, cy0 + sy_max + 1, cx0, cx0 + cw,
                                 src_pad_rgb.data(),
                                 p.fcs_strength, p.fcs_sigma_uv, p.defringe_strength);

            // Step A: Separable horizontal 4-tap Catmull-Rom (sp_h rows -> dev_w cols)
            horiz_rgb.resize(static_cast<size_t>(sp_h) * dev_w * 3);
            for (int sr = 0; sr < sp_h; ++sr) {
                const float* srow = src_pad_rgb.data() + static_cast<size_t>(sr) * cw * 3;
                float* drow = horiz_rgb.data() + static_cast<size_t>(sr) * dev_w * 3;
                for (int ox = 0; ox < dev_w; ++ox) {
                    const HorizTap& ht = h_taps[ox];
                    const float* p0 = srow + ht.s0;
                    const float* p1 = srow + ht.s1;
                    const float* p2 = srow + ht.s2;
                    const float* p3 = srow + ht.s3;
                    float* o = drow + static_cast<size_t>(ox) * 3;
                    o[0] = ht.w0 * p0[0] + ht.w1 * p1[0] + ht.w2 * p2[0] + ht.w3 * p3[0];
                    o[1] = ht.w0 * p0[1] + ht.w1 * p1[1] + ht.w2 * p2[1] + ht.w3 * p3[1];
                    o[2] = ht.w0 * p0[2] + ht.w1 * p1[2] + ht.w2 * p2[2] + ht.w3 * p3[2];
                }
            }

            // Step B: Separable vertical 4-tap Catmull-Rom + luma (NEON vectorized)
            up_pad_rgb.resize(static_cast<size_t>(opad_h) * dev_w * 3);
            up_pad_y.resize(static_cast<size_t>(opad_h) * dev_w);
            const int row_floats = dev_w * 3;
            for (int oy = oy_pad0; oy < oy_pad1; ++oy) {
                const float fy = (oy + 0.5f) * inv_sy - 0.5f;
                const int iy = static_cast<int>(std::floor(fy));
                float wy[4];
                catmull_weights(fy - static_cast<float>(iy), wy);
                const float* r0 = horiz_rgb.data() + static_cast<size_t>(clamp_i(iy - 1, sy_min, sy_max) - sy_min) * row_floats;
                const float* r1 = horiz_rgb.data() + static_cast<size_t>(clamp_i(iy + 0, sy_min, sy_max) - sy_min) * row_floats;
                const float* r2 = horiz_rgb.data() + static_cast<size_t>(clamp_i(iy + 1, sy_min, sy_max) - sy_min) * row_floats;
                const float* r3 = horiz_rgb.data() + static_cast<size_t>(clamp_i(iy + 2, sy_min, sy_max) - sy_min) * row_floats;
                float* dst_row = up_pad_rgb.data() + static_cast<size_t>(oy - oy_pad0) * row_floats;
                float* y_row = up_pad_y.data() + static_cast<size_t>(oy - oy_pad0) * dev_w;

                int fi = 0;
#if STAGE3_USE_NEON
                const float32x4_t vw0 = vdupq_n_f32(wy[0]);
                const float32x4_t vw1 = vdupq_n_f32(wy[1]);
                const float32x4_t vw2 = vdupq_n_f32(wy[2]);
                const float32x4_t vw3 = vdupq_n_f32(wy[3]);
                const float32x4_t vzero = vdupq_n_f32(0.0f);
                for (; fi + 4 <= row_floats; fi += 4) {
                    float32x4_t v = vmulq_f32(vld1q_f32(r0 + fi), vw0);
                    v = vfmaq_f32(v, vld1q_f32(r1 + fi), vw1);
                    v = vfmaq_f32(v, vld1q_f32(r2 + fi), vw2);
                    v = vfmaq_f32(v, vld1q_f32(r3 + fi), vw3);
                    vst1q_f32(dst_row + fi, vmaxq_f32(v, vzero));
                }
#endif
                for (; fi < row_floats; ++fi) {
                    float v = wy[0] * r0[fi] + wy[1] * r1[fi] + wy[2] * r2[fi] + wy[3] * r3[fi];
                    dst_row[fi] = v > 0.0f ? v : 0.0f;
                }

                int ox = 0;
#if STAGE3_USE_NEON
                const float32x4_t vkr = vdupq_n_f32(0.2126f);
                const float32x4_t vkg = vdupq_n_f32(0.7152f);
                const float32x4_t vkb = vdupq_n_f32(0.0722f);
                for (; ox + 4 <= dev_w; ox += 4) {
                    float32x4x3_t rgb = vld3q_f32(dst_row + static_cast<size_t>(ox) * 3);
                    float32x4_t yv = vfmaq_f32(vfmaq_f32(vmulq_f32(rgb.val[0], vkr), rgb.val[1], vkg), rgb.val[2], vkb);
                    vst1q_f32(y_row + ox, yv);
                }
#endif
                for (; ox < dev_w; ++ox) {
                    const size_t si = static_cast<size_t>(ox) * 3;
                    y_row[ox] = 0.2126f * dst_row[si] + 0.7152f * dst_row[si + 1] + 0.0722f * dst_row[si + 2];
                }
            }

            // Step C: Separable horizontal 5-tap Gaussian [1, 4, 6, 4, 1]/16 on up_pad_y (NEON)
            y_blur_h.resize(static_cast<size_t>(opad_h) * dev_w);
            for (int py = 0; py < opad_h; ++py) {
                const float* yr = up_pad_y.data() + static_cast<size_t>(py) * dev_w;
                float* hr = y_blur_h.data() + static_cast<size_t>(py) * dev_w;
                for (int ox = 0; ox < std::min(2, dev_w); ++ox) {
                    hr[ox] = (yr[clamp_i(ox - 2, 0, dev_w - 1)] +
                              4.0f * yr[clamp_i(ox - 1, 0, dev_w - 1)] +
                              6.0f * yr[ox] +
                              4.0f * yr[clamp_i(ox + 1, 0, dev_w - 1)] +
                              yr[clamp_i(ox + 2, 0, dev_w - 1)]) * 0.0625f;
                }
                int ox = 2;
#if STAGE3_USE_NEON
                const float32x4_t v4 = vdupq_n_f32(4.0f);
                const float32x4_t v6 = vdupq_n_f32(6.0f);
                const float32x4_t v16 = vdupq_n_f32(0.0625f);
                for (; ox + 4 <= dev_w - 2; ox += 4) {
                    float32x4_t s = vaddq_f32(vld1q_f32(yr + ox - 2), vld1q_f32(yr + ox + 2));
                    s = vfmaq_f32(s, vaddq_f32(vld1q_f32(yr + ox - 1), vld1q_f32(yr + ox + 1)), v4);
                    s = vfmaq_f32(s, vld1q_f32(yr + ox), v6);
                    vst1q_f32(hr + ox, vmulq_f32(s, v16));
                }
#endif
                for (; ox < dev_w - 2; ++ox) {
                    hr[ox] = ((yr[ox - 2] + yr[ox + 2]) + 4.0f * (yr[ox - 1] + yr[ox + 1]) + 6.0f * yr[ox]) * 0.0625f;
                }
                for (int bx = std::max(2, dev_w - 2); bx < dev_w; ++bx) {
                    hr[bx] = (yr[clamp_i(bx - 2, 0, dev_w - 1)] +
                              4.0f * yr[clamp_i(bx - 1, 0, dev_w - 1)] +
                              6.0f * yr[bx] +
                              4.0f * yr[clamp_i(bx + 1, 0, dev_w - 1)] +
                              yr[clamp_i(bx + 2, 0, dev_w - 1)]) * 0.0625f;
                }
            }

            // Step D: Separable vertical 5-tap Gaussian + SNR-gated MFSR Laplacian detail injection
            out_chunk_rgb.resize(static_cast<size_t>(ochunk_h) * dev_w * 3);
            for (int r = 0; r < ochunk_h; ++r) {
                const int oy = oy_blk + r;
                const int my = clamp_i(mfsr_cy0 + oy, 0, p.mfsr_h - 1);
                const int ly1 = clamp_i(static_cast<int>(std::floor((oy + 0.5f) * (static_cast<float>(ch) / static_cast<float>(dev_h)))), 0, ch - 1);
                const int16_t* det_row = p.mfsr_detail_y_q14 + static_cast<size_t>(my) * p.mfsr_w;
                const uint8_t* gate_row = p.mfsr_gate_u8 + static_cast<size_t>(my) * p.mfsr_w;
                const float* up_row = up_pad_rgb.data() + static_cast<size_t>(oy - oy_pad0) * dev_w * 3;
                const float* yc_row = up_pad_y.data() + static_cast<size_t>(oy - oy_pad0) * dev_w;
                float* out_row = out_chunk_rgb.data() + static_cast<size_t>(r) * dev_w * 3;

                const float* h0 = y_blur_h.data() + static_cast<size_t>(clamp_i(oy - 2 - oy_pad0, 0, opad_h - 1)) * dev_w;
                const float* h1 = y_blur_h.data() + static_cast<size_t>(clamp_i(oy - 1 - oy_pad0, 0, opad_h - 1)) * dev_w;
                const float* h2 = y_blur_h.data() + static_cast<size_t>(clamp_i(oy     - oy_pad0, 0, opad_h - 1)) * dev_w;
                const float* h3 = y_blur_h.data() + static_cast<size_t>(clamp_i(oy + 1 - oy_pad0, 0, opad_h - 1)) * dev_w;
                const float* h4 = y_blur_h.data() + static_cast<size_t>(clamp_i(oy + 2 - oy_pad0, 0, opad_h - 1)) * dev_w;

                const float inv_dev_w_cw = static_cast<float>(cw) / static_cast<float>(dev_w);
                for (int ox = 0; ox < dev_w; ++ox) {
                    const float y_lp = ((h0[ox] + h4[ox]) + 4.0f * (h1[ox] + h3[ox]) + 6.0f * h2[ox]) * 0.0625f;
                    const float y_base = yc_row[ox];
                    const float det_base = y_base - y_lp;
                    const int mx = clamp_i(mfsr_cx0 + ox, 0, p.mfsr_w - 1);
                    float lr = 1.0f, lg = 1.0f, lb = 1.0f;
                    if (has_lsc) {
                        const int lx1 = clamp_i(static_cast<int>(std::floor((ox + 0.5f) * inv_dev_w_cw)), 0, cw - 1);
                        sample_rgb_lsc_gains(p, cy0 + ly1, cx0 + lx1, inv_wm1, inv_hm1, lr, lg, lb);
                    }
                    const float mfsr_scale = 0.2126f * (lr * mfsr_wb_ratio_r) +
                                             0.7152f * (lg * mfsr_wb_ratio_g) +
                                             0.0722f * (lb * mfsr_wb_ratio_b);
                    const float det_mfsr = static_cast<float>(det_row[mx]) * (1.0f / 16384.0f) * mfsr_scale;
                    const float gate = static_cast<float>(gate_row[mx]) * (1.0f / 255.0f);
                    const float max_d = 0.35f * y_base + 0.01f;
                    const float delta = clampf(gate * (det_mfsr - det_base), -max_d, max_d);
                    const float ratio = (y_base > 1e-4f) ? std::max(0.0f, (y_base + delta) / y_base) : 1.0f;
                    out_row[ox * 3 + 0] = up_row[ox * 3 + 0] * ratio;
                    out_row[ox * 3 + 1] = up_row[ox * 3 + 1] * ratio;
                    out_row[ox * 3 + 2] = up_row[ox * 3 + 2] * ratio;
                }
            }
            write_chunk_rotated(oy_blk, ochunk_h, out_chunk_rgb.data(), dev_w, true);
        }
    };

    if (n_threads <= 1) {
        run_band(0, n_half_rows);
    } else {
        std::vector<std::thread> ths;
        ths.reserve(n_threads);
        for (int t = 0; t < n_threads; ++t) {
            int hy0 = (n_half_rows * t) / n_threads;
            int hy1 = (n_half_rows * (t + 1)) / n_threads;
            ths.emplace_back(run_band, hy0, hy1);
        }
        for (auto& th : ths) th.join();
    }

    if (cpu_convert_to_yuv420) {
        uint8_t* out_y = out_rgba8;
        const size_t y_plane_sz = static_cast<size_t>(out_w) * static_cast<size_t>(out_h);
        const int cw2 = out_w >> 1;
        const int ch2 = out_h >> 1;
        const size_t c_plane_sz = static_cast<size_t>(cw2) * static_cast<size_t>(ch2);
        uint8_t* out_u = out_y + y_plane_sz;
        uint8_t* out_v = out_u + c_plane_sz;
        const uint8_t* src_rgba = tmp_rgba.data();

        for (int y = 0; y < out_h; y += 2) {
            const uint8_t* r0 = src_rgba + static_cast<size_t>(y) * out_w * 4;
            const uint8_t* r1 = r0 + static_cast<size_t>(out_w) * 4;
            uint8_t* y0 = out_y + static_cast<size_t>(y) * out_w;
            uint8_t* y1 = y0 + out_w;
            uint8_t* u_row = out_u + static_cast<size_t>(y >> 1) * cw2;
            uint8_t* v_row = out_v + static_cast<size_t>(y >> 1) * cw2;
            for (int x = 0; x < out_w; x += 2) {
                const int o0 = x * 4;
                const int o1 = o0 + 4;
                const float r00 = r0[o0], g00 = r0[o0 + 1], b00 = r0[o0 + 2];
                const float r01 = r0[o1], g01 = r0[o1 + 1], b01 = r0[o1 + 2];
                const float r10 = r1[o0], g10 = r1[o0 + 1], b10 = r1[o0 + 2];
                const float r11 = r1[o1], g11 = r1[o1 + 1], b11 = r1[o1 + 2];

                y0[x]     = static_cast<uint8_t>(clamp_i(static_cast<int>(std::lrint(0.299f * r00 + 0.587f * g00 + 0.114f * b00)), 0, 255));
                y0[x + 1] = static_cast<uint8_t>(clamp_i(static_cast<int>(std::lrint(0.299f * r01 + 0.587f * g01 + 0.114f * b01)), 0, 255));
                y1[x]     = static_cast<uint8_t>(clamp_i(static_cast<int>(std::lrint(0.299f * r10 + 0.587f * g10 + 0.114f * b10)), 0, 255));
                y1[x + 1] = static_cast<uint8_t>(clamp_i(static_cast<int>(std::lrint(0.299f * r11 + 0.587f * g11 + 0.114f * b11)), 0, 255));

                const float mr = 0.25f * (r00 + r01 + r10 + r11);
                const float mg = 0.25f * (g00 + g01 + g10 + g11);
                const float mb = 0.25f * (b00 + b01 + b10 + b11);
                const int cx = x >> 1;
                u_row[cx] = static_cast<uint8_t>(clamp_i(static_cast<int>(std::lrint(-0.168736f * mr - 0.331264f * mg + 0.5f * mb + 128.0f)), 0, 255));
                v_row[cx] = static_cast<uint8_t>(clamp_i(static_cast<int>(std::lrint(0.5f * mr - 0.418688f * mg - 0.081312f * mb + 128.0f)), 0, 255));
            }
        }

        if (hdr_on && out_gainmap_r8) {
            const int gm_q_w = out_w / 4;
            const int gm_q_h = out_h / 4;
            const uint8_t* sg = tmp_gm.data();
            for (int y = 0; y < gm_q_h; ++y) {
                const uint8_t* g0 = sg + static_cast<size_t>(y * 2) * gm_ow;
                const uint8_t* g1 = g0 + gm_ow;
                uint8_t* gd = out_gainmap_r8 + static_cast<size_t>(y) * gm_q_w;
                for (int x = 0; x < gm_q_w; ++x) {
                    const int sx = x * 2;
                    gd[x] = static_cast<uint8_t>((g0[sx] + g0[sx + 1] + g1[sx] + g1[sx + 1] + 2) >> 2);
                }
            }
            out_gm.gainmap_w = gm_q_w;
            out_gm.gainmap_h = gm_q_h;
        }
        out_gm.yuv420_used = true;
    }

    return true;
}

}  // namespace sm8650
