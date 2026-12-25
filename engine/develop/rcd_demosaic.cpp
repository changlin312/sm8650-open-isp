#include "rcd_demosaic.h"

#include <algorithm>
#include <cmath>
#include <vector>

#if defined(__ARM_NEON) || defined(__aarch64__)
#include <arm_neon.h>
#define RCD_USE_NEON 1
#else
#define RCD_USE_NEON 0
#endif

namespace sm8650 {

namespace {

inline int clamp_i(int v, int lo, int hi) {
    return v < lo ? lo : (v > hi ? hi : v);
}

// Mirror-reflect index into [0, n-1] while strictly preserving parity (i & 1) for even n >= 2.
// Guarantees Bayer CFA phase continuity at all 4 image borders (zero false-color border fringes).
inline int reflect_bayer(int i, int n) {
    if (n <= 1) return 0;
    while (i < 0 || i >= n) {
        if (i < 0) i = -i;
        if (i >= n) i = 2 * (n - 1) - i;
    }
    return i;
}

// Phase enum: 0=R, 1=G_R, 2=G_B, 3=B
inline int cfa_phase(int y, int x, int cfa_id) {
    const int idx = ((y & 1) << 1) | (x & 1);
    static const int kLut[4][4] = {
        {2, 3, 0, 1},  // cfa_id=0 GBRG
        {0, 1, 2, 3},  // cfa_id=1 RGGB
        {1, 0, 3, 2},  // cfa_id=2 GRBG
        {3, 2, 1, 0},  // cfa_id=3 BGGR
    };
    return kLut[cfa_id & 3][idx];
}

inline bool is_green(int ph) {
    return ph == 1 || ph == 2;
}

inline float sample_clamped(const std::vector<float>& buf, int ww, int wh, int y, int x) {
    return buf[static_cast<size_t>(clamp_i(y, 0, wh - 1)) * ww + clamp_i(x, 0, ww - 1)];
}

inline void sort2(float& a, float& b) {
    float mn = (a < b) ? a : b;
    float mx = (a < b) ? b : a;
    a = mn;
    b = mx;
}

inline float median9(float a0, float a1, float a2,
                     float a3, float a4, float a5,
                     float a6, float a7, float a8) {
    // Sort 3 triples
    sort2(a1, a2); sort2(a0, a1); sort2(a1, a2);
    sort2(a4, a5); sort2(a3, a4); sort2(a4, a5);
    sort2(a7, a8); sort2(a6, a7); sort2(a7, a8);
    // Max of mins -> a6; min of maxes -> a2; median of mids -> a4
    sort2(a0, a3); sort2(a3, a6);
    sort2(a5, a8); sort2(a2, a5);
    sort2(a1, a4); sort2(a4, a7); sort2(a1, a4);
    // Median of (a6, a4, a2) -> a4
    sort2(a6, a4); sort2(a4, a2); sort2(a6, a4);
    return a4;
}

#if RCD_USE_NEON
inline void sort2_neon(float32x4_t& a, float32x4_t& b) {
    float32x4_t mn = vminq_f32(a, b);
    float32x4_t mx = vmaxq_f32(a, b);
    a = mn;
    b = mx;
}

inline float32x4_t median9_neon(float32x4_t a0, float32x4_t a1, float32x4_t a2,
                                float32x4_t a3, float32x4_t a4, float32x4_t a5,
                                float32x4_t a6, float32x4_t a7, float32x4_t a8) {
    sort2_neon(a1, a2); sort2_neon(a0, a1); sort2_neon(a1, a2);
    sort2_neon(a4, a5); sort2_neon(a3, a4); sort2_neon(a4, a5);
    sort2_neon(a7, a8); sort2_neon(a6, a7); sort2_neon(a7, a8);
    sort2_neon(a0, a3); sort2_neon(a3, a6);
    sort2_neon(a5, a8); sort2_neon(a2, a5);
    sort2_neon(a1, a4); sort2_neon(a4, a7); sort2_neon(a1, a4);
    sort2_neon(a6, a4); sort2_neon(a4, a2); sort2_neon(a6, a4);
    return a4;
}
#endif

struct RcdScratch {
    std::vector<float> wb_buf;
    std::vector<float> lpf_buf;
    std::vector<float> vh_raw;
    std::vector<float> vh_disc;
    std::vector<float> g_buf;
    std::vector<float> r_buf;
    std::vector<float> b_buf;
    std::vector<float> y_buf;
    std::vector<float> u_buf;
    std::vector<float> v_buf;

    void ensure(size_t n, bool need_chroma) {
        if (wb_buf.size() < n) {
            wb_buf.resize(n);
            lpf_buf.resize(n);
            vh_raw.resize(n);
            vh_disc.resize(n);
            g_buf.resize(n);
            r_buf.resize(n);
            b_buf.resize(n);
        }
        if (need_chroma && y_buf.size() < n) {
            y_buf.resize(n);
            u_buf.resize(n);
            v_buf.resize(n);
        }
    }
};

inline float smoothstep_rcd(float e0, float e1, float x) {
    float t = (x - e0) / std::max(1e-6f, e1 - e0);
    t = t < 0.0f ? 0.0f : (t > 1.0f ? 1.0f : t);
    return t * t * (3.0f - 2.0f * t);
}

void rcd_demosaic_wb_tile(const float* src_bayer,
                          int W, int H, int cfa_id,
                          float wb_r, float wb_g, float wb_b,
                          int y0, int y1, int x0, int x1,
                          float* out_rgb_wb,
                          int out_row_stride_floats,
                          float fcs_strength,
                          float fcs_sigma_uv,
                          float defringe_strength,
                          RcdScratch& sc) {
    const bool do_fcs = (fcs_strength > 1e-4f);
    const bool do_defringe = (defringe_strength > 1e-4f);
    const bool do_chroma_pass = (do_fcs || do_defringe);

    const int cid = cfa_id & 3;
    const float wb_tbl[4] = {wb_r, wb_g, wb_g, wb_b};

    const int kHalo = do_chroma_pass ? 12 : 8;
    constexpr float kEps = 1e-10f;

    // Always keep full kHalo padding on all 4 sides via Bayer-phase-preserving reflection
    // so outer image borders never break GBRG/RGGB CFA parity or produce false-color fringes.
    const int wy0 = y0 - kHalo;
    const int wy1 = y1 + kHalo;
    const int wx0 = x0 - kHalo;
    const int wx1 = x1 + kHalo;
    const int wh = wy1 - wy0;
    const int ww = wx1 - wx0;
    const size_t n_win = static_cast<size_t>(wh) * static_cast<size_t>(ww);

    sc.ensure(n_win, do_chroma_pass);
    std::vector<float>& wb_buf  = sc.wb_buf;
    std::vector<float>& lpf_buf = sc.lpf_buf;
    std::vector<float>& vh_raw  = sc.vh_raw;
    std::vector<float>& vh_disc = sc.vh_disc;
    std::vector<float>& g_buf   = sc.g_buf;
    std::vector<float>& r_buf   = sc.r_buf;
    std::vector<float>& b_buf   = sc.b_buf;

    // Pass 0: WB pre-scale in padded window (phase-preserving mirror reflection outside [0,W)x[0,H))
    for (int ly = 0; ly < wh; ++ly) {
        const int gy = wy0 + ly;
        const int ry = reflect_bayer(gy, H);
        const float* srow = src_bayer + static_cast<size_t>(ry) * W;
        float* drow = wb_buf.data() + static_cast<size_t>(ly) * ww;
        for (int lx = 0; lx < ww; ++lx) {
            const int gx = wx0 + lx;
            const int rx = reflect_bayer(gx, W);
            const int ph = cfa_phase(ry, rx, cid);
            drow[lx] = std::max(0.0f, srow[rx]) * wb_tbl[ph];
        }
    }

    // Pass 1: Low-pass filter (lpf) at every site (used at R/B sites for ratio-corrected Green)
    for (int ly = 0; ly < wh; ++ly) {
        const int gy = wy0 + ly;
        const bool interior_y = (ly >= 1 && ly < wh - 1);
        float* lrow = lpf_buf.data() + static_cast<size_t>(ly) * ww;
        if (interior_y && ww >= 3) {
            const float* rm1 = wb_buf.data() + static_cast<size_t>(ly - 1) * ww;
            const float* r0  = wb_buf.data() + static_cast<size_t>(ly)     * ww;
            const float* rp1 = wb_buf.data() + static_cast<size_t>(ly + 1) * ww;
            // Left border
            {
                const int ph = cfa_phase(gy, wx0, cid);
                if (!is_green(ph)) {
                    float C = r0[0];
                    float N = rm1[0], S = rp1[0], Wp = r0[0], E = r0[1];
                    float NW = rm1[0], NE = rm1[1], SW = rp1[0], SE = rp1[1];
                    lrow[0] = 0.25f * (C + 0.5f * (N + S + Wp + E) + 0.25f * (NW + NE + SW + SE));
                } else {
                    lrow[0] = r0[0];
                }
            }
            for (int lx = 1; lx < ww - 1; ++lx) {
                const int ph = cfa_phase(gy, wx0 + lx, cid);
                if (!is_green(ph)) {
                    float C = r0[lx];
                    float N = rm1[lx], S = rp1[lx], Wp = r0[lx - 1], E = r0[lx + 1];
                    float NW = rm1[lx - 1], NE = rm1[lx + 1], SW = rp1[lx - 1], SE = rp1[lx + 1];
                    lrow[lx] = 0.25f * (C + 0.5f * (N + S + Wp + E) + 0.25f * (NW + NE + SW + SE));
                } else {
                    lrow[lx] = r0[lx];
                }
            }
            // Right border
            {
                const int lx = ww - 1;
                const int ph = cfa_phase(gy, wx0 + lx, cid);
                if (!is_green(ph)) {
                    float C = r0[lx];
                    float N = rm1[lx], S = rp1[lx], Wp = r0[lx - 1], E = r0[lx];
                    float NW = rm1[lx - 1], NE = rm1[lx], SW = rp1[lx - 1], SE = rp1[lx];
                    lrow[lx] = 0.25f * (C + 0.5f * (N + S + Wp + E) + 0.25f * (NW + NE + SW + SE));
                } else {
                    lrow[lx] = r0[lx];
                }
            }
        } else {
            for (int lx = 0; lx < ww; ++lx) {
                const int ph = cfa_phase(gy, wx0 + lx, cid);
                float C = wb_buf[static_cast<size_t>(ly) * ww + lx];
                if (!is_green(ph)) {
                    float N = sample_clamped(wb_buf, ww, wh, ly - 1, lx);
                    float S = sample_clamped(wb_buf, ww, wh, ly + 1, lx);
                    float Wp = sample_clamped(wb_buf, ww, wh, ly, lx - 1);
                    float E = sample_clamped(wb_buf, ww, wh, ly, lx + 1);
                    float NW = sample_clamped(wb_buf, ww, wh, ly - 1, lx - 1);
                    float NE = sample_clamped(wb_buf, ww, wh, ly - 1, lx + 1);
                    float SW = sample_clamped(wb_buf, ww, wh, ly + 1, lx - 1);
                    float SE = sample_clamped(wb_buf, ww, wh, ly + 1, lx + 1);
                    lrow[lx] = 0.25f * (C + 0.5f * (N + S + Wp + E) + 0.25f * (NW + NE + SW + SE));
                } else {
                    lrow[lx] = C;
                }
            }
        }
    }

    // Pass 2a: Same-color directional variation V_Stat / H_Stat -> vh_raw
    //   0.0 = vertical edge, 1.0 = horizontal edge
    auto compute_vh_at = [&](int ly, int lx, bool safe) -> float {
        float C, N, S, Wp, E, NN, SS, WW, EE, NNN, SSS, WWW, EEE, NW, NE, SW, SE;
        if (!safe) {
            const float* rm3 = wb_buf.data() + static_cast<size_t>(ly - 3) * ww;
            const float* rm2 = wb_buf.data() + static_cast<size_t>(ly - 2) * ww;
            const float* rm1 = wb_buf.data() + static_cast<size_t>(ly - 1) * ww;
            const float* r0  = wb_buf.data() + static_cast<size_t>(ly)     * ww;
            const float* rp1 = wb_buf.data() + static_cast<size_t>(ly + 1) * ww;
            const float* rp2 = wb_buf.data() + static_cast<size_t>(ly + 2) * ww;
            const float* rp3 = wb_buf.data() + static_cast<size_t>(ly + 3) * ww;
            C = r0[lx];
            N = rm1[lx]; S = rp1[lx]; Wp = r0[lx - 1]; E = r0[lx + 1];
            NN = rm2[lx]; SS = rp2[lx]; WW = r0[lx - 2]; EE = r0[lx + 2];
            NNN = rm3[lx]; SSS = rp3[lx]; WWW = r0[lx - 3]; EEE = r0[lx + 3];
            NW = rm1[lx - 1]; NE = rm1[lx + 1]; SW = rp1[lx - 1]; SE = rp1[lx + 1];
        } else {
            C = sample_clamped(wb_buf, ww, wh, ly, lx);
            N = sample_clamped(wb_buf, ww, wh, ly - 1, lx);
            S = sample_clamped(wb_buf, ww, wh, ly + 1, lx);
            Wp = sample_clamped(wb_buf, ww, wh, ly, lx - 1);
            E = sample_clamped(wb_buf, ww, wh, ly, lx + 1);
            NN = sample_clamped(wb_buf, ww, wh, ly - 2, lx);
            SS = sample_clamped(wb_buf, ww, wh, ly + 2, lx);
            WW = sample_clamped(wb_buf, ww, wh, ly, lx - 2);
            EE = sample_clamped(wb_buf, ww, wh, ly, lx + 2);
            NNN = sample_clamped(wb_buf, ww, wh, ly - 3, lx);
            SSS = sample_clamped(wb_buf, ww, wh, ly + 3, lx);
            WWW = sample_clamped(wb_buf, ww, wh, ly, lx - 3);
            EEE = sample_clamped(wb_buf, ww, wh, ly, lx + 3);
            NW = sample_clamped(wb_buf, ww, wh, ly - 1, lx - 1);
            NE = sample_clamped(wb_buf, ww, wh, ly - 1, lx + 1);
            SW = sample_clamped(wb_buf, ww, wh, ly + 1, lx - 1);
            SE = sample_clamped(wb_buf, ww, wh, ly + 1, lx + 1);
        }

        const float v1 = 2.0f * C - NN - SS;
        const float v2 = N - S;
        const float v3 = NW - SW;
        const float v4 = NE - SE;
        const float v5 = 2.0f * N - NNN - S;
        const float v6 = 2.0f * S - SSS - N;
        const float V_Stat = kEps + v1 * v1 + v2 * v2 + 0.5f * (v3 * v3 + v4 * v4) + 0.25f * (v5 * v5 + v6 * v6);

        const float h1 = 2.0f * C - WW - EE;
        const float h2 = Wp - E;
        const float h3 = NW - NE;
        const float h4 = SW - SE;
        const float h5 = 2.0f * Wp - WWW - E;
        const float h6 = 2.0f * E - EEE - Wp;
        const float H_Stat = kEps + h1 * h1 + h2 * h2 + 0.5f * (h3 * h3 + h4 * h4) + 0.25f * (h5 * h5 + h6 * h6);

        return V_Stat / (V_Stat + H_Stat);
    };

    for (int ly = 0; ly < wh; ++ly) {
        float* vrow = vh_raw.data() + static_cast<size_t>(ly) * ww;
        if (ly >= 3 && ly < wh - 3 && ww >= 7) {
            for (int lx = 0; lx < 3; ++lx) vrow[lx] = compute_vh_at(ly, lx, true);
            for (int lx = 3; lx < ww - 3; ++lx) vrow[lx] = compute_vh_at(ly, lx, false);
            for (int lx = ww - 3; lx < ww; ++lx) vrow[lx] = compute_vh_at(ly, lx, true);
        } else {
            for (int lx = 0; lx < ww; ++lx) vrow[lx] = compute_vh_at(ly, lx, true);
        }
    }

    // Pass 2b: 3x3 Gaussian smooth [1,2,1; 2,4,2; 1,2,1]/16 -> vh_disc
    for (int ly = 0; ly < wh; ++ly) {
        float* drow = vh_disc.data() + static_cast<size_t>(ly) * ww;
        if (ly >= 1 && ly < wh - 1 && ww >= 3) {
            const float* rm1 = vh_raw.data() + static_cast<size_t>(ly - 1) * ww;
            const float* r0  = vh_raw.data() + static_cast<size_t>(ly)     * ww;
            const float* rp1 = vh_raw.data() + static_cast<size_t>(ly + 1) * ww;
            drow[0] = r0[0];
            for (int lx = 1; lx < ww - 1; ++lx) {
                drow[lx] = (rm1[lx - 1] + 2.0f * rm1[lx] + rm1[lx + 1] +
                            2.0f * r0[lx - 1] + 4.0f * r0[lx] + 2.0f * r0[lx + 1] +
                            rp1[lx - 1] + 2.0f * rp1[lx] + rp1[lx + 1]) * 0.0625f;
            }
            drow[ww - 1] = r0[ww - 1];
        } else {
            for (int lx = 0; lx < ww; ++lx) {
                drow[lx] = (sample_clamped(vh_raw, ww, wh, ly - 1, lx - 1) +
                            2.0f * sample_clamped(vh_raw, ww, wh, ly - 1, lx) +
                            sample_clamped(vh_raw, ww, wh, ly - 1, lx + 1) +
                            2.0f * sample_clamped(vh_raw, ww, wh, ly, lx - 1) +
                            4.0f * vh_raw[static_cast<size_t>(ly) * ww + lx] +
                            2.0f * sample_clamped(vh_raw, ww, wh, ly, lx + 1) +
                            sample_clamped(vh_raw, ww, wh, ly + 1, lx - 1) +
                            2.0f * sample_clamped(vh_raw, ww, wh, ly + 1, lx) +
                            sample_clamped(vh_raw, ww, wh, ly + 1, lx + 1)) * 0.0625f;
            }
        }
    }

    // Pass 3: Ratio-corrected directional Green interpolation at R/B sites
    auto interp_g_at = [&](int ly, int lx, bool safe) -> float {
        float C, N, S, Wp, E, NN, SS, WW, EE, NNN, SSS, WWW, EEE, NW, NE, SW, SE;
        float lpf_C, lpf_NN, lpf_SS, lpf_WW, lpf_EE;
        if (!safe) {
            const float* rm3 = wb_buf.data() + static_cast<size_t>(ly - 3) * ww;
            const float* rm2 = wb_buf.data() + static_cast<size_t>(ly - 2) * ww;
            const float* rm1 = wb_buf.data() + static_cast<size_t>(ly - 1) * ww;
            const float* r0  = wb_buf.data() + static_cast<size_t>(ly)     * ww;
            const float* rp1 = wb_buf.data() + static_cast<size_t>(ly + 1) * ww;
            const float* rp2 = wb_buf.data() + static_cast<size_t>(ly + 2) * ww;
            const float* rp3 = wb_buf.data() + static_cast<size_t>(ly + 3) * ww;
            C = r0[lx];
            N = rm1[lx]; S = rp1[lx]; Wp = r0[lx - 1]; E = r0[lx + 1];
            NN = rm2[lx]; SS = rp2[lx]; WW = r0[lx - 2]; EE = r0[lx + 2];
            NNN = rm3[lx]; SSS = rp3[lx]; WWW = r0[lx - 3]; EEE = r0[lx + 3];
            NW = rm1[lx - 1]; NE = rm1[lx + 1]; SW = rp1[lx - 1]; SE = rp1[lx + 1];

            lpf_C  = lpf_buf[static_cast<size_t>(ly)     * ww + lx];
            lpf_NN = lpf_buf[static_cast<size_t>(ly - 2) * ww + lx];
            lpf_SS = lpf_buf[static_cast<size_t>(ly + 2) * ww + lx];
            lpf_WW = lpf_buf[static_cast<size_t>(ly)     * ww + (lx - 2)];
            lpf_EE = lpf_buf[static_cast<size_t>(ly)     * ww + (lx + 2)];
        } else {
            C = sample_clamped(wb_buf, ww, wh, ly, lx);
            N = sample_clamped(wb_buf, ww, wh, ly - 1, lx);
            S = sample_clamped(wb_buf, ww, wh, ly + 1, lx);
            Wp = sample_clamped(wb_buf, ww, wh, ly, lx - 1);
            E = sample_clamped(wb_buf, ww, wh, ly, lx + 1);
            NN = sample_clamped(wb_buf, ww, wh, ly - 2, lx);
            SS = sample_clamped(wb_buf, ww, wh, ly + 2, lx);
            WW = sample_clamped(wb_buf, ww, wh, ly, lx - 2);
            EE = sample_clamped(wb_buf, ww, wh, ly, lx + 2);
            NNN = sample_clamped(wb_buf, ww, wh, ly - 3, lx);
            SSS = sample_clamped(wb_buf, ww, wh, ly + 3, lx);
            WWW = sample_clamped(wb_buf, ww, wh, ly, lx - 3);
            EEE = sample_clamped(wb_buf, ww, wh, ly, lx + 3);
            NW = sample_clamped(wb_buf, ww, wh, ly - 1, lx - 1);
            NE = sample_clamped(wb_buf, ww, wh, ly - 1, lx + 1);
            SW = sample_clamped(wb_buf, ww, wh, ly + 1, lx - 1);
            SE = sample_clamped(wb_buf, ww, wh, ly + 1, lx + 1);

            lpf_C  = sample_clamped(lpf_buf, ww, wh, ly, lx);
            lpf_NN = sample_clamped(lpf_buf, ww, wh, ly - 2, lx);
            lpf_SS = sample_clamped(lpf_buf, ww, wh, ly + 2, lx);
            lpf_WW = sample_clamped(lpf_buf, ww, wh, ly, lx - 2);
            lpf_EE = sample_clamped(lpf_buf, ww, wh, ly, lx + 2);
        }

        const float d_ns = std::fabs(N - S);
        const float d_we = std::fabs(Wp - E);
        const float d_vert_diag = 0.5f * (std::fabs(NW - SW) + std::fabs(NE - SE));
        const float d_horz_diag = 0.5f * (std::fabs(NW - NE) + std::fabs(SW - SE));

        const float N_Grad = kEps + d_ns + std::fabs(C - NN) + std::fabs(N - NNN) + d_vert_diag;
        const float S_Grad = kEps + d_ns + std::fabs(C - SS) + std::fabs(S - SSS) + d_vert_diag;
        const float W_Grad = kEps + d_we + std::fabs(C - WW) + std::fabs(Wp - WWW) + d_horz_diag;
        const float E_Grad = kEps + d_we + std::fabs(C - EE) + std::fabs(E - EEE) + d_horz_diag;

        const float N_Est = N + (C - NN) * (lpf_C / (lpf_C + lpf_NN + kEps));
        const float S_Est = S + (C - SS) * (lpf_C / (lpf_C + lpf_SS + kEps));
        const float W_Est = Wp + (C - WW) * (lpf_C / (lpf_C + lpf_WW + kEps));
        const float E_Est = E + (C - EE) * (lpf_C / (lpf_C + lpf_EE + kEps));

        const float G_V = (N_Est * S_Grad + S_Est * N_Grad) / (N_Grad + S_Grad);
        const float G_H = (W_Est * E_Grad + E_Est * W_Grad) / (W_Grad + E_Grad);
        const float vhd = vh_disc[static_cast<size_t>(ly) * ww + lx];
        return std::max(0.0f, G_V * (1.0f - vhd) + G_H * vhd);
    };

    for (int ly = 0; ly < wh; ++ly) {
        const int gy = wy0 + ly;
        float* gr = g_buf.data() + static_cast<size_t>(ly) * ww;
        const float* wr = wb_buf.data() + static_cast<size_t>(ly) * ww;
        const bool interior_y = (ly >= 3 && ly < wh - 3 && ww >= 7);
        for (int lx = 0; lx < ww; ++lx) {
            const int ph = cfa_phase(gy, wx0 + lx, cid);
            if (is_green(ph)) {
                gr[lx] = wr[lx];
            } else {
                const bool safe = !(interior_y && lx >= 3 && lx < ww - 3);
                gr[lx] = interp_g_at(ly, lx, safe);
            }
        }
    }

    // Pass 4a: Full 5x5 diagonal P_Stat / Q_Stat -> pq_raw (aliases dead vh_raw & lpf_buf)
    //   0.0 = NW-SE diagonal edge (P), 1.0 = NE-SW diagonal edge (Q)
    std::vector<float>& pq_raw = vh_raw;
    std::vector<float>& pq_disc = lpf_buf;

    auto compute_pq_at = [&](int ly, int lx, bool safe) -> float {
        float C, NW, SE, NE, SW, NW2, SE2, NE2, SW2, NW3, SE3, NE3, SW3;
        float g_N, g_S, g_W, g_E;
        if (!safe) {
            const float* wm3 = wb_buf.data() + static_cast<size_t>(ly - 3) * ww;
            const float* wm2 = wb_buf.data() + static_cast<size_t>(ly - 2) * ww;
            const float* wm1 = wb_buf.data() + static_cast<size_t>(ly - 1) * ww;
            const float* w0  = wb_buf.data() + static_cast<size_t>(ly)     * ww;
            const float* wp1 = wb_buf.data() + static_cast<size_t>(ly + 1) * ww;
            const float* wp2 = wb_buf.data() + static_cast<size_t>(ly + 2) * ww;
            const float* wp3 = wb_buf.data() + static_cast<size_t>(ly + 3) * ww;
            C = w0[lx];
            NW = wm1[lx - 1]; SE = wp1[lx + 1];
            NE = wm1[lx + 1]; SW = wp1[lx - 1];
            NW2 = wm2[lx - 2]; SE2 = wp2[lx + 2];
            NE2 = wm2[lx + 2]; SW2 = wp2[lx - 2];
            NW3 = wm3[lx - 3]; SE3 = wp3[lx + 3];
            NE3 = wm3[lx + 3]; SW3 = wp3[lx - 3];
            g_N = g_buf[static_cast<size_t>(ly - 1) * ww + lx];
            g_S = g_buf[static_cast<size_t>(ly + 1) * ww + lx];
            g_W = g_buf[static_cast<size_t>(ly)     * ww + (lx - 1)];
            g_E = g_buf[static_cast<size_t>(ly)     * ww + (lx + 1)];
        } else {
            C = sample_clamped(wb_buf, ww, wh, ly, lx);
            NW = sample_clamped(wb_buf, ww, wh, ly - 1, lx - 1);
            SE = sample_clamped(wb_buf, ww, wh, ly + 1, lx + 1);
            NE = sample_clamped(wb_buf, ww, wh, ly - 1, lx + 1);
            SW = sample_clamped(wb_buf, ww, wh, ly + 1, lx - 1);
            NW2 = sample_clamped(wb_buf, ww, wh, ly - 2, lx - 2);
            SE2 = sample_clamped(wb_buf, ww, wh, ly + 2, lx + 2);
            NE2 = sample_clamped(wb_buf, ww, wh, ly - 2, lx + 2);
            SW2 = sample_clamped(wb_buf, ww, wh, ly + 2, lx - 2);
            NW3 = sample_clamped(wb_buf, ww, wh, ly - 3, lx - 3);
            SE3 = sample_clamped(wb_buf, ww, wh, ly + 3, lx + 3);
            NE3 = sample_clamped(wb_buf, ww, wh, ly - 3, lx + 3);
            SW3 = sample_clamped(wb_buf, ww, wh, ly + 3, lx - 3);
            g_N = sample_clamped(g_buf, ww, wh, ly - 1, lx);
            g_S = sample_clamped(g_buf, ww, wh, ly + 1, lx);
            g_W = sample_clamped(g_buf, ww, wh, ly, lx - 1);
            g_E = sample_clamped(g_buf, ww, wh, ly, lx + 1);
        }

        const float p1 = 2.0f * C - NW2 - SE2;
        const float p2 = NW - SE;
        const float p3 = 2.0f * NW - NW3 - SE;
        const float p4 = 2.0f * SE - SE3 - NW;
        const float p5 = g_N - g_E;
        const float p6 = g_W - g_S;
        const float P_Stat = kEps + p1 * p1 + p2 * p2 + 0.25f * (p3 * p3 + p4 * p4) + 0.5f * (p5 * p5 + p6 * p6);

        const float q1 = 2.0f * C - NE2 - SW2;
        const float q2 = NE - SW;
        const float q3 = 2.0f * NE - NE3 - SW;
        const float q4 = 2.0f * SW - SW3 - NE;
        const float q5 = g_N - g_W;
        const float q6 = g_S - g_E;
        const float Q_Stat = kEps + q1 * q1 + q2 * q2 + 0.25f * (q3 * q3 + q4 * q4) + 0.5f * (q5 * q5 + q6 * q6);

        return P_Stat / (P_Stat + Q_Stat);
    };

    for (int ly = 0; ly < wh; ++ly) {
        float* prow = pq_raw.data() + static_cast<size_t>(ly) * ww;
        if (ly >= 3 && ly < wh - 3 && ww >= 7) {
            for (int lx = 0; lx < 3; ++lx) prow[lx] = compute_pq_at(ly, lx, true);
            for (int lx = 3; lx < ww - 3; ++lx) prow[lx] = compute_pq_at(ly, lx, false);
            for (int lx = ww - 3; lx < ww; ++lx) prow[lx] = compute_pq_at(ly, lx, true);
        } else {
            for (int lx = 0; lx < ww; ++lx) prow[lx] = compute_pq_at(ly, lx, true);
        }
    }

    // Pass 4b: 3x3 Gaussian smooth [1,2,1; 2,4,2; 1,2,1]/16 -> pq_disc
    for (int ly = 0; ly < wh; ++ly) {
        float* drow = pq_disc.data() + static_cast<size_t>(ly) * ww;
        if (ly >= 1 && ly < wh - 1 && ww >= 3) {
            const float* rm1 = pq_raw.data() + static_cast<size_t>(ly - 1) * ww;
            const float* r0  = pq_raw.data() + static_cast<size_t>(ly)     * ww;
            const float* rp1 = pq_raw.data() + static_cast<size_t>(ly + 1) * ww;
            drow[0] = r0[0];
            for (int lx = 1; lx < ww - 1; ++lx) {
                drow[lx] = (rm1[lx - 1] + 2.0f * rm1[lx] + rm1[lx + 1] +
                            2.0f * r0[lx - 1] + 4.0f * r0[lx] + 2.0f * r0[lx + 1] +
                            rp1[lx - 1] + 2.0f * rp1[lx] + rp1[lx + 1]) * 0.0625f;
            }
            drow[ww - 1] = r0[ww - 1];
        } else {
            for (int lx = 0; lx < ww; ++lx) {
                drow[lx] = (sample_clamped(pq_raw, ww, wh, ly - 1, lx - 1) +
                            2.0f * sample_clamped(pq_raw, ww, wh, ly - 1, lx) +
                            sample_clamped(pq_raw, ww, wh, ly - 1, lx + 1) +
                            2.0f * sample_clamped(pq_raw, ww, wh, ly, lx - 1) +
                            4.0f * pq_raw[static_cast<size_t>(ly) * ww + lx] +
                            2.0f * sample_clamped(pq_raw, ww, wh, ly, lx + 1) +
                            sample_clamped(pq_raw, ww, wh, ly + 1, lx - 1) +
                            2.0f * sample_clamped(pq_raw, ww, wh, ly + 1, lx) +
                            sample_clamped(pq_raw, ww, wh, ly + 1, lx + 1)) * 0.0625f;
            }
        }
    }

    // Pass 4c: Diagonal P/Q color-difference R at B sites and B at R sites using pq_disc
    for (int ly = 0; ly < wh; ++ly) {
        const int gy = wy0 + ly;
        float* rr = r_buf.data() + static_cast<size_t>(ly) * ww;
        float* br = b_buf.data() + static_cast<size_t>(ly) * ww;
        const float* wr = wb_buf.data() + static_cast<size_t>(ly) * ww;
        const float* gr = g_buf.data() + static_cast<size_t>(ly) * ww;
        const float* pd = pq_disc.data() + static_cast<size_t>(ly) * ww;
        const bool interior_y = (ly >= 1 && ly < wh - 1 && ww >= 3);
        for (int lx = 0; lx < ww; ++lx) {
            const int ph = cfa_phase(gy, wx0 + lx, cid);
            if (is_green(ph)) {
                rr[lx] = 0.0f;
                br[lx] = 0.0f;
                continue;
            }
            float c_NW, c_NE, c_SW, c_SE;
            float g_NW, g_NE, g_SW, g_SE;
            if (interior_y && lx >= 1 && lx < ww - 1) {
                const size_t rm1 = static_cast<size_t>(ly - 1) * ww;
                const size_t rp1 = static_cast<size_t>(ly + 1) * ww;
                c_NW = wb_buf[rm1 + lx - 1]; c_NE = wb_buf[rm1 + lx + 1];
                c_SW = wb_buf[rp1 + lx - 1]; c_SE = wb_buf[rp1 + lx + 1];
                g_NW = g_buf[rm1 + lx - 1];  g_NE = g_buf[rm1 + lx + 1];
                g_SW = g_buf[rp1 + lx - 1];  g_SE = g_buf[rp1 + lx + 1];
            } else {
                c_NW = sample_clamped(wb_buf, ww, wh, ly - 1, lx - 1);
                c_NE = sample_clamped(wb_buf, ww, wh, ly - 1, lx + 1);
                c_SW = sample_clamped(wb_buf, ww, wh, ly + 1, lx - 1);
                c_SE = sample_clamped(wb_buf, ww, wh, ly + 1, lx + 1);
                g_NW = sample_clamped(g_buf, ww, wh, ly - 1, lx - 1);
                g_NE = sample_clamped(g_buf, ww, wh, ly - 1, lx + 1);
                g_SW = sample_clamped(g_buf, ww, wh, ly + 1, lx - 1);
                g_SE = sample_clamped(g_buf, ww, wh, ly + 1, lx + 1);
            }

            const float pq_d = pd[lx];
            const float P_Est = 0.5f * ((c_NW - g_NW) + (c_SE - g_SE));
            const float Q_Est = 0.5f * ((c_NE - g_NE) + (c_SW - g_SW));
            const float opp = std::max(0.0f, gr[lx] + (1.0f - pq_d) * P_Est + pq_d * Q_Est);

            if (ph == 0) {
                rr[lx] = wr[lx];
                br[lx] = opp;
            } else {
                rr[lx] = opp;
                br[lx] = wr[lx];
            }
        }
    }

    // Pass 5: Directional V/H color-difference R & B at G sites
    auto resolve_rb_at_g = [&](int ly, int lx, bool interior, float G_C, float vhd, float& R_val, float& B_val) {
        float r_N, r_S, r_W, r_E, b_N, b_S, b_W, b_E, g_N, g_S, g_W, g_E;
        if (interior) {
            const size_t rm1 = static_cast<size_t>(ly - 1) * ww;
            const size_t r0  = static_cast<size_t>(ly)     * ww;
            const size_t rp1 = static_cast<size_t>(ly + 1) * ww;
            r_N = r_buf[rm1 + lx]; r_S = r_buf[rp1 + lx];
            r_W = r_buf[r0 + lx - 1]; r_E = r_buf[r0 + lx + 1];
            b_N = b_buf[rm1 + lx]; b_S = b_buf[rp1 + lx];
            b_W = b_buf[r0 + lx - 1]; b_E = b_buf[r0 + lx + 1];
            g_N = g_buf[rm1 + lx]; g_S = g_buf[rp1 + lx];
            g_W = g_buf[r0 + lx - 1]; g_E = g_buf[r0 + lx + 1];
        } else {
            r_N = sample_clamped(r_buf, ww, wh, ly - 1, lx);
            r_S = sample_clamped(r_buf, ww, wh, ly + 1, lx);
            r_W = sample_clamped(r_buf, ww, wh, ly, lx - 1);
            r_E = sample_clamped(r_buf, ww, wh, ly, lx + 1);
            b_N = sample_clamped(b_buf, ww, wh, ly - 1, lx);
            b_S = sample_clamped(b_buf, ww, wh, ly + 1, lx);
            b_W = sample_clamped(b_buf, ww, wh, ly, lx - 1);
            b_E = sample_clamped(b_buf, ww, wh, ly, lx + 1);
            g_N = sample_clamped(g_buf, ww, wh, ly - 1, lx);
            g_S = sample_clamped(g_buf, ww, wh, ly + 1, lx);
            g_W = sample_clamped(g_buf, ww, wh, ly, lx - 1);
            g_E = sample_clamped(g_buf, ww, wh, ly, lx + 1);
        }
        const float cdR_V = 0.5f * ((r_N - g_N) + (r_S - g_S));
        const float cdR_H = 0.5f * ((r_W - g_W) + (r_E - g_E));
        const float cdB_V = 0.5f * ((b_N - g_N) + (b_S - g_S));
        const float cdB_H = 0.5f * ((b_W - g_W) + (b_E - g_E));
        R_val = std::max(0.0f, G_C + (1.0f - vhd) * cdR_V + vhd * cdR_H);
        B_val = std::max(0.0f, G_C + (1.0f - vhd) * cdB_V + vhd * cdB_H);
    };

    if (!do_chroma_pass) {
        for (int gy = y0; gy < y1; ++gy) {
            const int ly = gy - wy0;
            const bool interior_y = (ly >= 1 && ly < wh - 1 && ww >= 3);
            float* dst = out_rgb_wb + static_cast<size_t>(gy - y0) * out_row_stride_floats;
            for (int gx = x0; gx < x1; ++gx) {
                const int lx = gx - wx0;
                const int ph = cfa_phase(gy, gx, cid);
                const size_t idx = static_cast<size_t>(ly) * ww + lx;
                const float G_C = g_buf[idx];
                float R_val, B_val;
                if (!is_green(ph)) {
                    R_val = r_buf[idx];
                    B_val = b_buf[idx];
                } else {
                    resolve_rb_at_g(ly, lx, interior_y && lx >= 1 && lx < ww - 1, G_C, vh_disc[idx], R_val, B_val);
                }
                const size_t oidx = static_cast<size_t>(gx - x0) * 3;
                dst[oidx + 0] = R_val;
                dst[oidx + 1] = G_C;
                dst[oidx + 2] = B_val;
            }
        }
        return;
    }

    // Pass 5 + 6a: Resolve full RGB over padded window and convert to sqrt-WB (Y, u=Cb/d, v=Cr/d)
    std::vector<float>& y_buf = sc.y_buf;
    std::vector<float>& u_buf = sc.u_buf;
    std::vector<float>& v_buf = sc.v_buf;
    for (int ly = 0; ly < wh; ++ly) {
        const int gy = wy0 + ly;
        const bool interior_y = (ly >= 1 && ly < wh - 1 && ww >= 3);
        const size_t row = static_cast<size_t>(ly) * ww;
        for (int lx = 0; lx < ww; ++lx) {
            const int ph = cfa_phase(gy, wx0 + lx, cid);
            const size_t idx = row + lx;
            const float G_C = g_buf[idx];
            float R_val, B_val;
            if (!is_green(ph)) {
                R_val = r_buf[idx];
                B_val = b_buf[idx];
            } else {
                resolve_rb_at_g(ly, lx, interior_y && lx >= 1 && lx < ww - 1, G_C, vh_disc[idx], R_val, B_val);
            }
            const float rs = std::sqrt(std::max(0.0f, R_val));
            const float gs = std::sqrt(std::max(0.0f, G_C));
            const float bs = std::sqrt(std::max(0.0f, B_val));
            const float Y  =  0.299000f * rs + 0.587000f * gs + 0.114000f * bs;
            const float Cb = -0.168736f * rs - 0.331264f * gs + 0.500000f * bs;
            const float Cr =  0.500000f * rs - 0.418688f * gs - 0.081312f * bs;
            const float denom = std::max(Y, 0.02f);
            y_buf[idx] = Y;
            u_buf[idx] = Cb / denom;
            v_buf[idx] = Cr / denom;
        }
    }

    // Pass 6a-defringe: Luma-preserving highlight-edge purple/CA defringe in (u, v)
    // Uses separable 5-tap local Y_max/Y_min to isolate backlit high-contrast edges
    // so uniform purple/magenta objects (flowers, signs) remain 100% untouched.
    if (do_defringe) {
        std::vector<float>& ymax_h = wb_buf;
        std::vector<float>& ymin_h = g_buf;
        for (int ly = 0; ly < wh; ++ly) {
            const size_t row = static_cast<size_t>(ly) * ww;
            const float* yr = y_buf.data() + row;
            for (int lx = 0; lx < ww; ++lx) {
                float mx = yr[lx], mn = yr[lx];
                for (int dx = -2; dx <= 2; ++dx) {
                    float v = yr[clamp_i(lx + dx, 0, ww - 1)];
                    if (v > mx) mx = v;
                    if (v < mn) mn = v;
                }
                ymax_h[row + lx] = mx;
                ymin_h[row + lx] = mn;
            }
        }
        for (int ly = 0; ly < wh; ++ly) {
            const size_t row = static_cast<size_t>(ly) * ww;
            for (int lx = 0; lx < ww; ++lx) {
                float mx = ymax_h[row + lx], mn = ymin_h[row + lx];
                for (int dy = -2; dy <= 2; ++dy) {
                    const size_t nrow = static_cast<size_t>(clamp_i(ly + dy, 0, wh - 1)) * ww;
                    float vmx = ymax_h[nrow + lx];
                    float vmn = ymin_h[nrow + lx];
                    if (vmx > mx) mx = vmx;
                    if (vmn < mn) mn = vmn;
                }
                const float contrast = mx - mn;
                const float w_edge = smoothstep_rcd(0.18f, 0.42f, contrast) *
                                     smoothstep_rcd(0.45f, 0.80f, mx);
                if (w_edge > 1e-4f) {
                    const size_t idx = row + lx;
                    const float u = u_buf[idx];
                    const float v = v_buf[idx];
                    // Purple/magenta axial/blooming fringe: both Cb>0 (B>G) and Cr>0 (R>G)
                    const float w_purple = smoothstep_rcd(0.015f, 0.12f, std::min(u, v));
                    // Green/cyan opposite lateral CA fringe on extreme highlight edges
                    const float w_green = 0.45f * smoothstep_rcd(0.03f, 0.18f, std::min(-u, -v)) *
                                          smoothstep_rcd(0.30f, 0.55f, contrast);
                    const float atten = std::min(0.92f, defringe_strength * w_edge * std::max(w_purple, w_green));
                    if (atten > 0.0f) {
                        u_buf[idx] = u * (1.0f - atten);
                        v_buf[idx] = v * (1.0f - atten);
                    }
                }
            }
        }
    }

    if (!do_fcs) {
        for (int gy = y0; gy < y1; ++gy) {
            const int ly = gy - wy0;
            const size_t row = static_cast<size_t>(ly) * ww;
            float* dst = out_rgb_wb + static_cast<size_t>(gy - y0) * out_row_stride_floats;
            for (int gx = x0; gx < x1; ++gx) {
                const int lx = gx - wx0;
                const size_t idx = row + lx;
                const float Y = y_buf[idx];
                const float denom = std::max(Y, 0.02f);
                const float Cb2 = u_buf[idx] * denom;
                const float Cr2 = v_buf[idx] * denom;
                const float R_s = std::max(0.0f, Y + 1.402000f * Cr2);
                const float G_s = std::max(0.0f, Y - 0.344136f * Cb2 - 0.714136f * Cr2);
                const float B_s = std::max(0.0f, Y + 1.772000f * Cb2);
                const size_t oidx = static_cast<size_t>(gx - x0) * 3;
                dst[oidx + 0] = R_s * R_s;
                dst[oidx + 1] = G_s * G_s;
                dst[oidx + 2] = B_s * B_s;
            }
        }
        return;
    }

    // Pass 6b: 3x3 exact median filter on relative chromaticity (u, v) (aliases dead r_buf/b_buf)
    std::vector<float>& u_med = r_buf;
    std::vector<float>& v_med = b_buf;
    for (int ly = 0; ly < wh; ++ly) {
        const size_t row = static_cast<size_t>(ly) * ww;
        if (ly >= 1 && ly < wh - 1 && ww >= 3) {
            const float* um1 = u_buf.data() + static_cast<size_t>(ly - 1) * ww;
            const float* u0  = u_buf.data() + row;
            const float* up1 = u_buf.data() + static_cast<size_t>(ly + 1) * ww;
            const float* vm1 = v_buf.data() + static_cast<size_t>(ly - 1) * ww;
            const float* v0  = v_buf.data() + row;
            const float* vp1 = v_buf.data() + static_cast<size_t>(ly + 1) * ww;
            u_med[row] = u0[0];
            v_med[row] = v0[0];
            int lx = 1;
#if RCD_USE_NEON
            for (; lx + 4 <= ww - 1; lx += 4) {
                float32x4_t mu = median9_neon(
                    vld1q_f32(um1 + lx - 1), vld1q_f32(um1 + lx), vld1q_f32(um1 + lx + 1),
                    vld1q_f32(u0  + lx - 1), vld1q_f32(u0  + lx), vld1q_f32(u0  + lx + 1),
                    vld1q_f32(up1 + lx - 1), vld1q_f32(up1 + lx), vld1q_f32(up1 + lx + 1));
                float32x4_t mv = median9_neon(
                    vld1q_f32(vm1 + lx - 1), vld1q_f32(vm1 + lx), vld1q_f32(vm1 + lx + 1),
                    vld1q_f32(v0  + lx - 1), vld1q_f32(v0  + lx), vld1q_f32(v0  + lx + 1),
                    vld1q_f32(vp1 + lx - 1), vld1q_f32(vp1 + lx), vld1q_f32(vp1 + lx + 1));
                vst1q_f32(u_med.data() + row + lx, mu);
                vst1q_f32(v_med.data() + row + lx, mv);
            }
#endif
            for (; lx < ww - 1; ++lx) {
                u_med[row + lx] = median9(um1[lx - 1], um1[lx], um1[lx + 1],
                                          u0[lx - 1],  u0[lx],  u0[lx + 1],
                                          up1[lx - 1], up1[lx], up1[lx + 1]);
                v_med[row + lx] = median9(vm1[lx - 1], vm1[lx], vm1[lx + 1],
                                          v0[lx - 1],  v0[lx],  v0[lx + 1],
                                          vp1[lx - 1], vp1[lx], vp1[lx + 1]);
            }
            u_med[row + ww - 1] = u0[ww - 1];
            v_med[row + ww - 1] = v0[ww - 1];
        } else {
            for (int lx = 0; lx < ww; ++lx) {
                u_med[row + lx] = median9(
                    sample_clamped(u_buf, ww, wh, ly - 1, lx - 1),
                    sample_clamped(u_buf, ww, wh, ly - 1, lx),
                    sample_clamped(u_buf, ww, wh, ly - 1, lx + 1),
                    sample_clamped(u_buf, ww, wh, ly,     lx - 1),
                    u_buf[row + lx],
                    sample_clamped(u_buf, ww, wh, ly,     lx + 1),
                    sample_clamped(u_buf, ww, wh, ly + 1, lx - 1),
                    sample_clamped(u_buf, ww, wh, ly + 1, lx),
                    sample_clamped(u_buf, ww, wh, ly + 1, lx + 1));
                v_med[row + lx] = median9(
                    sample_clamped(v_buf, ww, wh, ly - 1, lx - 1),
                    sample_clamped(v_buf, ww, wh, ly - 1, lx),
                    sample_clamped(v_buf, ww, wh, ly - 1, lx + 1),
                    sample_clamped(v_buf, ww, wh, ly,     lx - 1),
                    v_buf[row + lx],
                    sample_clamped(v_buf, ww, wh, ly,     lx + 1),
                    sample_clamped(v_buf, ww, wh, ly + 1, lx - 1),
                    sample_clamped(v_buf, ww, wh, ly + 1, lx),
                    sample_clamped(v_buf, ww, wh, ly + 1, lx + 1));
            }
        }
    }

    // Pass 6c: Separable 5-tap rational chroma bilateral (aliases dead vh_raw/vh_disc)
    static constexpr float kWs[5] = {0.36f, 0.77f, 1.00f, 0.77f, 0.36f};
    const float half_inv_2s2 = 0.25f / (fcs_sigma_uv * fcs_sigma_uv);

    std::vector<float>& u_h = vh_raw;
    std::vector<float>& v_h = vh_disc;
    for (int ly = 0; ly < wh; ++ly) {
        const size_t row = static_cast<size_t>(ly) * ww;
        const float* ur = u_med.data() + row;
        const float* vr = v_med.data() + row;
        float* uh_row = u_h.data() + row;
        float* vh_row = v_h.data() + row;
        auto do_h_scalar = [&](int lx) {
            const float uc = ur[lx];
            const float vc = vr[lx];
            float au = uc, av = vc, aw = 1.0f;  // dx == 0 -> w = 1.0
            for (int dx = -2; dx <= 2; ++dx) {
                if (dx == 0) continue;
                const int lx2 = clamp_i(lx + dx, 0, ww - 1);
                const float nu = ur[lx2];
                const float nv = vr[lx2];
                const float du = nu - uc;
                const float dv = nv - vc;
                const float t = 1.0f / (1.0f + (du * du + dv * dv) * half_inv_2s2);
                const float w = kWs[dx + 2] * t * t;
                au += w * nu;
                av += w * nv;
                aw += w;
            }
            const float iaw = 1.0f / aw;
            uh_row[lx] = au * iaw;
            vh_row[lx] = av * iaw;
        };
        if (ww >= 8) {
            do_h_scalar(0);
            do_h_scalar(1);
            int lx = 2;
#if RCD_USE_NEON && defined(__aarch64__)
            const float32x4_t v_one = vdupq_n_f32(1.0f);
            const float32x4_t v_h2s = vdupq_n_f32(half_inv_2s2);
            const float32x4_t v_w0 = vdupq_n_f32(kWs[0]);
            const float32x4_t v_w1 = vdupq_n_f32(kWs[1]);
            for (; lx + 4 <= ww - 2; lx += 4) {
                float32x4_t uc = vld1q_f32(ur + lx);
                float32x4_t vc = vld1q_f32(vr + lx);
                float32x4_t au = uc;
                float32x4_t av = vc;
                float32x4_t aw = v_one;
                auto acc_tap = [&](int dx, float32x4_t vw) {
                    float32x4_t nu = vld1q_f32(ur + lx + dx);
                    float32x4_t nv = vld1q_f32(vr + lx + dx);
                    float32x4_t du = vsubq_f32(nu, uc);
                    float32x4_t dv = vsubq_f32(nv, vc);
                    float32x4_t d2 = vfmaq_f32(vmulq_f32(du, du), dv, dv);
                    float32x4_t t = vdivq_f32(v_one, vfmaq_f32(v_one, d2, v_h2s));
                    float32x4_t w = vmulq_f32(vw, vmulq_f32(t, t));
                    au = vfmaq_f32(au, w, nu);
                    av = vfmaq_f32(av, w, nv);
                    aw = vaddq_f32(aw, w);
                };
                acc_tap(-2, v_w0);
                acc_tap(-1, v_w1);
                acc_tap( 1, v_w1);
                acc_tap( 2, v_w0);
                vst1q_f32(uh_row + lx, vdivq_f32(au, aw));
                vst1q_f32(vh_row + lx, vdivq_f32(av, aw));
            }
#endif
            for (; lx < ww - 2; ++lx) do_h_scalar(lx);
            do_h_scalar(ww - 2);
            do_h_scalar(ww - 1);
        } else {
            for (int lx = 0; lx < ww; ++lx) do_h_scalar(lx);
        }
    }

    for (int gy = y0; gy < y1; ++gy) {
        const int ly = gy - wy0;
        const size_t row = static_cast<size_t>(ly) * ww;
        const float* uh_m2 = u_h.data() + static_cast<size_t>(clamp_i(ly - 2, 0, wh - 1)) * ww;
        const float* uh_m1 = u_h.data() + static_cast<size_t>(clamp_i(ly - 1, 0, wh - 1)) * ww;
        const float* uh_0  = u_h.data() + row;
        const float* uh_p1 = u_h.data() + static_cast<size_t>(clamp_i(ly + 1, 0, wh - 1)) * ww;
        const float* uh_p2 = u_h.data() + static_cast<size_t>(clamp_i(ly + 2, 0, wh - 1)) * ww;
        const float* vh_m2 = v_h.data() + static_cast<size_t>(clamp_i(ly - 2, 0, wh - 1)) * ww;
        const float* vh_m1 = v_h.data() + static_cast<size_t>(clamp_i(ly - 1, 0, wh - 1)) * ww;
        const float* vh_0  = v_h.data() + row;
        const float* vh_p1 = v_h.data() + static_cast<size_t>(clamp_i(ly + 1, 0, wh - 1)) * ww;
        const float* vh_p2 = v_h.data() + static_cast<size_t>(clamp_i(ly + 2, 0, wh - 1)) * ww;
        const float* u_orig = u_buf.data() + row;
        const float* v_orig = v_buf.data() + row;
        const float* y_row  = y_buf.data() + row;
        float* dst = out_rgb_wb + static_cast<size_t>(gy - y0) * out_row_stride_floats;

        int gx = x0;
#if RCD_USE_NEON && defined(__aarch64__)
        const float32x4_t v_one = vdupq_n_f32(1.0f);
        const float32x4_t v_zero = vdupq_n_f32(0.0f);
        const float32x4_t v_h2s = vdupq_n_f32(half_inv_2s2);
        const float32x4_t v_w0 = vdupq_n_f32(kWs[0]);
        const float32x4_t v_w1 = vdupq_n_f32(kWs[1]);
        const float32x4_t v_fcs = vdupq_n_f32(fcs_strength);
        const float32x4_t v_dmin = vdupq_n_f32(0.02f);
        const float32x4_t v_c1402 = vdupq_n_f32(1.402000f);
        const float32x4_t v_c0344 = vdupq_n_f32(-0.344136f);
        const float32x4_t v_c0714 = vdupq_n_f32(-0.714136f);
        const float32x4_t v_c1772 = vdupq_n_f32(1.772000f);
        for (; gx + 4 <= x1; gx += 4) {
            const int lx = gx - wx0;
            float32x4_t uc = vld1q_f32(uh_0 + lx);
            float32x4_t vc = vld1q_f32(vh_0 + lx);
            float32x4_t au = uc;
            float32x4_t av = vc;
            float32x4_t aw = v_one;
            auto acc_vtap = [&](const float* up, const float* vp, float32x4_t vw) {
                float32x4_t nu = vld1q_f32(up + lx);
                float32x4_t nv = vld1q_f32(vp + lx);
                float32x4_t du = vsubq_f32(nu, uc);
                float32x4_t dv = vsubq_f32(nv, vc);
                float32x4_t d2 = vfmaq_f32(vmulq_f32(du, du), dv, dv);
                float32x4_t t = vdivq_f32(v_one, vfmaq_f32(v_one, d2, v_h2s));
                float32x4_t w = vmulq_f32(vw, vmulq_f32(t, t));
                au = vfmaq_f32(au, w, nu);
                av = vfmaq_f32(av, w, nv);
                aw = vaddq_f32(aw, w);
            };
            acc_vtap(uh_m2, vh_m2, v_w0);
            acc_vtap(uh_m1, vh_m1, v_w1);
            acc_vtap(uh_p1, vh_p1, v_w1);
            acc_vtap(uh_p2, vh_p2, v_w0);
            float32x4_t uf = vdivq_f32(au, aw);
            float32x4_t vf = vdivq_f32(av, aw);
            float32x4_t u0 = vld1q_f32(u_orig + lx);
            float32x4_t v0 = vld1q_f32(v_orig + lx);
            float32x4_t u_out = vfmaq_f32(u0, v_fcs, vsubq_f32(uf, u0));
            float32x4_t v_out = vfmaq_f32(v0, v_fcs, vsubq_f32(vf, v0));
            float32x4_t Y = vld1q_f32(y_row + lx);
            float32x4_t denom = vmaxq_f32(Y, v_dmin);
            float32x4_t Cb2 = vmulq_f32(u_out, denom);
            float32x4_t Cr2 = vmulq_f32(v_out, denom);
            float32x4_t Rs = vmaxq_f32(v_zero, vfmaq_f32(Y, v_c1402, Cr2));
            float32x4_t Gs = vmaxq_f32(v_zero, vfmaq_f32(vfmaq_f32(Y, v_c0344, Cb2), v_c0714, Cr2));
            float32x4_t Bs = vmaxq_f32(v_zero, vfmaq_f32(Y, v_c1772, Cb2));
            float32x4x3_t rgb;
            rgb.val[0] = vmulq_f32(Rs, Rs);
            rgb.val[1] = vmulq_f32(Gs, Gs);
            rgb.val[2] = vmulq_f32(Bs, Bs);
            vst3q_f32(dst + static_cast<size_t>(gx - x0) * 3, rgb);
        }
#endif
        for (; gx < x1; ++gx) {
            const int lx = gx - wx0;
            const size_t idx = row + lx;
            const float uc = uh_0[lx];
            const float vc = vh_0[lx];
            float au = uc, av = vc, aw = 1.0f;
            const float* ups[4] = {uh_m2, uh_m1, uh_p1, uh_p2};
            const float* vps[4] = {vh_m2, vh_m1, vh_p1, vh_p2};
            const float ws[4]   = {kWs[0], kWs[1], kWs[3], kWs[4]};
            for (int k = 0; k < 4; ++k) {
                const float nu = ups[k][lx];
                const float nv = vps[k][lx];
                const float du = nu - uc;
                const float dv = nv - vc;
                const float t = 1.0f / (1.0f + (du * du + dv * dv) * half_inv_2s2);
                const float w = ws[k] * t * t;
                au += w * nu;
                av += w * nv;
                aw += w;
            }
            const float iaw = 1.0f / aw;
            const float uf = au * iaw;
            const float vf = av * iaw;
            const float u_out = u_buf[idx] + fcs_strength * (uf - u_buf[idx]);
            const float v_out = v_buf[idx] + fcs_strength * (vf - v_buf[idx]);
            const float Y = y_buf[idx];
            const float denom = std::max(Y, 0.02f);
            const float Cb2 = u_out * denom;
            const float Cr2 = v_out * denom;
            const float R_s = std::max(0.0f, Y + 1.402000f * Cr2);
            const float G_s = std::max(0.0f, Y - 0.344136f * Cb2 - 0.714136f * Cr2);
            const float B_s = std::max(0.0f, Y + 1.772000f * Cb2);
            const size_t oidx = static_cast<size_t>(gx - x0) * 3;
            dst[oidx + 0] = R_s * R_s;
            dst[oidx + 1] = G_s * G_s;
            dst[oidx + 2] = B_s * B_s;
        }
    }
}

}  // namespace

void rcd_demosaic_wb_band(const float* src_bayer,
                          int W, int H, int cfa_id,
                          float wb_r, float wb_g, float wb_b,
                          int y0, int y1, int x0, int x1,
                          float* out_rgb_wb,
                          float fcs_strength,
                          float fcs_sigma_uv,
                          float defringe_strength) {
    if (!src_bayer || !out_rgb_wb || W < 4 || H < 4 || y1 <= y0 || x1 <= x0) return;

    fcs_strength = std::min(1.0f, std::max(0.0f, fcs_strength));
    fcs_sigma_uv = std::max(0.01f, fcs_sigma_uv);
    defringe_strength = std::min(1.0f, std::max(0.0f, defringe_strength));

    // L2-cache-friendly 2D horizontal tiling with thread-local scratch reuse
    // (cuts per-thread working set from ~25 MB to < 1 MB and eliminates ~750 malloc/free/shot)
#ifndef __MINGW32__
    thread_local
#endif
    RcdScratch scratch;
    const int out_row_stride_floats = (x1 - x0) * 3;
    constexpr int kTileW = 256;
    for (int tx0 = x0; tx0 < x1; tx0 += kTileW) {
        const int tx1 = std::min(x1, tx0 + kTileW);
        rcd_demosaic_wb_tile(src_bayer, W, H, cfa_id, wb_r, wb_g, wb_b,
                             y0, y1, tx0, tx1,
                             out_rgb_wb + static_cast<size_t>(tx0 - x0) * 3,
                             out_row_stride_floats,
                             fcs_strength, fcs_sigma_uv, defringe_strength,
                             scratch);
    }
}

}  // namespace sm8650
