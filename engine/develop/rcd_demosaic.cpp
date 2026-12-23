#include "rcd_demosaic.h"

#include <algorithm>
#include <cmath>
#include <vector>

namespace sm8650 {

namespace {

inline int clamp_i(int v, int lo, int hi) {
    return v < lo ? lo : (v > hi ? hi : v);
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

}  // namespace

void rcd_demosaic_wb_band(const float* src_bayer,
                          int W, int H, int cfa_id,
                          float wb_r, float wb_g, float wb_b,
                          int y0, int y1, int x0, int x1,
                          float* out_rgb_wb) {
    if (!src_bayer || !out_rgb_wb || W < 4 || H < 4 || y1 <= y0 || x1 <= x0) return;

    const int cid = cfa_id & 3;
    const float wb_tbl[4] = {wb_r, wb_g, wb_g, wb_b};

    constexpr int kHalo = 8;
    constexpr float kEps = 1e-10f;

    const int wy0 = std::max(0, y0 - kHalo);
    const int wy1 = std::min(H, y1 + kHalo);
    const int wx0 = std::max(0, x0 - kHalo);
    const int wx1 = std::min(W, x1 + kHalo);
    const int wh = wy1 - wy0;
    const int ww = wx1 - wx0;
    const size_t n_win = static_cast<size_t>(wh) * static_cast<size_t>(ww);

    std::vector<float> wb_buf(n_win);
    std::vector<float> lpf_buf(n_win);
    std::vector<float> vh_raw(n_win);
    std::vector<float> vh_disc(n_win);
    std::vector<float> g_buf(n_win);
    std::vector<float> r_buf(n_win);
    std::vector<float> b_buf(n_win);

    // Pass 0: WB pre-scale in padded window
    for (int ly = 0; ly < wh; ++ly) {
        const int gy = wy0 + ly;
        const float* srow = src_bayer + static_cast<size_t>(gy) * W;
        float* drow = wb_buf.data() + static_cast<size_t>(ly) * ww;
        for (int lx = 0; lx < ww; ++lx) {
            const int gx = wx0 + lx;
            const int ph = cfa_phase(gy, gx, cid);
            drow[lx] = std::max(0.0f, srow[gx]) * wb_tbl[ph];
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

    // Pass 4: Diagonal P/Q color-difference R at B sites and B at R sites
    for (int ly = 0; ly < wh; ++ly) {
        const int gy = wy0 + ly;
        float* rr = r_buf.data() + static_cast<size_t>(ly) * ww;
        float* br = b_buf.data() + static_cast<size_t>(ly) * ww;
        const float* wr = wb_buf.data() + static_cast<size_t>(ly) * ww;
        const float* gr = g_buf.data() + static_cast<size_t>(ly) * ww;
        const bool interior_y = (ly >= 1 && ly < wh - 1 && ww >= 3);
        for (int lx = 0; lx < ww; ++lx) {
            const int ph = cfa_phase(gy, wx0 + lx, cid);
            if (is_green(ph)) {
                rr[lx] = 0.0f;
                br[lx] = 0.0f;
                continue;
            }
            float c_NW, c_NE, c_SW, c_SE;
            float g_NW, g_NE, g_SW, g_SE, g_N, g_S, g_W, g_E;
            if (interior_y && lx >= 1 && lx < ww - 1) {
                const size_t rm1 = static_cast<size_t>(ly - 1) * ww;
                const size_t r0  = static_cast<size_t>(ly)     * ww;
                const size_t rp1 = static_cast<size_t>(ly + 1) * ww;
                c_NW = wb_buf[rm1 + lx - 1]; c_NE = wb_buf[rm1 + lx + 1];
                c_SW = wb_buf[rp1 + lx - 1]; c_SE = wb_buf[rp1 + lx + 1];
                g_NW = g_buf[rm1 + lx - 1];  g_NE = g_buf[rm1 + lx + 1];
                g_SW = g_buf[rp1 + lx - 1];  g_SE = g_buf[rp1 + lx + 1];
                g_N  = g_buf[rm1 + lx];      g_S  = g_buf[rp1 + lx];
                g_W  = g_buf[r0  + lx - 1];  g_E  = g_buf[r0  + lx + 1];
            } else {
                c_NW = sample_clamped(wb_buf, ww, wh, ly - 1, lx - 1);
                c_NE = sample_clamped(wb_buf, ww, wh, ly - 1, lx + 1);
                c_SW = sample_clamped(wb_buf, ww, wh, ly + 1, lx - 1);
                c_SE = sample_clamped(wb_buf, ww, wh, ly + 1, lx + 1);
                g_NW = sample_clamped(g_buf, ww, wh, ly - 1, lx - 1);
                g_NE = sample_clamped(g_buf, ww, wh, ly - 1, lx + 1);
                g_SW = sample_clamped(g_buf, ww, wh, ly + 1, lx - 1);
                g_SE = sample_clamped(g_buf, ww, wh, ly + 1, lx + 1);
                g_N  = sample_clamped(g_buf, ww, wh, ly - 1, lx);
                g_S  = sample_clamped(g_buf, ww, wh, ly + 1, lx);
                g_W  = sample_clamped(g_buf, ww, wh, ly, lx - 1);
                g_E  = sample_clamped(g_buf, ww, wh, ly, lx + 1);
            }

            const float P_Grad = kEps + std::fabs(c_NW - c_SE) + std::fabs(g_NW - g_SE) +
                                 0.5f * (std::fabs(g_N - g_E) + std::fabs(g_W - g_S));
            const float Q_Grad = kEps + std::fabs(c_NE - c_SW) + std::fabs(g_NE - g_SW) +
                                 0.5f * (std::fabs(g_N - g_W) + std::fabs(g_S - g_E));
            const float p2 = P_Grad * P_Grad;
            const float q2 = Q_Grad * Q_Grad;
            const float pq_dir = p2 / (p2 + q2);

            const float P_Est = 0.5f * ((c_NW - g_NW) + (c_SE - g_SE));
            const float Q_Est = 0.5f * ((c_NE - g_NE) + (c_SW - g_SW));
            const float opp = std::max(0.0f, gr[lx] + (1.0f - pq_dir) * P_Est + pq_dir * Q_Est);

            if (ph == 0) {
                rr[lx] = wr[lx];
                br[lx] = opp;
            } else {
                rr[lx] = opp;
                br[lx] = wr[lx];
            }
        }
    }

    // Pass 5: Directional V/H color-difference R & B at G sites, write final output band
    const int out_w = x1 - x0;
    for (int gy = y0; gy < y1; ++gy) {
        const int ly = gy - wy0;
        const bool interior_y = (ly >= 1 && ly < wh - 1 && ww >= 3);
        float* dst = out_rgb_wb + static_cast<size_t>(gy - y0) * out_w * 3;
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
                float r_N, r_S, r_W, r_E, b_N, b_S, b_W, b_E, g_N, g_S, g_W, g_E;
                if (interior_y && lx >= 1 && lx < ww - 1) {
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
                const float vhd = vh_disc[idx];
                const float cdR_V = 0.5f * ((r_N - g_N) + (r_S - g_S));
                const float cdR_H = 0.5f * ((r_W - g_W) + (r_E - g_E));
                const float cdB_V = 0.5f * ((b_N - g_N) + (b_S - g_S));
                const float cdB_H = 0.5f * ((b_W - g_W) + (b_E - g_E));
                R_val = std::max(0.0f, G_C + (1.0f - vhd) * cdR_V + vhd * cdR_H);
                B_val = std::max(0.0f, G_C + (1.0f - vhd) * cdB_V + vhd * cdB_H);
            }
            const size_t oidx = static_cast<size_t>(gx - x0) * 3;
            dst[oidx + 0] = R_val;
            dst[oidx + 1] = G_C;
            dst[oidx + 2] = B_val;
        }
    }
}

}  // namespace sm8650
