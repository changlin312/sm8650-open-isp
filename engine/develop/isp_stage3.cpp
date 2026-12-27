#include "isp_stage3.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <thread>
#include <vector>

namespace sm8650 {

namespace {

inline float clamp01(float v) {
    return v < 0.0f ? 0.0f : (v > 1.0f ? 1.0f : v);
}

inline int clamp_i(int v, int lo, int hi) {
    return v < lo ? lo : (v > hi ? hi : v);
}

const uint8_t* get_srgb_lut() {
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

void build_cam_to_srgb_matrix(const float cm1_f[9], float out_m[9]) {
    // Identity default
    out_m[0] = 1.0f; out_m[1] = 0.0f; out_m[2] = 0.0f;
    out_m[3] = 0.0f; out_m[4] = 1.0f; out_m[5] = 0.0f;
    out_m[6] = 0.0f; out_m[7] = 0.0f; out_m[8] = 1.0f;

    bool any_nonzero = false;
    double cm1[9];
    for (int i = 0; i < 9; ++i) {
        cm1[i] = static_cast<double>(cm1_f[i]);
        if (std::fabs(cm1[i]) > 1e-6) any_nonzero = true;
    }
    if (!any_nonzero) return;

    double cam_to_xyz[9];
    if (!invert_3x3(cm1, cam_to_xyz)) return;

    static const double kXyzD50ToSrgbD65[9] = {
         3.1338561, -1.6168667, -0.4906146,
        -0.9787684,  1.9161415,  0.0334540,
         0.0719453, -0.2289914,  1.4052427
    };

    double prod[9] = {};
    for (int r = 0; r < 3; ++r) {
        for (int c = 0; c < 3; ++c) {
            double s = 0.0;
            for (int k = 0; k < 3; ++k) {
                s += kXyzD50ToSrgbD65[r * 3 + k] * cam_to_xyz[k * 3 + c];
            }
            prod[r * 3 + c] = s;
        }
    }

    // Normalize each row so neutral [1,1,1] stays neutral [1,1,1]
    for (int r = 0; r < 3; ++r) {
        double rs = prod[r * 3 + 0] + prod[r * 3 + 1] + prod[r * 3 + 2];
        if (std::fabs(rs) < 1e-6) return;
        double irs = 1.0 / rs;
        out_m[r * 3 + 0] = static_cast<float>(prod[r * 3 + 0] * irs);
        out_m[r * 3 + 1] = static_cast<float>(prod[r * 3 + 1] * irs);
        out_m[r * 3 + 2] = static_cast<float>(prod[r * 3 + 2] * irs);
    }
}

// Phase enum for exact Malvar-He-Cutler 5x5 directional green weights:
//   0 = R, 1 = G_R (G on R row: R left/right, B up/down),
//   2 = G_B (G on B row: B left/right, R up/down), 3 = B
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

// LSC channel mapping matches Camera2 LensShadingMap [R, G_even, G_odd, B]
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

}  // namespace

bool develop_stage3_srgb(const float* bayer_01,
                         const Stage3Params& p,
                         uint8_t* out_rgba8,
                         int& out_w,
                         int& out_h) {
    if (!bayer_01 || !out_rgba8 || p.width < 4 || p.height < 4) return false;

    const int W = p.width;
    const int H = p.height;
    const int cfa_id = p.cfa_id & 3;
    const int rot = ((p.orientation_deg % 360) + 360) % 360;
    if (rot == 90 || rot == 270) {
        out_w = H;
        out_h = W;
    } else {
        out_w = W;
        out_h = H;
    }

    // Optional bilinear LSC into working buffer
    std::vector<float> lsc_buf;
    const float* src = bayer_01;
    const bool use_lsc = (p.lsc_map != nullptr && p.lsc_w >= 2 && p.lsc_h >= 2);
    if (use_lsc) {
        lsc_buf.resize(static_cast<size_t>(H) * W);
        const float inv_wm1 = 1.0f / static_cast<float>(W - 1);
        const float inv_hm1 = 1.0f / static_cast<float>(H - 1);
        const int n_threads = std::min<int>(6, std::max<int>(1, H / 128));
        auto lsc_worker = [&](int t) {
            int y_start = (H * t) / n_threads;
            int y_end = (H * (t + 1)) / n_threads;
            for (int y = y_start; y < y_end; ++y) {
                float v = static_cast<float>(y) * inv_hm1;
                size_t row_off = static_cast<size_t>(y) * W;
                for (int x = 0; x < W; ++x) {
                    float u = static_cast<float>(x) * inv_wm1;
                    int ch = lsc_channel_for_phase(cfa_phase(y, x, cfa_id));
                    float g = sample_lsc_gain(p.lsc_map, p.lsc_w, p.lsc_h, u, v, ch);
                    lsc_buf[row_off + x] = clamp01(bayer_01[row_off + x] * g);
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
        src = lsc_buf.data();
    }

    // Highlight-safe WB gains normalized by min(wb) so G=1.0 on HP3
    float wb_r = 1.0f / std::max(p.as_shot_neutral[0], 1e-4f);
    float wb_g = 1.0f / std::max(p.as_shot_neutral[1], 1e-4f);
    float wb_b = 1.0f / std::max(p.as_shot_neutral[2], 1e-4f);
    const float wb_min = std::min(wb_r, std::min(wb_g, wb_b));
    if (wb_min > 1e-6f) {
        wb_r /= wb_min;
        wb_g /= wb_min;
        wb_b /= wb_min;
    }

    float ccm[9];
    build_cam_to_srgb_matrix(p.color_matrix1, ccm);
    const uint8_t* lut = get_srgb_lut();

    const int ow = out_w;
    const int n_threads = std::min<int>(6, std::max<int>(1, H / 128));

    auto run_band = [&](int y_start, int y_end) {
        auto eval_pixel = [&](int y, int x) -> uint32_t {
            const int ym2 = clamp_i(y - 2, 0, H - 1);
            const int ym1 = clamp_i(y - 1, 0, H - 1);
            const int yp1 = clamp_i(y + 1, 0, H - 1);
            const int yp2 = clamp_i(y + 2, 0, H - 1);

            const float* rm2 = src + static_cast<size_t>(ym2) * W;
            const float* rm1 = src + static_cast<size_t>(ym1) * W;
            const float* r0  = src + static_cast<size_t>(y)   * W;
            const float* rp1 = src + static_cast<size_t>(yp1) * W;
            const float* rp2 = src + static_cast<size_t>(yp2) * W;

            const int xm2 = clamp_i(x - 2, 0, W - 1);
            const int xm1 = clamp_i(x - 1, 0, W - 1);
            const int xp1 = clamp_i(x + 1, 0, W - 1);
            const int xp2 = clamp_i(x + 2, 0, W - 1);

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

            float r_cam, g_cam, b_cam;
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

            r_cam = clamp01(r_cam * wb_r);
            g_cam = clamp01(g_cam * wb_g);
            b_cam = clamp01(b_cam * wb_b);

            float lr = clamp01(ccm[0] * r_cam + ccm[1] * g_cam + ccm[2] * b_cam);
            float lg = clamp01(ccm[3] * r_cam + ccm[4] * g_cam + ccm[5] * b_cam);
            float lb = clamp01(ccm[6] * r_cam + ccm[7] * g_cam + ccm[8] * b_cam);

            uint32_t sr = lut[static_cast<int>(lr * 4095.0f + 0.5f)];
            uint32_t sg = lut[static_cast<int>(lg * 4095.0f + 0.5f)];
            uint32_t sb = lut[static_cast<int>(lb * 4095.0f + 0.5f)];
            return sr | (sg << 8) | (sb << 16) | 0xFF000000u;
        };

        auto* dst_u32 = reinterpret_cast<uint32_t*>(out_rgba8);
        if (rot == 90 || rot == 270) {
            // 32x32 cache-tiled transpose so writes into out_rgba8 are sequential per row
            uint32_t blk[32][32];
            for (int by = y_start; by < y_end; by += 32) {
                const int bh = std::min(32, y_end - by);
                for (int bx = 0; bx < W; bx += 32) {
                    const int bw = std::min(32, W - bx);
                    for (int ly = 0; ly < bh; ++ly) {
                        for (int lx = 0; lx < bw; ++lx) {
                            blk[ly][lx] = eval_pixel(by + ly, bx + lx);
                        }
                    }
                    if (rot == 90) {
                        // (x, y) -> (dx = H - 1 - y, dy = x)
                        for (int lx = 0; lx < bw; ++lx) {
                            uint32_t* drow = dst_u32 + static_cast<size_t>(bx + lx) * ow;
                            for (int ly = bh - 1; ly >= 0; --ly) {
                                drow[H - 1 - (by + ly)] = blk[ly][lx];
                            }
                        }
                    } else {
                        // rot == 270: (x, y) -> (dx = y, dy = W - 1 - x)
                        for (int lx = 0; lx < bw; ++lx) {
                            uint32_t* drow = dst_u32 + static_cast<size_t>(W - 1 - (bx + lx)) * ow;
                            for (int ly = 0; ly < bh; ++ly) {
                                drow[by + ly] = blk[ly][lx];
                            }
                        }
                    }
                }
            }
        } else if (rot == 180) {
            for (int y = y_start; y < y_end; ++y) {
                uint32_t* drow = dst_u32 + static_cast<size_t>(H - 1 - y) * ow;
                for (int x = 0; x < W; ++x) {
                    drow[W - 1 - x] = eval_pixel(y, x);
                }
            }
        } else {
            for (int y = y_start; y < y_end; ++y) {
                uint32_t* drow = dst_u32 + static_cast<size_t>(y) * ow;
                for (int x = 0; x < W; ++x) {
                    drow[x] = eval_pixel(y, x);
                }
            }
        }
    };

    if (n_threads <= 1) {
        run_band(0, H);
    } else {
        std::vector<std::thread> ths;
        ths.reserve(n_threads);
        for (int t = 0; t < n_threads; ++t) {
            int y0 = (H * t) / n_threads;
            int y1 = (H * (t + 1)) / n_threads;
            ths.emplace_back(run_band, y0, y1);
        }
        for (auto& th : ths) th.join();
    }
    return true;
}

}  // namespace sm8650
