#pragma once

namespace sm8650 {

// Embedded OpenCL C kernels for Adreno 750 Stage-3 Post-RCD (1.5x Catmull-Rom + 5x5 MFSR Detail + HNCS Display P3 + GainMap + Rotate).
// Matches engine/develop/hdr_iso21496.cpp math exactly while offloading 27MP pixel shading to Adreno 750.
static const char* kStage3PostRcdOpenCLKernels = R"CL(

inline float s3_smoothstep(float e0, float e1, float x) {
    float t = clamp((x - e0) / max(1e-6f, e1 - e0), 0.0f, 1.0f);
    return t * t * (3.0f - 2.0f * t);
}

inline float s3_hncs_sdr_curve(float x) {
    if (x <= 0.0f) return 0.0f;
    const float x_ref = 0.22f;
    const float gamma_s = 1.20f;
    const float k = 0.46f;
    const float head = 0.54f;
    float x_s = x_ref * native_powr(x * (1.0f / x_ref), gamma_s);
    if (x_s <= k) return x_s;
    float t = x_s - k;
    return k + head * t / (t + head);
}

inline float s3_hncs_hdr_curve(float x, float y_sdr, float max_hdr) {
    const float k_hdr = 0.58f;
    if (x <= k_hdr || max_hdr <= 1.01f) return y_sdr;
    const float y0 = s3_hncs_sdr_curve(k_hdr);
    float span = max(0.05f, max_hdr - y0);
    float u = 1.22f * (x - k_hdr) / span;
    return y0 + span * (u * rsqrt(1.0f + u * u));
}

inline uchar s3_p3_srgb_u8(float x) {
    x = clamp(x, 0.0f, 1.0f);
    float y = (x <= 0.0031308f) ? (12.92f * x) : (1.055f * native_powr(x, 1.0f / 2.4f) - 0.055f);
    return (uchar)clamp((int)rint(clamp(y, 0.0f, 1.0f) * 255.0f), 0, 255);
}

inline float s3_sample_lsc(__global const float* lsc_map, int lsc_w, int lsc_h, float u, float v, int ch) {
    float fx = u * (float)(lsc_w - 1);
    float fy = v * (float)(lsc_h - 1);
    int x0 = clamp((int)fx, 0, lsc_w - 2);
    int y0 = clamp((int)fy, 0, lsc_h - 2);
    float tx = fx - (float)x0;
    float ty = fy - (float)y0;
    float g00 = lsc_map[(y0 * lsc_w + x0) * 4 + ch];
    float g10 = lsc_map[(y0 * lsc_w + x0 + 1) * 4 + ch];
    float g01 = lsc_map[((y0 + 1) * lsc_w + x0) * 4 + ch];
    float g11 = lsc_map[((y0 + 1) * lsc_w + x0 + 1) * 4 + ch];
    float g0 = g00 + (g10 - g00) * tx;
    float g1 = g01 + (g11 - g01) * tx;
    return g0 + (g1 - g0) * ty;
}

inline void s3_catmull_w(float t, float w[4]) {
    float t2 = t * t;
    float t3 = t2 * t;
    w[0] = -0.5f * t + t2 - 0.5f * t3;
    w[1] = 1.0f - 2.5f * t2 + 1.5f * t3;
    w[2] = 0.5f * t + 2.0f * t2 - 1.5f * t3;
    w[3] = -0.5f * t2 + 0.5f * t3;
}

// Kernel 1 (27MP 1.5x MFSR only): 2D 4x4 Catmull-Rom upsample from half4 RCD RGB (cw x ch)
// -> half4 upsampled RGB (dev_w x dev_h, reusing d_mfsr_gw_) + float luma (reusing d_mfsr_y_).
__kernel void s3_catmull_1_5x(
    __global const ushort* rcd_rgb_h4,
    int cw,
    int ch,
    int dev_w,
    int dev_h,
    __global ushort* out_up_h4,
    __global float* out_up_y)
{
    int ox = get_global_id(0);
    int oy = get_global_id(1);
    if (ox >= dev_w || oy >= dev_h) return;

    float inv_sx = (float)cw / (float)dev_w;
    float inv_sy = (float)ch / (float)dev_h;
    float fx = ((float)ox + 0.5f) * inv_sx - 0.5f;
    float fy = ((float)oy + 0.5f) * inv_sy - 0.5f;
    int ix = (int)floor(fx);
    int iy = (int)floor(fy);

    float wx[4], wy[4];
    s3_catmull_w(fx - (float)ix, wx);
    s3_catmull_w(fy - (float)iy, wy);

    int sx[4];
    int sy[4];
    sx[0] = clamp(ix - 1, 0, cw - 1);
    sx[1] = clamp(ix + 0, 0, cw - 1);
    sx[2] = clamp(ix + 1, 0, cw - 1);
    sx[3] = clamp(ix + 2, 0, cw - 1);
    sy[0] = clamp(iy - 1, 0, ch - 1);
    sy[1] = clamp(iy + 0, 0, ch - 1);
    sy[2] = clamp(iy + 1, 0, ch - 1);
    sy[3] = clamp(iy + 2, 0, ch - 1);

    float4 acc = (float4)(0.0f);
    for (int ky = 0; ky < 4; ++ky) {
        size_t row = (size_t)sy[ky] * (size_t)cw;
        float wky = wy[ky];
        float4 r0 = vload_half4(row + (size_t)sx[0], (__global const half*)rcd_rgb_h4);
        float4 r1 = vload_half4(row + (size_t)sx[1], (__global const half*)rcd_rgb_h4);
        float4 r2 = vload_half4(row + (size_t)sx[2], (__global const half*)rcd_rgb_h4);
        float4 r3 = vload_half4(row + (size_t)sx[3], (__global const half*)rcd_rgb_h4);
        acc += wky * (wx[0] * r0 + wx[1] * r1 + wx[2] * r2 + wx[3] * r3);
    }
    acc = max(acc, (float4)(0.0f));
    acc.w = 0.0f;

    size_t oidx = (size_t)oy * (size_t)dev_w + (size_t)ox;
    vstore_half4(acc, oidx, (__global half*)out_up_h4);
    out_up_y[oidx] = 0.2126f * acc.x + 0.7152f * acc.y + 0.0722f * acc.z;
}

// Kernel 2: Fused Stage-3 Develop (optional 5x5 local-memory MFSR detail injection +
// Highlight Recovery + Display P3 CCM + HNCS SDR/HDR + Color Science v4.0 + Rotate + 2x2 GainMap).
// Work-group size MUST be (16, 16); global size MUST be padded to multiples of 16.
__kernel void s3_develop_hncs_hdr(
    __global const ushort* in_rgb_h4,
    __global const float* in_up_y,
    __global const short* mfsr_detail_i16,
    __global const uchar* mfsr_gate_u8,
    __global const float* lsc_map,
    __global const float* base_x_grid,
    int W,
    int H,
    int cx0,
    int cy0,
    int cw,
    int ch,
    int dev_w,
    int dev_h,
    int out_w,
    int out_h,
    int rot,
    int use_mfsr,
    int mfsr_cx0,
    int mfsr_cy0,
    int mfsr_w,
    int mfsr_h,
    int lsc_w,
    int lsc_h,
    int grid_w,
    int grid_h,
    float inv_wb_r,
    float inv_wb_g,
    float inv_wb_b,
    float hl_pre_thresh,
    float ccm0, float ccm1, float ccm2,
    float ccm3, float ccm4, float ccm5,
    float ccm6, float ccm7, float ccm8,
    float black_floor,
    float inv_bf,
    float exp_scale,
    float shadow_lift_max_gain,
    float sat_boost_scale,
    float vibrance,
    int hdr_on,
    float max_hdr,
    float inv_log2_rmax,
    __global uchar4* out_rgba8,
    __global uchar* out_gainmap_r8)
{
    int lx = get_local_id(0);
    int ly = get_local_id(1);
    int tid = ly * 16 + lx;
    int ox = get_global_id(0);
    int oy = get_global_id(1);

    __local float y_smem[20][20];
    __local float y_hmem[20][16];
    __local float g_smem[16][16];

    if (use_mfsr) {
        int base_x = get_group_id(0) * 16 - 2;
        int base_y = get_group_id(1) * 16 - 2;
        for (int i = tid; i < 400; i += 256) {
            int ty = i / 20;
            int tx = i - ty * 20;
            int sy = clamp(base_y + ty, 0, dev_h - 1);
            int sx = clamp(base_x + tx, 0, dev_w - 1);
            y_smem[ty][tx] = in_up_y[(size_t)sy * (size_t)dev_w + (size_t)sx];
        }
        barrier(CLK_LOCAL_MEM_FENCE);

        for (int ty = ly; ty < 20; ty += 16) {
            float s0 = y_smem[ty][lx + 0];
            float s1 = y_smem[ty][lx + 1];
            float s2 = y_smem[ty][lx + 2];
            float s3 = y_smem[ty][lx + 3];
            float s4 = y_smem[ty][lx + 4];
            y_hmem[ty][lx] = ((s0 + s4) + 4.0f * (s1 + s3) + 6.0f * s2) * 0.0625f;
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }

    float gnorm = 0.0f;
    if (ox < dev_w && oy < dev_h) {
        size_t oidx = (size_t)oy * (size_t)dev_w + (size_t)ox;
        float4 rgb4 = vload_half4(oidx, (__global const half*)in_rgb_h4);
        float rw = rgb4.x;
        float gw = rgb4.y;
        float bw = rgb4.z;

        if (use_mfsr) {
            float y_lp = ((y_hmem[ly + 0][lx] + y_hmem[ly + 4][lx]) +
                          4.0f * (y_hmem[ly + 1][lx] + y_hmem[ly + 3][lx]) +
                          6.0f * y_hmem[ly + 2][lx]) * 0.0625f;
            float y_base = y_smem[ly + 2][lx + 2];
            float det_base = y_base - y_lp;
            int mx = clamp(mfsr_cx0 + ox, 0, mfsr_w - 1);
            int my = clamp(mfsr_cy0 + oy, 0, mfsr_h - 1);
            size_t midx = (size_t)my * (size_t)mfsr_w + (size_t)mx;
            float det_mfsr = (float)mfsr_detail_i16[midx] * (1.0f / 16384.0f);
            float gate = (float)mfsr_gate_u8[midx] * (1.0f / 255.0f);
            float max_d = 0.35f * y_base + 0.01f;
            float delta = clamp(gate * (det_mfsr - det_base), -max_d, max_d);
            float ratio = (y_base > 1e-4f) ? max(0.0f, (y_base + delta) / y_base) : 1.0f;
            rw *= ratio;
            gw *= ratio;
            bw *= ratio;
        }

        int lx1 = use_mfsr ? clamp((int)floor(((float)ox + 0.5f) * ((float)cw / (float)dev_w)), 0, cw - 1) : ox;
        int ly1 = use_mfsr ? clamp((int)floor(((float)oy + 0.5f) * ((float)ch / (float)dev_h)), 0, ch - 1) : oy;

        // Highlight recovery
        if (rw * inv_wb_r >= hl_pre_thresh || gw * inv_wb_g >= hl_pre_thresh || bw * inv_wb_b >= hl_pre_thresh) {
            float lr = 1.0f, lg = 1.0f, lb = 1.0f;
            if (lsc_w >= 2 && lsc_h >= 2) {
                float u = (float)(cx0 + lx1) / (float)max(1, W - 1);
                float v = (float)(cy0 + ly1) / (float)max(1, H - 1);
                lr = max(0.25f, s3_sample_lsc(lsc_map, lsc_w, lsc_h, u, v, 0));
                float lg1 = s3_sample_lsc(lsc_map, lsc_w, lsc_h, u, v, 1);
                float lg2 = s3_sample_lsc(lsc_map, lsc_w, lsc_h, u, v, 2);
                lg = max(0.25f, 0.5f * (lg1 + lg2));
                lb = max(0.25f, s3_sample_lsc(lsc_map, lsc_w, lsc_h, u, v, 3));
            }
            float r_pre = rw * inv_wb_r / lr;
            float g_pre = gw * inv_wb_g / lg;
            float b_pre = bw * inv_wb_b / lb;
            float cr = s3_smoothstep(0.92f, 0.985f, r_pre);
            float cg = s3_smoothstep(0.92f, 0.985f, g_pre);
            float cb = s3_smoothstep(0.92f, 0.985f, b_pre);
            if (cr > 0.0f || cg > 0.0f || cb > 0.0f) {
                float max_ch = max(rw, max(gw, bw));
                float c_all = min(cr, min(cg, cb));
                float r_rec = rw, g_rec = gw, b_rec = bw;
                if (cg > 0.0f) {
                    float g_mid = max(gw, 0.5f * (rw + bw));
                    g_rec = mix(gw, mix(g_mid, max_ch, max(cr, cb)), cg);
                }
                if (cr > 0.0f) {
                    float r_tgt = max(rw, mix(max(g_rec, bw), max_ch, cb));
                    r_rec = mix(rw, r_tgt, cr);
                }
                if (cb > 0.0f) {
                    float b_tgt = max(bw, mix(max(g_rec, rw), max_ch, cr));
                    b_rec = mix(bw, b_tgt, cb);
                }
                if (c_all > 0.0f) {
                    float wl = max(r_rec, max(g_rec, b_rec));
                    r_rec = mix(r_rec, wl, c_all);
                    g_rec = mix(g_rec, wl, c_all);
                    b_rec = mix(b_rec, wl, c_all);
                }
                rw = r_rec; gw = g_rec; bw = b_rec;
            }
        }

        // Linear Display P3
        float pr = max(0.0f, ccm0 * rw + ccm1 * gw + ccm2 * bw);
        float pg = max(0.0f, ccm3 * rw + ccm4 * gw + ccm5 * bw);
        float pb = max(0.0f, ccm6 * rw + ccm7 * gw + ccm8 * bw);
        float yp = 0.2289746f * pr + 0.6917385f * pg + 0.0792869f * pb;

        float yc_p = max(0.0f, (yp - black_floor) * inv_bf);
        float xv_raw = ((yc_p * yc_p) / (yc_p + 0.0035f)) * exp_scale;

        float sh_gain = 1.0f;
        if (grid_w >= 4 && grid_h >= 4 && xv_raw > 0.0015f && xv_raw < 0.60f) {
            float fu = (float)lx1 * (float)(grid_w - 1) / (float)max(1, cw - 1);
            float fv = (float)ly1 * (float)(grid_h - 1) / (float)max(1, ch - 1);
            int gx0 = clamp((int)fu, 0, grid_w - 2);
            int gy0 = clamp((int)fv, 0, grid_h - 2);
            float tx = fu - (float)gx0;
            float ty = fv - (float)gy0;
            float b00 = base_x_grid[gy0 * grid_w + gx0];
            float b10 = base_x_grid[gy0 * grid_w + gx0 + 1];
            float b01 = base_x_grid[(gy0 + 1) * grid_w + gx0];
            float b11 = base_x_grid[(gy0 + 1) * grid_w + gx0 + 1];
            float bx = mix(mix(b00, b10, tx), mix(b01, b11, tx), ty);
            float w_sh = s3_smoothstep(0.0015f, 0.012f, xv_raw) *
                         (1.0f - s3_smoothstep(0.05f, 0.24f, bx)) *
                         (1.0f - s3_smoothstep(0.12f, 0.60f, xv_raw));
            sh_gain = mix(1.0f, shadow_lift_max_gain, w_sh);
            if (sh_gain > 1.02f) {
                float detail_ratio = clamp(xv_raw / max(bx, 0.008f), 0.55f, 1.85f);
                float mc_exp = 0.12f * (sh_gain - 1.0f) / 0.45f;
                sh_gain *= native_powr(detail_ratio, mc_exp);
            }
        }

        float xv = xv_raw * sh_gain;
        float y_sdr = s3_hncs_sdr_curve(xv);
        float gain = (yp > 1e-6f) ? (y_sdr / yp) : 0.0f;

        float yc_r = max(0.0f, (pr - black_floor) * inv_bf);
        float yc_g = max(0.0f, (pg - black_floor) * inv_bf);
        float yc_b = max(0.0f, (pb - black_floor) * inv_bf);
        float r_ch = s3_hncs_sdr_curve(((yc_r * yc_r) / (yc_r + 0.0035f)) * exp_scale * sh_gain);
        float g_ch = s3_hncs_sdr_curve(((yc_g * yc_g) / (yc_g + 0.0035f)) * exp_scale * sh_gain);
        float b_ch = s3_hncs_sdr_curve(((yc_b * yc_b) / (yc_b + 0.0035f)) * exp_scale * sh_gain);

        float r = mix(pr * gain, r_ch, 0.30f);
        float g = mix(pg * gain, g_ch, 0.30f);
        float b = mix(pb * gain, b_ch, 0.30f);

        float sat_scale = clamp(sat_boost_scale, 0.0f, 1.5f);
        if (sat_scale > 1e-3f && g > r * 1.06f && g > b && r > b) {
            float fol_scale = min(1.0f, sat_scale);
            float sat_g = (g - b) / max(1e-4f, g);
            float w = s3_smoothstep(0.10f, 0.35f, sat_g) * s3_smoothstep(0.04f, 0.16f, y_sdr) *
                      (1.0f - s3_smoothstep(0.70f, 0.95f, y_sdr)) * fol_scale;
            float d = g - b;
            r = max(0.0f, r - 0.035f * w * d);
            b = max(0.0f, b + 0.015f * w * d);
        }

        if (sat_scale > 1e-3f) {
            float y_cur = 0.2289746f * r + 0.6917385f * g + 0.0792869f * b;
            float mx = max(r, max(g, b));
            float mn = min(r, min(g, b));
            float chroma = (mx > 1e-4f) ? ((mx - mn) / mx) : 0.0f;
            float tone_gate = s3_smoothstep(0.03f, 0.14f, y_cur) * (1.0f - s3_smoothstep(0.76f, 0.96f, y_cur));
            float sat_boost = (0.14f + 0.14f * (1.0f - s3_smoothstep(0.45f, 0.88f, chroma))) * tone_gate * sat_scale;
            if (r > g && g > b && chroma < 0.55f) {
                float hue_rg = (r - g) / max(1e-4f, r - b);
                if (hue_rg >= 0.25f && hue_rg <= 0.55f) sat_boost *= 0.78f;
            }
            if (sat_boost > 0.0f) {
                float s = 1.0f + sat_boost;
                r = max(0.0f, y_cur + (r - y_cur) * s);
                g = max(0.0f, y_cur + (g - y_cur) * s);
                b = max(0.0f, y_cur + (b - y_cur) * s);
            }
        }

        float vib_user = clamp(vibrance, 0.0f, 1.0f);
        if (vib_user > 1e-3f) {
            float yv = 0.2289746f * r + 0.6917385f * g + 0.0792869f * b;
            float mxv = max(r, max(g, b));
            float mnv = min(r, min(g, b));
            float chv = (mxv > 1e-4f) ? ((mxv - mnv) / mxv) : 0.0f;
            float muted_w = 1.0f - s3_smoothstep(0.15f, 0.85f, chv);
            float tone_w = s3_smoothstep(0.02f, 0.12f, yv) * (1.0f - s3_smoothstep(0.75f, 0.96f, yv));
            float skin_guard = 1.0f;
            if (r > g && g > b && chv < 0.58f) {
                float hue_rg = (r - g) / max(1e-4f, r - b);
                if (hue_rg >= 0.22f && hue_rg <= 0.58f) skin_guard = 0.55f;
            }
            float s_max = 1.0f + vib_user * 0.65f * (0.35f + 0.65f * muted_w) * tone_w * skin_guard;
            if (r < yv - 1e-5f) s_max = min(s_max, yv / (yv - r));
            else if (r > yv + 1e-5f) s_max = min(s_max, (1.0f - yv) / (r - yv));
            if (g < yv - 1e-5f) s_max = min(s_max, yv / (yv - g));
            else if (g > yv + 1e-5f) s_max = min(s_max, (1.0f - yv) / (g - yv));
            if (b < yv - 1e-5f) s_max = min(s_max, yv / (yv - b));
            else if (b > yv + 1e-5f) s_max = min(s_max, (1.0f - yv) / (b - yv));
            float s_safe = max(1.0f, s_max);
            r = yv + (r - yv) * s_safe;
            g = yv + (g - yv) * s_safe;
            b = yv + (b - yv) * s_safe;
        }

        // Yellow-wood purity (Color Science v4.0)
        if (r > b && g > b) {
            float yw = 0.2289746f * r + 0.6917385f * g + 0.0792869f * b;
            float mxw = max(r, g);
            float chw = (mxw > 1e-4f) ? ((mxw - b) / mxw) : 0.0f;
            float gr_ratio = g / max(r, 1e-4f);
            float w_wood = s3_smoothstep(0.86f, 0.94f, gr_ratio) * (1.0f - s3_smoothstep(1.02f, 1.10f, gr_ratio))
                         * s3_smoothstep(0.06f, 0.16f, chw) * (1.0f - s3_smoothstep(0.45f, 0.65f, chw))
                         * s3_smoothstep(0.06f, 0.16f, yw) * (1.0f - s3_smoothstep(0.80f, 0.96f, yw));
            if (w_wood > 1e-4f) {
                g = max(b, g - 0.022f * w_wood * (min(r, g) - b));
            }
        }

        // Light cyan-blue clarity + targeted aqua hue rotation (Color Science v4.0)
        if (b > r && g > r) {
            float yc = 0.2289746f * r + 0.6917385f * g + 0.0792869f * b;
            float mxc = max(g, b);
            float chc = (mxc > 1e-4f) ? ((mxc - r) / mxc) : 0.0f;
            float cb_bal = min(g - r, b - r) / max(mxc - r, 1e-4f);
            float w_cyan = s3_smoothstep(0.08f, 0.22f, chc) * (1.0f - s3_smoothstep(0.75f, 0.95f, chc))
                         * s3_smoothstep(0.12f, 0.45f, cb_bal)
                         * s3_smoothstep(0.10f, 0.24f, yc) * (1.0f - s3_smoothstep(0.80f, 0.96f, yc));
            if (w_cyan > 1e-4f) {
                float bg_ratio = b / max(g, 1e-4f);
                float w_aqua = w_cyan * s3_smoothstep(0.80f, 1.02f, bg_ratio);
                if (w_aqua > 1e-4f) {
                    float span = b - r;
                    g = min(1.0f, g + 0.084f * w_aqua * span);
                    b = max(r, b - 0.114f * w_aqua * span);
                }
                float mxc2 = max(g, b);
                float lift = 1.0f + (0.045f + 0.035f * vib_user) * w_cyan;
                float safe_lift = min(lift, 1.0f / max(mxc2, 1e-4f));
                r *= safe_lift; g *= safe_lift; b *= safe_lift;
            }
        }

        if (y_sdr > 0.82f) {
            float desat = 0.18f * s3_smoothstep(0.82f, 0.99f, y_sdr);
            r = mix(r, y_sdr, desat);
            g = mix(g, y_sdr, desat);
            b = mix(b, y_sdr, desat);
        }

        if (hdr_on && xv > 0.58f) {
            float y_hdr = s3_hncs_hdr_curve(xv, y_sdr, max_hdr);
            float ratio = (y_hdr + (1.0f / 64.0f)) / (y_sdr + (1.0f / 64.0f));
            gnorm = (ratio > 1.0f) ? clamp(native_log2(ratio) * inv_log2_rmax, 0.0f, 1.0f) : 0.0f;
        }

        uchar4 px = (uchar4)(s3_p3_srgb_u8(r), s3_p3_srgb_u8(g), s3_p3_srgb_u8(b), (uchar)255);
        int dx, dy;
        if (rot == 90)       { dx = dev_h - 1 - oy; dy = ox; }
        else if (rot == 270) { dx = oy;             dy = dev_w - 1 - ox; }
        else if (rot == 180) { dx = dev_w - 1 - ox; dy = dev_h - 1 - oy; }
        else                 { dx = ox;             dy = oy; }
        out_rgba8[(size_t)dy * (size_t)out_w + (size_t)dx] = px;
    }

    if (hdr_on) {
        g_smem[ly][lx] = gnorm;
        barrier(CLK_LOCAL_MEM_FENCE);
        if ((lx & 1) == 0 && (ly & 1) == 0 && ox + 1 < dev_w && oy + 1 < dev_h) {
            float gavg = 0.25f * (g_smem[ly][lx] + g_smem[ly][lx + 1] +
                                  g_smem[ly + 1][lx] + g_smem[ly + 1][lx + 1]);
            int gx = ox >> 1;
            int gy = oy >> 1;
            int gm_raw_w = dev_w >> 1;
            int gm_raw_h = dev_h >> 1;
            int gm_ow = out_w >> 1;
            int gdx, gdy;
            if (rot == 90)       { gdx = gm_raw_h - 1 - gy; gdy = gx; }
            else if (rot == 270) { gdx = gy;                gdy = gm_raw_w - 1 - gx; }
            else if (rot == 180) { gdx = gm_raw_w - 1 - gx; gdy = gm_raw_h - 1 - gy; }
            else                 { gdx = gx;                gdy = gy; }
            out_gainmap_r8[(size_t)gdy * (size_t)gm_ow + (size_t)gdx] =
                (uchar)clamp((int)rint(gavg * 255.0f), 0, 255);
        }
    }
}

)CL";

}  // namespace sm8650
