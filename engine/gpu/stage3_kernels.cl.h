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
    float mfsr_wb_ratio_r,
    float mfsr_wb_ratio_g,
    float mfsr_wb_ratio_b,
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
    int yuv_mode,
    float max_hdr,
    float inv_log2_rmax,
    int ldc_enable,
    float4 ldc_k,
    float4 ldc_num,
    float4 ldc_den,
    __global uchar4* out_rgba8,
    __global uchar* out_gainmap_r8)
{
    int lx = get_local_id(0);
    int ly = get_local_id(1);
    int tid = ly * 16 + lx;
    int gx0 = get_group_id(0) * 16;
    int gy0 = get_group_id(1) * 16;
    int ox = gx0 + lx;
    int oy = gy0 + ly;

    __local ushort4 rcd_smem[18][18];
    __local float y_smem[20][20];
    __local float y_hmem[20][16];
    __local float g_smem[16][16];
    __local uchar4 r_smem[16][17];
    __local uchar gm_smem[8][9];

    float4 rgb4_reg = (float4)(0.0f);
    if (use_mfsr) {
        float inv_sx = (float)cw / (float)dev_w;
        float inv_sy = (float)ch / (float)dev_h;
        int base_x = gx0 - 2;
        int base_y = gy0 - 2;
        int ix_min = (int)floor(((float)base_x + 0.5f) * inv_sx - 0.5f) - 1;
        int iy_min = (int)floor(((float)base_y + 0.5f) * inv_sy - 0.5f) - 1;

        for (int i = tid; i < 324; i += 256) {
            int ry = i / 18;
            int rx = i - ry * 18;
            int sy = clamp(iy_min + ry, 0, ch - 1);
            int sx = clamp(ix_min + rx, 0, cw - 1);
            rcd_smem[ry][rx] = ((__global const ushort4*)in_rgb_h4)[(size_t)sy * (size_t)cw + (size_t)sx];
        }
        barrier(CLK_LOCAL_MEM_FENCE);

        // Compute 20x20 Catmull-Rom patch from LDS; cache each thread's center (lx+2, ly+2) in rgb4_reg
        for (int i = tid; i < 400; i += 256) {
            int ty = i / 20;
            int tx = i - ty * 20;
            int py = clamp(base_y + ty, 0, dev_h - 1);
            int px = clamp(base_x + tx, 0, dev_w - 1);
            float fx = ((float)px + 0.5f) * inv_sx - 0.5f;
            float fy = ((float)py + 0.5f) * inv_sy - 0.5f;
            int ix = (int)floor(fx);
            int iy = (int)floor(fy);
            float wx[4], wy[4];
            s3_catmull_w(fx - (float)ix, wx);
            s3_catmull_w(fy - (float)iy, wy);
            int lx0 = clamp(ix - 1 - ix_min, 0, 17);
            int lx1 = clamp(ix + 0 - ix_min, 0, 17);
            int lx2 = clamp(ix + 1 - ix_min, 0, 17);
            int lx3 = clamp(ix + 2 - ix_min, 0, 17);
            float4 acc = (float4)(0.0f);
            for (int ky = 0; ky < 4; ++ky) {
                int ly_k = clamp(iy + (ky - 1) - iy_min, 0, 17);
                float4 r0 = vload_half4(0, (__local const half*)&rcd_smem[ly_k][lx0]);
                float4 r1 = vload_half4(0, (__local const half*)&rcd_smem[ly_k][lx1]);
                float4 r2 = vload_half4(0, (__local const half*)&rcd_smem[ly_k][lx2]);
                float4 r3 = vload_half4(0, (__local const half*)&rcd_smem[ly_k][lx3]);
                acc += wy[ky] * (wx[0] * r0 + wx[1] * r1 + wx[2] * r2 + wx[3] * r3);
            }
            acc = max(acc, (float4)(0.0f));
            y_smem[ty][tx] = 0.2126f * acc.x + 0.7152f * acc.y + 0.0722f * acc.z;
        }
        // Compute thread's own center rgb4 directly from fast LDS (zero global DRAM round-trip)
        if (ox < dev_w && oy < dev_h) {
            float fx = ((float)ox + 0.5f) * inv_sx - 0.5f;
            float fy = ((float)oy + 0.5f) * inv_sy - 0.5f;
            int ix = (int)floor(fx);
            int iy = (int)floor(fy);
            float wx[4], wy[4];
            s3_catmull_w(fx - (float)ix, wx);
            s3_catmull_w(fy - (float)iy, wy);
            int lx0 = clamp(ix - 1 - ix_min, 0, 17);
            int lx1 = clamp(ix + 0 - ix_min, 0, 17);
            int lx2 = clamp(ix + 1 - ix_min, 0, 17);
            int lx3 = clamp(ix + 2 - ix_min, 0, 17);
            float4 acc = (float4)(0.0f);
            for (int ky = 0; ky < 4; ++ky) {
                int ly_k = clamp(iy + (ky - 1) - iy_min, 0, 17);
                float4 r0 = vload_half4(0, (__local const half*)&rcd_smem[ly_k][lx0]);
                float4 r1 = vload_half4(0, (__local const half*)&rcd_smem[ly_k][lx1]);
                float4 r2 = vload_half4(0, (__local const half*)&rcd_smem[ly_k][lx2]);
                float4 r3 = vload_half4(0, (__local const half*)&rcd_smem[ly_k][lx3]);
                acc += wy[ky] * (wx[0] * r0 + wx[1] * r1 + wx[2] * r2 + wx[3] * r3);
            }
            rgb4_reg = max(acc, (float4)(0.0f));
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
    uchar4 out_px = (uchar4)(0, 0, 0, 255);
    if (ox < dev_w && oy < dev_h) {
        float4 rgb4;
        int lx1 = use_mfsr ? clamp((int)floor(((float)ox + 0.5f) * ((float)cw / (float)dev_w)), 0, cw - 1) : ox;
        int ly1 = use_mfsr ? clamp((int)floor(((float)oy + 0.5f) * ((float)ch / (float)dev_h)), 0, ch - 1) : oy;
        if (use_mfsr) {
            rgb4 = rgb4_reg;
        } else if (ldc_enable != 0) {
            float lfx = ldc_k.x, lfy = ldc_k.y, lcx = ldc_k.z, lcy = ldc_k.w;
            float s_ldc = ldc_num.w;
            float xn = ((float)(cx0 + ox) - lcx) / (s_ldc * lfx);
            float yn = ((float)(cy0 + oy) - lcy) / (s_ldc * lfy);
            float r2 = xn * xn + yn * yn;
            float r4 = r2 * r2;
            float r6 = r4 * r2;
            float num = 1.0f + ldc_num.x * r2 + ldc_num.y * r4 + ldc_num.z * r6;
            float den = max(0.1f, 1.0f + ldc_den.x * r2 + ldc_den.y * r4 + ldc_den.z * r6);
            float rad = num / den;
            float fx = lcx + lfx * xn * rad - (float)cx0;
            float fy = lcy + lfy * yn * rad - (float)cy0;
            int ix = (int)floor(fx);
            int iy = (int)floor(fy);
            float wx[4], wy[4];
            s3_catmull_w(fx - (float)ix, wx);
            s3_catmull_w(fy - (float)iy, wy);
            float4 acc = (float4)(0.0f);
            for (int ky = 0; ky < 4; ++ky) {
                int sy = clamp(iy + (ky - 1), 0, ch - 1);
                size_t row = (size_t)sy * (size_t)cw;
                float4 r0 = vload_half4(row + (size_t)clamp(ix - 1, 0, cw - 1), (__global const half*)in_rgb_h4);
                float4 r1 = vload_half4(row + (size_t)clamp(ix + 0, 0, cw - 1), (__global const half*)in_rgb_h4);
                float4 r2 = vload_half4(row + (size_t)clamp(ix + 1, 0, cw - 1), (__global const half*)in_rgb_h4);
                float4 r3 = vload_half4(row + (size_t)clamp(ix + 2, 0, cw - 1), (__global const half*)in_rgb_h4);
                acc += wy[ky] * (wx[0] * r0 + wx[1] * r1 + wx[2] * r2 + wx[3] * r3);
            }
            rgb4 = max(acc, (float4)(0.0f));
            lx1 = clamp((int)rint(fx), 0, cw - 1);
            ly1 = clamp((int)rint(fy), 0, ch - 1);
        } else {
            rgb4 = vload_half4((size_t)oy * (size_t)dev_w + (size_t)ox,
                               (__global const half*)in_rgb_h4);
        }
        float rw = rgb4.x;
        float gw = rgb4.y;
        float bw = rgb4.z;

        float lr = 1.0f, lg = 1.0f, lb = 1.0f;
        int lsc_sampled = 0;

        if (use_mfsr) {
            if (lsc_w >= 2 && lsc_h >= 2) {
                float u = (float)(cx0 + lx1) / (float)max(1, W - 1);
                float v = (float)(cy0 + ly1) / (float)max(1, H - 1);
                lr = max(0.25f, s3_sample_lsc(lsc_map, lsc_w, lsc_h, u, v, 0));
                float lg1 = s3_sample_lsc(lsc_map, lsc_w, lsc_h, u, v, 1);
                float lg2 = s3_sample_lsc(lsc_map, lsc_w, lsc_h, u, v, 2);
                lg = max(0.25f, 0.5f * (lg1 + lg2));
                lb = max(0.25f, s3_sample_lsc(lsc_map, lsc_w, lsc_h, u, v, 3));
                lsc_sampled = 1;
            }
            float y_lp = ((y_hmem[ly + 0][lx] + y_hmem[ly + 4][lx]) +
                          4.0f * (y_hmem[ly + 1][lx] + y_hmem[ly + 3][lx]) +
                          6.0f * y_hmem[ly + 2][lx]) * 0.0625f;
            float y_base = y_smem[ly + 2][lx + 2];
            float det_base = y_base - y_lp;
            int mx = clamp(mfsr_cx0 + ox, 0, mfsr_w - 1);
            int my = clamp(mfsr_cy0 + oy, 0, mfsr_h - 1);
            size_t midx = (size_t)my * (size_t)mfsr_w + (size_t)mx;
            float mfsr_scale = 0.2126f * (lr * mfsr_wb_ratio_r) +
                               0.7152f * (lg * mfsr_wb_ratio_g) +
                               0.0722f * (lb * mfsr_wb_ratio_b);
            float det_mfsr = (float)mfsr_detail_i16[midx] * (1.0f / 16384.0f) * mfsr_scale;
            float gate = (float)mfsr_gate_u8[midx] * (1.0f / 255.0f);
            float max_d = 0.35f * y_base + 0.01f;
            float delta = clamp(gate * (det_mfsr - det_base), -max_d, max_d);
            float ratio = (y_base > 1e-4f) ? max(0.0f, (y_base + delta) / y_base) : 1.0f;
            rw *= ratio;
            gw *= ratio;
            bw *= ratio;
        }

        // Highlight recovery (reuses lsc_map sample when use_mfsr already sampled it)
        if (rw * inv_wb_r >= hl_pre_thresh || gw * inv_wb_g >= hl_pre_thresh || bw * inv_wb_b >= hl_pre_thresh) {
            if (!lsc_sampled && lsc_w >= 2 && lsc_h >= 2) {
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

        out_px = (uchar4)(s3_p3_srgb_u8(r), s3_p3_srgb_u8(g), s3_p3_srgb_u8(b), (uchar)255);
        if (!yuv_mode) {
            if (rot == 0) {
                out_rgba8[(size_t)oy * (size_t)out_w + (size_t)ox] = out_px;
            } else if (rot == 180) {
                out_rgba8[(size_t)(dev_h - 1 - oy) * (size_t)out_w + (size_t)(dev_w - 1 - ox)] = out_px;
            }
        }
    }

    if (yuv_mode) {
        // Unified positively-oriented 16x16 transpose -> coalesced Planar BT.601 YUV420 + 1/4-res GainMap
        r_smem[ly][lx] = out_px;
        g_smem[ly][lx] = gnorm;
        barrier(CLK_LOCAL_MEM_FENCE);

        int src_lx, src_ly, dx, dy;
        if (rot == 90) {
            src_lx = ly;
            src_ly = 15 - lx;
            dx = dev_h - 1 - (gy0 + src_ly);
            dy = gx0 + src_lx;
        } else if (rot == 270) {
            src_lx = 15 - ly;
            src_ly = lx;
            dx = gy0 + src_ly;
            dy = dev_w - 1 - (gx0 + src_lx);
        } else if (rot == 180) {
            src_lx = 15 - lx;
            src_ly = 15 - ly;
            dx = dev_w - 1 - (gx0 + src_lx);
            dy = dev_h - 1 - (gy0 + src_ly);
        } else {
            src_lx = lx;
            src_ly = ly;
            dx = gx0 + src_lx;
            dy = gy0 + src_ly;
        }

        __global uchar* out_y = (__global uchar*)out_rgba8;
        const size_t y_plane_sz = (size_t)out_w * (size_t)out_h;
        const size_t c_plane_sz = (size_t)(out_w >> 1) * (size_t)(out_h >> 1);
        __global uchar* out_u = out_y + y_plane_sz;
        __global uchar* out_v = out_u + c_plane_sz;

        const bool valid_px = (gx0 + src_lx < dev_w) && (gy0 + src_ly < dev_h) &&
                              (dx >= 0 && dx < out_w && dy >= 0 && dy < out_h);
        if (valid_px) {
            uchar4 p = r_smem[src_ly][src_lx];
            float fr = (float)p.x;
            float fg = (float)p.y;
            float fb = (float)p.z;
            int yv = clamp((int)rint(0.299f * fr + 0.587f * fg + 0.114f * fb), 0, 255);
            out_y[(size_t)dy * (size_t)out_w + (size_t)dx] = (uchar)yv;
        }

        // Coalesced 2x2 chroma (U, V) averaged in LDS
        if ((lx & 1) == 0 && (ly & 1) == 0 && valid_px && (dx + 1 < out_w) && (dy + 1 < out_h)) {
            int s_lx0 = src_lx, s_ly0 = src_ly;
            int s_lx1, s_ly1, s_lx2, s_ly2, s_lx3, s_ly3;
            if (rot == 90) {
                s_lx1 = s_lx0;     s_ly1 = s_ly0 - 1;
                s_lx2 = s_lx0 + 1; s_ly2 = s_ly0;
                s_lx3 = s_lx0 + 1; s_ly3 = s_ly0 - 1;
            } else if (rot == 270) {
                s_lx1 = s_lx0;     s_ly1 = s_ly0 + 1;
                s_lx2 = s_lx0 - 1; s_ly2 = s_ly0;
                s_lx3 = s_lx0 - 1; s_ly3 = s_ly0 + 1;
            } else if (rot == 180) {
                s_lx1 = s_lx0 - 1; s_ly1 = s_ly0;
                s_lx2 = s_lx0;     s_ly2 = s_ly0 - 1;
                s_lx3 = s_lx0 - 1; s_ly3 = s_ly0 - 1;
            } else {
                s_lx1 = s_lx0 + 1; s_ly1 = s_ly0;
                s_lx2 = s_lx0;     s_ly2 = s_ly0 + 1;
                s_lx3 = s_lx0 + 1; s_ly3 = s_ly0 + 1;
            }
            uchar4 p0 = r_smem[s_ly0][s_lx0];
            uchar4 p1 = r_smem[s_ly1][s_lx1];
            uchar4 p2 = r_smem[s_ly2][s_lx2];
            uchar4 p3 = r_smem[s_ly3][s_lx3];
            float mr = 0.25f * ((float)p0.x + (float)p1.x + (float)p2.x + (float)p3.x);
            float mg = 0.25f * ((float)p0.y + (float)p1.y + (float)p2.y + (float)p3.y);
            float mb = 0.25f * ((float)p0.z + (float)p1.z + (float)p2.z + (float)p3.z);
            int uv = clamp((int)rint(-0.168736f * mr - 0.331264f * mg + 0.5f * mb + 128.0f), 0, 255);
            int vv = clamp((int)rint(0.5f * mr - 0.418688f * mg - 0.081312f * mb + 128.0f), 0, 255);
            size_t cidx = (size_t)(dy >> 1) * (size_t)(out_w >> 1) + (size_t)(dx >> 1);
            out_u[cidx] = (uchar)uv;
            out_v[cidx] = (uchar)vv;
        }

        // Coalesced 4x4 (1/4-res) GainMap averaged in LDS
        if (hdr_on && (lx & 3) == 0 && (ly & 3) == 0 && valid_px && (dx + 3 < out_w) && (dy + 3 < out_h)) {
            float gsum = 0.0f;
            for (int jy = 0; jy < 4; ++jy) {
                for (int jx = 0; jx < 4; ++jx) {
                    int slx, sly;
                    if (rot == 90)       { slx = src_lx + jy; sly = src_ly - jx; }
                    else if (rot == 270) { slx = src_lx - jy; sly = src_ly + jx; }
                    else if (rot == 180) { slx = src_lx - jx; sly = src_ly - jy; }
                    else                 { slx = src_lx + jx; sly = src_ly + jy; }
                    gsum += g_smem[sly][slx];
                }
            }
            int gm_ow = out_w >> 2;
            out_gainmap_r8[(size_t)(dy >> 2) * (size_t)gm_ow + (size_t)(dx >> 2)] =
                (uchar)clamp((int)rint(gsum * (255.0f / 16.0f)), 0, 255);
        }
        return;
    }

    // Coalesced in-WG transpose for portrait rotations (rot=90/270): eliminates 16-32x write amplification
    if (rot == 90 || rot == 270) {
        r_smem[ly][lx] = out_px;
        barrier(CLK_LOCAL_MEM_FENCE);
        if (rot == 90) {
            int ox_s = gx0 + ly;
            int oy_s = gy0 + (15 - lx);
            if (ox_s < dev_w && oy_s < dev_h) {
                int dx = dev_h - 1 - oy_s;
                int dy = ox_s;
                out_rgba8[(size_t)dy * (size_t)out_w + (size_t)dx] = r_smem[15 - lx][ly];
            }
        } else {
            int ox_s = gx0 + ly;
            int oy_s = gy0 + lx;
            if (ox_s < dev_w && oy_s < dev_h) {
                int dx = oy_s;
                int dy = dev_w - 1 - ox_s;
                out_rgba8[(size_t)dy * (size_t)out_w + (size_t)dx] = r_smem[lx][ly];
            }
        }
    }

    if (hdr_on) {
        g_smem[ly][lx] = gnorm;
        barrier(CLK_LOCAL_MEM_FENCE);
        int gm_raw_w = dev_w >> 1;
        int gm_raw_h = dev_h >> 1;
        int gm_ow = out_w >> 1;
        if (lx < 8 && ly < 8) {
            int bx = lx << 1;
            int by = ly << 1;
            int gx = (gx0 >> 1) + lx;
            int gy = (gy0 >> 1) + ly;
            uchar gv = 0;
            if (gx < gm_raw_w && gy < gm_raw_h) {
                float gavg = 0.25f * (g_smem[by][bx] + g_smem[by][bx + 1] +
                                      g_smem[by + 1][bx] + g_smem[by + 1][bx + 1]);
                gv = (uchar)clamp((int)rint(gavg * 255.0f), 0, 255);
                if (rot == 0) {
                    out_gainmap_r8[(size_t)gy * (size_t)gm_ow + (size_t)gx] = gv;
                } else if (rot == 180) {
                    out_gainmap_r8[(size_t)(gm_raw_h - 1 - gy) * (size_t)gm_ow + (size_t)(gm_raw_w - 1 - gx)] = gv;
                }
            }
            if (rot == 90 || rot == 270) {
                gm_smem[ly][lx] = gv;
            }
        }
        if (rot == 90 || rot == 270) {
            barrier(CLK_LOCAL_MEM_FENCE);
            if (lx < 8 && ly < 8) {
                int gbase_x = gx0 >> 1;
                int gbase_y = gy0 >> 1;
                if (rot == 90) {
                    int gx_s = gbase_x + ly;
                    int gy_s = gbase_y + (7 - lx);
                    if (gx_s < gm_raw_w && gy_s < gm_raw_h) {
                        out_gainmap_r8[(size_t)gx_s * (size_t)gm_ow + (size_t)(gm_raw_h - 1 - gy_s)] =
                            gm_smem[7 - lx][ly];
                    }
                } else {
                    int gx_s = gbase_x + ly;
                    int gy_s = gbase_y + lx;
                    if (gx_s < gm_raw_w && gy_s < gm_raw_h) {
                        out_gainmap_r8[(size_t)(gm_raw_w - 1 - gx_s) * (size_t)gm_ow + (size_t)gy_s] =
                            gm_smem[lx][ly];
                    }
                }
            }
        }
    }
}

// ============================================================================
// Stage-3 Full-GPU RCD Demosaic + Highlight-Edge Defringe + FCS (12MP)
// Exact math parity with engine/develop/rcd_demosaic.cpp; zero CPU upload of 96MB FP16.
// ============================================================================

inline int rcd_reflect_bayer(int i, int n) {
    if (n <= 1) return 0;
    if (i < 0) i = -i;
    if (i >= n) i = 2 * (n - 1) - i;
    if (i < 0) i = 0;
    if (i >= n) i = n - 1;
    return i;
}

inline int rcd_cfa_phase(int y, int x, int cid) {
    int idx = ((y & 1) << 1) | (x & 1);
    if (cid == 0) { // GBRG
        return (idx == 0) ? 2 : ((idx == 1) ? 3 : ((idx == 2) ? 0 : 1));
    } else if (cid == 1) { // RGGB
        return idx;
    } else if (cid == 2) { // GRBG
        return (idx == 0) ? 1 : ((idx == 1) ? 0 : ((idx == 2) ? 3 : 2));
    } else { // BGGR
        return 3 - idx;
    }
}

inline void rcd_sort2(float* a, float* b) {
    float mn = fmin(*a, *b);
    float mx = fmax(*a, *b);
    *a = mn;
    *b = mx;
}

inline float rcd_median9(float a0, float a1, float a2,
                         float a3, float a4, float a5,
                         float a6, float a7, float a8) {
    rcd_sort2(&a1, &a2); rcd_sort2(&a0, &a1); rcd_sort2(&a1, &a2);
    rcd_sort2(&a4, &a5); rcd_sort2(&a3, &a4); rcd_sort2(&a4, &a5);
    rcd_sort2(&a7, &a8); rcd_sort2(&a6, &a7); rcd_sort2(&a7, &a8);
    rcd_sort2(&a0, &a3); rcd_sort2(&a3, &a6);
    rcd_sort2(&a5, &a8); rcd_sort2(&a2, &a5);
    rcd_sort2(&a1, &a4); rcd_sort2(&a4, &a7); rcd_sort2(&a1, &a4);
    rcd_sort2(&a6, &a4); rcd_sort2(&a4, &a2); rcd_sort2(&a6, &a4);
    return a4;
}

inline float rcd_wb_at(__global const float* wb_buf, int W, int H, int gy, int gx) {
    int ry = rcd_reflect_bayer(gy, H);
    int rx = rcd_reflect_bayer(gx, W);
    return wb_buf[(size_t)ry * (size_t)W + (size_t)rx];
}

inline float rcd_clamped(__global const float* buf, int cw, int ch, int y, int x) {
    int cy = clamp(y, 0, ch - 1);
    int cx = clamp(x, 0, cw - 1);
    return buf[(size_t)cy * (size_t)cw + (size_t)cx];
}

// Pass 0: Unclamped bilinear LSC + WB pre-scale on full sensor (W x H) -> wb_buf
__kernel void s3_rcd_wb_lsc(
    __global const float* bayer_01,
    __global const float* lsc_map,
    int W, int H, int cfa_id,
    int lsc_w, int lsc_h,
    float wb_r, float wb_g, float wb_b,
    __global float* wb_out)
{
    int x = get_global_id(0);
    int y = get_global_id(1);
    if (x >= W || y >= H) return;

    int ph = rcd_cfa_phase(y, x, cfa_id & 3);
    float v = bayer_01[(size_t)y * (size_t)W + (size_t)x];
    if (lsc_w >= 2 && lsc_h >= 2) {
        float u = (W > 1) ? ((float)x / (float)(W - 1)) : 0.0f;
        float vv = (H > 1) ? ((float)y / (float)(H - 1)) : 0.0f;
        float g = s3_sample_lsc(lsc_map, lsc_w, lsc_h, u, vv, ph);
        v = max(0.0f, v * g);
    } else {
        v = max(0.0f, v);
    }
    float wb = (ph == 0) ? wb_r : ((ph == 3) ? wb_b : wb_g);
    wb_out[(size_t)y * (size_t)W + (size_t)x] = v * wb;
}

// Pass 1: Fused LPF (at R/B sites) + V_Stat/H_Stat -> lpf_buf & vh_raw (cw x ch)
__kernel void s3_rcd_lpf_vh(
    __global const float* wb_buf,
    int W, int H, int cx0, int cy0, int cw, int ch, int cfa_id,
    __global float* lpf_out,
    __global float* vh_raw_out)
{
    int lx = get_global_id(0);
    int ly = get_global_id(1);
    if (lx >= cw || ly >= ch) return;

    int gy = cy0 + ly;
    int gx = cx0 + lx;
    int ph = rcd_cfa_phase(gy, gx, cfa_id & 3);

    float C   = rcd_wb_at(wb_buf, W, H, gy,     gx);
    float N   = rcd_wb_at(wb_buf, W, H, gy - 1, gx);
    float S   = rcd_wb_at(wb_buf, W, H, gy + 1, gx);
    float Wp  = rcd_wb_at(wb_buf, W, H, gy,     gx - 1);
    float E   = rcd_wb_at(wb_buf, W, H, gy,     gx + 1);
    float NN  = rcd_wb_at(wb_buf, W, H, gy - 2, gx);
    float SS  = rcd_wb_at(wb_buf, W, H, gy + 2, gx);
    float WW  = rcd_wb_at(wb_buf, W, H, gy,     gx - 2);
    float EE  = rcd_wb_at(wb_buf, W, H, gy,     gx + 2);
    float NNN = rcd_wb_at(wb_buf, W, H, gy - 3, gx);
    float SSS = rcd_wb_at(wb_buf, W, H, gy + 3, gx);
    float WWW = rcd_wb_at(wb_buf, W, H, gy,     gx - 3);
    float EEE = rcd_wb_at(wb_buf, W, H, gy,     gx + 3);
    float NW  = rcd_wb_at(wb_buf, W, H, gy - 1, gx - 1);
    float NE  = rcd_wb_at(wb_buf, W, H, gy - 1, gx + 1);
    float SW  = rcd_wb_at(wb_buf, W, H, gy + 1, gx - 1);
    float SE  = rcd_wb_at(wb_buf, W, H, gy + 1, gx + 1);

    size_t idx = (size_t)ly * (size_t)cw + (size_t)lx;
    if (ph == 0 || ph == 3) {
        lpf_out[idx] = 0.25f * (C + 0.5f * (N + S + Wp + E) + 0.25f * (NW + NE + SW + SE));
    } else {
        lpf_out[idx] = C;
    }

    const float kEps = 1e-10f;
    float v1 = 2.0f * C - NN - SS;
    float v2 = N - S;
    float v3 = NW - SW;
    float v4 = NE - SE;
    float v5 = 2.0f * N - NNN - S;
    float v6 = 2.0f * S - SSS - N;
    float V_Stat = kEps + v1 * v1 + v2 * v2 + 0.5f * (v3 * v3 + v4 * v4) + 0.25f * (v5 * v5 + v6 * v6);

    float h1 = 2.0f * C - WW - EE;
    float h2 = Wp - E;
    float h3 = NW - NE;
    float h4 = SW - SE;
    float h5 = 2.0f * Wp - WWW - E;
    float h6 = 2.0f * E - EEE - Wp;
    float H_Stat = kEps + h1 * h1 + h2 * h2 + 0.5f * (h3 * h3 + h4 * h4) + 0.25f * (h5 * h5 + h6 * h6);

    vh_raw_out[idx] = V_Stat / (V_Stat + H_Stat);
}

// Pass 2: 3x3 Gaussian smooth of vh_raw -> vh_disc (cw x ch)
__kernel void s3_rcd_vh_disc(
    __global const float* vh_raw,
    int cw, int ch,
    __global float* vh_disc_out)
{
    int lx = get_global_id(0);
    int ly = get_global_id(1);
    if (lx >= cw || ly >= ch) return;

    float s =
        rcd_clamped(vh_raw, cw, ch, ly - 1, lx - 1) +
        2.0f * rcd_clamped(vh_raw, cw, ch, ly - 1, lx) +
        rcd_clamped(vh_raw, cw, ch, ly - 1, lx + 1) +
        2.0f * rcd_clamped(vh_raw, cw, ch, ly, lx - 1) +
        4.0f * rcd_clamped(vh_raw, cw, ch, ly, lx) +
        2.0f * rcd_clamped(vh_raw, cw, ch, ly, lx + 1) +
        rcd_clamped(vh_raw, cw, ch, ly + 1, lx - 1) +
        2.0f * rcd_clamped(vh_raw, cw, ch, ly + 1, lx) +
        rcd_clamped(vh_raw, cw, ch, ly + 1, lx + 1);
    vh_disc_out[(size_t)ly * (size_t)cw + (size_t)lx] = s * 0.0625f;
}

// Pass 3: Ratio-corrected directional Green interpolation at R/B sites -> g_buf (cw x ch)
__kernel void s3_rcd_green(
    __global const float* wb_buf,
    __global const float* lpf_buf,
    __global const float* vh_disc,
    int W, int H, int cx0, int cy0, int cw, int ch, int cfa_id,
    __global float* g_out)
{
    int lx = get_global_id(0);
    int ly = get_global_id(1);
    if (lx >= cw || ly >= ch) return;

    int gy = cy0 + ly;
    int gx = cx0 + lx;
    int ph = rcd_cfa_phase(gy, gx, cfa_id & 3);
    size_t idx = (size_t)ly * (size_t)cw + (size_t)lx;

    float C = rcd_wb_at(wb_buf, W, H, gy, gx);
    if (ph == 1 || ph == 2) {
        g_out[idx] = C;
        return;
    }

    float N   = rcd_wb_at(wb_buf, W, H, gy - 1, gx);
    float S   = rcd_wb_at(wb_buf, W, H, gy + 1, gx);
    float Wp  = rcd_wb_at(wb_buf, W, H, gy,     gx - 1);
    float E   = rcd_wb_at(wb_buf, W, H, gy,     gx + 1);
    float NN  = rcd_wb_at(wb_buf, W, H, gy - 2, gx);
    float SS  = rcd_wb_at(wb_buf, W, H, gy + 2, gx);
    float WW  = rcd_wb_at(wb_buf, W, H, gy,     gx - 2);
    float EE  = rcd_wb_at(wb_buf, W, H, gy,     gx + 2);
    float NNN = rcd_wb_at(wb_buf, W, H, gy - 3, gx);
    float SSS = rcd_wb_at(wb_buf, W, H, gy + 3, gx);
    float WWW = rcd_wb_at(wb_buf, W, H, gy,     gx - 3);
    float EEE = rcd_wb_at(wb_buf, W, H, gy,     gx + 3);
    float NW  = rcd_wb_at(wb_buf, W, H, gy - 1, gx - 1);
    float NE  = rcd_wb_at(wb_buf, W, H, gy - 1, gx + 1);
    float SW  = rcd_wb_at(wb_buf, W, H, gy + 1, gx - 1);
    float SE  = rcd_wb_at(wb_buf, W, H, gy + 1, gx + 1);

    float lpf_C  = lpf_buf[idx];
    float lpf_NN = rcd_clamped(lpf_buf, cw, ch, ly - 2, lx);
    float lpf_SS = rcd_clamped(lpf_buf, cw, ch, ly + 2, lx);
    float lpf_WW = rcd_clamped(lpf_buf, cw, ch, ly, lx - 2);
    float lpf_EE = rcd_clamped(lpf_buf, cw, ch, ly, lx + 2);

    const float kEps = 1e-10f;
    float d_ns = fabs(N - S);
    float d_we = fabs(Wp - E);
    float d_vd = 0.5f * (fabs(NW - SW) + fabs(NE - SE));
    float d_hd = 0.5f * (fabs(NW - NE) + fabs(SW - SE));

    float N_Grad = kEps + d_ns + fabs(C - NN) + fabs(N - NNN) + d_vd;
    float S_Grad = kEps + d_ns + fabs(C - SS) + fabs(S - SSS) + d_vd;
    float W_Grad = kEps + d_we + fabs(C - WW) + fabs(Wp - WWW) + d_hd;
    float E_Grad = kEps + d_we + fabs(C - EE) + fabs(E - EEE) + d_hd;

    float N_Est = N  + (C - NN) * (lpf_C / (lpf_C + lpf_NN + kEps));
    float S_Est = S  + (C - SS) * (lpf_C / (lpf_C + lpf_SS + kEps));
    float W_Est = Wp + (C - WW) * (lpf_C / (lpf_C + lpf_WW + kEps));
    float E_Est = E  + (C - EE) * (lpf_C / (lpf_C + lpf_EE + kEps));

    float G_V = (N_Est * S_Grad + S_Est * N_Grad) / (N_Grad + S_Grad);
    float G_H = (W_Est * E_Grad + E_Est * W_Grad) / (W_Grad + E_Grad);
    float vhd = vh_disc[idx];
    g_out[idx] = max(0.0f, G_V * (1.0f - vhd) + G_H * vhd);
}

// Pass 4a: Full 5x5 diagonal P_Stat / Q_Stat -> pq_raw (cw x ch)
__kernel void s3_rcd_pq_raw(
    __global const float* wb_buf,
    __global const float* g_buf,
    int W, int H, int cx0, int cy0, int cw, int ch,
    __global float* pq_raw_out)
{
    int lx = get_global_id(0);
    int ly = get_global_id(1);
    if (lx >= cw || ly >= ch) return;

    int gy = cy0 + ly;
    int gx = cx0 + lx;

    float C   = rcd_wb_at(wb_buf, W, H, gy,     gx);
    float NW  = rcd_wb_at(wb_buf, W, H, gy - 1, gx - 1);
    float SE  = rcd_wb_at(wb_buf, W, H, gy + 1, gx + 1);
    float NE  = rcd_wb_at(wb_buf, W, H, gy - 1, gx + 1);
    float SW  = rcd_wb_at(wb_buf, W, H, gy + 1, gx - 1);
    float NW2 = rcd_wb_at(wb_buf, W, H, gy - 2, gx - 2);
    float SE2 = rcd_wb_at(wb_buf, W, H, gy + 2, gx + 2);
    float NE2 = rcd_wb_at(wb_buf, W, H, gy - 2, gx + 2);
    float SW2 = rcd_wb_at(wb_buf, W, H, gy + 2, gx - 2);
    float NW3 = rcd_wb_at(wb_buf, W, H, gy - 3, gx - 3);
    float SE3 = rcd_wb_at(wb_buf, W, H, gy + 3, gx + 3);
    float NE3 = rcd_wb_at(wb_buf, W, H, gy - 3, gx + 3);
    float SW3 = rcd_wb_at(wb_buf, W, H, gy + 3, gx - 3);

    float g_N = rcd_clamped(g_buf, cw, ch, ly - 1, lx);
    float g_S = rcd_clamped(g_buf, cw, ch, ly + 1, lx);
    float g_W = rcd_clamped(g_buf, cw, ch, ly, lx - 1);
    float g_E = rcd_clamped(g_buf, cw, ch, ly, lx + 1);

    const float kEps = 1e-10f;
    float p1 = 2.0f * C - NW2 - SE2;
    float p2 = NW - SE;
    float p3 = 2.0f * NW - NW3 - SE;
    float p4 = 2.0f * SE - SE3 - NW;
    float p5 = g_N - g_E;
    float p6 = g_W - g_S;
    float P_Stat = kEps + p1 * p1 + p2 * p2 + 0.25f * (p3 * p3 + p4 * p4) + 0.5f * (p5 * p5 + p6 * p6);

    float q1 = 2.0f * C - NE2 - SW2;
    float q2 = NE - SW;
    float q3 = 2.0f * NE - NE3 - SW;
    float q4 = 2.0f * SW - SW3 - NE;
    float q5 = g_N - g_W;
    float q6 = g_S - g_E;
    float Q_Stat = kEps + q1 * q1 + q2 * q2 + 0.25f * (q3 * q3 + q4 * q4) + 0.5f * (q5 * q5 + q6 * q6);

    pq_raw_out[(size_t)ly * (size_t)cw + (size_t)lx] = P_Stat / (P_Stat + Q_Stat);
}

// Pass 4b+4c fused: Inline 3x3 Gaussian pq_disc + diagonal R at B / B at R -> r_buf, b_buf
__kernel void s3_rcd_rb_diag(
    __global const float* wb_buf,
    __global const float* g_buf,
    __global const float* pq_raw,
    int W, int H, int cx0, int cy0, int cw, int ch, int cfa_id,
    __global float* r_out,
    __global float* b_out)
{
    int lx = get_global_id(0);
    int ly = get_global_id(1);
    if (lx >= cw || ly >= ch) return;

    int gy = cy0 + ly;
    int gx = cx0 + lx;
    int ph = rcd_cfa_phase(gy, gx, cfa_id & 3);
    size_t idx = (size_t)ly * (size_t)cw + (size_t)lx;

    if (ph == 1 || ph == 2) {
        r_out[idx] = 0.0f;
        b_out[idx] = 0.0f;
        return;
    }

    float pq_d = (
        rcd_clamped(pq_raw, cw, ch, ly - 1, lx - 1) +
        2.0f * rcd_clamped(pq_raw, cw, ch, ly - 1, lx) +
        rcd_clamped(pq_raw, cw, ch, ly - 1, lx + 1) +
        2.0f * rcd_clamped(pq_raw, cw, ch, ly, lx - 1) +
        4.0f * pq_raw[idx] +
        2.0f * rcd_clamped(pq_raw, cw, ch, ly, lx + 1) +
        rcd_clamped(pq_raw, cw, ch, ly + 1, lx - 1) +
        2.0f * rcd_clamped(pq_raw, cw, ch, ly + 1, lx) +
        rcd_clamped(pq_raw, cw, ch, ly + 1, lx + 1)) * 0.0625f;

    float c_NW = rcd_wb_at(wb_buf, W, H, gy - 1, gx - 1);
    float c_NE = rcd_wb_at(wb_buf, W, H, gy - 1, gx + 1);
    float c_SW = rcd_wb_at(wb_buf, W, H, gy + 1, gx - 1);
    float c_SE = rcd_wb_at(wb_buf, W, H, gy + 1, gx + 1);

    float g_NW = rcd_clamped(g_buf, cw, ch, ly - 1, lx - 1);
    float g_NE = rcd_clamped(g_buf, cw, ch, ly - 1, lx + 1);
    float g_SW = rcd_clamped(g_buf, cw, ch, ly + 1, lx - 1);
    float g_SE = rcd_clamped(g_buf, cw, ch, ly + 1, lx + 1);

    float P_Est = 0.5f * ((c_NW - g_NW) + (c_SE - g_SE));
    float Q_Est = 0.5f * ((c_NE - g_NE) + (c_SW - g_SW));
    float opp = max(0.0f, g_buf[idx] + (1.0f - pq_d) * P_Est + pq_d * Q_Est);
    float C = rcd_wb_at(wb_buf, W, H, gy, gx);

    if (ph == 0) {
        r_out[idx] = C;
        b_out[idx] = opp;
    } else {
        r_out[idx] = opp;
        b_out[idx] = C;
    }
}

// Pass 5: Resolve R & B at G sites -> either direct half4 RGB (if !do_chroma) or sqrt-WB (Y, u, v)
__kernel void s3_rcd_rb_g(
    __global const float* r_buf,
    __global const float* g_buf,
    __global const float* b_buf,
    __global const float* vh_disc,
    int cx0, int cy0, int cw, int ch, int cfa_id,
    int do_chroma,
    __global float* y_out,
    __global float* u_out,
    __global float* v_out,
    __global ushort* h4_out)
{
    int lx = get_global_id(0);
    int ly = get_global_id(1);
    if (lx >= cw || ly >= ch) return;

    int gy = cy0 + ly;
    int gx = cx0 + lx;
    int ph = rcd_cfa_phase(gy, gx, cfa_id & 3);
    size_t idx = (size_t)ly * (size_t)cw + (size_t)lx;

    float G_C = g_buf[idx];
    float R_val, B_val;
    if (ph == 0 || ph == 3) {
        R_val = r_buf[idx];
        B_val = b_buf[idx];
    } else {
        float r_N = rcd_clamped(r_buf, cw, ch, ly - 1, lx);
        float r_S = rcd_clamped(r_buf, cw, ch, ly + 1, lx);
        float r_W = rcd_clamped(r_buf, cw, ch, ly, lx - 1);
        float r_E = rcd_clamped(r_buf, cw, ch, ly, lx + 1);
        float b_N = rcd_clamped(b_buf, cw, ch, ly - 1, lx);
        float b_S = rcd_clamped(b_buf, cw, ch, ly + 1, lx);
        float b_W = rcd_clamped(b_buf, cw, ch, ly, lx - 1);
        float b_E = rcd_clamped(b_buf, cw, ch, ly, lx + 1);
        float g_N = rcd_clamped(g_buf, cw, ch, ly - 1, lx);
        float g_S = rcd_clamped(g_buf, cw, ch, ly + 1, lx);
        float g_W = rcd_clamped(g_buf, cw, ch, ly, lx - 1);
        float g_E = rcd_clamped(g_buf, cw, ch, ly, lx + 1);
        float vhd = vh_disc[idx];
        float cdR_V = 0.5f * ((r_N - g_N) + (r_S - g_S));
        float cdR_H = 0.5f * ((r_W - g_W) + (r_E - g_E));
        float cdB_V = 0.5f * ((b_N - g_N) + (b_S - g_S));
        float cdB_H = 0.5f * ((b_W - g_W) + (b_E - g_E));
        R_val = max(0.0f, G_C + (1.0f - vhd) * cdR_V + vhd * cdR_H);
        B_val = max(0.0f, G_C + (1.0f - vhd) * cdB_V + vhd * cdB_H);
    }

    if (!do_chroma) {
        vstore_half4((float4)(R_val, G_C, B_val, 0.0f), idx, (__global half*)h4_out);
        return;
    }

    float rs = sqrt(max(0.0f, R_val));
    float gs = sqrt(max(0.0f, G_C));
    float bs = sqrt(max(0.0f, B_val));
    float Y  =  0.299000f * rs + 0.587000f * gs + 0.114000f * bs;
    float Cb = -0.168736f * rs - 0.331264f * gs + 0.500000f * bs;
    float Cr =  0.500000f * rs - 0.418688f * gs - 0.081312f * bs;
    float denom = max(Y, 0.02f);
    y_out[idx] = Y;
    u_out[idx] = Cb / denom;
    v_out[idx] = Cr / denom;
}

// Pass 6a-H: Separable 5-tap horizontal Y_max / Y_min for defringe
__kernel void s3_rcd_defringe_h(
    __global const float* y_buf,
    int cw, int ch,
    __global float* ymax_h,
    __global float* ymin_h)
{
    int lx = get_global_id(0);
    int ly = get_global_id(1);
    if (lx >= cw || ly >= ch) return;

    size_t row = (size_t)ly * (size_t)cw;
    float mx = y_buf[row + (size_t)lx];
    float mn = mx;
    for (int dx = -2; dx <= 2; ++dx) {
        float v = y_buf[row + (size_t)clamp(lx + dx, 0, cw - 1)];
        mx = fmax(mx, v);
        mn = fmin(mn, v);
    }
    ymax_h[row + (size_t)lx] = mx;
    ymin_h[row + (size_t)lx] = mn;
}

// Pass 6a-V: Vertical 5-tap Y_max / Y_min + in-place highlight-edge purple/CA defringe on (u, v)
__kernel void s3_rcd_defringe_v(
    __global const float* ymax_h,
    __global const float* ymin_h,
    int cw, int ch,
    float defringe_strength,
    __global float* u_buf,
    __global float* v_buf)
{
    int lx = get_global_id(0);
    int ly = get_global_id(1);
    if (lx >= cw || ly >= ch) return;

    size_t idx = (size_t)ly * (size_t)cw + (size_t)lx;
    float mx = ymax_h[idx];
    float mn = ymin_h[idx];
    for (int dy = -2; dy <= 2; ++dy) {
        size_t nidx = (size_t)clamp(ly + dy, 0, ch - 1) * (size_t)cw + (size_t)lx;
        mx = fmax(mx, ymax_h[nidx]);
        mn = fmin(mn, ymin_h[nidx]);
    }
    float contrast = mx - mn;
    float w_edge = s3_smoothstep(0.18f, 0.42f, contrast) * s3_smoothstep(0.45f, 0.80f, mx);
    if (w_edge > 1e-4f) {
        float u = u_buf[idx];
        float v = v_buf[idx];
        float w_purple = s3_smoothstep(0.015f, 0.12f, fmin(u, v));
        float w_green = 0.45f * s3_smoothstep(0.03f, 0.18f, fmin(-u, -v)) *
                        s3_smoothstep(0.30f, 0.55f, contrast);
        float atten = fmin(0.92f, defringe_strength * w_edge * fmax(w_purple, w_green));
        if (atten > 0.0f) {
            u_buf[idx] = u * (1.0f - atten);
            v_buf[idx] = v * (1.0f - atten);
        }
    }
}

// Pass 6b: 3x3 exact median filter on (u, v) -> (u_med, v_med)
__kernel void s3_rcd_fcs_med(
    __global const float* u_buf,
    __global const float* v_buf,
    int cw, int ch,
    __global float* u_med,
    __global float* v_med)
{
    int lx = get_global_id(0);
    int ly = get_global_id(1);
    if (lx >= cw || ly >= ch) return;

    size_t idx = (size_t)ly * (size_t)cw + (size_t)lx;
    u_med[idx] = rcd_median9(
        rcd_clamped(u_buf, cw, ch, ly - 1, lx - 1), rcd_clamped(u_buf, cw, ch, ly - 1, lx), rcd_clamped(u_buf, cw, ch, ly - 1, lx + 1),
        rcd_clamped(u_buf, cw, ch, ly,     lx - 1), u_buf[idx],                              rcd_clamped(u_buf, cw, ch, ly,     lx + 1),
        rcd_clamped(u_buf, cw, ch, ly + 1, lx - 1), rcd_clamped(u_buf, cw, ch, ly + 1, lx), rcd_clamped(u_buf, cw, ch, ly + 1, lx + 1));
    v_med[idx] = rcd_median9(
        rcd_clamped(v_buf, cw, ch, ly - 1, lx - 1), rcd_clamped(v_buf, cw, ch, ly - 1, lx), rcd_clamped(v_buf, cw, ch, ly - 1, lx + 1),
        rcd_clamped(v_buf, cw, ch, ly,     lx - 1), v_buf[idx],                              rcd_clamped(v_buf, cw, ch, ly,     lx + 1),
        rcd_clamped(v_buf, cw, ch, ly + 1, lx - 1), rcd_clamped(v_buf, cw, ch, ly + 1, lx), rcd_clamped(v_buf, cw, ch, ly + 1, lx + 1));
}

// Pass 6c-H: Horizontal 5-tap rational chroma bilateral on (u_med, v_med) -> (u_h, v_h)
__kernel void s3_rcd_fcs_bilat_h(
    __global const float* u_med,
    __global const float* v_med,
    int cw, int ch,
    float half_inv_2s2,
    __global float* u_h,
    __global float* v_h)
{
    int lx = get_global_id(0);
    int ly = get_global_id(1);
    if (lx >= cw || ly >= ch) return;

    size_t row = (size_t)ly * (size_t)cw;
    float uc = u_med[row + (size_t)lx];
    float vc = v_med[row + (size_t)lx];
    float au = uc, av = vc, aw = 1.0f;
    const float kWs[5] = {0.36f, 0.77f, 1.00f, 0.77f, 0.36f};
    for (int dx = -2; dx <= 2; ++dx) {
        if (dx == 0) continue;
        int lx2 = clamp(lx + dx, 0, cw - 1);
        float nu = u_med[row + (size_t)lx2];
        float nv = v_med[row + (size_t)lx2];
        float du = nu - uc;
        float dv = nv - vc;
        float t = 1.0f / (1.0f + (du * du + dv * dv) * half_inv_2s2);
        float w = kWs[dx + 2] * t * t;
        au += w * nu;
        av += w * nv;
        aw += w;
    }
    float iaw = 1.0f / aw;
    u_h[row + (size_t)lx] = au * iaw;
    v_h[row + (size_t)lx] = av * iaw;
}

// Pass 6c-V + Inverse YCbCr -> half4 RGB output (handles both do_fcs=1 and do_fcs=0)
__kernel void s3_rcd_fcs_bilat_v_out(
    __global const float* y_buf,
    __global const float* u_orig,
    __global const float* v_orig,
    __global const float* u_h,
    __global const float* v_h,
    int cw, int ch,
    int do_fcs,
    float fcs_strength,
    float half_inv_2s2,
    __global ushort* h4_out)
{
    int lx = get_global_id(0);
    int ly = get_global_id(1);
    if (lx >= cw || ly >= ch) return;

    size_t idx = (size_t)ly * (size_t)cw + (size_t)lx;
    float u_out = u_orig[idx];
    float v_out = v_orig[idx];
    if (do_fcs) {
        float uc = u_h[idx];
        float vc = v_h[idx];
        float au = uc, av = vc, aw = 1.0f;
        const float kWs[5] = {0.36f, 0.77f, 1.00f, 0.77f, 0.36f};
        for (int dy = -2; dy <= 2; ++dy) {
            if (dy == 0) continue;
            size_t nidx = (size_t)clamp(ly + dy, 0, ch - 1) * (size_t)cw + (size_t)lx;
            float nu = u_h[nidx];
            float nv = v_h[nidx];
            float du = nu - uc;
            float dv = nv - vc;
            float t = 1.0f / (1.0f + (du * du + dv * dv) * half_inv_2s2);
            float w = kWs[dy + 2] * t * t;
            au += w * nu;
            av += w * nv;
            aw += w;
        }
        float iaw = 1.0f / aw;
        u_out = u_out + fcs_strength * (au * iaw - u_out);
        v_out = v_out + fcs_strength * (av * iaw - v_out);
    }

    float Y = y_buf[idx];
    float denom = max(Y, 0.02f);
    float Cb2 = u_out * denom;
    float Cr2 = v_out * denom;
    float Rs = max(0.0f, Y + 1.402000f * Cr2);
    float Gs = max(0.0f, Y - 0.344136f * Cb2 - 0.714136f * Cr2);
    float Bs = max(0.0f, Y + 1.772000f * Cb2);
    vstore_half4((float4)(Rs * Rs, Gs * Gs, Bs * Bs, 0.0f), idx, (__global half*)h4_out);
}

)CL";

}  // namespace sm8650
