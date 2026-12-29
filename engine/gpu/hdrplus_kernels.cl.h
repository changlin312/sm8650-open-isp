#pragma once

namespace sm8650 {

// Embedded OpenCL C kernels for Adreno 750 HDR+ (Phase 2D optimized).
// Matches research/src/hdrplus_merge.py math exactly in canonical [R, Gr, Gb, B] linear [0, 1] domain.
static const char* kHdrPlusOpenCLKernels = R"CL(
#pragma OPENCL EXTENSION cl_khr_fp16 : enable

// Precomputed twiddle factors exp(-2*pi*i*k/32) for k = 0..15 (zero runtime cos/sin).
__constant float2 kTwiddle32[16] = {
    (float2)( 1.00000000f,  0.00000000f),
    (float2)( 0.98078528f, -0.19509032f),
    (float2)( 0.92387953f, -0.38268343f),
    (float2)( 0.83146961f, -0.55557023f),
    (float2)( 0.70710678f, -0.70710678f),
    (float2)( 0.55557023f, -0.83146961f),
    (float2)( 0.38268343f, -0.92387953f),
    (float2)( 0.19509032f, -0.98078528f),
    (float2)( 0.00000000f, -1.00000000f),
    (float2)(-0.19509032f, -0.98078528f),
    (float2)(-0.38268343f, -0.92387953f),
    (float2)(-0.55557023f, -0.83146961f),
    (float2)(-0.70710678f, -0.70710678f),
    (float2)(-0.83146961f, -0.55557023f),
    (float2)(-0.92387953f, -0.38268343f),
    (float2)(-0.98078528f, -0.19509032f)
};

inline int reflect_idx(int i, int n) {
    if (n <= 1) return 0;
    while (i < 0 || i >= n) {
        if (i < 0) i = -i;
        if (i >= n) i = 2 * (n - 1) - i;
    }
    return i;
}

inline int clamp_i(int v, int lo, int hi) {
    return v < lo ? lo : (v > hi ? hi : v);
}

inline int bitrev5(int i) {
    return ((i & 1) << 4) | ((i & 2) << 2) | (i & 4) | ((i & 8) >> 2) | ((i & 16) >> 4);
}

__kernel void zero_float_buf(__global float* buf, int count) {
    int i = get_global_id(0);
    if (i < count) buf[i] = 0.0f;
}

// Lightweight same-color 8-neighbor hot/dead pixel removal (texture-safe: preserves
// 1px edges, corners, and Nyquist checkerboards because all 8 same-color neighbors are checked).
inline float dpc_8nb(float c,
                     float n, float s, float w, float e,
                     float nw, float ne, float sw, float se) {
    float mn4 = min(min(n, s), min(w, e));
    float mx4 = max(max(n, s), max(w, e));
    float mn8 = min(mn4, min(min(nw, ne), min(sw, se)));
    float mx8 = max(mx4, max(max(nw, ne), max(sw, se)));
    float med4 = 0.5f * ((n + s + w + e) - mn4 - mx4);
    float thr = max(0.05f, 0.85f * (mx8 - mn8) + 0.15f * med4);
    if (c > mx8 + thr || c < mn8 - thr) return med4;
    return c;
}

inline float sample_bayer_f32_dpc(__global const float* bayer, int img_h, int img_w, int by, int bx, int enable_dpc) {
    float c = bayer[by * img_w + bx];
    if (!enable_dpc) return c;
    int py0 = by & 1;
    int px0 = bx & 1;
    int ym = max(py0, by - 2);
    int yp = min(img_h - 2 + py0, by + 2);
    int xm = max(px0, bx - 2);
    int xp = min(img_w - 2 + px0, bx + 2);
    return dpc_8nb(
        c,
        bayer[ym * img_w + bx], bayer[yp * img_w + bx],
        bayer[by * img_w + xm], bayer[by * img_w + xp],
        bayer[ym * img_w + xm], bayer[ym * img_w + xp],
        bayer[yp * img_w + xm], bayer[yp * img_w + xp]);
}

inline float sample_bayer_u16_dpc(__global const ushort* raw_u16, int img_h, int img_w, int row_stride_u16,
                                  int by, int bx, float bl, float inv_denom, int enable_dpc) {
    float c = clamp(((float)raw_u16[(size_t)by * (size_t)row_stride_u16 + bx] - bl) * inv_denom, 0.0f, 1.0f);
    if (!enable_dpc) return c;
    int py0 = by & 1;
    int px0 = bx & 1;
    int ym = max(py0, by - 2);
    int yp = min(img_h - 2 + py0, by + 2);
    int xm = max(px0, bx - 2);
    int xp = min(img_w - 2 + px0, bx + 2);
    size_t rm = (size_t)ym * (size_t)row_stride_u16;
    size_t rc = (size_t)by * (size_t)row_stride_u16;
    size_t rp = (size_t)yp * (size_t)row_stride_u16;
    float n  = clamp(((float)raw_u16[rm + bx] - bl) * inv_denom, 0.0f, 1.0f);
    float s  = clamp(((float)raw_u16[rp + bx] - bl) * inv_denom, 0.0f, 1.0f);
    float w  = clamp(((float)raw_u16[rc + xm] - bl) * inv_denom, 0.0f, 1.0f);
    float e  = clamp(((float)raw_u16[rc + xp] - bl) * inv_denom, 0.0f, 1.0f);
    float nw = clamp(((float)raw_u16[rm + xm] - bl) * inv_denom, 0.0f, 1.0f);
    float ne = clamp(((float)raw_u16[rm + xp] - bl) * inv_denom, 0.0f, 1.0f);
    float sw = clamp(((float)raw_u16[rp + xm] - bl) * inv_denom, 0.0f, 1.0f);
    float se = clamp(((float)raw_u16[rp + xp] - bl) * inv_denom, 0.0f, 1.0f);
    return dpc_8nb(c, n, s, w, e, nw, ne, sw, se);
}

// Convert normalized linear Bayer (H, W) into reflect-padded 4ch (4, hp, wp) [R, Gr, Gb, B]
// directly at frame_slot (eliminates alt_stack host round-trip!) and compute level-0 luma.
// cfa_id: 0=GBRG, 1=RGGB, 2=GRBG, 3=BGGR
__kernel void pack_4ch_and_luma(
    __global const float* bayer,
    __global half* out_4ch_base,
    __global half* out_luma,
    int img_h,
    int img_w,
    int h2,
    int w2,
    int hp,
    int wp,
    int cfa_id,
    int frame_slot,
    int enable_dpc)
{
    int x = get_global_id(0);
    int y = get_global_id(1);
    if (x >= wp || y >= hp) return;

    int sy = reflect_idx(y, h2);
    int sx = reflect_idx(x, w2);
    int by = sy * 2;
    int bx = sx * 2;
    float p00 = sample_bayer_f32_dpc(bayer, img_h, img_w, by,     bx,     enable_dpc);
    float p01 = sample_bayer_f32_dpc(bayer, img_h, img_w, by,     bx + 1, enable_dpc);
    float p10 = sample_bayer_f32_dpc(bayer, img_h, img_w, by + 1, bx,     enable_dpc);
    float p11 = sample_bayer_f32_dpc(bayer, img_h, img_w, by + 1, bx + 1, enable_dpc);

    float r, gr, gb, b;
    if (cfa_id == 0) { r = p10; gr = p00; gb = p11; b = p01; }       // GBRG
    else if (cfa_id == 1) { r = p00; gr = p01; gb = p10; b = p11; }  // RGGB
    else if (cfa_id == 2) { r = p01; gr = p00; gb = p11; b = p10; }  // GRBG
    else { r = p11; gr = p10; gb = p01; b = p00; }                   // BGGR

    int plane = hp * wp;
    int idx = y * wp + x;
    __global half* dst = out_4ch_base + (size_t)frame_slot * 4 * (size_t)plane;
    dst[idx] = convert_half(r);
    dst[plane + idx] = convert_half(gr);
    dst[2 * plane + idx] = convert_half(gb);
    dst[3 * plane + idx] = convert_half(b);
    out_luma[idx] = convert_half(0.25f * (r + gr + gb + b));
}

// Direct uint16 RAW_SENSOR upload kernel: subtracts per-position dynamic black level,
// normalizes to [0, 1], applies optional pre-alignment DPC, reflect-pads, packs canonical
// 4ch [R, Gr, Gb, B] directly into frame_slot, and computes level-0 luma.
__kernel void pack_u16_4ch_and_luma(
    __global const ushort* raw_u16,
    __global half* out_4ch_base,
    __global half* out_luma,
    int img_h,
    int img_w,
    int row_stride_u16,
    int h2,
    int w2,
    int hp,
    int wp,
    int cfa_id,
    int frame_slot,
    float bl0,
    float bl1,
    float bl2,
    float bl3,
    float inv_denom,
    int enable_dpc)
{
    int x = get_global_id(0);
    int y = get_global_id(1);
    if (x >= wp || y >= hp) return;

    int sy = reflect_idx(y, h2);
    int sx = reflect_idx(x, w2);
    int by = sy * 2;
    int bx = sx * 2;
    float p00 = sample_bayer_u16_dpc(raw_u16, img_h, img_w, row_stride_u16, by,     bx,     bl0, inv_denom, enable_dpc);
    float p01 = sample_bayer_u16_dpc(raw_u16, img_h, img_w, row_stride_u16, by,     bx + 1, bl1, inv_denom, enable_dpc);
    float p10 = sample_bayer_u16_dpc(raw_u16, img_h, img_w, row_stride_u16, by + 1, bx,     bl2, inv_denom, enable_dpc);
    float p11 = sample_bayer_u16_dpc(raw_u16, img_h, img_w, row_stride_u16, by + 1, bx + 1, bl3, inv_denom, enable_dpc);

    float r, gr, gb, b;
    if (cfa_id == 0) { r = p10; gr = p00; gb = p11; b = p01; }       // GBRG
    else if (cfa_id == 1) { r = p00; gr = p01; gb = p10; b = p11; }  // RGGB
    else if (cfa_id == 2) { r = p01; gr = p00; gb = p11; b = p10; }  // GRBG
    else { r = p11; gr = p10; gb = p01; b = p00; }                   // BGGR

    int plane = hp * wp;
    int idx = y * wp + x;
    __global half* dst = out_4ch_base + (size_t)frame_slot * 4 * (size_t)plane;
    dst[idx] = convert_half(r);
    dst[plane + idx] = convert_half(gr);
    dst[2 * plane + idx] = convert_half(gb);
    dst[3 * plane + idx] = convert_half(b);
    out_luma[idx] = convert_half(0.25f * (r + gr + gb + b));
}

// 2x2 average pooling downsample for alignment pyramid.
__kernel void downsample_2x2(
    __global const half* src,
    __global half* dst,
    int src_h,
    int src_w,
    int dst_h,
    int dst_w)
{
    int x = get_global_id(0);
    int y = get_global_id(1);
    if (x >= dst_w || y >= dst_h) return;
    int sy = y * 2;
    int sx = x * 2;
    float s = (float)src[sy * src_w + sx] + (float)src[sy * src_w + sx + 1] +
              (float)src[(sy + 1) * src_w + sx] + (float)src[(sy + 1) * src_w + sx + 1];
    dst[y * dst_w + x] = convert_half(0.25f * s);
}

// Occupancy-optimized COARSE alignment kernel (L3, L2, L1: t_lvl <= 16, rad <= 4).
// Uses only 1.6 KB local half memory (vs 9.5 KB float before) -> ~5x higher occupancy on Adreno 750.
// Vectorized half4 SAD inner loop. Work-group size MUST be (64, 1, 1); group grid = (nx, ny, 1).
__kernel void align_pyramid_coarse_wg(
    __global const half* ref,
    __global const half* alt,
    __global int* dy_buf_base,
    __global int* dx_buf_base,
    __global float* sub_dy_buf_base,
    __global float* sub_dx_buf_base,
    int hl,
    int wl,
    int ny,
    int nx,
    int tile0,
    int stride0,
    int scale,
    int t_lvl,
    int rad,
    int is_coarsest,
    int shift_slot)
{
    int tid = get_local_id(0);
    int c = get_group_id(0);
    int r = get_group_id(1);
    if (c >= nx || r >= ny) return;

    int tile_idx = r * nx + c;
    int slot_off = shift_slot * ny * nx;
    __global int* dy_buf = dy_buf_base + slot_off;
    __global int* dx_buf = dx_buf_base + slot_off;

    __local half ref_s[256];  // max 16x16
    __local half alt_s[576];  // max (16+8)x(16+8) = 24x24
    __local float red_err[64];
    __local int red_dy[64];
    __local int red_dx[64];
    __local int dy0_s;
    __local int dx0_s;

    if (tid == 0) {
        dy0_s = is_coarsest ? 0 : (dy_buf[tile_idx] * 2);
        dx0_s = is_coarsest ? 0 : (dx_buf[tile_idx] * 2);
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    int dy0 = dy0_s;
    int dx0 = dx0_s;

    int ys0 = r * stride0;
    int xs0 = c * stride0;
    int yc = (ys0 + tile0 / 2) / scale;
    int xc = (xs0 + tile0 / 2) / scale;
    int y0 = clamp_i(yc - t_lvl / 2, 0, max(0, hl - t_lvl));
    int x0 = clamp_i(xc - t_lvl / 2, 0, max(0, wl - t_lvl));

    int ref_n = t_lvl * t_lvl;
    for (int i = tid; i < ref_n; i += 64) {
        int py = i / t_lvl;
        int px = i - py * t_lvl;
        ref_s[i] = ref[(y0 + py) * wl + (x0 + px)];
    }

    int aw = t_lvl + 2 * rad;
    int alt_n = aw * aw;
    int ay_base = y0 + dy0 - rad;
    int ax_base = x0 + dx0 - rad;
    for (int i = tid; i < alt_n; i += 64) {
        int py = i / aw;
        int px = i - py * aw;
        int ay = clamp_i(ay_base + py, 0, hl - 1);
        int ax = clamp_i(ax_base + px, 0, wl - 1);
        alt_s[i] = alt[ay * wl + ax];
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    int side = 2 * rad + 1;
    int n_cand = side * side;
    float my_best = 1e30f;
    int my_dy = dy0;
    int my_dx = dx0;

    for (int cand = tid; cand < n_cand; cand += 64) {
        int oy_i = cand / side;
        int ox_i = cand - oy_i * side;
        float4 acc4 = (float4)(0.0f);
        for (int py = 0; py < t_lvl; ++py) {
            int r_off = py * t_lvl;
            int a_off = (py + oy_i) * aw + ox_i;
            for (int px = 0; px < t_lvl; px += 4) {
                half4 rv = vload4(0, ref_s + r_off + px);
                half4 av = vload4(0, alt_s + a_off + px);
                acc4 += fabs(convert_float4(rv) - convert_float4(av));
            }
        }
        float sum = acc4.x + acc4.y + acc4.z + acc4.w;
        if (sum < my_best) {
            my_best = sum;
            my_dy = dy0 + (oy_i - rad);
            my_dx = dx0 + (ox_i - rad);
        }
    }
    red_err[tid] = my_best;
    red_dy[tid] = my_dy;
    red_dx[tid] = my_dx;
    barrier(CLK_LOCAL_MEM_FENCE);

    for (int stride = 32; stride > 0; stride >>= 1) {
        if (tid < stride) {
            float oe = red_err[tid + stride];
            if (oe < red_err[tid]) {
                red_err[tid] = oe;
                red_dy[tid] = red_dy[tid + stride];
                red_dx[tid] = red_dx[tid + stride];
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    if (tid == 0) {
        dy_buf[tile_idx] = red_dy[0];
        dx_buf[tile_idx] = red_dx[0];
    }
}

// Occupancy-optimized FINE alignment kernel (L0: t_lvl=32, rad=2, 25 candidates).
// Uses 4.6 KB local half memory (vs 9.5 KB float before) -> ~2x higher occupancy on Adreno 750.
// Vectorized half4 SAD inner loop (8 iters/row vs 32 scalar).
__kernel void align_pyramid_fine_wg(
    __global const half* ref,
    __global const half* alt,
    __global int* dy_buf_base,
    __global int* dx_buf_base,
    __global float* sub_dy_buf_base,
    __global float* sub_dx_buf_base,
    int hl,
    int wl,
    int ny,
    int nx,
    int tile0,
    int stride0,
    int scale,
    int t_lvl,
    int rad,
    int is_coarsest,
    int shift_slot)
{
    int tid = get_local_id(0);
    int c = get_group_id(0);
    int r = get_group_id(1);
    if (c >= nx || r >= ny) return;

    int tile_idx = r * nx + c;
    int slot_off = shift_slot * ny * nx;
    __global int* dy_buf = dy_buf_base + slot_off;
    __global int* dx_buf = dx_buf_base + slot_off;
    __global float* sub_dy_buf = sub_dy_buf_base + slot_off;
    __global float* sub_dx_buf = sub_dx_buf_base + slot_off;

    __local half ref_s[1024];   // 32x32
    __local half alt_s[1296];   // (32+4)x(32+4) = 36x36
    __local float red_err[64];
    __local float cand_err[25];
    __local int dy0_s;
    __local int dx0_s;

    if (tid == 0) {
        dy0_s = is_coarsest ? 0 : (dy_buf[tile_idx] * 2);
        dx0_s = is_coarsest ? 0 : (dx_buf[tile_idx] * 2);
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    int dy0 = dy0_s;
    int dx0 = dx0_s;

    int ys0 = r * stride0;
    int xs0 = c * stride0;
    int yc = (ys0 + tile0 / 2) / scale;
    int xc = (xs0 + tile0 / 2) / scale;
    int y0 = clamp_i(yc - 16, 0, max(0, hl - 32));
    int x0 = clamp_i(xc - 16, 0, max(0, wl - 32));

    for (int i = tid; i < 1024; i += 64) {
        int py = i >> 5;
        int px = i & 31;
        ref_s[i] = ref[(y0 + py) * wl + (x0 + px)];
    }

    int aw = 32 + 2 * rad;
    int alt_n = aw * aw;
    int ay_base = y0 + dy0 - rad;
    int ax_base = x0 + dx0 - rad;
    for (int i = tid; i < alt_n; i += 64) {
        int py = i / aw;
        int px = i - py * aw;
        int ay = clamp_i(ay_base + py, 0, hl - 1);
        int ax = clamp_i(ax_base + px, 0, wl - 1);
        alt_s[i] = alt[ay * wl + ax];
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    int side = 2 * rad + 1;
    int n_cand = side * side;
    if (tid < 2 * n_cand) {
        int cand = (tid < n_cand) ? tid : (tid - n_cand);
        int half_idx = (tid < n_cand) ? 0 : 1;
        int oy_i = cand / side;
        int ox_i = cand - oy_i * side;
        int py0 = half_idx * 16;
        int py1 = py0 + 16;
        float4 acc4 = (float4)(0.0f);
        for (int py = py0; py < py1; ++py) {
            int r_off = py * 32;
            int a_off = (py + oy_i) * aw + ox_i;
            for (int px = 0; px < 32; px += 4) {
                half4 rv = vload4(0, ref_s + r_off + px);
                half4 av = vload4(0, alt_s + a_off + px);
                acc4 += fabs(convert_float4(rv) - convert_float4(av));
            }
        }
        red_err[tid] = acc4.x + acc4.y + acc4.z + acc4.w;
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    if (tid < n_cand) {
        cand_err[tid] = red_err[tid] + red_err[tid + n_cand];
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    if (tid == 0) {
        float best_err = 1e30f;
        int best_oy = rad;
        int best_ox = rad;
        for (int oy_i = 0; oy_i < side; ++oy_i) {
            for (int ox_i = 0; ox_i < side; ++ox_i) {
                float e = cand_err[oy_i * side + ox_i];
                if (e < best_err) {
                    best_err = e;
                    best_oy = oy_i;
                    best_ox = ox_i;
                }
            }
        }
        dy_buf[tile_idx] = dy0 + (best_oy - rad);
        dx_buf[tile_idx] = dx0 + (best_ox - rad);
        float sdy = 0.0f;
        float sdx = 0.0f;
        if (best_oy > 0 && best_oy < side - 1) {
            float em = cand_err[(best_oy - 1) * side + best_ox];
            float e0 = cand_err[best_oy * side + best_ox];
            float ep = cand_err[(best_oy + 1) * side + best_ox];
            float denom = 2.0f * (em - 2.0f * e0 + ep);
            if (denom > 1e-6f) sdy = clamp((em - ep) / denom, -0.5f, 0.5f);
        }
        if (best_ox > 0 && best_ox < side - 1) {
            float em = cand_err[best_oy * side + (best_ox - 1)];
            float e0 = cand_err[best_oy * side + best_ox];
            float ep = cand_err[best_oy * side + (best_ox + 1)];
            float denom = 2.0f * (em - 2.0f * e0 + ep);
            if (denom > 1e-6f) sdx = clamp((em - ep) / denom, -0.5f, 0.5f);
        }
        sub_dy_buf[tile_idx] = sdy;
        sub_dx_buf[tile_idx] = sdx;
    }
}

// Compute per-tile Wiener noise power across all 4 channels.
// Work-group size = (64, 1, 1); groups = (nx, ny, 1).
__kernel void compute_tile_noise_pow(
    __global const half* ref_4ch,
    __global float* noise_pow_out,
    int hp,
    int wp,
    int ny,
    int nx,
    int stride,
    float a_avg,
    float b_avg,
    float wiener_c,
    float win_energy)
{
    int tid = get_local_id(0);
    int c = get_group_id(0);
    int r = get_group_id(1);
    if (c >= nx || r >= ny) return;

    int y0 = r * stride;
    int x0 = c * stride;
    int plane = hp * wp;

    float part = 0.0f;
    for (int ch = 0; ch < 4; ++ch) {
        int ch_off = ch * plane + y0 * wp + x0;
        for (int i = tid; i < 1024; i += 64) {
            int py = i >> 5;
            int px = i & 31;
            part += (float)ref_4ch[ch_off + py * wp + px];
        }
    }
    __local float red[64];
    red[tid] = part;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int s = 32; s > 0; s >>= 1) {
        if (tid < s) red[tid] += red[tid + s];
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    if (tid == 0) {
        float tile_mean = max(0.0f, red[0] / (4.0f * 1024.0f));
        float var_spatial = max(a_avg * tile_mean + b_avg, 1e-9f);
        noise_pow_out[r * nx + c] = wiener_c * var_spatial * win_energy;
    }
}

// Helper: one parallel butterfly on a single row inside __local half2 smem[32][33].
inline void butterfly_row_h(__local half2 smem[32][33], int row, int idx0, int idx1, half2 tw) {
    half2 u = smem[row][idx0];
    half2 v = smem[row][idx1];
    half tr = v.x * tw.x - v.y * tw.y;
    half ti = v.x * tw.y + v.y * tw.x;
    smem[row][idx0] = (half2)(u.x + tr, u.y + ti);
    smem[row][idx1] = (half2)(u.x - tr, u.y - ti);
}

inline void butterfly_col_h(__local half2 smem[32][33], int col, int idx0, int idx1, half2 tw) {
    half2 u = smem[idx0][col];
    half2 v = smem[idx1][col];
    half tr = v.x * tw.x - v.y * tw.y;
    half ti = v.x * tw.y + v.y * tw.x;
    smem[idx0][col] = (half2)(u.x + tr, u.y + ti);
    smem[idx1][col] = (half2)(u.x - tr, u.y - ti);
}

// 128-thread parallel 32x32 2D radix-2 DIT FFT in a SINGLE __local half2 smem[32][33] (4.1 KB).
// Work-group MUST be (16, 8, 1): lx in 0..15, ly in 0..7.
inline void fft2d_32x32_par(__local half2 smem[32][33], int lx, int ly, int inverse) {
    int r0 = ly, r1 = ly + 8, r2 = ly + 16, r3 = ly + 24;
    int lx16 = lx + 16;
    int br0 = bitrev5(lx);
    int br1 = bitrev5(lx16);

    half2 a0 = smem[r0][lx], a1 = smem[r0][lx16];
    half2 a2 = smem[r1][lx], a3 = smem[r1][lx16];
    half2 a4 = smem[r2][lx], a5 = smem[r2][lx16];
    half2 a6 = smem[r3][lx], a7 = smem[r3][lx16];
    barrier(CLK_LOCAL_MEM_FENCE);
    smem[r0][br0] = a0; smem[r0][br1] = a1;
    smem[r1][br0] = a2; smem[r1][br1] = a3;
    smem[r2][br0] = a4; smem[r2][br1] = a5;
    smem[r3][br0] = a6; smem[r3][br1] = a7;
    barrier(CLK_LOCAL_MEM_FENCE);

    for (int s = 0; s < 5; ++s) {
        int half_len = 1 << s;
        int len = half_len << 1;
        int j = lx & (half_len - 1);
        int idx0 = (lx >> s) * len + j;
        int idx1 = idx0 + half_len;
        half2 tw = convert_half2(kTwiddle32[j << (4 - s)]);
        if (inverse) tw.y = -tw.y;
        butterfly_row_h(smem, r0, idx0, idx1, tw);
        butterfly_row_h(smem, r1, idx0, idx1, tw);
        butterfly_row_h(smem, r2, idx0, idx1, tw);
        butterfly_row_h(smem, r3, idx0, idx1, tw);
        barrier(CLK_LOCAL_MEM_FENCE);
    }

    half2 b0 = smem[lx][r0], b1 = smem[lx16][r0];
    half2 b2 = smem[lx][r1], b3 = smem[lx16][r1];
    half2 b4 = smem[lx][r2], b5 = smem[lx16][r2];
    half2 b6 = smem[lx][r3], b7 = smem[lx16][r3];
    barrier(CLK_LOCAL_MEM_FENCE);
    smem[br0][r0] = b0; smem[br1][r0] = b1;
    smem[br0][r1] = b2; smem[br1][r1] = b3;
    smem[br0][r2] = b4; smem[br1][r2] = b5;
    smem[br0][r3] = b6; smem[br1][r3] = b7;
    barrier(CLK_LOCAL_MEM_FENCE);

    for (int s = 0; s < 5; ++s) {
        int half_len = 1 << s;
        int len = half_len << 1;
        int j = lx & (half_len - 1);
        int idx0 = (lx >> s) * len + j;
        int idx1 = idx0 + half_len;
        half2 tw = convert_half2(kTwiddle32[j << (4 - s)]);
        if (inverse) tw.y = -tw.y;
        butterfly_col_h(smem, r0, idx0, idx1, tw);
        butterfly_col_h(smem, r1, idx0, idx1, tw);
        butterfly_col_h(smem, r2, idx0, idx1, tw);
        butterfly_col_h(smem, r3, idx0, idx1, tw);
        barrier(CLK_LOCAL_MEM_FENCE);
    }

    if (inverse) {
        const half inv_1024 = (half)(1.0f / 1024.0f);
        smem[r0][lx] *= inv_1024; smem[r0][lx16] *= inv_1024;
        smem[r1][lx] *= inv_1024; smem[r1][lx16] *= inv_1024;
        smem[r2][lx] *= inv_1024; smem[r2][lx16] *= inv_1024;
        smem[r3][lx] *= inv_1024; smem[r3][lx16] *= inv_1024;
        barrier(CLK_LOCAL_MEM_FENCE);
    }
}

inline void split_hermitian_2ch(__local half2 smem[32][33], int v, int u, half2* f0, half2* f1) {
    int vc = (32 - v) & 31;
    int uc = (32 - u) & 31;
    half2 zp = smem[v][u];
    half2 zm = smem[vc][uc];
    const half h5 = (half)0.5f;
    *f0 = (half2)((zp.x + zm.x) * h5, (zp.y - zm.y) * h5);
    *f1 = (half2)((zp.y + zm.y) * h5, (zm.x - zp.x) * h5);
}

inline void fourier_shift_pair(float2 a0, float2 a1, int v, int u, float sub_dy, float sub_dx,
                               float2* o0, float2* o1) {
    float fy = (v == 16) ? 0.0f : ((v < 16) ? (float)v : (float)(v - 32));
    float fx = (u == 16) ? 0.0f : ((u < 16) ? (float)u : (float)(u - 32));
    float ang = 0.19634954084936207f * (fx * sub_dx + fy * sub_dy);
    float s = native_sin(ang);
    float c = native_cos(ang);
    *o0 = (float2)(a0.x * c - a0.y * s, a0.x * s + a0.y * c);
    *o1 = (float2)(a1.x * c - a1.y * s, a1.x * s + a1.y * c);
}

inline float2 combine_pair_inv(float2 m0, float2 m1, float inv_nf) {
    return (float2)((m0.x - m1.y) * inv_nf, (m0.y + m1.x) * inv_nf);
}

inline void wiener_accum(float2 rf, float2 af, float noise_pow, float2* mrg, float* neff_acc) {
    float dr = af.x - rf.x;
    float di = af.y - rf.y;
    float diff_pow = dr * dr + di * di;
    float az = clamp(noise_pow / (diff_pow + noise_pow), 0.0f, 1.0f);
    mrg->x += az * af.x + (1.0f - az) * rf.x;
    mrg->y += az * af.y + (1.0f - az) * rf.y;
    *neff_acc += az;
}

inline void wiener_bin_sep(
    __local half2 smem[32][33],
    __local const half2 ex[32],
    __local const half2 ey[32],
    int v, int u,
    int do_sub,
    float noise_pow,
    half2* r_a, half2* r_b,
    half2* m_a, half2* m_b,
    float* neff_acc0, float* neff_acc1)
{
    half2 ha0, ha1;
    split_hermitian_2ch(smem, v, u, &ha0, &ha1);
    float2 a0 = convert_float2(ha0);
    float2 a1 = convert_float2(ha1);
    if (do_sub) {
        float2 px = convert_float2(ex[u]);
        float2 py = convert_float2(ey[v]);
        float c = px.x * py.x - px.y * py.y;
        float s = px.x * py.y + px.y * py.x;
        a0 = (float2)(a0.x * c - a0.y * s, a0.x * s + a0.y * c);
        a1 = (float2)(a1.x * c - a1.y * s, a1.x * s + a1.y * c);
    }
    float2 ra = convert_float2(*r_a);
    float2 rb = convert_float2(*r_b);
    float2 ma = convert_float2(*m_a);
    float2 mb = convert_float2(*m_b);
    wiener_accum(ra, a0, noise_pow, &ma, neff_acc0);
    wiener_accum(rb, a1, noise_pow, &mb, neff_acc1);
    *m_a = convert_half2(ma);
    *m_b = convert_half2(mb);
}

// 128-thread register-optimized parallel 32x32 2D FFT Wiener merge with 2-channel real packing.
// - Half-precision global buffers (d_ref_4ch_, d_alt_stack_) halve DRAM bandwidth.
// - Half2 register state for reference/merge spectra halves GPR footprint (eliminates spilling).
// - Separable 32-entry local phase table eliminates 32x redundant native_sin/cos SFU calls.
// - Final FFT butterfly and acc_4ch/wsum accumulation remain in FP32 for >= 65 dB PSNR.
// Work-group size MUST be (16, 8, 1); global groups = (nx_p, ny_p, 2) -> 1 group per (tile, ch_pair).
__kernel void wiener_merge_32x32_fast(
    __global const half* ref_4ch,
    __global const half* alt_4ch_stack,
    __global const int* shifts_dy,
    __global const int* shifts_dx,
    __global const float* shifts_sub_dy,
    __global const float* shifts_sub_dx,
    __global const float* noise_pow_buf,
    __global const float* win2d,
    __global float* acc_4ch,
    __global float* wsum,
    __global float* ch_neff_out,
    int n_frames,
    int hp,
    int wp,
    int ny,
    int nx,
    int phase_y,
    int phase_x,
    int stride,
    int max_shift,
    float subpixel_scale,
    int gy_offset)
{
    int lx = get_local_id(0);  // 0..15
    int ly = get_local_id(1);  // 0..7
    int tid = ly * 16 + lx;    // 0..127
    int gx = get_group_id(0);
    int gy = gy_offset + get_group_id(1);
    int pair = get_group_id(2);  // 0=(R,Gr), 1=(Gb,B)

    int c = phase_x + gx * 2;
    int r = phase_y + gy * 2;
    if (c >= nx || r >= ny) return;

    int y0 = r * stride;
    int x0 = c * stride;
    int plane = hp * wp;
    int ch0 = pair * 2;
    int ch1 = ch0 + 1;
    int ch0_off = ch0 * plane;
    int ch1_off = ch1 * plane;
    int tile_idx = r * nx + c;

    int r0 = ly, r1 = ly + 8, r2 = ly + 16, r3 = ly + 24;
    int lx16 = lx + 16;

    __local half2 smem[32][33];
    __local half2 ex_s[32];
    __local half2 ey_s[32];

    // Load window weights into registers once
    half w0 = convert_half(win2d[r0 * 32 + lx]), w1 = convert_half(win2d[r0 * 32 + lx16]);
    half w2 = convert_half(win2d[r1 * 32 + lx]), w3 = convert_half(win2d[r1 * 32 + lx16]);
    half w4 = convert_half(win2d[r2 * 32 + lx]), w5 = convert_half(win2d[r2 * 32 + lx16]);
    half w6 = convert_half(win2d[r3 * 32 + lx]), w7 = convert_half(win2d[r3 * 32 + lx16]);

    // 1. Pack (ch0, ch1) reference tile -> complex 2D FFT -> split Hermitian spectra into half2 regs
    {
        int o0 = (y0 + r0) * wp + x0 + lx, o1 = (y0 + r0) * wp + x0 + lx16;
        int o2 = (y0 + r1) * wp + x0 + lx, o3 = (y0 + r1) * wp + x0 + lx16;
        int o4 = (y0 + r2) * wp + x0 + lx, o5 = (y0 + r2) * wp + x0 + lx16;
        int o6 = (y0 + r3) * wp + x0 + lx, o7 = (y0 + r3) * wp + x0 + lx16;

        smem[r0][lx]   = (half2)(ref_4ch[ch0_off + o0] * w0, ref_4ch[ch1_off + o0] * w0);
        smem[r0][lx16] = (half2)(ref_4ch[ch0_off + o1] * w1, ref_4ch[ch1_off + o1] * w1);
        smem[r1][lx]   = (half2)(ref_4ch[ch0_off + o2] * w2, ref_4ch[ch1_off + o2] * w2);
        smem[r1][lx16] = (half2)(ref_4ch[ch0_off + o3] * w3, ref_4ch[ch1_off + o3] * w3);
        smem[r2][lx]   = (half2)(ref_4ch[ch0_off + o4] * w4, ref_4ch[ch1_off + o4] * w4);
        smem[r2][lx16] = (half2)(ref_4ch[ch0_off + o5] * w5, ref_4ch[ch1_off + o5] * w5);
        smem[r3][lx]   = (half2)(ref_4ch[ch0_off + o6] * w6, ref_4ch[ch1_off + o6] * w6);
        smem[r3][lx16] = (half2)(ref_4ch[ch0_off + o7] * w7, ref_4ch[ch1_off + o7] * w7);
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    fft2d_32x32_par(smem, lx, ly, 0);

    half2 ra0, rb0, ra1, rb1, ra2, rb2, ra3, rb3;
    half2 ra4, rb4, ra5, rb5, ra6, rb6, ra7, rb7;
    split_hermitian_2ch(smem, r0, lx,   &ra0, &rb0);
    split_hermitian_2ch(smem, r0, lx16, &ra1, &rb1);
    split_hermitian_2ch(smem, r1, lx,   &ra2, &rb2);
    split_hermitian_2ch(smem, r1, lx16, &ra3, &rb3);
    split_hermitian_2ch(smem, r2, lx,   &ra4, &rb4);
    split_hermitian_2ch(smem, r2, lx16, &ra5, &rb5);
    split_hermitian_2ch(smem, r3, lx,   &ra6, &rb6);
    split_hermitian_2ch(smem, r3, lx16, &ra7, &rb7);
    half2 ma0 = ra0, ma1 = ra1, ma2 = ra2, ma3 = ra3, ma4 = ra4, ma5 = ra5, ma6 = ra6, ma7 = ra7;
    half2 mb0 = rb0, mb1 = rb1, mb2 = rb2, mb3 = rb3, mb4 = rb4, mb5 = rb5, mb6 = rb6, mb7 = rb7;
    barrier(CLK_LOCAL_MEM_FENCE);

    const float noise_pow = noise_pow_buf[tile_idx];
    const int num_alts = n_frames - 1;
    const size_t frame_stride = (size_t)4 * (size_t)plane;
    float neff_acc0 = 0.0f;
    float neff_acc1 = 0.0f;

    // 2. Accumulate aligned alt frames in frequency domain (2 channels per complex FFT)
    for (int k = 0; k < num_alts; ++k) {
        int dy = clamp_i(shifts_dy[k * ny * nx + tile_idx], -max_shift, max_shift);
        int dx = clamp_i(shifts_dx[k * ny * nx + tile_idx], -max_shift, max_shift);
        float sub_dy = shifts_sub_dy[k * ny * nx + tile_idx] * subpixel_scale;
        float sub_dx = shifts_sub_dx[k * ny * nx + tile_idx] * subpixel_scale;
        int do_sub = (fabs(sub_dy) > 1e-4f || fabs(sub_dx) > 1e-4f);

        // Separable phase shift vectors computed once per alt frame (32x fewer SFU calls!)
        if (do_sub && tid < 32) {
            float f = (tid == 16) ? 0.0f : ((tid < 16) ? (float)tid : (float)(tid - 32));
            float ax = 0.19634954084936207f * f * sub_dx;
            float ay = 0.19634954084936207f * f * sub_dy;
            ex_s[tid] = (half2)(convert_half(native_cos(ax)), convert_half(native_sin(ax)));
            ey_s[tid] = (half2)(convert_half(native_cos(ay)), convert_half(native_sin(ay)));
        }

        __global const half* alt_ch0 = alt_4ch_stack + (size_t)k * frame_stride + ch0_off;
        __global const half* alt_ch1 = alt_4ch_stack + (size_t)k * frame_stride + ch1_off;

        int ay0 = clamp_i(y0 + dy + r0, 0, hp - 1);
        int ay1 = clamp_i(y0 + dy + r1, 0, hp - 1);
        int ay2 = clamp_i(y0 + dy + r2, 0, hp - 1);
        int ay3 = clamp_i(y0 + dy + r3, 0, hp - 1);
        int ax0 = clamp_i(x0 + dx + lx, 0, wp - 1);
        int ax1 = clamp_i(x0 + dx + lx16, 0, wp - 1);

        int ao0 = ay0 * wp + ax0, ao1 = ay0 * wp + ax1;
        int ao2 = ay1 * wp + ax0, ao3 = ay1 * wp + ax1;
        int ao4 = ay2 * wp + ax0, ao5 = ay2 * wp + ax1;
        int ao6 = ay3 * wp + ax0, ao7 = ay3 * wp + ax1;

        smem[r0][lx]   = (half2)(alt_ch0[ao0] * w0, alt_ch1[ao0] * w0);
        smem[r0][lx16] = (half2)(alt_ch0[ao1] * w1, alt_ch1[ao1] * w1);
        smem[r1][lx]   = (half2)(alt_ch0[ao2] * w2, alt_ch1[ao2] * w2);
        smem[r1][lx16] = (half2)(alt_ch0[ao3] * w3, alt_ch1[ao3] * w3);
        smem[r2][lx]   = (half2)(alt_ch0[ao4] * w4, alt_ch1[ao4] * w4);
        smem[r2][lx16] = (half2)(alt_ch0[ao5] * w5, alt_ch1[ao5] * w5);
        smem[r3][lx]   = (half2)(alt_ch0[ao6] * w6, alt_ch1[ao6] * w6);
        smem[r3][lx16] = (half2)(alt_ch0[ao7] * w7, alt_ch1[ao7] * w7);
        barrier(CLK_LOCAL_MEM_FENCE);
        fft2d_32x32_par(smem, lx, ly, 0);

        wiener_bin_sep(smem, ex_s, ey_s, r0, lx,   do_sub, noise_pow, &ra0, &rb0, &ma0, &mb0, &neff_acc0, &neff_acc1);
        wiener_bin_sep(smem, ex_s, ey_s, r0, lx16, do_sub, noise_pow, &ra1, &rb1, &ma1, &mb1, &neff_acc0, &neff_acc1);
        wiener_bin_sep(smem, ex_s, ey_s, r1, lx,   do_sub, noise_pow, &ra2, &rb2, &ma2, &mb2, &neff_acc0, &neff_acc1);
        wiener_bin_sep(smem, ex_s, ey_s, r1, lx16, do_sub, noise_pow, &ra3, &rb3, &ma3, &mb3, &neff_acc0, &neff_acc1);
        wiener_bin_sep(smem, ex_s, ey_s, r2, lx,   do_sub, noise_pow, &ra4, &rb4, &ma4, &mb4, &neff_acc0, &neff_acc1);
        wiener_bin_sep(smem, ex_s, ey_s, r2, lx16, do_sub, noise_pow, &ra5, &rb5, &ma5, &mb5, &neff_acc0, &neff_acc1);
        wiener_bin_sep(smem, ex_s, ey_s, r3, lx,   do_sub, noise_pow, &ra6, &rb6, &ma6, &mb6, &neff_acc0, &neff_acc1);
        wiener_bin_sep(smem, ex_s, ey_s, r3, lx16, do_sub, noise_pow, &ra7, &rb7, &ma7, &mb7, &neff_acc0, &neff_acc1);
        barrier(CLK_LOCAL_MEM_FENCE);
    }

    // 3. Recombine M_ch0 + i*M_ch1 -> single inverse 2D FFT -> real=ch0, imag=ch1
    const float inv_nf = 1.0f / (float)n_frames;
    smem[r0][lx]   = convert_half2(combine_pair_inv(convert_float2(ma0), convert_float2(mb0), inv_nf));
    smem[r0][lx16] = convert_half2(combine_pair_inv(convert_float2(ma1), convert_float2(mb1), inv_nf));
    smem[r1][lx]   = convert_half2(combine_pair_inv(convert_float2(ma2), convert_float2(mb2), inv_nf));
    smem[r1][lx16] = convert_half2(combine_pair_inv(convert_float2(ma3), convert_float2(mb3), inv_nf));
    smem[r2][lx]   = convert_half2(combine_pair_inv(convert_float2(ma4), convert_float2(mb4), inv_nf));
    smem[r2][lx16] = convert_half2(combine_pair_inv(convert_float2(ma5), convert_float2(mb5), inv_nf));
    smem[r3][lx]   = convert_half2(combine_pair_inv(convert_float2(ma6), convert_float2(mb6), inv_nf));
    smem[r3][lx16] = convert_half2(combine_pair_inv(convert_float2(ma7), convert_float2(mb7), inv_nf));
    barrier(CLK_LOCAL_MEM_FENCE);
    fft2d_32x32_par(smem, lx, ly, 1);

    // 4. Synthesis window & lock-free FP32 accumulation for both ch0 and ch1
    int o0 = (y0 + r0) * wp + x0 + lx, o1 = (y0 + r0) * wp + x0 + lx16;
    int o2 = (y0 + r1) * wp + x0 + lx, o3 = (y0 + r1) * wp + x0 + lx16;
    int o4 = (y0 + r2) * wp + x0 + lx, o5 = (y0 + r2) * wp + x0 + lx16;
    int o6 = (y0 + r3) * wp + x0 + lx, o7 = (y0 + r3) * wp + x0 + lx16;
    float fw0 = (float)w0, fw1 = (float)w1, fw2 = (float)w2, fw3 = (float)w3;
    float fw4 = (float)w4, fw5 = (float)w5, fw6 = (float)w6, fw7 = (float)w7;

    acc_4ch[ch0_off + o0] += (float)smem[r0][lx].x   * fw0;
    acc_4ch[ch0_off + o1] += (float)smem[r0][lx16].x * fw1;
    acc_4ch[ch0_off + o2] += (float)smem[r1][lx].x   * fw2;
    acc_4ch[ch0_off + o3] += (float)smem[r1][lx16].x * fw3;
    acc_4ch[ch0_off + o4] += (float)smem[r2][lx].x   * fw4;
    acc_4ch[ch0_off + o5] += (float)smem[r2][lx16].x * fw5;
    acc_4ch[ch0_off + o6] += (float)smem[r3][lx].x   * fw6;
    acc_4ch[ch0_off + o7] += (float)smem[r3][lx16].x * fw7;

    acc_4ch[ch1_off + o0] += (float)smem[r0][lx].y   * fw0;
    acc_4ch[ch1_off + o1] += (float)smem[r0][lx16].y * fw1;
    acc_4ch[ch1_off + o2] += (float)smem[r1][lx].y   * fw2;
    acc_4ch[ch1_off + o3] += (float)smem[r1][lx16].y * fw3;
    acc_4ch[ch1_off + o4] += (float)smem[r2][lx].y   * fw4;
    acc_4ch[ch1_off + o5] += (float)smem[r2][lx16].y * fw5;
    acc_4ch[ch1_off + o6] += (float)smem[r3][lx].y   * fw6;
    acc_4ch[ch1_off + o7] += (float)smem[r3][lx16].y * fw7;

    if (pair == 0) {
        wsum[o0] += fw0 * fw0;
        wsum[o1] += fw1 * fw1;
        wsum[o2] += fw2 * fw2;
        wsum[o3] += fw3 * fw3;
        wsum[o4] += fw4 * fw4;
        wsum[o5] += fw5 * fw5;
        wsum[o6] += fw6 * fw6;
        wsum[o7] += fw7 * fw7;
    }

    // 5. Reduce per-channel N_eff contribution reusing smem[0..127] as float2? Use dedicated 128-entry local array? No, cast half2 -> keep float2 buffer tiny (1 KB).
    __local float2 red_neff[128];
    red_neff[tid] = (float2)(neff_acc0, neff_acc1);
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int s = 64; s > 0; s >>= 1) {
        if (tid < s) red_neff[tid] += red_neff[tid + s];
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    if (tid == 0) {
        ch_neff_out[tile_idx * 4 + ch0] = red_neff[0].x / 1024.0f;
        ch_neff_out[tile_idx * 4 + ch1] = red_neff[0].y / 1024.0f;
    }
}

__kernel void normalize_and_unpack_bayer(
    __global const float* acc_4ch,
    __global const float* wsum,
    __global const half* ref_4ch,
    __global float* out_bayer,
    int img_h,
    int img_w,
    int h2,
    int w2,
    int hp,
    int wp,
    int cfa_id)
{
    int x = get_global_id(0);
    int y = get_global_id(1);
    if (x >= w2 || y >= h2) return;

    int plane = hp * wp;
    int idx = y * wp + x;
    float ws = wsum[idx];
    float inv_w = 1.0f / max(ws, 1e-6f);
    // Border guard: interior overlapping Hann tiles always have ws >= 0.50; outermost border
    // pixels without a neighbor tile drop to ~5.8e-6, which would amplify FFT leakage 400x.
    // Smoothly fall back to the clean DPC-filtered reference frame ref_4ch when ws < 0.25.
    float t = clamp((ws - 0.02f) / 0.23f, 0.0f, 1.0f);
    float blend = t * t * (3.0f - 2.0f * t);
    float r  = clamp(mix((float)ref_4ch[idx],             acc_4ch[idx] * inv_w,             blend), 0.0f, 1.0f);
    float gr = clamp(mix((float)ref_4ch[plane + idx],     acc_4ch[plane + idx] * inv_w,     blend), 0.0f, 1.0f);
    float gb = clamp(mix((float)ref_4ch[2 * plane + idx], acc_4ch[2 * plane + idx] * inv_w, blend), 0.0f, 1.0f);
    float b  = clamp(mix((float)ref_4ch[3 * plane + idx], acc_4ch[3 * plane + idx] * inv_w, blend), 0.0f, 1.0f);

    float p00, p01, p10, p11;
    if (cfa_id == 0) { p00 = gr; p01 = b;  p10 = r;  p11 = gb; }       // GBRG
    else if (cfa_id == 1) { p00 = r;  p01 = gr; p10 = gb; p11 = b; }   // RGGB
    else if (cfa_id == 2) { p00 = gr; p01 = r;  p10 = b;  p11 = gb; }  // GRBG
    else { p00 = b;  p01 = gb; p10 = gr; p11 = r; }                    // BGGR

    int by = y * 2;
    int bx = x * 2;
    out_bayer[by * img_w + bx] = p00;
    out_bayer[by * img_w + bx + 1] = p01;
    out_bayer[(by + 1) * img_w + bx] = p10;
    out_bayer[(by + 1) * img_w + bx + 1] = p11;
}

)CL";

static const char* kHdrPlusOpenCLMfsrKernels = R"CL(
#pragma OPENCL EXTENSION cl_khr_fp16 : enable

inline float sample_luma0(__global const float* luma0, int hp, int wp, float fy, float fx) {
    float cy = clamp(fy, 0.0f, (float)(hp - 1));
    float cx = clamp(fx, 0.0f, (float)(wp - 1));
    int y0 = (int)floor(cy);
    int x0 = (int)floor(cx);
    int y1 = min(y0 + 1, hp - 1);
    int x1 = min(x0 + 1, wp - 1);
    float wy = cy - (float)y0;
    float wx = cx - (float)x0;
    float v00 = luma0[y0 * wp + x0];
    float v01 = luma0[y0 * wp + x1];
    float v10 = luma0[y1 * wp + x0];
    float v11 = luma0[y1 * wp + x1];
    return (v00 * (1.0f - wx) + v01 * wx) * (1.0f - wy) +
           (v10 * (1.0f - wx) + v11 * wx) * wy;
}

inline void sample_bayer_4ch_pixel(__global const half* frame4, int plane, int wp,
                                   int ny, int nx, int cfa_id,
                                   float* out_val, int* out_color3) {
    int py = ny >> 1;
    int px = nx >> 1;
    int p = (ny & 1) * 2 + (nx & 1); // 0:(0,0), 1:(0,1), 2:(1,0), 3:(1,1)
    int ch4 = 1;
    int col3 = 1;
    if (cfa_id == 0) { // GBRG
        if (p == 0) { ch4 = 1; col3 = 1; }
        else if (p == 1) { ch4 = 3; col3 = 2; }
        else if (p == 2) { ch4 = 0; col3 = 0; }
        else { ch4 = 2; col3 = 1; }
    } else if (cfa_id == 1) { // RGGB
        if (p == 0) { ch4 = 0; col3 = 0; }
        else if (p == 1) { ch4 = 1; col3 = 1; }
        else if (p == 2) { ch4 = 2; col3 = 1; }
        else { ch4 = 3; col3 = 2; }
    } else if (cfa_id == 2) { // GRBG
        if (p == 0) { ch4 = 1; col3 = 1; }
        else if (p == 1) { ch4 = 0; col3 = 0; }
        else if (p == 2) { ch4 = 3; col3 = 2; }
        else { ch4 = 2; col3 = 1; }
    } else { // BGGR
        if (p == 0) { ch4 = 3; col3 = 2; }
        else if (p == 1) { ch4 = 2; col3 = 1; }
        else if (p == 2) { ch4 = 1; col3 = 1; }
        else { ch4 = 0; col3 = 0; }
    }
    *out_val = (float)frame4[ch4 * plane + py * wp + px];
    *out_color3 = col3;
}

// Precompute anisotropic Gaussian covariance tensor (m_xx, m_xy, m_yy) + luma on half-res grid (hp x wp).
// Eliminates 9x redundant 144-read structure tensor + atan2/cos/sin work in 27MP mfsr_splat_1_5x.
__kernel void mfsr_structure_tensor_1_5x(
    __global const half* d_ref_luma0,
    int hp,
    int wp,
    __global float4* out_tensor)
{
    int lx = get_global_id(0);
    int ly = get_global_id(1);
    if (lx >= wp || ly >= hp) return;

    float l_c = (float)d_ref_luma0[ly * wp + lx];
    float jxx = 0.0f, jyy = 0.0f, jxy = 0.0f;
    for (int gy = -1; gy <= 1; ++gy) {
        int sy = clamp(ly + gy, 0, hp - 1);
        int sym = clamp(sy - 1, 0, hp - 1);
        int syp = clamp(sy + 1, 0, hp - 1);
        for (int gx = -1; gx <= 1; ++gx) {
            int sx = clamp(lx + gx, 0, wp - 1);
            int sxm = clamp(sx - 1, 0, wp - 1);
            int sxp = clamp(sx + 1, 0, wp - 1);
            float dx_v = 0.5f * ((float)d_ref_luma0[sy * wp + sxp] - (float)d_ref_luma0[sy * wp + sxm]);
            float dy_v = 0.5f * ((float)d_ref_luma0[syp * wp + sx] - (float)d_ref_luma0[sym * wp + sx]);
            jxx += dx_v * dx_v;
            jyy += dy_v * dy_v;
            jxy += dx_v * dy_v;
        }
    }
    jxx *= (1.0f / 9.0f);
    jyy *= (1.0f / 9.0f);
    jxy *= (1.0f / 9.0f);

    float tr = jxx + jyy;
    float diff = jxx - jyy;
    float disc = sqrt(max(diff * diff + 4.0f * jxy * jxy, 0.0f));
    float lam1 = 0.5f * (tr + disc);
    float lam2 = 0.5f * (tr - disc);
    float aniso = clamp((lam1 - lam2) / (lam1 + lam2 + 1e-6f), 0.0f, 1.0f);
    float detail_str = clamp(lam1 / (lam1 + 2e-4f), 0.0f, 1.0f);
    float strength = aniso * detail_str;

    float theta = 0.5f * atan2(2.0f * jxy, diff);
    float nx_e = native_cos(theta);
    float ny_e = native_sin(theta);
    float tx_e = -ny_e;
    float ty_e = nx_e;

    float s_perp = 0.58f - 0.26f * strength;
    float s_par  = 0.58f + 0.27f * strength;
    float inv_vp = 0.5f / (s_perp * s_perp);
    float inv_va = 0.5f / (s_par * s_par);

    float m_xx = inv_vp * nx_e * nx_e + inv_va * tx_e * tx_e;
    float m_xy = inv_vp * nx_e * ny_e + inv_va * tx_e * ty_e;
    float m_yy = inv_vp * ny_e * ny_e + inv_va * ty_e * ty_e;

    out_tensor[ly * wp + lx] = (float4)(m_xx, m_xy, m_yy, l_c);
}

__kernel void mfsr_splat_1_5x(
    __global const half* d_ref_4ch,
    __global const half* d_alt_stack,
    __global const float4* d_mfsr_tensor,
    __global const int* d_shifts_dy,
    __global const int* d_shifts_dx,
    __global const float* d_shifts_sub_dy,
    __global const float* d_shifts_sub_dx,
    int n_frames,
    int img_h,
    int img_w,
    int hp,
    int wp,
    int ny,
    int nx,
    int tile_stride,
    int out_h,
    int out_w,
    int cfa_id,
    float noise_a,
    float noise_b,
    float wb_r,
    float wb_g,
    float wb_b,
    __global float* out_y,
    __global float2* out_gw)
{
    int ox = get_global_id(0);
    int oy = get_global_id(1);
    if (ox >= out_w || oy >= out_h) return;

    float inv_scale = (float)img_w / (float)out_w;
    float rx = ((float)ox + 0.5f) * inv_scale - 0.5f;
    float ry = ((float)oy + 0.5f) * inv_scale - 0.5f;

    // 1. Bilinearly sample precomputed structure tensor (m_xx, m_xy, m_yy, l_c) from half-res grid
    float lx = rx * 0.5f;
    float ly = ry * 0.5f;
    float clx = clamp(lx, 0.0f, (float)(wp - 1));
    float cly = clamp(ly, 0.0f, (float)(hp - 1));
    int lx0 = (int)floor(clx);
    int ly0 = (int)floor(cly);
    int lx1 = min(lx0 + 1, wp - 1);
    int ly1 = min(ly0 + 1, hp - 1);
    float lwx = clx - (float)lx0;
    float lwy = cly - (float)ly0;
    float4 t00 = d_mfsr_tensor[ly0 * wp + lx0];
    float4 t01 = d_mfsr_tensor[ly0 * wp + lx1];
    float4 t10 = d_mfsr_tensor[ly1 * wp + lx0];
    float4 t11 = d_mfsr_tensor[ly1 * wp + lx1];
    float4 tens = (t00 * (1.0f - lwx) + t01 * lwx) * (1.0f - lwy) +
                  (t10 * (1.0f - lwx) + t11 * lwx) * lwy;

    float m_xx = tens.x;
    float m_xy = tens.y;
    float m_yy = tens.z;
    float l_c  = tens.w;

    // Tile coordinates for bilinear flow interpolation in 4ch space
    // Tile (r, c) center is at (r * tile_stride + tile_size/2) = (r + 1) * tile_stride
    float tx_f = clamp(lx / (float)tile_stride - 1.0f, 0.0f, (float)(nx - 1));
    float ty_f = clamp(ly / (float)tile_stride - 1.0f, 0.0f, (float)(ny - 1));
    int tx0 = (int)floor(tx_f);
    int ty0 = (int)floor(ty_f);
    int tx1 = min(tx0 + 1, nx - 1);
    int ty1 = min(ty0 + 1, ny - 1);
    float twx = tx_f - (float)tx0;
    float twy = ty_f - (float)ty0;

    int plane = hp * wp;
    int tile_plane = ny * nx;
    float var_l = max(noise_a * max(l_c, 0.0f) + noise_b, 1e-7f) * 0.25f;
    float inv_5var = 1.0f / (5.0f * var_l);

    float num0 = 0.0f, num1 = 0.0f, num2 = 0.0f;
    float den0 = 0.0f, den1 = 0.0f, den2 = 0.0f;
    float wsum_rob = 0.0f;

    for (int f = 0; f < n_frames; ++f) {
        float fx_full = 0.0f;
        float fy_full = 0.0f;
        float ri = 1.0f;
        __global const half* frame4 = d_ref_4ch;

        if (f > 0) {
            int k = f - 1;
            int base_t = k * tile_plane;
            int i00 = base_t + ty0 * nx + tx0;
            int i01 = base_t + ty0 * nx + tx1;
            int i10 = base_t + ty1 * nx + tx0;
            int i11 = base_t + ty1 * nx + tx1;

            float sdx00 = (float)d_shifts_dx[i00] + d_shifts_sub_dx[i00];
            float sdx01 = (float)d_shifts_dx[i01] + d_shifts_sub_dx[i01];
            float sdx10 = (float)d_shifts_dx[i10] + d_shifts_sub_dx[i10];
            float sdx11 = (float)d_shifts_dx[i11] + d_shifts_sub_dx[i11];
            float sdy00 = (float)d_shifts_dy[i00] + d_shifts_sub_dy[i00];
            float sdy01 = (float)d_shifts_dy[i01] + d_shifts_sub_dy[i01];
            float sdy10 = (float)d_shifts_dy[i10] + d_shifts_sub_dy[i10];
            float sdy11 = (float)d_shifts_dy[i11] + d_shifts_sub_dy[i11];

            float dx_4ch = (sdx00 * (1.0f - twx) + sdx01 * twx) * (1.0f - twy) +
                           (sdx10 * (1.0f - twx) + sdx11 * twx) * twy;
            float dy_4ch = (sdy00 * (1.0f - twx) + sdy01 * twx) * (1.0f - twy) +
                           (sdy10 * (1.0f - twx) + sdy11 * twx) * twy;
            fx_full = dx_4ch * 2.0f;
            fy_full = dy_4ch * 2.0f;

            frame4 = d_alt_stack + (size_t)k * 4 * (size_t)plane;

            // Robustness weight against reference luma (zero-ghosting)
            int ay = clamp((int)floor(ly + dy_4ch + 0.5f), 0, hp - 1);
            int ax = clamp((int)floor(lx + dx_4ch + 0.5f), 0, wp - 1);
            int aidx = ay * wp + ax;
            float alt_l = 0.25f * ((float)frame4[aidx] + (float)frame4[plane + aidx] +
                                   (float)frame4[2 * plane + aidx] + (float)frame4[3 * plane + aidx]);
            float diff2 = (alt_l - l_c) * (alt_l - l_c);
            float excess = max(diff2 - 2.5f * var_l, 0.0f);
            ri = native_exp(-excess * inv_5var);
        }
        wsum_rob += ri;
        if (ri < 0.02f) continue;

        float sx = rx + fx_full;
        float sy = ry + fy_full;
        int ix0 = (int)floor(sx + 0.5f);
        int iy0 = (int)floor(sy + 0.5f);

        for (int dy = -1; dy <= 1; ++dy) {
            int nby = clamp(iy0 + dy, 0, img_h - 1);
            float ddy = (float)nby - sy;
            for (int dx = -1; dx <= 1; ++dx) {
                int nbx = clamp(ix0 + dx, 0, img_w - 1);
                float ddx = (float)nbx - sx;
                float dist2 = ddx * ddx * m_xx + 2.0f * ddx * ddy * m_xy + ddy * ddy * m_yy;
                float w_k = native_exp(-dist2) * ri;
                float val = 0.0f;
                int col3 = 1;
                sample_bayer_4ch_pixel(frame4, plane, wp, nby, nbx, cfa_id, &val, &col3);
                if (col3 == 0)      { num0 += w_k * val; den0 += w_k; }
                else if (col3 == 1) { num1 += w_k * val; den1 += w_k; }
                else                { num2 += w_k * val; den2 += w_k; }
            }
        }
    }

    float r_v = num0 / max(den0, 1e-6f);
    float g_v = num1 / max(den1, 1e-6f);
    float b_v = num2 / max(den2, 1e-6f);
    float y_mfsr = 0.2126f * r_v * wb_r + 0.7152f * g_v * wb_g + 0.0722f * b_v * wb_b;

    int oidx = oy * out_w + ox;
    out_y[oidx] = y_mfsr;
    out_gw[oidx] = (float2)(g_v, wsum_rob);
}

// Local-memory separable 5x5 Gaussian [1,4,6,4,1]/16 + SNR gate (16x16 WG, 16x less global DRAM bandwidth).
// Work-group size MUST be (16, 16); global size MUST be padded to multiples of 16.
__kernel void mfsr_detail_gate_1_5x(
    __global const float* in_y,
    __global const float2* in_gw,
    int out_h,
    int out_w,
    float noise_a,
    float noise_b,
    __global short* out_detail_i16,
    __global uchar* out_gate_u8)
{
    int lx = get_local_id(0);
    int ly = get_local_id(1);
    int tid = ly * 16 + lx;
    int base_x = get_group_id(0) * 16 - 2;
    int base_y = get_group_id(1) * 16 - 2;

    __local float2 smem[20][20];
    __local float2 hmem[20][16];

    // Cooperative load of 20x20 (y, g) tile into local memory (~1.56 global loads/px vs 25 before)
    for (int i = tid; i < 400; i += 256) {
        int ty = i / 20;
        int tx = i - ty * 20;
        int sy = clamp(base_y + ty, 0, out_h - 1);
        int sx = clamp(base_x + tx, 0, out_w - 1);
        int idx = sy * out_w + sx;
        smem[ty][tx] = (float2)(in_y[idx], in_gw[idx].x);
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    // Separable horizontal 5-tap [1, 4, 6, 4, 1]/16
    for (int ty = ly; ty < 20; ty += 16) {
        float2 s0 = smem[ty][lx + 0];
        float2 s1 = smem[ty][lx + 1];
        float2 s2 = smem[ty][lx + 2];
        float2 s3 = smem[ty][lx + 3];
        float2 s4 = smem[ty][lx + 4];
        hmem[ty][lx] = ((s0 + s4) + 4.0f * (s1 + s3) + 6.0f * s2) * 0.0625f;
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    int ox = get_global_id(0);
    int oy = get_global_id(1);
    if (ox >= out_w || oy >= out_h) return;

    // Separable vertical 5-tap [1, 4, 6, 4, 1]/16
    float2 lp = ((hmem[ly + 0][lx] + hmem[ly + 4][lx]) +
                 4.0f * (hmem[ly + 1][lx] + hmem[ly + 3][lx]) +
                 6.0f * hmem[ly + 2][lx]) * 0.0625f;

    int cidx = oy * out_w + ox;
    float y_c = smem[ly + 2][lx + 2].x;
    float2 gw_c = in_gw[cidx];
    float detail_y = y_c - lp.x;
    float detail_g_abs = fabs(gw_c.x - lp.y);

    float sigma_mf = sqrt(max(noise_a * max(gw_c.x, 0.0f) + noise_b, 1e-8f) / max(gw_c.y, 1.0f));
    float snr = detail_g_abs / (sigma_mf * 1.2f + 1e-5f);
    float gate = clamp((snr - 0.5f) / 1.0f, 0.0f, 1.0f) *
                 clamp((gw_c.y - 1.5f) / 2.0f, 0.0f, 1.0f);

    int q_det = (int)rint(clamp(detail_y * 16384.0f, -32767.0f, 32767.0f));
    int q_gate = (int)rint(clamp(gate * 255.0f, 0.0f, 255.0f));
    out_detail_i16[cidx] = (short)q_det;
    out_gate_u8[cidx] = (uchar)q_gate;
}

)CL";

}  // namespace sm8650
