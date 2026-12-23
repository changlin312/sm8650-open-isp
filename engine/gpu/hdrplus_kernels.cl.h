#pragma once

namespace sm8650 {

// Embedded OpenCL C kernels for Adreno 750 HDR+ (Phase 2D optimized).
// Matches research/src/hdrplus_merge.py math exactly in canonical [R, Gr, Gb, B] linear [0, 1] domain.
static const char* kHdrPlusOpenCLKernels = R"CL(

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

// Convert normalized linear Bayer (H, W) into reflect-padded 4ch (4, hp, wp) [R, Gr, Gb, B]
// directly at frame_slot (eliminates alt_stack host round-trip!) and compute level-0 luma.
// cfa_id: 0=GBRG, 1=RGGB, 2=GRBG, 3=BGGR
__kernel void pack_4ch_and_luma(
    __global const float* bayer,
    __global float* out_4ch_base,
    __global float* out_luma,
    int img_h,
    int img_w,
    int h2,
    int w2,
    int hp,
    int wp,
    int cfa_id,
    int frame_slot)
{
    int x = get_global_id(0);
    int y = get_global_id(1);
    if (x >= wp || y >= hp) return;

    int sy = reflect_idx(y, h2);
    int sx = reflect_idx(x, w2);
    int by = sy * 2;
    int bx = sx * 2;
    float p00 = bayer[by * img_w + bx];
    float p01 = bayer[by * img_w + bx + 1];
    float p10 = bayer[(by + 1) * img_w + bx];
    float p11 = bayer[(by + 1) * img_w + bx + 1];

    float r, gr, gb, b;
    if (cfa_id == 0) { r = p10; gr = p00; gb = p11; b = p01; }       // GBRG
    else if (cfa_id == 1) { r = p00; gr = p01; gb = p10; b = p11; }  // RGGB
    else if (cfa_id == 2) { r = p01; gr = p00; gb = p11; b = p10; }  // GRBG
    else { r = p11; gr = p10; gb = p01; b = p00; }                   // BGGR

    int plane = hp * wp;
    int idx = y * wp + x;
    __global float* dst = out_4ch_base + (size_t)frame_slot * 4 * (size_t)plane;
    dst[idx] = r;
    dst[plane + idx] = gr;
    dst[2 * plane + idx] = gb;
    dst[3 * plane + idx] = b;
    out_luma[idx] = 0.25f * (r + gr + gb + b);
}

// Direct uint16 RAW_SENSOR upload kernel: subtracts per-position dynamic black level,
// normalizes to [0, 1], reflect-pads, packs canonical 4ch [R, Gr, Gb, B] directly into
// frame_slot, and computes level-0 luma. Halves host->GPU bandwidth (24 MB vs 48 MB/frame).
__kernel void pack_u16_4ch_and_luma(
    __global const ushort* raw_u16,
    __global float* out_4ch_base,
    __global float* out_luma,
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
    float inv_denom)
{
    int x = get_global_id(0);
    int y = get_global_id(1);
    if (x >= wp || y >= hp) return;

    int sy = reflect_idx(y, h2);
    int sx = reflect_idx(x, w2);
    int by = sy * 2;
    int bx = sx * 2;
    size_t row0 = (size_t)by * (size_t)row_stride_u16;
    size_t row1 = row0 + (size_t)row_stride_u16;
    float p00 = clamp(((float)raw_u16[row0 + bx]     - bl0) * inv_denom, 0.0f, 1.0f);
    float p01 = clamp(((float)raw_u16[row0 + bx + 1] - bl1) * inv_denom, 0.0f, 1.0f);
    float p10 = clamp(((float)raw_u16[row1 + bx]     - bl2) * inv_denom, 0.0f, 1.0f);
    float p11 = clamp(((float)raw_u16[row1 + bx + 1] - bl3) * inv_denom, 0.0f, 1.0f);

    float r, gr, gb, b;
    if (cfa_id == 0) { r = p10; gr = p00; gb = p11; b = p01; }       // GBRG
    else if (cfa_id == 1) { r = p00; gr = p01; gb = p10; b = p11; }  // RGGB
    else if (cfa_id == 2) { r = p01; gr = p00; gb = p11; b = p10; }  // GRBG
    else { r = p11; gr = p10; gb = p01; b = p00; }                   // BGGR

    int plane = hp * wp;
    int idx = y * wp + x;
    __global float* dst = out_4ch_base + (size_t)frame_slot * 4 * (size_t)plane;
    dst[idx] = r;
    dst[plane + idx] = gr;
    dst[2 * plane + idx] = gb;
    dst[3 * plane + idx] = b;
    out_luma[idx] = 0.25f * (r + gr + gb + b);
}

// 2x2 average pooling downsample for alignment pyramid.
__kernel void downsample_2x2(
    __global const float* src,
    __global float* dst,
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
    float s = src[sy * src_w + sx] + src[sy * src_w + sx + 1] +
              src[(sy + 1) * src_w + sx] + src[(sy + 1) * src_w + sx + 1];
    dst[y * dst_w + x] = 0.25f * s;
}

// 64-thread work-group cooperative coarse-to-fine L1 SAD alignment.
// Work-group size MUST be (64, 1, 1); group grid = (nx, ny, 1).
// Writes directly into dy_buf/dx_buf at shift_slot (zero host round-trip).
__kernel void align_pyramid_level_wg(
    __global const float* ref,
    __global const float* alt,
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

    __local float ref_s[1024];  // max 32x32
    __local float alt_s[1296];  // max (32+4)x(32+4) = 36x36
    __local float red_err[64];
    __local float cand_err[25]; // max 5x5 fine-level SAD grid for parabolic sub-pixel fit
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

    // Cooperatively load ref patch (t_lvl x t_lvl)
    int ref_n = t_lvl * t_lvl;
    for (int i = tid; i < ref_n; i += 64) {
        int py = i / t_lvl;
        int px = i - py * t_lvl;
        ref_s[i] = ref[(y0 + py) * wl + (x0 + px)];
    }

    // Cooperatively load alt search window ((t_lvl + 2*rad) x (t_lvl + 2*rad))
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

    if (t_lvl <= 16) {
        // Coarse levels: each thread evaluates 1 or 2 full candidates from shared memory
        float my_best = 1e30f;
        int my_dy = dy0;
        int my_dx = dx0;
        for (int cand = tid; cand < n_cand; cand += 64) {
            int oy_i = cand / side;
            int ox_i = cand - oy_i * side;
            float sum = 0.0f;
            for (int py = 0; py < t_lvl; ++py) {
                int r_off = py * t_lvl;
                int a_off = (py + oy_i) * aw + ox_i;
                for (int px = 0; px < t_lvl; ++px) {
                    sum += fabs(ref_s[r_off + px] - alt_s[a_off + px]);
                }
            }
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
    } else {
        // Fine level (t_lvl=32, rad=2, 25 candidates): 50 threads evaluate all 25 candidates
        // in parallel (2 halves of 16 rows each) with only 2 barriers total (vs 200 barriers before).
        if (side <= 5) {
            if (tid < 2 * n_cand) {
                int cand = (tid < n_cand) ? tid : (tid - n_cand);
                int half_idx = (tid < n_cand) ? 0 : 1;
                int oy_i = cand / side;
                int ox_i = cand - oy_i * side;
                int py0 = half_idx * 16;
                int py1 = py0 + 16;
                float part = 0.0f;
                for (int py = py0; py < py1; ++py) {
                    int r_off = py * 32;
                    int a_off = (py + oy_i) * aw + ox_i;
                    for (int px = 0; px < 32; ++px) {
                        part += fabs(ref_s[r_off + px] - alt_s[a_off + px]);
                    }
                }
                red_err[tid] = part;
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
        } else {
            float best_err = 1e30f;
            int best_dy = dy0;
            int best_dx = dx0;
            for (int oy_i = 0; oy_i < side; ++oy_i) {
                for (int ox_i = 0; ox_i < side; ++ox_i) {
                    float part = 0.0f;
                    for (int i = tid; i < ref_n; i += 64) {
                        int py = i >> 5;
                        int px = i & 31;
                        part += fabs(ref_s[i] - alt_s[(py + oy_i) * aw + (px + ox_i)]);
                    }
                    red_err[tid] = part;
                    barrier(CLK_LOCAL_MEM_FENCE);
                    for (int stride = 32; stride > 0; stride >>= 1) {
                        if (tid < stride) red_err[tid] += red_err[tid + stride];
                        barrier(CLK_LOCAL_MEM_FENCE);
                    }
                    if (tid == 0 && red_err[0] < best_err) {
                        best_err = red_err[0];
                        best_dy = dy0 + (oy_i - rad);
                        best_dx = dx0 + (ox_i - rad);
                    }
                    barrier(CLK_LOCAL_MEM_FENCE);
                }
            }
            if (tid == 0) {
                dy_buf[tile_idx] = best_dy;
                dx_buf[tile_idx] = best_dx;
                sub_dy_buf[tile_idx] = 0.0f;
                sub_dx_buf[tile_idx] = 0.0f;
            }
        }
    }
}

// Compute per-tile Wiener noise power across all 4 channels.
// Work-group size = (64, 1, 1); groups = (nx, ny, 1).
__kernel void compute_tile_noise_pow(
    __global const float* ref_4ch,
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
            part += ref_4ch[ch_off + py * wp + px];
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

// Helper: one parallel butterfly on a single row inside __local float2 smem[32][33].
inline void butterfly_row(__local float2 smem[32][33], int row, int idx0, int idx1, float2 tw) {
    float2 u = smem[row][idx0];
    float2 v = smem[row][idx1];
    float tr = v.x * tw.x - v.y * tw.y;
    float ti = v.x * tw.y + v.y * tw.x;
    smem[row][idx0] = (float2)(u.x + tr, u.y + ti);
    smem[row][idx1] = (float2)(u.x - tr, u.y - ti);
}

inline void butterfly_col(__local float2 smem[32][33], int col, int idx0, int idx1, float2 tw) {
    float2 u = smem[idx0][col];
    float2 v = smem[idx1][col];
    float tr = v.x * tw.x - v.y * tw.y;
    float ti = v.x * tw.y + v.y * tw.x;
    smem[idx0][col] = (float2)(u.x + tr, u.y + ti);
    smem[idx1][col] = (float2)(u.x - tr, u.y - ti);
}

// 128-thread parallel 32x32 2D radix-2 DIT FFT in a SINGLE __local float2 smem[32][33] (8.25 KB).
// Work-group MUST be (16, 8, 1): lx in 0..15, ly in 0..7.
inline void fft2d_32x32_par(__local float2 smem[32][33], int lx, int ly, int inverse) {
    int r0 = ly, r1 = ly + 8, r2 = ly + 16, r3 = ly + 24;
    int lx16 = lx + 16;
    int br0 = bitrev5(lx);
    int br1 = bitrev5(lx16);

    // Row bit-reversal (in-place via 8 scalar registers)
    float2 a0 = smem[r0][lx], a1 = smem[r0][lx16];
    float2 a2 = smem[r1][lx], a3 = smem[r1][lx16];
    float2 a4 = smem[r2][lx], a5 = smem[r2][lx16];
    float2 a6 = smem[r3][lx], a7 = smem[r3][lx16];
    barrier(CLK_LOCAL_MEM_FENCE);
    smem[r0][br0] = a0; smem[r0][br1] = a1;
    smem[r1][br0] = a2; smem[r1][br1] = a3;
    smem[r2][br0] = a4; smem[r2][br1] = a5;
    smem[r3][br0] = a6; smem[r3][br1] = a7;
    barrier(CLK_LOCAL_MEM_FENCE);

    // 5 parallel row butterfly stages
    for (int s = 0; s < 5; ++s) {
        int half_len = 1 << s;
        int len = half_len << 1;
        int j = lx & (half_len - 1);
        int idx0 = (lx >> s) * len + j;
        int idx1 = idx0 + half_len;
        float2 tw = kTwiddle32[j << (4 - s)];
        if (inverse) tw.y = -tw.y;
        butterfly_row(smem, r0, idx0, idx1, tw);
        butterfly_row(smem, r1, idx0, idx1, tw);
        butterfly_row(smem, r2, idx0, idx1, tw);
        butterfly_row(smem, r3, idx0, idx1, tw);
        barrier(CLK_LOCAL_MEM_FENCE);
    }

    // Col bit-reversal (cols c0..c3 == r0..r3)
    float2 b0 = smem[lx][r0], b1 = smem[lx16][r0];
    float2 b2 = smem[lx][r1], b3 = smem[lx16][r1];
    float2 b4 = smem[lx][r2], b5 = smem[lx16][r2];
    float2 b6 = smem[lx][r3], b7 = smem[lx16][r3];
    barrier(CLK_LOCAL_MEM_FENCE);
    smem[br0][r0] = b0; smem[br1][r0] = b1;
    smem[br0][r1] = b2; smem[br1][r1] = b3;
    smem[br0][r2] = b4; smem[br1][r2] = b5;
    smem[br0][r3] = b6; smem[br1][r3] = b7;
    barrier(CLK_LOCAL_MEM_FENCE);

    // 5 parallel col butterfly stages
    for (int s = 0; s < 5; ++s) {
        int half_len = 1 << s;
        int len = half_len << 1;
        int j = lx & (half_len - 1);
        int idx0 = (lx >> s) * len + j;
        int idx1 = idx0 + half_len;
        float2 tw = kTwiddle32[j << (4 - s)];
        if (inverse) tw.y = -tw.y;
        butterfly_col(smem, r0, idx0, idx1, tw);
        butterfly_col(smem, r1, idx0, idx1, tw);
        butterfly_col(smem, r2, idx0, idx1, tw);
        butterfly_col(smem, r3, idx0, idx1, tw);
        barrier(CLK_LOCAL_MEM_FENCE);
    }

    if (inverse) {
        const float inv_1024 = 1.0f / 1024.0f;
        smem[r0][lx] *= inv_1024; smem[r0][lx16] *= inv_1024;
        smem[r1][lx] *= inv_1024; smem[r1][lx16] *= inv_1024;
        smem[r2][lx] *= inv_1024; smem[r2][lx16] *= inv_1024;
        smem[r3][lx] *= inv_1024; smem[r3][lx16] *= inv_1024;
        barrier(CLK_LOCAL_MEM_FENCE);
    }
}

inline void split_hermitian_2ch(__local float2 smem[32][33], int v, int u, float2* f0, float2* f1) {
    int vc = (32 - v) & 31;
    int uc = (32 - u) & 31;
    float2 zp = smem[v][u];
    float2 zm = smem[vc][uc];
    *f0 = (float2)(0.5f * (zp.x + zm.x), 0.5f * (zp.y - zm.y));
    *f1 = (float2)(0.5f * (zp.y + zm.y), 0.5f * (zm.x - zp.x));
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

// 128-thread register-resident parallel 32x32 2D FFT Wiener merge with 2-channel real packing.
// Packs (R, Gr) and (Gb, B) into complex pairs Z = ch0 + i*ch1, halving 2D FFT count (2x speedup, exact math).
// Work-group size MUST be (16, 8, 1); global groups = (nx_p, ny_p, 2) -> 1 group per (tile, ch_pair).
__kernel void wiener_merge_32x32_fast(
    __global const float* ref_4ch,
    __global const float* alt_4ch_stack,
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
    float subpixel_scale)
{
    int lx = get_local_id(0);  // 0..15
    int ly = get_local_id(1);  // 0..7
    int tid = ly * 16 + lx;    // 0..127
    int gx = get_group_id(0);
    int gy = get_group_id(1);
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

    __local float2 smem[32][33];
    __local float2 red_neff[128];

    // Load window weights into registers once
    float w0 = win2d[r0 * 32 + lx], w1 = win2d[r0 * 32 + lx16];
    float w2 = win2d[r1 * 32 + lx], w3 = win2d[r1 * 32 + lx16];
    float w4 = win2d[r2 * 32 + lx], w5 = win2d[r2 * 32 + lx16];
    float w6 = win2d[r3 * 32 + lx], w7 = win2d[r3 * 32 + lx16];

    // 1. Pack (ch0, ch1) reference tile -> complex 2D FFT -> split Hermitian spectra into registers
    int o0 = (y0 + r0) * wp + x0 + lx, o1 = (y0 + r0) * wp + x0 + lx16;
    int o2 = (y0 + r1) * wp + x0 + lx, o3 = (y0 + r1) * wp + x0 + lx16;
    int o4 = (y0 + r2) * wp + x0 + lx, o5 = (y0 + r2) * wp + x0 + lx16;
    int o6 = (y0 + r3) * wp + x0 + lx, o7 = (y0 + r3) * wp + x0 + lx16;

    smem[r0][lx]   = (float2)(ref_4ch[ch0_off + o0] * w0, ref_4ch[ch1_off + o0] * w0);
    smem[r0][lx16] = (float2)(ref_4ch[ch0_off + o1] * w1, ref_4ch[ch1_off + o1] * w1);
    smem[r1][lx]   = (float2)(ref_4ch[ch0_off + o2] * w2, ref_4ch[ch1_off + o2] * w2);
    smem[r1][lx16] = (float2)(ref_4ch[ch0_off + o3] * w3, ref_4ch[ch1_off + o3] * w3);
    smem[r2][lx]   = (float2)(ref_4ch[ch0_off + o4] * w4, ref_4ch[ch1_off + o4] * w4);
    smem[r2][lx16] = (float2)(ref_4ch[ch0_off + o5] * w5, ref_4ch[ch1_off + o5] * w5);
    smem[r3][lx]   = (float2)(ref_4ch[ch0_off + o6] * w6, ref_4ch[ch1_off + o6] * w6);
    smem[r3][lx16] = (float2)(ref_4ch[ch0_off + o7] * w7, ref_4ch[ch1_off + o7] * w7);
    barrier(CLK_LOCAL_MEM_FENCE);
    fft2d_32x32_par(smem, lx, ly, 0);

    float2 r0a, r0b, r1a, r1b, r2a, r2b, r3a, r3b;
    float2 r4a, r4b, r5a, r5b, r6a, r6b, r7a, r7b;
    split_hermitian_2ch(smem, r0, lx,   &r0a, &r0b);
    split_hermitian_2ch(smem, r0, lx16, &r1a, &r1b);
    split_hermitian_2ch(smem, r1, lx,   &r2a, &r2b);
    split_hermitian_2ch(smem, r1, lx16, &r3a, &r3b);
    split_hermitian_2ch(smem, r2, lx,   &r4a, &r4b);
    split_hermitian_2ch(smem, r2, lx16, &r5a, &r5b);
    split_hermitian_2ch(smem, r3, lx,   &r6a, &r6b);
    split_hermitian_2ch(smem, r3, lx16, &r7a, &r7b);
    float2 m0a = r0a, m1a = r1a, m2a = r2a, m3a = r3a, m4a = r4a, m5a = r5a, m6a = r6a, m7a = r7a;
    float2 m0b = r0b, m1b = r1b, m2b = r2b, m3b = r3b, m4b = r4b, m5b = r5b, m6b = r6b, m7b = r7b;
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
        __global const float* alt_ch0 = alt_4ch_stack + (size_t)k * frame_stride + ch0_off;
        __global const float* alt_ch1 = alt_4ch_stack + (size_t)k * frame_stride + ch1_off;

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

        smem[r0][lx]   = (float2)(alt_ch0[ao0] * w0, alt_ch1[ao0] * w0);
        smem[r0][lx16] = (float2)(alt_ch0[ao1] * w1, alt_ch1[ao1] * w1);
        smem[r1][lx]   = (float2)(alt_ch0[ao2] * w2, alt_ch1[ao2] * w2);
        smem[r1][lx16] = (float2)(alt_ch0[ao3] * w3, alt_ch1[ao3] * w3);
        smem[r2][lx]   = (float2)(alt_ch0[ao4] * w4, alt_ch1[ao4] * w4);
        smem[r2][lx16] = (float2)(alt_ch0[ao5] * w5, alt_ch1[ao5] * w5);
        smem[r3][lx]   = (float2)(alt_ch0[ao6] * w6, alt_ch1[ao6] * w6);
        smem[r3][lx16] = (float2)(alt_ch0[ao7] * w7, alt_ch1[ao7] * w7);
        barrier(CLK_LOCAL_MEM_FENCE);
        fft2d_32x32_par(smem, lx, ly, 0);

        float sub_dy = shifts_sub_dy[k * ny * nx + tile_idx] * subpixel_scale;
        float sub_dx = shifts_sub_dx[k * ny * nx + tile_idx] * subpixel_scale;
        int do_sub = (fabs(sub_dy) > 1e-4f || fabs(sub_dx) > 1e-4f);

        float2 a0a, a0b, a1a, a1b, a2a, a2b, a3a, a3b;
        float2 a4a, a4b, a5a, a5b, a6a, a6b, a7a, a7b;
        split_hermitian_2ch(smem, r0, lx,   &a0a, &a0b);
        split_hermitian_2ch(smem, r0, lx16, &a1a, &a1b);
        split_hermitian_2ch(smem, r1, lx,   &a2a, &a2b);
        split_hermitian_2ch(smem, r1, lx16, &a3a, &a3b);
        split_hermitian_2ch(smem, r2, lx,   &a4a, &a4b);
        split_hermitian_2ch(smem, r2, lx16, &a5a, &a5b);
        split_hermitian_2ch(smem, r3, lx,   &a6a, &a6b);
        split_hermitian_2ch(smem, r3, lx16, &a7a, &a7b);

        if (do_sub) {
            fourier_shift_pair(a0a, a0b, r0, lx,   sub_dy, sub_dx, &a0a, &a0b);
            fourier_shift_pair(a1a, a1b, r0, lx16, sub_dy, sub_dx, &a1a, &a1b);
            fourier_shift_pair(a2a, a2b, r1, lx,   sub_dy, sub_dx, &a2a, &a2b);
            fourier_shift_pair(a3a, a3b, r1, lx16, sub_dy, sub_dx, &a3a, &a3b);
            fourier_shift_pair(a4a, a4b, r2, lx,   sub_dy, sub_dx, &a4a, &a4b);
            fourier_shift_pair(a5a, a5b, r2, lx16, sub_dy, sub_dx, &a5a, &a5b);
            fourier_shift_pair(a6a, a6b, r3, lx,   sub_dy, sub_dx, &a6a, &a6b);
            fourier_shift_pair(a7a, a7b, r3, lx16, sub_dy, sub_dx, &a7a, &a7b);
        }

        wiener_accum(r0a, a0a, noise_pow, &m0a, &neff_acc0);
        wiener_accum(r1a, a1a, noise_pow, &m1a, &neff_acc0);
        wiener_accum(r2a, a2a, noise_pow, &m2a, &neff_acc0);
        wiener_accum(r3a, a3a, noise_pow, &m3a, &neff_acc0);
        wiener_accum(r4a, a4a, noise_pow, &m4a, &neff_acc0);
        wiener_accum(r5a, a5a, noise_pow, &m5a, &neff_acc0);
        wiener_accum(r6a, a6a, noise_pow, &m6a, &neff_acc0);
        wiener_accum(r7a, a7a, noise_pow, &m7a, &neff_acc0);

        wiener_accum(r0b, a0b, noise_pow, &m0b, &neff_acc1);
        wiener_accum(r1b, a1b, noise_pow, &m1b, &neff_acc1);
        wiener_accum(r2b, a2b, noise_pow, &m2b, &neff_acc1);
        wiener_accum(r3b, a3b, noise_pow, &m3b, &neff_acc1);
        wiener_accum(r4b, a4b, noise_pow, &m4b, &neff_acc1);
        wiener_accum(r5b, a5b, noise_pow, &m5b, &neff_acc1);
        wiener_accum(r6b, a6b, noise_pow, &m6b, &neff_acc1);
        wiener_accum(r7b, a7b, noise_pow, &m7b, &neff_acc1);
        barrier(CLK_LOCAL_MEM_FENCE);
    }

    // 3. Recombine M_ch0 + i*M_ch1 -> single inverse 2D FFT -> real=ch0, imag=ch1
    const float inv_nf = 1.0f / (float)n_frames;
    smem[r0][lx]   = combine_pair_inv(m0a, m0b, inv_nf);
    smem[r0][lx16] = combine_pair_inv(m1a, m1b, inv_nf);
    smem[r1][lx]   = combine_pair_inv(m2a, m2b, inv_nf);
    smem[r1][lx16] = combine_pair_inv(m3a, m3b, inv_nf);
    smem[r2][lx]   = combine_pair_inv(m4a, m4b, inv_nf);
    smem[r2][lx16] = combine_pair_inv(m5a, m5b, inv_nf);
    smem[r3][lx]   = combine_pair_inv(m6a, m6b, inv_nf);
    smem[r3][lx16] = combine_pair_inv(m7a, m7b, inv_nf);
    barrier(CLK_LOCAL_MEM_FENCE);
    fft2d_32x32_par(smem, lx, ly, 1);

    // 4. Synthesis window & lock-free accumulation for both ch0 and ch1
    acc_4ch[ch0_off + o0] += smem[r0][lx].x   * w0;
    acc_4ch[ch0_off + o1] += smem[r0][lx16].x * w1;
    acc_4ch[ch0_off + o2] += smem[r1][lx].x   * w2;
    acc_4ch[ch0_off + o3] += smem[r1][lx16].x * w3;
    acc_4ch[ch0_off + o4] += smem[r2][lx].x   * w4;
    acc_4ch[ch0_off + o5] += smem[r2][lx16].x * w5;
    acc_4ch[ch0_off + o6] += smem[r3][lx].x   * w6;
    acc_4ch[ch0_off + o7] += smem[r3][lx16].x * w7;

    acc_4ch[ch1_off + o0] += smem[r0][lx].y   * w0;
    acc_4ch[ch1_off + o1] += smem[r0][lx16].y * w1;
    acc_4ch[ch1_off + o2] += smem[r1][lx].y   * w2;
    acc_4ch[ch1_off + o3] += smem[r1][lx16].y * w3;
    acc_4ch[ch1_off + o4] += smem[r2][lx].y   * w4;
    acc_4ch[ch1_off + o5] += smem[r2][lx16].y * w5;
    acc_4ch[ch1_off + o6] += smem[r3][lx].y   * w6;
    acc_4ch[ch1_off + o7] += smem[r3][lx16].y * w7;

    if (pair == 0) {
        wsum[o0] += w0 * w0;
        wsum[o1] += w1 * w1;
        wsum[o2] += w2 * w2;
        wsum[o3] += w3 * w3;
        wsum[o4] += w4 * w4;
        wsum[o5] += w5 * w5;
        wsum[o6] += w6 * w6;
        wsum[o7] += w7 * w7;
    }

    // 5. Reduce per-channel N_eff contribution for ch0 & ch1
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
    float inv_w = 1.0f / max(wsum[idx], 1e-6f);
    float r  = clamp(acc_4ch[idx] * inv_w, 0.0f, 1.0f);
    float gr = clamp(acc_4ch[plane + idx] * inv_w, 0.0f, 1.0f);
    float gb = clamp(acc_4ch[2 * plane + idx] * inv_w, 0.0f, 1.0f);
    float b  = clamp(acc_4ch[3 * plane + idx] * inv_w, 0.0f, 1.0f);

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

}  // namespace sm8650
