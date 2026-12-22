#pragma once

namespace sm8650 {

// Embedded OpenCL C kernels for Adreno 750 HDR+ pyramid alignment & 32x32 2D FFT Wiener merge.
// Matches research/src/hdrplus_merge.py math exactly in canonical [R, Gr, Gb, B] linear [0, 1] domain.
static const char* kHdrPlusOpenCLKernels = R"CL(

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

// Convert normalized linear Bayer (H, W) into reflect-padded 4ch (4, hp, wp) [R, Gr, Gb, B]
// and compute level-0 luma (hp, wp).
// cfa_id: 0=GBRG, 1=RGGB, 2=GRBG, 3=BGGR
__kernel void pack_4ch_and_luma(
    __global const float* bayer,
    __global float* out_4ch,
    __global float* out_luma,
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
    out_4ch[idx] = r;
    out_4ch[plane + idx] = gr;
    out_4ch[2 * plane + idx] = gb;
    out_4ch[3 * plane + idx] = b;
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

// Coarse-to-fine L1 SAD alignment kernel (one thread per tile in grid ny x nx).
__kernel void align_pyramid_level(
    __global const float* ref,
    __global const float* alt,
    __global int* dy_buf,
    __global int* dx_buf,
    int hl,
    int wl,
    int ny,
    int nx,
    int tile0,
    int stride0,
    int scale,
    int t_lvl,
    int rad,
    int is_coarsest)
{
    int c = get_global_id(0);
    int r = get_global_id(1);
    if (c >= nx || r >= ny) return;

    int tid = r * nx + c;
    int dy0 = is_coarsest ? 0 : (dy_buf[tid] * 2);
    int dx0 = is_coarsest ? 0 : (dx_buf[tid] * 2);

    int ys0 = r * stride0;
    int xs0 = c * stride0;
    int yc = (ys0 + tile0 / 2) / scale;
    int xc = (xs0 + tile0 / 2) / scale;
    int y0 = clamp_i(yc - t_lvl / 2, 0, max(0, hl - t_lvl));
    int x0 = clamp_i(xc - t_lvl / 2, 0, max(0, wl - t_lvl));

    float best_err = 1e30f;
    int best_dy = dy0;
    int best_dx = dx0;

    for (int oy = -rad; oy <= rad; ++oy) {
        int cdy = dy0 + oy;
        int ay0 = y0 + cdy;
        for (int ox = -rad; ox <= rad; ++ox) {
            int cdx = dx0 + ox;
            int ax0 = x0 + cdx;
            float sum = 0.0f;
            for (int py = 0; py < t_lvl; ++py) {
                int ry = y0 + py;
                int ay = clamp_i(ay0 + py, 0, hl - 1);
                __global const float* ref_row = ref + ry * wl;
                __global const float* alt_row = alt + ay * wl;
                for (int px = 0; px < t_lvl; ++px) {
                    int ax = clamp_i(ax0 + px, 0, wl - 1);
                    sum += fabs(ref_row[x0 + px] - alt_row[ax]);
                }
            }
            if (sum < best_err) {
                best_err = sum;
                best_dy = cdy;
                best_dx = cdx;
            }
        }
    }
    dy_buf[tid] = best_dy;
    dx_buf[tid] = best_dx;
}

inline int bitrev5(int i) {
    return ((i & 1) << 4) | ((i & 2) << 2) | (i & 4) | ((i & 8) >> 2) | ((i & 16) >> 4);
}

// Pure __local in-place 32x32 2D radix-2 DIT FFT.
// Zero private float2[32] arrays and zero pointer passing (avoids Adreno OpenCL LLVM miscompile).
inline void fft2d_32x32(__local float2 smem[32][33], int tid, int inverse) {
    const float sign = inverse ? 1.0f : -1.0f;
    const float kTwoPiOver32 = 0.19634954084936207740f;

    // --- Row FFT (thread tid owns row tid) ---
    for (int i = 0; i < 32; ++i) {
        int j = bitrev5(i);
        if (i < j) {
            float2 t = smem[tid][i];
            smem[tid][i] = smem[tid][j];
            smem[tid][j] = t;
        }
    }
    for (int len = 2; len <= 32; len <<= 1) {
        int half_len = len >> 1;
        int step = 32 / len;
        for (int i = 0; i < 32; i += len) {
            for (int j = 0; j < half_len; ++j) {
                float ang = sign * kTwoPiOver32 * (float)(j * step);
                float wr = cos(ang);
                float wi = sin(ang);
                float2 u = smem[tid][i + j];
                float2 v = smem[tid][i + j + half_len];
                float tr = v.x * wr - v.y * wi;
                float ti = v.x * wi + v.y * wr;
                smem[tid][i + j] = (float2)(u.x + tr, u.y + ti);
                smem[tid][i + j + half_len] = (float2)(u.x - tr, u.y - ti);
            }
        }
    }
    if (inverse) {
        const float inv_n = 1.0f / 32.0f;
        for (int x = 0; x < 32; ++x) smem[tid][x] *= inv_n;
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    // --- Col FFT (thread tid owns col tid) ---
    for (int i = 0; i < 32; ++i) {
        int j = bitrev5(i);
        if (i < j) {
            float2 t = smem[i][tid];
            smem[i][tid] = smem[j][tid];
            smem[j][tid] = t;
        }
    }
    for (int len = 2; len <= 32; len <<= 1) {
        int half_len = len >> 1;
        int step = 32 / len;
        for (int i = 0; i < 32; i += len) {
            for (int j = 0; j < half_len; ++j) {
                float ang = sign * kTwoPiOver32 * (float)(j * step);
                float wr = cos(ang);
                float wi = sin(ang);
                float2 u = smem[i + j][tid];
                float2 v = smem[i + j + half_len][tid];
                float tr = v.x * wr - v.y * wi;
                float ti = v.x * wi + v.y * wr;
                smem[i + j][tid] = (float2)(u.x + tr, u.y + ti);
                smem[i + j + half_len][tid] = (float2)(u.x - tr, u.y - ti);
            }
        }
    }
    if (inverse) {
        const float inv_n = 1.0f / 32.0f;
        for (int y = 0; y < 32; ++y) smem[y][tid] *= inv_n;
    }
    barrier(CLK_LOCAL_MEM_FENCE);
}

// Lock-free checkerboard-phased 32x32 2D FFT Wiener merge.
// Work-group size MUST be (32, 1, 1). Number of groups = (nx_p, ny_p, 1).
// All alt frames are stacked in alt_4ch_stack: (n_frames - 1, 4, hp, wp).
__kernel void wiener_merge_32x32_phase(
    __global const float* ref_4ch,
    __global const float* alt_4ch_stack,
    __global const int* shifts_dy,
    __global const int* shifts_dx,
    __global const float* win2d,
    __global float* acc_4ch,
    __global float* wsum,
    __global float* tile_neff_out,
    int n_frames,
    int hp,
    int wp,
    int ny,
    int nx,
    int phase_y,
    int phase_x,
    int stride,
    float a_avg,
    float b_avg,
    float wiener_c,
    float win_energy,
    int max_shift)
{
    int tid = get_local_id(0);
    int gx = get_group_id(0);
    int gy = get_group_id(1);
    int c = phase_x + gx * 2;
    int r = phase_y + gy * 2;
    if (c >= nx || r >= ny) return;

    int y0 = r * stride;
    int x0 = c * stride;
    int plane = hp * wp;
    int tile_idx = r * nx + c;

    __local float2 ref_s[32][33];
    __local float2 mrg_s[32][33];
    __local float2 alt_s[32][33];
    __local float row_sum[32];
    __local float neff_row[32];
    __local float noise_pow_s;

    // 1. Compute tile_mean across all 4 channels (matches research/src/hdrplus_merge.py)
    float local_sum = 0.0f;
    for (int ch = 0; ch < 4; ++ch) {
        int base = ch * plane + (y0 + tid) * wp + x0;
        for (int x = 0; x < 32; ++x) local_sum += ref_4ch[base + x];
    }
    row_sum[tid] = local_sum;
    barrier(CLK_LOCAL_MEM_FENCE);
    if (tid == 0) {
        float total = 0.0f;
        for (int i = 0; i < 32; ++i) total += row_sum[i];
        float tile_mean = max(0.0f, total / (4.0f * 1024.0f));
        float var_spatial = max(a_avg * tile_mean + b_avg, 1e-9f);
        noise_pow_s = wiener_c * var_spatial * win_energy;
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    const float noise_pow = noise_pow_s;
    const float inv_nframes = 1.0f / (float)n_frames;
    float neff_acc = 0.0f;
    int num_alts = n_frames - 1;
    int frame_stride = 4 * plane;

    // 2. Process each Bayer channel [R, Gr, Gb, B] in shared memory
    for (int ch = 0; ch < 4; ++ch) {
        int ch_off = ch * plane;
        int ref_row_off = ch_off + (y0 + tid) * wp + x0;
        int win_row_off = tid * 32;

        for (int x = 0; x < 32; ++x) {
            float v = ref_4ch[ref_row_off + x] * win2d[win_row_off + x];
            ref_s[tid][x] = (float2)(v, 0.0f);
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        fft2d_32x32(ref_s, tid, 0);

        for (int x = 0; x < 32; ++x) {
            mrg_s[tid][x] = ref_s[tid][x];
        }
        barrier(CLK_LOCAL_MEM_FENCE);

        for (int k = 0; k < num_alts; ++k) {
            int dy = clamp_i(shifts_dy[k * ny * nx + tile_idx], -max_shift, max_shift);
            int dx = clamp_i(shifts_dx[k * ny * nx + tile_idx], -max_shift, max_shift);
            int ay = clamp_i(y0 + dy + tid, 0, hp - 1);
            int alt_base = k * frame_stride + ch_off + ay * wp;

            for (int x = 0; x < 32; ++x) {
                int ax = clamp_i(x0 + dx + x, 0, wp - 1);
                float av = alt_4ch_stack[alt_base + ax] * win2d[win_row_off + x];
                alt_s[tid][x] = (float2)(av, 0.0f);
            }
            barrier(CLK_LOCAL_MEM_FENCE);
            fft2d_32x32(alt_s, tid, 0);

            for (int x = 0; x < 32; ++x) {
                float2 rf = ref_s[tid][x];
                float2 af = alt_s[tid][x];
                float dr = af.x - rf.x;
                float di = af.y - rf.y;
                float diff_pow = dr * dr + di * di;
                float az = clamp(noise_pow / (diff_pow + noise_pow), 0.0f, 1.0f);
                mrg_s[tid][x].x += az * af.x + (1.0f - az) * rf.x;
                mrg_s[tid][x].y += az * af.y + (1.0f - az) * rf.y;
                neff_acc += az;
            }
            barrier(CLK_LOCAL_MEM_FENCE);
        }

        for (int x = 0; x < 32; ++x) {
            mrg_s[tid][x] *= inv_nframes;
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        fft2d_32x32(mrg_s, tid, 1);

        // Synthesis windowing & lock-free accumulation (non-overlapping within phase)
        int acc_row_off = ch_off + (y0 + tid) * wp + x0;
        for (int x = 0; x < 32; ++x) {
            float w = win2d[win_row_off + x];
            acc_4ch[acc_row_off + x] += mrg_s[tid][x].x * w;
        }
    }

    // Update wsum once per tile (identical across all 4 channels)
    int wsum_row_off = (y0 + tid) * wp + x0;
    int win_row_off = tid * 32;
    for (int x = 0; x < 32; ++x) {
        float w = win2d[win_row_off + x];
        wsum[wsum_row_off + x] += w * w;
    }

    neff_row[tid] = neff_acc;
    barrier(CLK_LOCAL_MEM_FENCE);
    if (tid == 0) {
        float total_az = 0.0f;
        for (int i = 0; i < 32; ++i) total_az += neff_row[i];
        // Average over 4 * 32 * 32 bins, matching az.mean(dim=(-3,-2,-1))
        tile_neff_out[tile_idx] = 1.0f + total_az / (4.0f * 1024.0f);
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
