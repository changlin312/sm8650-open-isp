#include "hdrplus_opencl.h"

#include "hdrplus_kernels.cl.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>

namespace sm8650 {

namespace {

using Clock = std::chrono::steady_clock;

double ms_since(Clock::time_point t0) {
    return std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
}

int cfa_to_id(const std::string& cfa) {
    if (cfa == "GBRG") return 0;
    if (cfa == "RGGB") return 1;
    if (cfa == "GRBG") return 2;
    if (cfa == "BGGR") return 3;
    return 0;
}

inline int reflect_idx_cpu(int i, int n) {
    if (n <= 1) return 0;
    while (i < 0 || i >= n) {
        if (i < 0) i = -i;
        if (i >= n) i = 2 * (n - 1) - i;
    }
    return i;
}

std::vector<float> build_raised_cosine_win2d(int tile_size, float& out_energy) {
    constexpr double kPi = 3.14159265358979323846;
    std::vector<float> w1d(tile_size);
    for (int i = 0; i < tile_size; ++i) {
        w1d[i] = static_cast<float>(0.5 - 0.5 * std::cos(2.0 * kPi * (i + 0.5) / tile_size));
    }
    std::vector<float> win(static_cast<size_t>(tile_size) * tile_size);
    double energy = 0.0;
    for (int y = 0; y < tile_size; ++y) {
        for (int x = 0; x < tile_size; ++x) {
            float v = std::max(1e-6f, w1d[y] * w1d[x]);
            win[static_cast<size_t>(y) * tile_size + x] = v;
            energy += static_cast<double>(v) * v;
        }
    }
    out_energy = static_cast<float>(energy);
    return win;
}

void fft32_1d_cpu(float* re, float* im, bool inverse) {
    static const uint8_t bitrev[32] = {
         0, 16,  8, 24,  4, 20, 12, 28,
         2, 18, 10, 26,  6, 22, 14, 30,
         1, 17,  9, 25,  5, 21, 13, 29,
         3, 19, 11, 27,  7, 23, 15, 31
    };
    float tr[32], ti[32];
    for (int i = 0; i < 32; ++i) {
        tr[i] = re[bitrev[i]];
        ti[i] = im[bitrev[i]];
    }
    std::memcpy(re, tr, sizeof(tr));
    std::memcpy(im, ti, sizeof(ti));

    constexpr double kTwoPi = 6.28318530717958647692;
    const double sign = inverse ? 1.0 : -1.0;
    for (int len = 2; len <= 32; len <<= 1) {
        const int half = len >> 1;
        const double ang = sign * kTwoPi / len;
        const float wlen_r = static_cast<float>(std::cos(ang));
        const float wlen_i = static_cast<float>(std::sin(ang));
        for (int i = 0; i < 32; i += len) {
            float wr = 1.0f, wi = 0.0f;
            for (int j = 0; j < half; ++j) {
                float ur = re[i + j], ui = im[i + j];
                float vr = re[i + j + half], vi = im[i + j + half];
                float xr = vr * wr - vi * wi;
                float xi = vr * wi + vi * wr;
                re[i + j] = ur + xr;
                im[i + j] = ui + xi;
                re[i + j + half] = ur - xr;
                im[i + j + half] = ui - xi;
                float nwr = wr * wlen_r - wi * wlen_i;
                wi = wr * wlen_i + wi * wlen_r;
                wr = nwr;
            }
        }
    }
    if (inverse) {
        constexpr float inv_n = 1.0f / 32.0f;
        for (int i = 0; i < 32; ++i) {
            re[i] *= inv_n;
            im[i] *= inv_n;
        }
    }
}

std::vector<float> downsample_2x2_cpu(const std::vector<float>& src, int sh, int sw, int& dh, int& dw) {
    dh = sh / 2;
    dw = sw / 2;
    std::vector<float> dst(static_cast<size_t>(dh) * dw);
    for (int y = 0; y < dh; ++y) {
        for (int x = 0; x < dw; ++x) {
            dst[static_cast<size_t>(y) * dw + x] =
                0.25f * (src[static_cast<size_t>(y * 2) * sw + x * 2] +
                         src[static_cast<size_t>(y * 2) * sw + x * 2 + 1] +
                         src[static_cast<size_t>(y * 2 + 1) * sw + x * 2] +
                         src[static_cast<size_t>(y * 2 + 1) * sw + x * 2 + 1]);
        }
    }
    return dst;
}

}  // namespace

HdrPlusMerger::~HdrPlusMerger() {
    shutdown_opencl();
}

void HdrPlusMerger::shutdown_opencl() {
    if (cl_.is_loaded()) {
        if (k_pack_) cl_.clReleaseKernel(k_pack_);
        if (k_down_) cl_.clReleaseKernel(k_down_);
        if (k_align_) cl_.clReleaseKernel(k_align_);
        if (k_wiener_) cl_.clReleaseKernel(k_wiener_);
        if (k_unpack_) cl_.clReleaseKernel(k_unpack_);
        if (program_) cl_.clReleaseProgram(program_);
        if (queue_) cl_.clReleaseCommandQueue(queue_);
        if (ctx_) cl_.clReleaseContext(ctx_);
        cl_.unload();
    }
    k_pack_ = k_down_ = k_align_ = k_wiener_ = k_unpack_ = nullptr;
    program_ = nullptr;
    queue_ = nullptr;
    ctx_ = nullptr;
    device_ = nullptr;
    cl_ready_ = false;
}

bool HdrPlusMerger::init_opencl(std::string* device_name, std::string* err) {
    if (cl_ready_) {
        if (device_name) *device_name = device_name_;
        return true;
    }
    if (!cl_.load(err)) return false;

    cl_uint num_plat = 0;
    cl_int rc = cl_.clGetPlatformIDs(0, nullptr, &num_plat);
    if (rc != CL_SUCCESS || num_plat == 0) {
        if (err) *err = "No OpenCL platforms found (rc=" + std::to_string(rc) + ")";
        shutdown_opencl();
        return false;
    }
    std::vector<cl_platform_id> plats(num_plat);
    cl_.clGetPlatformIDs(num_plat, plats.data(), nullptr);

    cl_device_id chosen = nullptr;
    for (auto p : plats) {
        cl_uint ndev = 0;
        if (cl_.clGetDeviceIDs(p, CL_DEVICE_TYPE_GPU, 1, &chosen, &ndev) == CL_SUCCESS && ndev > 0) {
            break;
        }
    }
    if (!chosen) {
        if (err) *err = "No OpenCL GPU device found";
        shutdown_opencl();
        return false;
    }
    device_ = chosen;

    char name_buf[256] = {};
    cl_uint cu = 0;
    cl_ulong lmem = 0;
    if (cl_.clGetDeviceInfo) {
        cl_.clGetDeviceInfo(device_, CL_DEVICE_NAME, sizeof(name_buf), name_buf, nullptr);
        cl_.clGetDeviceInfo(device_, CL_DEVICE_MAX_COMPUTE_UNITS, sizeof(cu), &cu, nullptr);
        cl_.clGetDeviceInfo(device_, CL_DEVICE_LOCAL_MEM_SIZE, sizeof(lmem), &lmem, nullptr);
    }
    device_name_ = std::string(name_buf) + " (CU=" + std::to_string(cu) +
                   ", localMem=" + std::to_string(lmem / 1024) + "KB)";
    if (device_name) *device_name = device_name_;

    ctx_ = cl_.clCreateContext(nullptr, 1, &device_, nullptr, nullptr, &rc);
    if (rc != CL_SUCCESS || !ctx_) {
        if (err) *err = "clCreateContext failed (rc=" + std::to_string(rc) + ")";
        shutdown_opencl();
        return false;
    }
    queue_ = cl_.clCreateCommandQueue(ctx_, device_, 0, &rc);
    if (rc != CL_SUCCESS || !queue_) {
        if (err) *err = "clCreateCommandQueue failed (rc=" + std::to_string(rc) + ")";
        shutdown_opencl();
        return false;
    }

    const char* src_ptr = kHdrPlusOpenCLKernels;
    const size_t src_len = std::strlen(kHdrPlusOpenCLKernels);
    program_ = cl_.clCreateProgramWithSource(ctx_, 1, &src_ptr, &src_len, &rc);
    if (rc != CL_SUCCESS || !program_) {
        if (err) *err = "clCreateProgramWithSource failed (rc=" + std::to_string(rc) + ")";
        shutdown_opencl();
        return false;
    }

    rc = cl_.clBuildProgram(program_, 1, &device_, "-cl-mad-enable", nullptr, nullptr);
    if (rc != CL_SUCCESS) {
        std::string log_str;
        if (cl_.clGetProgramBuildInfo) {
            size_t log_sz = 0;
            cl_.clGetProgramBuildInfo(program_, device_, CL_PROGRAM_BUILD_LOG, 0, nullptr, &log_sz);
            if (log_sz > 1) {
                log_str.resize(log_sz);
                cl_.clGetProgramBuildInfo(program_, device_, CL_PROGRAM_BUILD_LOG, log_sz, log_str.data(), nullptr);
            }
        }
        if (err) *err = "clBuildProgram failed (rc=" + std::to_string(rc) + "):\n" + log_str;
        shutdown_opencl();
        return false;
    }

    k_pack_ = cl_.clCreateKernel(program_, "pack_4ch_and_luma", &rc);
    k_down_ = cl_.clCreateKernel(program_, "downsample_2x2", &rc);
    k_align_ = cl_.clCreateKernel(program_, "align_pyramid_level", &rc);
    k_wiener_ = cl_.clCreateKernel(program_, "wiener_merge_32x32_phase", &rc);
    k_unpack_ = cl_.clCreateKernel(program_, "normalize_and_unpack_bayer", &rc);
    if (!k_pack_ || !k_down_ || !k_align_ || !k_wiener_ || !k_unpack_) {
        if (err) *err = "clCreateKernel failed for one or more HDR+ kernels";
        shutdown_opencl();
        return false;
    }

    cl_ready_ = true;
    return true;
}

bool HdrPlusMerger::merge_opencl(const std::vector<RawImage>& frames,
                                 const HdrPlusConfig& cfg,
                                 std::vector<float>& merged_bayer,
                                 float& out_n_eff,
                                 MergeTimings& timings,
                                 std::string* err) {
    timings = {};
    if (frames.empty()) {
        if (err) *err = "merge_opencl called with empty frame list";
        return false;
    }
    if (frames.size() == 1) {
        merged_bayer = frames[0].bayer;
        out_n_eff = 1.0f;
        return true;
    }
    if (!cl_ready_) {
        auto ti = Clock::now();
        if (!init_opencl(nullptr, err)) return false;
        timings.cl_init_ms = ms_since(ti);
    }

    const auto t_total0 = Clock::now();
    const int n_frames = static_cast<int>(frames.size());
    const int num_alts = n_frames - 1;
    const int img_w = frames[0].width;
    const int img_h = frames[0].height;
    const int w2 = img_w / 2;
    const int h2 = img_h / 2;
    const int T = cfg.tile_size;
    const int S = cfg.tile_stride;
    if (T != 32) {
        if (err) *err = "OpenCL Wiener kernel currently requires tile_size=32";
        return false;
    }
    const int rem_h = (S - (h2 - T) % S) % S;
    const int rem_w = (S - (w2 - T) % S) % S;
    const int hp = h2 + rem_h;
    const int wp = w2 + rem_w;
    const int ny = (hp - T) / S + 1;
    const int nx = (wp - T) / S + 1;
    const int cfa_id = cfa_to_id(frames[0].meta.cfa);

    const float a_avg = (frames[0].meta.noise_profile[0] + frames[0].meta.noise_profile[2] +
                         frames[0].meta.noise_profile[4]) / 3.0f;
    const float b_avg = (frames[0].meta.noise_profile[1] + frames[0].meta.noise_profile[3] +
                         frames[0].meta.noise_profile[5]) / 3.0f;

    float win_energy = 0.0f;
    std::vector<float> win2d = build_raised_cosine_win2d(T, win_energy);

    // Helper for tracked CL buffers
    std::vector<cl_mem> allocs;
    auto mk_buf = [&](cl_mem_flags flags, size_t bytes, void* host = nullptr, const char* tag = "buf") -> cl_mem {
        cl_int rc = CL_SUCCESS;
        cl_mem m = cl_.clCreateBuffer(ctx_, flags, bytes, host, &rc);
        if (rc != CL_SUCCESS || !m) {
            std::fprintf(stderr, "[OCL-ERR] clCreateBuffer(%s, %zu bytes) rc=%d\n", tag, bytes, rc);
        } else {
            allocs.push_back(m);
        }
        return m;
    };
    auto cleanup = [&]() {
        for (auto m : allocs) cl_.clReleaseMemObject(m);
        allocs.clear();
    };

    const size_t bayer_bytes = static_cast<size_t>(img_h) * img_w * sizeof(float);
    const size_t plane = static_cast<size_t>(hp) * wp;
    const size_t frame4_bytes = 4 * plane * sizeof(float);

    auto t_up0 = Clock::now();
    cl_mem d_bayer_in = mk_buf(CL_MEM_READ_WRITE, bayer_bytes, nullptr, "bayer_in");
    cl_mem d_ref_4ch = mk_buf(CL_MEM_READ_WRITE, frame4_bytes, nullptr, "ref_4ch");
    cl_mem d_alt_stack = mk_buf(CL_MEM_READ_WRITE, static_cast<size_t>(num_alts) * frame4_bytes, nullptr, "alt_stack");
    cl_mem d_acc = mk_buf(CL_MEM_READ_WRITE, frame4_bytes, nullptr, "acc");
    cl_mem d_wsum = mk_buf(CL_MEM_READ_WRITE, plane * sizeof(float), nullptr, "wsum");
    cl_mem d_win = mk_buf(CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, win2d.size() * sizeof(float), win2d.data(), "win");
    cl_mem d_tile_neff = mk_buf(CL_MEM_WRITE_ONLY, static_cast<size_t>(ny) * nx * sizeof(float), nullptr, "tile_neff");
    cl_mem d_shifts_dy = mk_buf(CL_MEM_READ_WRITE, static_cast<size_t>(num_alts) * ny * nx * sizeof(int), nullptr, "shifts_dy");
    cl_mem d_shifts_dx = mk_buf(CL_MEM_READ_WRITE, static_cast<size_t>(num_alts) * ny * nx * sizeof(int), nullptr, "shifts_dx");

    std::vector<cl_mem> ref_pyr(cfg.pyramid_levels, nullptr);
    std::vector<cl_mem> alt_pyr(cfg.pyramid_levels, nullptr);
    std::vector<int> pyr_h(cfg.pyramid_levels), pyr_w(cfg.pyramid_levels);
    for (int l = 0; l < cfg.pyramid_levels; ++l) {
        pyr_h[l] = (l == 0) ? hp : (pyr_h[l - 1] / 2);
        pyr_w[l] = (l == 0) ? wp : (pyr_w[l - 1] / 2);
        size_t lb = static_cast<size_t>(pyr_h[l]) * pyr_w[l] * sizeof(float);
        ref_pyr[l] = mk_buf(CL_MEM_READ_WRITE, lb);
        alt_pyr[l] = mk_buf(CL_MEM_READ_WRITE, lb);
    }

    // Zero acc & wsum
    std::vector<float> zero4(4 * plane, 0.0f);
    cl_.clEnqueueWriteBuffer(queue_, d_acc, CL_FALSE, 0, frame4_bytes, zero4.data(), 0, nullptr, nullptr);
    cl_.clEnqueueWriteBuffer(queue_, d_wsum, CL_FALSE, 0, plane * sizeof(float), zero4.data(), 0, nullptr, nullptr);

    auto run_pack_and_pyr = [&](const RawImage& img, cl_mem d_out4, std::vector<cl_mem>& pyr) -> bool {
        cl_int rc = cl_.clEnqueueWriteBuffer(queue_, d_bayer_in, CL_FALSE, 0, bayer_bytes,
                                             img.bayer.data(), 0, nullptr, nullptr);
        if (rc != CL_SUCCESS) return false;
        cl_uint arg = 0;
        cl_.clSetKernelArg(k_pack_, arg++, sizeof(cl_mem), &d_bayer_in);
        cl_.clSetKernelArg(k_pack_, arg++, sizeof(cl_mem), &d_out4);
        cl_.clSetKernelArg(k_pack_, arg++, sizeof(cl_mem), &pyr[0]);
        cl_.clSetKernelArg(k_pack_, arg++, sizeof(int), &img_h);
        cl_.clSetKernelArg(k_pack_, arg++, sizeof(int), &img_w);
        cl_.clSetKernelArg(k_pack_, arg++, sizeof(int), &h2);
        cl_.clSetKernelArg(k_pack_, arg++, sizeof(int), &w2);
        cl_.clSetKernelArg(k_pack_, arg++, sizeof(int), &hp);
        cl_.clSetKernelArg(k_pack_, arg++, sizeof(int), &wp);
        cl_.clSetKernelArg(k_pack_, arg++, sizeof(int), &cfa_id);
        size_t gs[2] = {static_cast<size_t>(wp), static_cast<size_t>(hp)};
        rc = cl_.clEnqueueNDRangeKernel(queue_, k_pack_, 2, nullptr, gs, nullptr, 0, nullptr, nullptr);
        if (rc != CL_SUCCESS) return false;

        for (int l = 1; l < cfg.pyramid_levels; ++l) {
            arg = 0;
            cl_.clSetKernelArg(k_down_, arg++, sizeof(cl_mem), &pyr[l - 1]);
            cl_.clSetKernelArg(k_down_, arg++, sizeof(cl_mem), &pyr[l]);
            cl_.clSetKernelArg(k_down_, arg++, sizeof(int), &pyr_h[l - 1]);
            cl_.clSetKernelArg(k_down_, arg++, sizeof(int), &pyr_w[l - 1]);
            cl_.clSetKernelArg(k_down_, arg++, sizeof(int), &pyr_h[l]);
            cl_.clSetKernelArg(k_down_, arg++, sizeof(int), &pyr_w[l]);
            size_t dgs[2] = {static_cast<size_t>(pyr_w[l]), static_cast<size_t>(pyr_h[l])};
            rc = cl_.clEnqueueNDRangeKernel(queue_, k_down_, 2, nullptr, dgs, nullptr, 0, nullptr, nullptr);
            if (rc != CL_SUCCESS) return false;
        }
        return true;
    };

    // Pack ref frame and build reference pyramid
    if (!run_pack_and_pyr(frames[0], d_ref_4ch, ref_pyr)) {
        if (err) *err = "Failed packing reference frame on OpenCL";
        cleanup();
        return false;
    }
    cl_.clFinish(queue_);
    timings.upload_ms = ms_since(t_up0);

    // Align each alt frame (and pack into alt_stack sub-regions via temporary buffer write? Better: use cl_mem sub-buffer or pack directly!)
    // To stay strictly OpenCL 1.2 portable with zero sub-buffer alignment risk, pack into a single temp buffer and enqueue copy into alt_stack.
    auto t_al0 = Clock::now();
    cl_mem d_alt_tmp = mk_buf(CL_MEM_READ_WRITE, frame4_bytes);
    cl_mem d_dy_tmp = mk_buf(CL_MEM_READ_WRITE, static_cast<size_t>(ny) * nx * sizeof(int));
    cl_mem d_dx_tmp = mk_buf(CL_MEM_READ_WRITE, static_cast<size_t>(ny) * nx * sizeof(int));
    std::vector<float> host_tmp4(4 * plane);
    std::vector<int> host_dy(static_cast<size_t>(ny) * nx), host_dx(static_cast<size_t>(ny) * nx);

    for (int k = 0; k < num_alts; ++k) {
        if (!run_pack_and_pyr(frames[k + 1], d_alt_tmp, alt_pyr)) {
            if (err) *err = "Failed packing alt frame on OpenCL";
            cleanup();
            return false;
        }
        // Copy alt_4ch into alt_stack slot k (CPU-free DMA via read->write or copy? We keep simple read->write if no clEnqueueCopyBuffer)
        cl_.clEnqueueReadBuffer(queue_, d_alt_tmp, CL_TRUE, 0, frame4_bytes, host_tmp4.data(), 0, nullptr, nullptr);
        cl_.clEnqueueWriteBuffer(queue_, d_alt_stack, CL_FALSE, static_cast<size_t>(k) * frame4_bytes,
                                 frame4_bytes, host_tmp4.data(), 0, nullptr, nullptr);

        for (int l = cfg.pyramid_levels - 1; l >= 0; --l) {
            int scale = 1 << l;
            int t_lvl = std::max(8, T / scale);
            int rad = (l > 0) ? cfg.search_radius : 2;
            int is_coarsest = (l == cfg.pyramid_levels - 1) ? 1 : 0;
            cl_uint arg = 0;
            cl_.clSetKernelArg(k_align_, arg++, sizeof(cl_mem), &ref_pyr[l]);
            cl_.clSetKernelArg(k_align_, arg++, sizeof(cl_mem), &alt_pyr[l]);
            cl_.clSetKernelArg(k_align_, arg++, sizeof(cl_mem), &d_dy_tmp);
            cl_.clSetKernelArg(k_align_, arg++, sizeof(cl_mem), &d_dx_tmp);
            cl_.clSetKernelArg(k_align_, arg++, sizeof(int), &pyr_h[l]);
            cl_.clSetKernelArg(k_align_, arg++, sizeof(int), &pyr_w[l]);
            cl_.clSetKernelArg(k_align_, arg++, sizeof(int), &ny);
            cl_.clSetKernelArg(k_align_, arg++, sizeof(int), &nx);
            cl_.clSetKernelArg(k_align_, arg++, sizeof(int), &T);
            cl_.clSetKernelArg(k_align_, arg++, sizeof(int), &S);
            cl_.clSetKernelArg(k_align_, arg++, sizeof(int), &scale);
            cl_.clSetKernelArg(k_align_, arg++, sizeof(int), &t_lvl);
            cl_.clSetKernelArg(k_align_, arg++, sizeof(int), &rad);
            cl_.clSetKernelArg(k_align_, arg++, sizeof(int), &is_coarsest);
            size_t gs[2] = {static_cast<size_t>(nx), static_cast<size_t>(ny)};
            cl_int rc = cl_.clEnqueueNDRangeKernel(queue_, k_align_, 2, nullptr, gs, nullptr, 0, nullptr, nullptr);
            if (rc != CL_SUCCESS) {
                if (err) *err = "align_pyramid_level failed (rc=" + std::to_string(rc) + ")";
                cleanup();
                return false;
            }
        }
        const size_t shift_bytes = static_cast<size_t>(ny) * nx * sizeof(int);
        cl_.clEnqueueReadBuffer(queue_, d_dy_tmp, CL_TRUE, 0, shift_bytes, host_dy.data(), 0, nullptr, nullptr);
        cl_.clEnqueueReadBuffer(queue_, d_dx_tmp, CL_TRUE, 0, shift_bytes, host_dx.data(), 0, nullptr, nullptr);
        cl_.clEnqueueWriteBuffer(queue_, d_shifts_dy, CL_FALSE, static_cast<size_t>(k) * shift_bytes,
                                 shift_bytes, host_dy.data(), 0, nullptr, nullptr);
        cl_.clEnqueueWriteBuffer(queue_, d_shifts_dx, CL_FALSE, static_cast<size_t>(k) * shift_bytes,
                                 shift_bytes, host_dx.data(), 0, nullptr, nullptr);
    }
    cl_.clFinish(queue_);
    timings.align_ms = ms_since(t_al0);

    // 4-phase lock-free 32x32 2D FFT Wiener merge
    auto t_w0 = Clock::now();
    for (int py = 0; py < 2; ++py) {
        for (int px = 0; px < 2; ++px) {
            int ny_p = (ny - py + 1) / 2;
            int nx_p = (nx - px + 1) / 2;
            if (ny_p <= 0 || nx_p <= 0) continue;

            cl_uint arg = 0;
            cl_.clSetKernelArg(k_wiener_, arg++, sizeof(cl_mem), &d_ref_4ch);
            cl_.clSetKernelArg(k_wiener_, arg++, sizeof(cl_mem), &d_alt_stack);
            cl_.clSetKernelArg(k_wiener_, arg++, sizeof(cl_mem), &d_shifts_dy);
            cl_.clSetKernelArg(k_wiener_, arg++, sizeof(cl_mem), &d_shifts_dx);
            cl_.clSetKernelArg(k_wiener_, arg++, sizeof(cl_mem), &d_win);
            cl_.clSetKernelArg(k_wiener_, arg++, sizeof(cl_mem), &d_acc);
            cl_.clSetKernelArg(k_wiener_, arg++, sizeof(cl_mem), &d_wsum);
            cl_.clSetKernelArg(k_wiener_, arg++, sizeof(cl_mem), &d_tile_neff);
            cl_.clSetKernelArg(k_wiener_, arg++, sizeof(int), &n_frames);
            cl_.clSetKernelArg(k_wiener_, arg++, sizeof(int), &hp);
            cl_.clSetKernelArg(k_wiener_, arg++, sizeof(int), &wp);
            cl_.clSetKernelArg(k_wiener_, arg++, sizeof(int), &ny);
            cl_.clSetKernelArg(k_wiener_, arg++, sizeof(int), &nx);
            cl_.clSetKernelArg(k_wiener_, arg++, sizeof(int), &py);
            cl_.clSetKernelArg(k_wiener_, arg++, sizeof(int), &px);
            cl_.clSetKernelArg(k_wiener_, arg++, sizeof(int), &S);
            cl_.clSetKernelArg(k_wiener_, arg++, sizeof(float), &a_avg);
            cl_.clSetKernelArg(k_wiener_, arg++, sizeof(float), &b_avg);
            cl_.clSetKernelArg(k_wiener_, arg++, sizeof(float), &cfg.wiener_c);
            cl_.clSetKernelArg(k_wiener_, arg++, sizeof(float), &win_energy);
            cl_.clSetKernelArg(k_wiener_, arg++, sizeof(int), &cfg.max_shift);

            size_t ls[2] = {32, 1};
            size_t gs[2] = {static_cast<size_t>(nx_p) * 32, static_cast<size_t>(ny_p)};
            cl_int rc = cl_.clEnqueueNDRangeKernel(queue_, k_wiener_, 2, nullptr, gs, ls, 0, nullptr, nullptr);
            if (rc != CL_SUCCESS) {
                if (err) *err = "wiener_merge_32x32_phase failed (rc=" + std::to_string(rc) + ")";
                cleanup();
                return false;
            }
        }
    }

    // Normalize & unpack back to Bayer
    cl_uint arg = 0;
    cl_.clSetKernelArg(k_unpack_, arg++, sizeof(cl_mem), &d_acc);
    cl_.clSetKernelArg(k_unpack_, arg++, sizeof(cl_mem), &d_wsum);
    cl_.clSetKernelArg(k_unpack_, arg++, sizeof(cl_mem), &d_bayer_in);
    cl_.clSetKernelArg(k_unpack_, arg++, sizeof(int), &img_h);
    cl_.clSetKernelArg(k_unpack_, arg++, sizeof(int), &img_w);
    cl_.clSetKernelArg(k_unpack_, arg++, sizeof(int), &h2);
    cl_.clSetKernelArg(k_unpack_, arg++, sizeof(int), &w2);
    cl_.clSetKernelArg(k_unpack_, arg++, sizeof(int), &hp);
    cl_.clSetKernelArg(k_unpack_, arg++, sizeof(int), &wp);
    cl_.clSetKernelArg(k_unpack_, arg++, sizeof(int), &cfa_id);
    size_t ugs[2] = {static_cast<size_t>(w2), static_cast<size_t>(h2)};
    cl_int rc = cl_.clEnqueueNDRangeKernel(queue_, k_unpack_, 2, nullptr, ugs, nullptr, 0, nullptr, nullptr);
    if (rc != CL_SUCCESS) {
        if (err) *err = "normalize_and_unpack_bayer failed (rc=" + std::to_string(rc) + ")";
        cleanup();
        return false;
    }
    cl_.clFinish(queue_);
    timings.wiener_ms = ms_since(t_w0);

    auto t_dl0 = Clock::now();
    merged_bayer.resize(static_cast<size_t>(img_h) * img_w);
    cl_.clEnqueueReadBuffer(queue_, d_bayer_in, CL_TRUE, 0, bayer_bytes, merged_bayer.data(), 0, nullptr, nullptr);

    std::vector<float> neff_tiles(static_cast<size_t>(ny) * nx);
    cl_.clEnqueueReadBuffer(queue_, d_tile_neff, CL_TRUE, 0, neff_tiles.size() * sizeof(float),
                            neff_tiles.data(), 0, nullptr, nullptr);
    double sum_neff = 0.0;
    for (float v : neff_tiles) sum_neff += v;
    out_n_eff = static_cast<float>(sum_neff / std::max<size_t>(1, neff_tiles.size()));
    timings.download_ms = ms_since(t_dl0);

    cleanup();
    timings.total_ms = ms_since(t_total0);
    return true;
}

void HdrPlusMerger::cpu_fft2d_32x32(float* re, float* im, bool inverse) {
    float line_r[32], line_i[32];
    for (int y = 0; y < 32; ++y) {
        fft32_1d_cpu(re + y * 32, im + y * 32, inverse);
    }
    for (int x = 0; x < 32; ++x) {
        for (int y = 0; y < 32; ++y) {
            line_r[y] = re[y * 32 + x];
            line_i[y] = im[y * 32 + x];
        }
        fft32_1d_cpu(line_r, line_i, inverse);
        for (int y = 0; y < 32; ++y) {
            re[y * 32 + x] = line_r[y];
            im[y * 32 + x] = line_i[y];
        }
    }
}

bool HdrPlusMerger::merge_cpu(const std::vector<RawImage>& frames,
                              const HdrPlusConfig& cfg,
                              std::vector<float>& merged_bayer,
                              float& out_n_eff,
                              MergeTimings& timings,
                              std::string* err) {
    timings = {};
    if (frames.empty()) {
        if (err) *err = "merge_cpu called with empty frame list";
        return false;
    }
    if (frames.size() == 1) {
        merged_bayer = frames[0].bayer;
        out_n_eff = 1.0f;
        return true;
    }

    auto t0 = Clock::now();
    const int n_frames = static_cast<int>(frames.size());
    const int img_w = frames[0].width;
    const int img_h = frames[0].height;
    const int w2 = img_w / 2;
    const int h2 = img_h / 2;
    const int T = cfg.tile_size;
    const int S = cfg.tile_stride;
    if (T != 32) {
        if (err) *err = "CPU Wiener merge requires tile_size=32";
        return false;
    }
    const int rem_h = (S - (h2 - T) % S) % S;
    const int rem_w = (S - (w2 - T) % S) % S;
    const int hp = h2 + rem_h;
    const int wp = w2 + rem_w;
    const int ny = (hp - T) / S + 1;
    const int nx = (wp - T) / S + 1;
    const size_t plane = static_cast<size_t>(hp) * wp;

    auto pack_padded = [&](const RawImage& img, std::vector<float>& out4, std::vector<float>& luma) {
        std::vector<float> tmp4(static_cast<size_t>(4) * h2 * w2);
        pack_bayer_4ch_planar(img.bayer.data(), img_w, img_h, img.meta.cfa, tmp4.data());
        out4.assign(4 * plane, 0.0f);
        luma.assign(plane, 0.0f);
        const size_t sp = static_cast<size_t>(h2) * w2;
        for (int y = 0; y < hp; ++y) {
            int sy = reflect_idx_cpu(y, h2);
            for (int x = 0; x < wp; ++x) {
                int sx = reflect_idx_cpu(x, w2);
                float ls = 0.0f;
                for (int ch = 0; ch < 4; ++ch) {
                    float v = tmp4[ch * sp + static_cast<size_t>(sy) * w2 + sx];
                    out4[ch * plane + static_cast<size_t>(y) * wp + x] = v;
                    ls += v;
                }
                luma[static_cast<size_t>(y) * wp + x] = 0.25f * ls;
            }
        }
    };

    std::vector<std::vector<float>> f4(n_frames);
    std::vector<std::vector<float>> lumas(n_frames);
    for (int i = 0; i < n_frames; ++i) pack_padded(frames[i], f4[i], lumas[i]);

    auto build_pyr = [&](const std::vector<float>& l0,
                         std::vector<std::vector<float>>& pyr,
                         std::vector<int>& ph, std::vector<int>& pw) {
        pyr.resize(cfg.pyramid_levels);
        ph.resize(cfg.pyramid_levels);
        pw.resize(cfg.pyramid_levels);
        pyr[0] = l0;
        ph[0] = hp;
        pw[0] = wp;
        for (int l = 1; l < cfg.pyramid_levels; ++l) {
            pyr[l] = downsample_2x2_cpu(pyr[l - 1], ph[l - 1], pw[l - 1], ph[l], pw[l]);
        }
    };

    std::vector<std::vector<float>> ref_pyr;
    std::vector<int> ph, pw;
    build_pyr(lumas[0], ref_pyr, ph, pw);

    auto t_al0 = Clock::now();
    std::vector<std::vector<int>> dys(n_frames - 1, std::vector<int>(static_cast<size_t>(ny) * nx, 0));
    std::vector<std::vector<int>> dxs(n_frames - 1, std::vector<int>(static_cast<size_t>(ny) * nx, 0));
    for (int k = 0; k < n_frames - 1; ++k) {
        std::vector<std::vector<float>> alt_pyr;
        std::vector<int> aph, apw;
        build_pyr(lumas[k + 1], alt_pyr, aph, apw);
        for (int l = cfg.pyramid_levels - 1; l >= 0; --l) {
            int scale = 1 << l;
            int t_lvl = std::max(8, T / scale);
            int rad = (l > 0) ? cfg.search_radius : 2;
            int hl = ph[l], wl = pw[l];
            for (int r = 0; r < ny; ++r) {
                for (int c = 0; c < nx; ++c) {
                    int tid = r * nx + c;
                    int dy0 = (l == cfg.pyramid_levels - 1) ? 0 : dys[k][tid] * 2;
                    int dx0 = (l == cfg.pyramid_levels - 1) ? 0 : dxs[k][tid] * 2;
                    int yc = (r * S + T / 2) / scale;
                    int xc = (c * S + T / 2) / scale;
                    int y0 = std::min(std::max(0, yc - t_lvl / 2), std::max(0, hl - t_lvl));
                    int x0 = std::min(std::max(0, xc - t_lvl / 2), std::max(0, wl - t_lvl));
                    float best_err = 1e30f;
                    int best_dy = dy0, best_dx = dx0;
                    for (int oy = -rad; oy <= rad; ++oy) {
                        for (int ox = -rad; ox <= rad; ++ox) {
                            int cdy = dy0 + oy, cdx = dx0 + ox;
                            float sum = 0.0f;
                            for (int py = 0; py < t_lvl; ++py) {
                                int ay = std::min(std::max(0, y0 + cdy + py), hl - 1);
                                for (int px = 0; px < t_lvl; ++px) {
                                    int ax = std::min(std::max(0, x0 + cdx + px), wl - 1);
                                    sum += std::fabs(ref_pyr[l][static_cast<size_t>(y0 + py) * wl + x0 + px] -
                                                     alt_pyr[l][static_cast<size_t>(ay) * wl + ax]);
                                }
                            }
                            if (sum < best_err) {
                                best_err = sum;
                                best_dy = cdy;
                                best_dx = cdx;
                            }
                        }
                    }
                    dys[k][tid] = best_dy;
                    dxs[k][tid] = best_dx;
                }
            }
        }
    }
    timings.align_ms = ms_since(t_al0);

    auto t_w0 = Clock::now();
    float win_energy = 0.0f;
    std::vector<float> win = build_raised_cosine_win2d(T, win_energy);
    const float a_avg = (frames[0].meta.noise_profile[0] + frames[0].meta.noise_profile[2] +
                         frames[0].meta.noise_profile[4]) / 3.0f;
    const float b_avg = (frames[0].meta.noise_profile[1] + frames[0].meta.noise_profile[3] +
                         frames[0].meta.noise_profile[5]) / 3.0f;

    std::vector<float> acc(4 * plane, 0.0f);
    std::vector<float> wsum(plane, 0.0f);
    double neff_sum = 0.0;
    const float inv_n = 1.0f / static_cast<float>(n_frames);

    float ref_r[1024], ref_i[1024], alt_r[1024], alt_i[1024], mrg_r[1024], mrg_i[1024];
    for (int r = 0; r < ny; ++r) {
        for (int c = 0; c < nx; ++c) {
            int y0 = r * S, x0 = c * S, tid = r * nx + c;
            float sum = 0.0f;
            for (int ch = 0; ch < 4; ++ch) {
                for (int py = 0; py < 32; ++py) {
                    for (int px = 0; px < 32; ++px) {
                        sum += f4[0][ch * plane + static_cast<size_t>(y0 + py) * wp + x0 + px];
                    }
                }
            }
            float tile_mean = std::max(0.0f, sum / 4096.0f);
            float var_sp = std::max(a_avg * tile_mean + b_avg, 1e-9f);
            float noise_pow = cfg.wiener_c * var_sp * win_energy;

            double az_acc = 0.0;
            for (int ch = 0; ch < 4; ++ch) {
                size_t co = ch * plane;
                for (int py = 0; py < 32; ++py) {
                    for (int px = 0; px < 32; ++px) {
                        ref_r[py * 32 + px] = f4[0][co + static_cast<size_t>(y0 + py) * wp + x0 + px] * win[py * 32 + px];
                        ref_i[py * 32 + px] = 0.0f;
                    }
                }
                cpu_fft2d_32x32(ref_r, ref_i, false);
                std::memcpy(mrg_r, ref_r, sizeof(ref_r));
                std::memcpy(mrg_i, ref_i, sizeof(ref_i));

                for (int k = 0; k < n_frames - 1; ++k) {
                    int dy = std::min(std::max(dys[k][tid], -cfg.max_shift), cfg.max_shift);
                    int dx = std::min(std::max(dxs[k][tid], -cfg.max_shift), cfg.max_shift);
                    for (int py = 0; py < 32; ++py) {
                        int ay = std::min(std::max(0, y0 + dy + py), hp - 1);
                        for (int px = 0; px < 32; ++px) {
                            int ax = std::min(std::max(0, x0 + dx + px), wp - 1);
                            alt_r[py * 32 + px] = f4[k + 1][co + static_cast<size_t>(ay) * wp + ax] * win[py * 32 + px];
                            alt_i[py * 32 + px] = 0.0f;
                        }
                    }
                    cpu_fft2d_32x32(alt_r, alt_i, false);
                    for (int i = 0; i < 1024; ++i) {
                        float dr = alt_r[i] - ref_r[i];
                        float di = alt_i[i] - ref_i[i];
                        float dp = dr * dr + di * di;
                        float az = std::min(1.0f, std::max(0.0f, noise_pow / (dp + noise_pow)));
                        mrg_r[i] += az * alt_r[i] + (1.0f - az) * ref_r[i];
                        mrg_i[i] += az * alt_i[i] + (1.0f - az) * ref_i[i];
                        az_acc += az;
                    }
                }
                for (int i = 0; i < 1024; ++i) {
                    mrg_r[i] *= inv_n;
                    mrg_i[i] *= inv_n;
                }
                cpu_fft2d_32x32(mrg_r, mrg_i, true);
                for (int py = 0; py < 32; ++py) {
                    for (int px = 0; px < 32; ++px) {
                        acc[co + static_cast<size_t>(y0 + py) * wp + x0 + px] += mrg_r[py * 32 + px] * win[py * 32 + px];
                    }
                }
            }
            for (int py = 0; py < 32; ++py) {
                for (int px = 0; px < 32; ++px) {
                    float w = win[py * 32 + px];
                    wsum[static_cast<size_t>(y0 + py) * wp + x0 + px] += w * w;
                }
            }
            neff_sum += 1.0 + az_acc / 4096.0;
        }
    }
    timings.wiener_ms = ms_since(t_w0);

    std::vector<float> out4(static_cast<size_t>(4) * h2 * w2);
    const size_t sp = static_cast<size_t>(h2) * w2;
    for (int y = 0; y < h2; ++y) {
        for (int x = 0; x < w2; ++x) {
            float iw = 1.0f / std::max(wsum[static_cast<size_t>(y) * wp + x], 1e-6f);
            for (int ch = 0; ch < 4; ++ch) {
                float v = acc[ch * plane + static_cast<size_t>(y) * wp + x] * iw;
                out4[ch * sp + static_cast<size_t>(y) * w2 + x] = std::min(1.0f, std::max(0.0f, v));
            }
        }
    }
    merged_bayer.resize(static_cast<size_t>(img_h) * img_w);
    unpack_bayer_4ch_planar(out4.data(), img_w, img_h, frames[0].meta.cfa, merged_bayer.data());
    out_n_eff = static_cast<float>(neff_sum / std::max(1, ny * nx));
    timings.total_ms = ms_since(t0);
    return true;
}

}  // namespace sm8650
