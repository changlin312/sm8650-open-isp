#include "hdrplus_opencl.h"

#include "hdrplus_kernels.cl.h"
#include "stage3_kernels.cl.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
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

inline float dpc_8nb_cpu(float c,
                         float n, float s, float w, float e,
                         float nw, float ne, float sw, float se) {
    float mn4 = std::min(std::min(n, s), std::min(w, e));
    float mx4 = std::max(std::max(n, s), std::max(w, e));
    float mn8 = std::min(mn4, std::min(std::min(nw, ne), std::min(sw, se)));
    float mx8 = std::max(mx4, std::max(std::max(nw, ne), std::max(sw, se)));
    float med4 = 0.5f * ((n + s + w + e) - mn4 - mx4);
    float thr = std::max(0.05f, 0.85f * (mx8 - mn8) + 0.15f * med4);
    if (c > mx8 + thr || c < mn8 - thr) return med4;
    return c;
}

std::vector<float> apply_dpc_bayer_cpu(const std::vector<float>& src, int H, int W) {
    std::vector<float> dst(src.size());
    for (int y = 0; y < H; ++y) {
        int py0 = y & 1;
        int ym = std::max(py0, y - 2);
        int yp = std::min(H - 2 + py0, y + 2);
        for (int x = 0; x < W; ++x) {
            int px0 = x & 1;
            int xm = std::max(px0, x - 2);
            int xp = std::min(W - 2 + px0, x + 2);
            dst[static_cast<size_t>(y) * W + x] = dpc_8nb_cpu(
                src[static_cast<size_t>(y) * W + x],
                src[static_cast<size_t>(ym) * W + x],  src[static_cast<size_t>(yp) * W + x],
                src[static_cast<size_t>(y)  * W + xm], src[static_cast<size_t>(y)  * W + xp],
                src[static_cast<size_t>(ym) * W + xm], src[static_cast<size_t>(ym) * W + xp],
                src[static_cast<size_t>(yp) * W + xm], src[static_cast<size_t>(yp) * W + xp]);
        }
    }
    return dst;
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

void HdrPlusMerger::release_buffers() {
    if (cl_.is_loaded()) {
        auto rel = [&](cl_mem& m) { if (m) { cl_.clReleaseMemObject(m); m = nullptr; } };
        rel(d_bayer_in_[0]); rel(d_bayer_in_[1]); rel(d_ref_4ch_); rel(d_alt_stack_);
        rel(d_acc_); rel(d_wsum_); rel(d_win_);
        rel(d_noise_pow_); rel(d_ch_neff_);
        rel(d_shifts_dy_); rel(d_shifts_dx_);
        rel(d_shifts_sub_dy_); rel(d_shifts_sub_dx_);
        rel(d_mfsr_y_); rel(d_mfsr_gw_);
        rel(d_mfsr_detail_i16_); rel(d_mfsr_gate_u8_);
        rel(d_s3_rcd_h4_); rel(d_s3_rgba_out_); rel(d_s3_gm_out_);
        rel(d_s3_lsc_); rel(d_s3_base_x_);
        for (int i = 0; i < 6; ++i) { rel(d_s3_tmp_[i]); buf_s3_tmp_bytes_[i] = 0; }
        for (auto& m : ref_pyr_) rel(m);
        for (auto& m : alt_pyr_) rel(m);
    }
    ref_pyr_.clear();
    alt_pyr_.clear();
    pyr_h_.clear();
    pyr_w_.clear();
    buf_max_frames_ = buf_h_ = buf_w_ = buf_hp_ = buf_wp_ = 0;
    buf_ny_ = buf_nx_ = buf_levels_ = 0;
    buf_mfsr_h_ = buf_mfsr_w_ = 0;
    buf_bayer_in_bytes_ = 0;
    buf_s3_rcd_bytes_ = buf_s3_rgba_bytes_ = buf_s3_gm_bytes_ = 0;
    buf_s3_lsc_bytes_ = buf_s3_bx_bytes_ = 0;
}

bool HdrPlusMerger::ensure_buffers(int n_frames, int img_h, int img_w, int hp, int wp,
                                   int ny, int nx, int pyramid_levels,
                                   size_t min_bayer_in_bytes,
                                   const std::vector<float>& win2d, std::string* err) {
    const size_t req_bayer_bytes = std::max(
        static_cast<size_t>(img_h) * img_w * sizeof(float),
        min_bayer_in_bytes);
    if (d_bayer_in_[0] && d_bayer_in_[1] && buf_max_frames_ >= n_frames && buf_h_ == img_h && buf_w_ == img_w &&
        buf_hp_ == hp && buf_wp_ == wp && buf_ny_ == ny && buf_nx_ == nx &&
        buf_levels_ == pyramid_levels && buf_bayer_in_bytes_ >= req_bayer_bytes) {
        return true;
    }
    release_buffers();

    const int alloc_frames = std::max(n_frames, buf_max_frames_);
    const int num_alts = alloc_frames - 1;
    const size_t plane = static_cast<size_t>(hp) * wp;
    const size_t frame4_bytes = 4 * plane * sizeof(uint16_t);  // FP16 half (2B/elem)
    const size_t acc_bytes = 4 * plane * sizeof(float);        // FP32 accumulator

    auto mk = [&](cl_mem_flags flags, size_t bytes, void* host, const char* tag) -> cl_mem {
        cl_int rc = CL_SUCCESS;
        cl_mem m = cl_.clCreateBuffer(ctx_, flags, bytes, host, &rc);
        if (rc != CL_SUCCESS || !m) {
            if (err) *err = std::string("clCreateBuffer(") + tag + ") rc=" + std::to_string(rc);
            return nullptr;
        }
        return m;
    };

    const cl_mem_flags uma_rw = cl_.clEnqueueMapBuffer ? (CL_MEM_READ_WRITE | CL_MEM_ALLOC_HOST_PTR) : CL_MEM_READ_WRITE;
    const cl_mem_flags uma_wo = cl_.clEnqueueMapBuffer ? (CL_MEM_WRITE_ONLY | CL_MEM_ALLOC_HOST_PTR) : CL_MEM_WRITE_ONLY;
    d_bayer_in_[0] = mk(uma_rw, req_bayer_bytes, nullptr, "bayer_in0");
    d_bayer_in_[1] = mk(uma_rw, req_bayer_bytes, nullptr, "bayer_in1");
    d_ref_4ch_ = mk(CL_MEM_READ_WRITE, frame4_bytes, nullptr, "ref_4ch");
    d_alt_stack_ = mk(CL_MEM_READ_WRITE, static_cast<size_t>(num_alts) * frame4_bytes, nullptr, "alt_stack");
    d_acc_ = mk(CL_MEM_READ_WRITE, acc_bytes, nullptr, "acc");
    d_wsum_ = mk(CL_MEM_READ_WRITE, plane * sizeof(float), nullptr, "wsum");
    d_win_ = mk(CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, win2d.size() * sizeof(float),
                const_cast<float*>(win2d.data()), "win");
    d_noise_pow_ = mk(CL_MEM_READ_WRITE, static_cast<size_t>(ny) * nx * sizeof(float), nullptr, "noise_pow");
    d_ch_neff_ = mk(uma_wo, static_cast<size_t>(ny) * nx * 4 * sizeof(float), nullptr, "ch_neff");
    d_shifts_dy_ = mk(CL_MEM_READ_WRITE, static_cast<size_t>(num_alts) * ny * nx * sizeof(int), nullptr, "shifts_dy");
    d_shifts_dx_ = mk(CL_MEM_READ_WRITE, static_cast<size_t>(num_alts) * ny * nx * sizeof(int), nullptr, "shifts_dx");
    d_shifts_sub_dy_ = mk(CL_MEM_READ_WRITE, static_cast<size_t>(num_alts) * ny * nx * sizeof(float), nullptr, "shifts_sub_dy");
    d_shifts_sub_dx_ = mk(CL_MEM_READ_WRITE, static_cast<size_t>(num_alts) * ny * nx * sizeof(float), nullptr, "shifts_sub_dx");
    if (!d_bayer_in_[0] || !d_bayer_in_[1] || !d_ref_4ch_ || !d_alt_stack_ || !d_acc_ || !d_wsum_ ||
        !d_win_ || !d_noise_pow_ || !d_ch_neff_ || !d_shifts_dy_ || !d_shifts_dx_ ||
        !d_shifts_sub_dy_ || !d_shifts_sub_dx_) {
        release_buffers();
        return false;
    }

    ref_pyr_.assign(pyramid_levels, nullptr);
    alt_pyr_.assign(pyramid_levels, nullptr);
    pyr_h_.resize(pyramid_levels);
    pyr_w_.resize(pyramid_levels);
    for (int l = 0; l < pyramid_levels; ++l) {
        pyr_h_[l] = (l == 0) ? hp : (pyr_h_[l - 1] / 2);
        pyr_w_[l] = (l == 0) ? wp : (pyr_w_[l - 1] / 2);
        size_t lb = static_cast<size_t>(pyr_h_[l]) * pyr_w_[l] * sizeof(uint16_t);  // FP16 half
        ref_pyr_[l] = mk(CL_MEM_READ_WRITE, lb, nullptr, "ref_pyr");
        alt_pyr_[l] = mk(CL_MEM_READ_WRITE, lb, nullptr, "alt_pyr");
        if (!ref_pyr_[l] || !alt_pyr_[l]) { release_buffers(); return false; }
    }

    buf_max_frames_ = alloc_frames; buf_h_ = img_h; buf_w_ = img_w;
    buf_hp_ = hp; buf_wp_ = wp; buf_ny_ = ny; buf_nx_ = nx;
    buf_levels_ = pyramid_levels;
    buf_bayer_in_bytes_ = req_bayer_bytes;
    return true;
}

void HdrPlusMerger::shutdown_opencl() {
    release_buffers();
    if (cl_.is_loaded()) {
        if (k_zero_) cl_.clReleaseKernel(k_zero_);
        if (k_pack_) cl_.clReleaseKernel(k_pack_);
        if (k_pack_u16_) cl_.clReleaseKernel(k_pack_u16_);
        if (k_down_) cl_.clReleaseKernel(k_down_);
        if (k_align_coarse_) cl_.clReleaseKernel(k_align_coarse_);
        if (k_align_fine_) cl_.clReleaseKernel(k_align_fine_);
        if (k_npow_) cl_.clReleaseKernel(k_npow_);
        if (k_wiener_) cl_.clReleaseKernel(k_wiener_);
        if (k_unpack_) cl_.clReleaseKernel(k_unpack_);
        if (k_mfsr_tensor_) cl_.clReleaseKernel(k_mfsr_tensor_);
        if (k_mfsr_splat_) cl_.clReleaseKernel(k_mfsr_splat_);
        if (k_mfsr_detail_) cl_.clReleaseKernel(k_mfsr_detail_);
        if (k_s3_catmull_) cl_.clReleaseKernel(k_s3_catmull_);
        if (k_s3_develop_) cl_.clReleaseKernel(k_s3_develop_);
        if (k_s3_rcd_wb_lsc_) cl_.clReleaseKernel(k_s3_rcd_wb_lsc_);
        if (k_s3_rcd_lpf_vh_) cl_.clReleaseKernel(k_s3_rcd_lpf_vh_);
        if (k_s3_rcd_vh_disc_) cl_.clReleaseKernel(k_s3_rcd_vh_disc_);
        if (k_s3_rcd_green_) cl_.clReleaseKernel(k_s3_rcd_green_);
        if (k_s3_rcd_pq_raw_) cl_.clReleaseKernel(k_s3_rcd_pq_raw_);
        if (k_s3_rcd_rb_diag_) cl_.clReleaseKernel(k_s3_rcd_rb_diag_);
        if (k_s3_rcd_rb_g_) cl_.clReleaseKernel(k_s3_rcd_rb_g_);
        if (k_s3_rcd_defringe_h_) cl_.clReleaseKernel(k_s3_rcd_defringe_h_);
        if (k_s3_rcd_defringe_v_) cl_.clReleaseKernel(k_s3_rcd_defringe_v_);
        if (k_s3_rcd_fcs_med_) cl_.clReleaseKernel(k_s3_rcd_fcs_med_);
        if (k_s3_rcd_fcs_bilat_h_) cl_.clReleaseKernel(k_s3_rcd_fcs_bilat_h_);
        if (k_s3_rcd_fcs_bilat_v_out_) cl_.clReleaseKernel(k_s3_rcd_fcs_bilat_v_out_);
        if (program_) cl_.clReleaseProgram(program_);
        if (queue_) cl_.clReleaseCommandQueue(queue_);
        if (ctx_) cl_.clReleaseContext(ctx_);
        cl_.unload();
    }
    k_zero_ = k_pack_ = k_pack_u16_ = k_down_ = k_align_coarse_ = k_align_fine_ = k_npow_ = k_wiener_ = k_unpack_ = nullptr;
    k_mfsr_tensor_ = k_mfsr_splat_ = k_mfsr_detail_ = nullptr;
    k_s3_catmull_ = k_s3_develop_ = nullptr;
    k_s3_rcd_wb_lsc_ = k_s3_rcd_lpf_vh_ = k_s3_rcd_vh_disc_ = k_s3_rcd_green_ = nullptr;
    k_s3_rcd_pq_raw_ = k_s3_rcd_rb_diag_ = k_s3_rcd_rb_g_ = nullptr;
    k_s3_rcd_defringe_h_ = k_s3_rcd_defringe_v_ = nullptr;
    k_s3_rcd_fcs_med_ = k_s3_rcd_fcs_bilat_h_ = k_s3_rcd_fcs_bilat_v_out_ = nullptr;
    program_ = nullptr;
    queue_ = nullptr;
    ctx_ = nullptr;
    device_ = nullptr;
    cl_ready_ = false;
    cl_profiling_enabled_ = false;
}

bool HdrPlusMerger::init_opencl(std::string* device_name,
                                std::string* err,
                                const std::string& binary_cache_path,
                                bool enable_profiling) {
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
    char drv_ver_buf[256] = {};
    char dev_ver_buf[256] = {};
    cl_uint cu = 0;
    cl_ulong lmem = 0;
    if (cl_.clGetDeviceInfo) {
        cl_.clGetDeviceInfo(device_, CL_DEVICE_NAME, sizeof(name_buf), name_buf, nullptr);
        cl_.clGetDeviceInfo(device_, CL_DRIVER_VERSION, sizeof(drv_ver_buf), drv_ver_buf, nullptr);
        cl_.clGetDeviceInfo(device_, CL_DEVICE_VERSION, sizeof(dev_ver_buf), dev_ver_buf, nullptr);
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
    cl_command_queue_properties qprops = enable_profiling ? CL_QUEUE_PROFILING_ENABLE : 0;
    std::string cl_exts;
    if (cl_.clGetDeviceInfo) {
        size_t ext_len = 0;
        if (cl_.clGetDeviceInfo(device_, CL_DEVICE_EXTENSIONS, 0, nullptr, &ext_len) == CL_SUCCESS && ext_len > 1) {
            cl_exts.resize(ext_len, '\0');
            cl_.clGetDeviceInfo(device_, CL_DEVICE_EXTENSIONS, ext_len, cl_exts.data(), nullptr);
        }
    }
    const bool has_prio_hints = (cl_exts.find("cl_khr_priority_hints") != std::string::npos);
    bool low_prio_queue = false;
    if (has_prio_hints && cl_.clCreateCommandQueueWithProperties) {
        const cl_queue_properties props[] = {
            CL_QUEUE_PROPERTIES, static_cast<cl_queue_properties>(qprops),
            CL_QUEUE_PRIORITY_KHR, CL_QUEUE_PRIORITY_LOW_KHR,
            0
        };
        queue_ = cl_.clCreateCommandQueueWithProperties(ctx_, device_, props, &rc);
        if (rc == CL_SUCCESS && queue_) {
            low_prio_queue = true;
        } else {
            queue_ = nullptr;
        }
    }
    if (!queue_) {
        queue_ = cl_.clCreateCommandQueue(ctx_, device_, qprops, &rc);
    }
    if (rc != CL_SUCCESS || !queue_) {
        if (err) *err = "clCreateCommandQueue failed (rc=" + std::to_string(rc) + ")";
        shutdown_opencl();
        return false;
    }
    device_name_ = std::string(name_buf) + " (CU=" + std::to_string(cu) +
                   ", localMem=" + std::to_string(lmem / 1024) + "KB, prioLow=" +
                   (low_prio_queue ? "1" : "0") + ")";
    if (device_name) *device_name = device_name_;
    cl_profiling_enabled_ = (enable_profiling && cl_.clGetEventProfilingInfo && cl_.clReleaseEvent);

    const char* src_ptrs[3] = {kHdrPlusOpenCLKernels, kHdrPlusOpenCLMfsrKernels, kStage3PostRcdOpenCLKernels};
    const size_t src_lens[3] = {
        std::strlen(kHdrPlusOpenCLKernels),
        std::strlen(kHdrPlusOpenCLMfsrKernels),
        std::strlen(kStage3PostRcdOpenCLKernels)
    };
    const char* kBuildOpts = "-cl-mad-enable -cl-no-signed-zeros -cl-denorms-are-zero";

    // Compute 64-bit FNV-1a cache key over kernel sources + device name + build options
    uint64_t cache_hash = 14695981039346656037ULL;
    auto fnv_mix = [&](const void* data, size_t len) {
        const auto* p = static_cast<const uint8_t*>(data);
        for (size_t i = 0; i < len; ++i) {
            cache_hash ^= p[i];
            cache_hash *= 1099511628211ULL;
        }
    };
    for (int i = 0; i < 3; ++i) fnv_mix(src_ptrs[i], src_lens[i]);
    fnv_mix(device_name_.data(), device_name_.size());
    fnv_mix(drv_ver_buf, std::strlen(drv_ver_buf));
    fnv_mix(dev_ver_buf, std::strlen(dev_ver_buf));
    fnv_mix(kBuildOpts, std::strlen(kBuildOpts));

    bool loaded_from_cache = false;
    if (!binary_cache_path.empty() && cl_.clCreateProgramWithBinary) {
        FILE* fp = std::fopen(binary_cache_path.c_str(), "rb");
        if (fp) {
            uint64_t file_hash = 0;
            uint64_t bin_len = 0;
            if (std::fread(&file_hash, sizeof(file_hash), 1, fp) == 1 &&
                std::fread(&bin_len, sizeof(bin_len), 1, fp) == 1 &&
                file_hash == cache_hash && bin_len > 0 && bin_len < 64ULL * 1024 * 1024) {
                std::vector<unsigned char> bin(static_cast<size_t>(bin_len));
                if (std::fread(bin.data(), 1, bin.size(), fp) == bin.size()) {
                    const size_t bsz = bin.size();
                    const unsigned char* bptr = bin.data();
                    cl_int bstat = CL_SUCCESS;
                    cl_program p_cached = cl_.clCreateProgramWithBinary(
                        ctx_, 1, &device_, &bsz, &bptr, &bstat, &rc);
                    if (p_cached && rc == CL_SUCCESS && bstat == CL_SUCCESS) {
                        if (cl_.clBuildProgram(p_cached, 1, &device_, kBuildOpts, nullptr, nullptr) == CL_SUCCESS) {
                            program_ = p_cached;
                            loaded_from_cache = true;
                        } else {
                            cl_.clReleaseProgram(p_cached);
                        }
                    }
                }
            }
            std::fclose(fp);
        }
    }

    if (!loaded_from_cache) {
        program_ = cl_.clCreateProgramWithSource(ctx_, 3, src_ptrs, src_lens, &rc);
        if (rc != CL_SUCCESS || !program_) {
            if (err) *err = "clCreateProgramWithSource failed (rc=" + std::to_string(rc) + ")";
            shutdown_opencl();
            return false;
        }

        rc = cl_.clBuildProgram(program_, 1, &device_, kBuildOpts, nullptr, nullptr);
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

        // Save compiled OpenCL binary to disk for near-instant future cold starts
        if (!binary_cache_path.empty() && cl_.clGetProgramInfo) {
            size_t bsz = 0;
            if (cl_.clGetProgramInfo(program_, CL_PROGRAM_BINARY_SIZES, sizeof(bsz), &bsz, nullptr) == CL_SUCCESS &&
                bsz > 0 && bsz < 64ULL * 1024 * 1024) {
                std::vector<unsigned char> bin(bsz);
                unsigned char* ptrs[1] = {bin.data()};
                if (cl_.clGetProgramInfo(program_, CL_PROGRAM_BINARIES, sizeof(ptrs), ptrs, nullptr) == CL_SUCCESS) {
                    std::string tmp_path = binary_cache_path + ".tmp";
                    FILE* fp = std::fopen(tmp_path.c_str(), "wb");
                    if (fp) {
                        uint64_t blen = static_cast<uint64_t>(bsz);
                        bool ok_w = (std::fwrite(&cache_hash, sizeof(cache_hash), 1, fp) == 1 &&
                                     std::fwrite(&blen, sizeof(blen), 1, fp) == 1 &&
                                     std::fwrite(bin.data(), 1, bsz, fp) == bsz);
                        std::fclose(fp);
                        if (ok_w) std::rename(tmp_path.c_str(), binary_cache_path.c_str());
                        else std::remove(tmp_path.c_str());
                    }
                }
            }
        }
    }

    k_zero_ = cl_.clCreateKernel(program_, "zero_float_buf", &rc);
    k_pack_ = cl_.clCreateKernel(program_, "pack_4ch_and_luma", &rc);
    k_pack_u16_ = cl_.clCreateKernel(program_, "pack_u16_4ch_and_luma", &rc);
    k_down_ = cl_.clCreateKernel(program_, "downsample_2x2", &rc);
    k_align_coarse_ = cl_.clCreateKernel(program_, "align_pyramid_coarse_wg", &rc);
    k_align_fine_ = cl_.clCreateKernel(program_, "align_pyramid_fine_wg", &rc);
    k_npow_ = cl_.clCreateKernel(program_, "compute_tile_noise_pow", &rc);
    k_wiener_ = cl_.clCreateKernel(program_, "wiener_merge_32x32_fast", &rc);
    k_unpack_ = cl_.clCreateKernel(program_, "normalize_and_unpack_bayer", &rc);
    k_mfsr_tensor_ = cl_.clCreateKernel(program_, "mfsr_structure_tensor_1_5x", &rc);
    k_mfsr_splat_ = cl_.clCreateKernel(program_, "mfsr_splat_1_5x", &rc);
    k_mfsr_detail_ = cl_.clCreateKernel(program_, "mfsr_detail_gate_1_5x", &rc);
    k_s3_catmull_ = cl_.clCreateKernel(program_, "s3_catmull_1_5x", &rc);
    k_s3_develop_ = cl_.clCreateKernel(program_, "s3_develop_hncs_hdr", &rc);
    k_s3_rcd_wb_lsc_ = cl_.clCreateKernel(program_, "s3_rcd_wb_lsc", &rc);
    k_s3_rcd_lpf_vh_ = cl_.clCreateKernel(program_, "s3_rcd_lpf_vh", &rc);
    k_s3_rcd_vh_disc_ = cl_.clCreateKernel(program_, "s3_rcd_vh_disc", &rc);
    k_s3_rcd_green_ = cl_.clCreateKernel(program_, "s3_rcd_green", &rc);
    k_s3_rcd_pq_raw_ = cl_.clCreateKernel(program_, "s3_rcd_pq_raw", &rc);
    k_s3_rcd_rb_diag_ = cl_.clCreateKernel(program_, "s3_rcd_rb_diag", &rc);
    k_s3_rcd_rb_g_ = cl_.clCreateKernel(program_, "s3_rcd_rb_g", &rc);
    k_s3_rcd_defringe_h_ = cl_.clCreateKernel(program_, "s3_rcd_defringe_h", &rc);
    k_s3_rcd_defringe_v_ = cl_.clCreateKernel(program_, "s3_rcd_defringe_v", &rc);
    k_s3_rcd_fcs_med_ = cl_.clCreateKernel(program_, "s3_rcd_fcs_med", &rc);
    k_s3_rcd_fcs_bilat_h_ = cl_.clCreateKernel(program_, "s3_rcd_fcs_bilat_h", &rc);
    k_s3_rcd_fcs_bilat_v_out_ = cl_.clCreateKernel(program_, "s3_rcd_fcs_bilat_v_out", &rc);
    if (!k_zero_ || !k_pack_ || !k_pack_u16_ || !k_down_ || !k_align_coarse_ || !k_align_fine_ || !k_npow_ ||
        !k_wiener_ || !k_unpack_ || !k_mfsr_tensor_ || !k_mfsr_splat_ || !k_mfsr_detail_ ||
        !k_s3_catmull_ || !k_s3_develop_ ||
        !k_s3_rcd_wb_lsc_ || !k_s3_rcd_lpf_vh_ || !k_s3_rcd_vh_disc_ || !k_s3_rcd_green_ ||
        !k_s3_rcd_pq_raw_ || !k_s3_rcd_rb_diag_ || !k_s3_rcd_rb_g_ ||
        !k_s3_rcd_defringe_h_ || !k_s3_rcd_defringe_v_ ||
        !k_s3_rcd_fcs_med_ || !k_s3_rcd_fcs_bilat_h_ || !k_s3_rcd_fcs_bilat_v_out_) {
        if (err) *err = "clCreateKernel failed for one or more HDR+/Stage-3 kernels";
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
                                 std::string* err,
                                 SpatialNeffMap* out_neff_map) {
    timings = {};
    if (frames.empty()) {
        if (err) *err = "merge_opencl called with empty frame list";
        return false;
    }
    if (frames.size() == 1) {
        merged_bayer = frames[0].bayer;
        out_n_eff = 1.0f;
        if (out_neff_map) {
            *out_neff_map = {1, 1, cfg.tile_size, cfg.tile_stride, 1, 1.0f, {1.0f}};
        }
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

    const size_t bayer_bytes = static_cast<size_t>(img_h) * img_w * sizeof(float);
    const size_t plane = static_cast<size_t>(hp) * wp;

    auto t_alloc0 = Clock::now();
    if (!ensure_buffers(n_frames, img_h, img_w, hp, wp, ny, nx, cfg.pyramid_levels, bayer_bytes, win2d, err)) {
        return false;
    }
    timings.alloc_ms = ms_since(t_alloc0);

    auto t_up0 = Clock::now();
    const bool do_prof = (cfg.enable_cl_profiling && cl_profiling_enabled_ &&
                          cl_.clGetEventProfilingInfo && cl_.clReleaseEvent);
    struct ClProfEntry { const char* name; cl_event ev; };
    std::vector<ClProfEntry> prof_events;
    if (do_prof) prof_events.reserve(128);
    auto prof_slot = [&](const char* name) -> cl_event* {
        if (!do_prof) return nullptr;
        prof_events.push_back({name, nullptr});
        return &prof_events.back().ev;
    };
    static const char* kAlignNames[4] = {"align_L0", "align_L1", "align_L2", "align_L3"};
    auto align_name = [&](int l) -> const char* {
        return (l >= 0 && l < 4) ? kAlignNames[l] : "align_LX";
    };

    // Zero acc & wsum directly on GPU (eliminates 48 MB CPU alloc & upload)
    auto gpu_zero = [&](cl_mem buf, size_t n_floats) {
        int cnt = static_cast<int>(n_floats);
        cl_.clSetKernelArg(k_zero_, 0, sizeof(cl_mem), &buf);
        cl_.clSetKernelArg(k_zero_, 1, sizeof(int), &cnt);
        size_t zgs = ((n_floats + 255) / 256) * 256;
        size_t zls = 256;
        cl_.clEnqueueNDRangeKernel(queue_, k_zero_, 1, nullptr, &zgs, &zls, 0, nullptr, prof_slot("zero"));
    };
    gpu_zero(d_acc_, 4 * plane);
    gpu_zero(d_wsum_, plane);

    auto upload_uma = [&](cl_mem buf, const void* src, size_t bytes, const char* tag) -> bool {
        if (cl_.clEnqueueMapBuffer && cl_.clEnqueueUnmapMemObject) {
            cl_int rc = CL_SUCCESS;
            void* mapped = cl_.clEnqueueMapBuffer(queue_, buf, CL_TRUE, CL_MAP_WRITE_INVALIDATE_REGION,
                                                  0, bytes, 0, nullptr, prof_slot(tag), &rc);
            if (rc == CL_SUCCESS && mapped) {
                std::memcpy(mapped, src, bytes);
                return cl_.clEnqueueUnmapMemObject(queue_, buf, mapped, 0, nullptr, prof_slot("unmap_w")) == CL_SUCCESS;
            }
        }
        return cl_.clEnqueueWriteBuffer(queue_, buf, CL_FALSE, 0, bytes, src, 0, nullptr, prof_slot("write_bayer")) == CL_SUCCESS;
    };

    auto run_pack_and_pyr = [&](const RawImage& img, cl_mem d_in, cl_mem d_out_base, int frame_slot,
                                std::vector<cl_mem>& pyr) -> bool {
        if (!upload_uma(d_in, img.bayer.data(), bayer_bytes, "map_write")) return false;
        cl_uint arg = 0;
        cl_.clSetKernelArg(k_pack_, arg++, sizeof(cl_mem), &d_in);
        cl_.clSetKernelArg(k_pack_, arg++, sizeof(cl_mem), &d_out_base);
        cl_.clSetKernelArg(k_pack_, arg++, sizeof(cl_mem), &pyr[0]);
        cl_.clSetKernelArg(k_pack_, arg++, sizeof(int), &img_h);
        cl_.clSetKernelArg(k_pack_, arg++, sizeof(int), &img_w);
        cl_.clSetKernelArg(k_pack_, arg++, sizeof(int), &h2);
        cl_.clSetKernelArg(k_pack_, arg++, sizeof(int), &w2);
        cl_.clSetKernelArg(k_pack_, arg++, sizeof(int), &hp);
        cl_.clSetKernelArg(k_pack_, arg++, sizeof(int), &wp);
        cl_.clSetKernelArg(k_pack_, arg++, sizeof(int), &cfa_id);
        cl_.clSetKernelArg(k_pack_, arg++, sizeof(int), &frame_slot);
        int dpc_flag = cfg.enable_dpc ? 1 : 0;
        cl_.clSetKernelArg(k_pack_, arg++, sizeof(int), &dpc_flag);
        size_t gs[2] = {static_cast<size_t>(wp), static_cast<size_t>(hp)};
        cl_int rc = cl_.clEnqueueNDRangeKernel(queue_, k_pack_, 2, nullptr, gs, nullptr, 0, nullptr, prof_slot("pack_4ch"));
        if (rc != CL_SUCCESS) return false;

        for (int l = 1; l < cfg.pyramid_levels; ++l) {
            arg = 0;
            cl_.clSetKernelArg(k_down_, arg++, sizeof(cl_mem), &pyr[l - 1]);
            cl_.clSetKernelArg(k_down_, arg++, sizeof(cl_mem), &pyr[l]);
            cl_.clSetKernelArg(k_down_, arg++, sizeof(int), &pyr_h_[l - 1]);
            cl_.clSetKernelArg(k_down_, arg++, sizeof(int), &pyr_w_[l - 1]);
            cl_.clSetKernelArg(k_down_, arg++, sizeof(int), &pyr_h_[l]);
            cl_.clSetKernelArg(k_down_, arg++, sizeof(int), &pyr_w_[l]);
            size_t dgs[2] = {static_cast<size_t>(pyr_w_[l]), static_cast<size_t>(pyr_h_[l])};
            rc = cl_.clEnqueueNDRangeKernel(queue_, k_down_, 2, nullptr, dgs, nullptr, 0, nullptr, prof_slot("downsample"));
            if (rc != CL_SUCCESS) return false;
        }
        return true;
    };

    // Pack ref frame into ping-pong slot 0 and build reference pyramid (flush immediately for async overlap)
    if (!run_pack_and_pyr(frames[0], d_bayer_in_[0], d_ref_4ch_, 0, ref_pyr_)) {
        if (err) *err = "Failed packing reference frame on OpenCL";
        return false;
    }
    if (cl_.clFlush) cl_.clFlush(queue_);
    timings.upload_ms = ms_since(t_up0);

    // Pack each alt frame using ping-pong UMA slots & run 64-thread work-group alignment (no mid-stream clFinish!)
    auto t_al0 = Clock::now();
    for (int k = 0; k < num_alts; ++k) {
        const cl_mem d_in = d_bayer_in_[(k + 1) & 1];
        if (!run_pack_and_pyr(frames[k + 1], d_in, d_alt_stack_, k, alt_pyr_)) {
            if (err) *err = "Failed packing alt frame on OpenCL";
            return false;
        }

        for (int l = cfg.pyramid_levels - 1; l >= 0; --l) {
            int scale = 1 << l;
            int t_lvl = std::max(8, T / scale);
            int rad = (l > 0) ? cfg.search_radius : 2;
            int is_coarsest = (l == cfg.pyramid_levels - 1) ? 1 : 0;
            cl_kernel ka = (t_lvl <= 16) ? k_align_coarse_ : k_align_fine_;
            cl_uint arg = 0;
            cl_.clSetKernelArg(ka, arg++, sizeof(cl_mem), &ref_pyr_[l]);
            cl_.clSetKernelArg(ka, arg++, sizeof(cl_mem), &alt_pyr_[l]);
            cl_.clSetKernelArg(ka, arg++, sizeof(cl_mem), &d_shifts_dy_);
            cl_.clSetKernelArg(ka, arg++, sizeof(cl_mem), &d_shifts_dx_);
            cl_.clSetKernelArg(ka, arg++, sizeof(cl_mem), &d_shifts_sub_dy_);
            cl_.clSetKernelArg(ka, arg++, sizeof(cl_mem), &d_shifts_sub_dx_);
            cl_.clSetKernelArg(ka, arg++, sizeof(int), &pyr_h_[l]);
            cl_.clSetKernelArg(ka, arg++, sizeof(int), &pyr_w_[l]);
            cl_.clSetKernelArg(ka, arg++, sizeof(int), &ny);
            cl_.clSetKernelArg(ka, arg++, sizeof(int), &nx);
            cl_.clSetKernelArg(ka, arg++, sizeof(int), &T);
            cl_.clSetKernelArg(ka, arg++, sizeof(int), &S);
            cl_.clSetKernelArg(ka, arg++, sizeof(int), &scale);
            cl_.clSetKernelArg(ka, arg++, sizeof(int), &t_lvl);
            cl_.clSetKernelArg(ka, arg++, sizeof(int), &rad);
            cl_.clSetKernelArg(ka, arg++, sizeof(int), &is_coarsest);
            cl_.clSetKernelArg(ka, arg++, sizeof(int), &k);
            size_t ls[2] = {64, 1};
            size_t gs[2] = {static_cast<size_t>(nx) * 64, static_cast<size_t>(ny)};
            cl_int rc = cl_.clEnqueueNDRangeKernel(queue_, ka, 2, nullptr, gs, ls, 0, nullptr, prof_slot(align_name(l)));
            if (rc != CL_SUCCESS) {
                if (err) *err = "align_pyramid kernel failed (rc=" + std::to_string(rc) + ")";
                return false;
            }
        }
        if (cl_.clFlush) cl_.clFlush(queue_);
    }
    timings.align_ms = ms_since(t_al0);

    // Pre-pass: compute per-tile Wiener noise power
    auto t_w0 = Clock::now();
    {
        cl_uint arg = 0;
        cl_.clSetKernelArg(k_npow_, arg++, sizeof(cl_mem), &d_ref_4ch_);
        cl_.clSetKernelArg(k_npow_, arg++, sizeof(cl_mem), &d_noise_pow_);
        cl_.clSetKernelArg(k_npow_, arg++, sizeof(int), &hp);
        cl_.clSetKernelArg(k_npow_, arg++, sizeof(int), &wp);
        cl_.clSetKernelArg(k_npow_, arg++, sizeof(int), &ny);
        cl_.clSetKernelArg(k_npow_, arg++, sizeof(int), &nx);
        cl_.clSetKernelArg(k_npow_, arg++, sizeof(int), &S);
        cl_.clSetKernelArg(k_npow_, arg++, sizeof(float), &a_avg);
        cl_.clSetKernelArg(k_npow_, arg++, sizeof(float), &b_avg);
        cl_.clSetKernelArg(k_npow_, arg++, sizeof(float), &cfg.wiener_c);
        cl_.clSetKernelArg(k_npow_, arg++, sizeof(float), &win_energy);
        size_t ls[2] = {64, 1};
        size_t gs[2] = {static_cast<size_t>(nx) * 64, static_cast<size_t>(ny)};
        cl_int rc = cl_.clEnqueueNDRangeKernel(queue_, k_npow_, 2, nullptr, gs, ls, 0, nullptr, prof_slot("noise_pow"));
        if (rc != CL_SUCCESS) {
            if (err) *err = "compute_tile_noise_pow failed (rc=" + std::to_string(rc) + ")";
            return false;
        }
    }

    // 4-phase lock-free 128-thread parallel 32x32 2D FFT Wiener merge (1 WG per (tile, ch))
    for (int py = 0; py < 2; ++py) {
        for (int px = 0; px < 2; ++px) {
            int ny_p = (ny - py + 1) / 2;
            int nx_p = (nx - px + 1) / 2;
            if (ny_p <= 0 || nx_p <= 0) continue;

            cl_uint arg = 0;
            cl_.clSetKernelArg(k_wiener_, arg++, sizeof(cl_mem), &d_ref_4ch_);
            cl_.clSetKernelArg(k_wiener_, arg++, sizeof(cl_mem), &d_alt_stack_);
            cl_.clSetKernelArg(k_wiener_, arg++, sizeof(cl_mem), &d_shifts_dy_);
            cl_.clSetKernelArg(k_wiener_, arg++, sizeof(cl_mem), &d_shifts_dx_);
            cl_.clSetKernelArg(k_wiener_, arg++, sizeof(cl_mem), &d_shifts_sub_dy_);
            cl_.clSetKernelArg(k_wiener_, arg++, sizeof(cl_mem), &d_shifts_sub_dx_);
            cl_.clSetKernelArg(k_wiener_, arg++, sizeof(cl_mem), &d_noise_pow_);
            cl_.clSetKernelArg(k_wiener_, arg++, sizeof(cl_mem), &d_win_);
            cl_.clSetKernelArg(k_wiener_, arg++, sizeof(cl_mem), &d_acc_);
            cl_.clSetKernelArg(k_wiener_, arg++, sizeof(cl_mem), &d_wsum_);
            cl_.clSetKernelArg(k_wiener_, arg++, sizeof(cl_mem), &d_ch_neff_);
            cl_.clSetKernelArg(k_wiener_, arg++, sizeof(int), &n_frames);
            cl_.clSetKernelArg(k_wiener_, arg++, sizeof(int), &hp);
            cl_.clSetKernelArg(k_wiener_, arg++, sizeof(int), &wp);
            cl_.clSetKernelArg(k_wiener_, arg++, sizeof(int), &ny);
            cl_.clSetKernelArg(k_wiener_, arg++, sizeof(int), &nx);
            cl_.clSetKernelArg(k_wiener_, arg++, sizeof(int), &py);
            cl_.clSetKernelArg(k_wiener_, arg++, sizeof(int), &px);
            cl_.clSetKernelArg(k_wiener_, arg++, sizeof(int), &S);
            cl_.clSetKernelArg(k_wiener_, arg++, sizeof(int), &cfg.max_shift);
            float subpx_scale = cfg.enable_subpixel_mfsr ? 1.0f : 0.0f;
            cl_.clSetKernelArg(k_wiener_, arg++, sizeof(float), &subpx_scale);

            constexpr int kChunks = 8;
            for (int ch_i = 0; ch_i < kChunks; ++ch_i) {
                int gy0 = (ny_p * ch_i) / kChunks;
                int gy1 = (ny_p * (ch_i + 1)) / kChunks;
                int chunk_ny = gy1 - gy0;
                if (chunk_ny <= 0) continue;
                cl_.clSetKernelArg(k_wiener_, arg, sizeof(int), &gy0);
                size_t ls[3] = {16, 8, 1};
                size_t gs[3] = {static_cast<size_t>(nx_p) * 16, static_cast<size_t>(chunk_ny) * 8, 2};
                cl_int rc = cl_.clEnqueueNDRangeKernel(queue_, k_wiener_, 3, nullptr, gs, ls, 0, nullptr, prof_slot("wiener_32x32"));
                if (rc != CL_SUCCESS) {
                    if (err) *err = "wiener_merge_32x32_fast failed (rc=" + std::to_string(rc) + ")";
                    return false;
                }
                if (cl_.clFlush) cl_.clFlush(queue_);
            }
        }
    }

    // Normalize & unpack back to Bayer
    cl_uint arg = 0;
    cl_.clSetKernelArg(k_unpack_, arg++, sizeof(cl_mem), &d_acc_);
    cl_.clSetKernelArg(k_unpack_, arg++, sizeof(cl_mem), &d_wsum_);
    cl_.clSetKernelArg(k_unpack_, arg++, sizeof(cl_mem), &d_ref_4ch_);
    cl_.clSetKernelArg(k_unpack_, arg++, sizeof(cl_mem), &d_bayer_in_[0]);
    cl_.clSetKernelArg(k_unpack_, arg++, sizeof(int), &img_h);
    cl_.clSetKernelArg(k_unpack_, arg++, sizeof(int), &img_w);
    cl_.clSetKernelArg(k_unpack_, arg++, sizeof(int), &h2);
    cl_.clSetKernelArg(k_unpack_, arg++, sizeof(int), &w2);
    cl_.clSetKernelArg(k_unpack_, arg++, sizeof(int), &hp);
    cl_.clSetKernelArg(k_unpack_, arg++, sizeof(int), &wp);
    cl_.clSetKernelArg(k_unpack_, arg++, sizeof(int), &cfa_id);
    size_t ugs[2] = {static_cast<size_t>(w2), static_cast<size_t>(h2)};
    cl_int rc = cl_.clEnqueueNDRangeKernel(queue_, k_unpack_, 2, nullptr, ugs, nullptr, 0, nullptr, prof_slot("unpack_bayer"));
    if (rc != CL_SUCCESS) {
        if (err) *err = "normalize_and_unpack_bayer failed (rc=" + std::to_string(rc) + ")";
        return false;
    }
    if (cl_.clFlush) cl_.clFlush(queue_);
    timings.wiener_ms = ms_since(t_w0);

    auto t_dl0 = Clock::now();
    merged_bayer.resize(static_cast<size_t>(img_h) * img_w);
    if (cl_.clEnqueueMapBuffer && cl_.clEnqueueUnmapMemObject) {
        cl_int mrc = CL_SUCCESS;
        void* mb = cl_.clEnqueueMapBuffer(queue_, d_bayer_in_[0], CL_TRUE, CL_MAP_READ,
                                          0, bayer_bytes, 0, nullptr, prof_slot("map_read"), &mrc);
        if (mrc == CL_SUCCESS && mb) {
            std::memcpy(merged_bayer.data(), mb, bayer_bytes);
            cl_.clEnqueueUnmapMemObject(queue_, d_bayer_in_[0], mb, 0, nullptr, prof_slot("unmap_r"));
        } else {
            cl_.clEnqueueReadBuffer(queue_, d_bayer_in_[0], CL_TRUE, 0, bayer_bytes, merged_bayer.data(), 0, nullptr, prof_slot("read_bayer"));
        }
    } else {
        cl_.clEnqueueReadBuffer(queue_, d_bayer_in_[0], CL_TRUE, 0, bayer_bytes, merged_bayer.data(), 0, nullptr, prof_slot("read_bayer"));
    }

    const size_t neff_cnt = static_cast<size_t>(ny) * nx * 4;
    const size_t neff_bytes = neff_cnt * sizeof(float);
    if (cl_.clEnqueueMapBuffer && cl_.clEnqueueUnmapMemObject) {
        cl_int mrc = CL_SUCCESS;
        void* mn = cl_.clEnqueueMapBuffer(queue_, d_ch_neff_, CL_TRUE, CL_MAP_READ,
                                          0, neff_bytes, 0, nullptr, prof_slot("map_neff"), &mrc);
        if (mrc == CL_SUCCESS && mn) {
            const float* ch_ptr = static_cast<const float*>(mn);
            double sum_az = 0.0;
            for (size_t i = 0; i < neff_cnt; ++i) sum_az += ch_ptr[i];
            out_n_eff = static_cast<float>(1.0 + sum_az / std::max<size_t>(1, neff_cnt));
            if (out_neff_map) {
                build_smoothed_neff_map(ch_ptr, ny, nx, T, S, n_frames, *out_neff_map);
            }
            cl_.clEnqueueUnmapMemObject(queue_, d_ch_neff_, mn, 0, nullptr, prof_slot("unmap_n"));
        } else {
            std::vector<float> ch_neff(neff_cnt);
            cl_.clEnqueueReadBuffer(queue_, d_ch_neff_, CL_TRUE, 0, neff_bytes, ch_neff.data(), 0, nullptr, prof_slot("read_neff"));
            double sum_az = 0.0;
            for (float v : ch_neff) sum_az += v;
            out_n_eff = static_cast<float>(1.0 + sum_az / std::max<size_t>(1, neff_cnt));
            if (out_neff_map) {
                build_smoothed_neff_map(ch_neff.data(), ny, nx, T, S, n_frames, *out_neff_map);
            }
        }
    } else {
        std::vector<float> ch_neff(neff_cnt);
        cl_.clEnqueueReadBuffer(queue_, d_ch_neff_, CL_TRUE, 0, neff_bytes, ch_neff.data(), 0, nullptr, prof_slot("read_neff"));
        double sum_az = 0.0;
        for (float v : ch_neff) sum_az += v;
        out_n_eff = static_cast<float>(1.0 + sum_az / std::max<size_t>(1, neff_cnt));
        if (out_neff_map) {
            build_smoothed_neff_map(ch_neff.data(), ny, nx, T, S, n_frames, *out_neff_map);
        }
    }
    timings.download_ms = ms_since(t_dl0);

    if (do_prof && !prof_events.empty()) {
        cl_.clFinish(queue_);
        struct Agg { const char* name; int calls; double ms; };
        std::vector<Agg> aggs;
        double gpu_total = 0.0;
        for (auto& e : prof_events) {
            if (!e.ev) continue;
            cl_ulong t0 = 0, t1 = 0;
            if (cl_.clGetEventProfilingInfo(e.ev, CL_PROFILING_COMMAND_START, sizeof(t0), &t0, nullptr) == CL_SUCCESS &&
                cl_.clGetEventProfilingInfo(e.ev, CL_PROFILING_COMMAND_END, sizeof(t1), &t1, nullptr) == CL_SUCCESS &&
                t1 >= t0) {
                double ms = static_cast<double>(t1 - t0) * 1e-6;
                gpu_total += ms;
                bool found = false;
                for (auto& a : aggs) {
                    if (std::strcmp(a.name, e.name) == 0) {
                        a.calls++;
                        a.ms += ms;
                        found = true;
                        break;
                    }
                }
                if (!found) aggs.push_back({e.name, 1, ms});
            }
            cl_.clReleaseEvent(e.ev);
        }
        std::printf("[CL_PROFILE] GPU total=%.2f ms (wall alloc=%.2f upload=%.2f align=%.2f wiener=%.2f dl=%.2f total=%.2f)\n",
                    gpu_total, timings.alloc_ms, timings.upload_ms, timings.align_ms,
                    timings.wiener_ms, timings.download_ms, ms_since(t_total0));
        std::printf("[CL_PROFILE] %-14s %5s %9s %9s %7s\n", "kernel/op", "calls", "gpu_ms", "avg_ms", "pct");
        for (const auto& a : aggs) {
            double pct = (gpu_total > 1e-6) ? (100.0 * a.ms / gpu_total) : 0.0;
            std::printf("[CL_PROFILE] %-14s %5d %9.2f %9.3f %6.1f%%\n",
                        a.name, a.calls, a.ms, a.ms / std::max(1, a.calls), pct);
        }
    }

    timings.total_ms = ms_since(t_total0);
    return true;
}

bool HdrPlusMerger::merge_opencl_u16(const RawU16FrameDesc* frames,
                                     int n_frames,
                                     const HdrPlusConfig& cfg,
                                     std::vector<float>& merged_bayer,
                                     float& out_n_eff,
                                     MergeTimings& timings,
                                     std::string* err,
                                     Mfsr15xDetailOutput* out_mfsr,
                                     SpatialNeffMap* out_neff_map) {
    timings = {};
    if (!frames || n_frames <= 0) {
        if (err) *err = "merge_opencl_u16 called with empty frame list";
        return false;
    }
    const int img_w = frames[0].width;
    const int img_h = frames[0].height;
    if (img_w <= 0 || img_h <= 0 || (img_w & 1) || (img_h & 1)) {
        if (err) *err = "merge_opencl_u16 dimensions must be positive and even";
        return false;
    }
    for (int i = 0; i < n_frames; ++i) {
        if (!frames[i].data || frames[i].width != img_w || frames[i].height != img_h ||
            frames[i].row_stride_bytes < img_w * 2 || (frames[i].row_stride_bytes & 1)) {
            if (err) *err = "merge_opencl_u16 invalid frame descriptor at index " + std::to_string(i);
            return false;
        }
    }

    if (n_frames == 1) {
        const auto& f = frames[0];
        const int stride_u16 = f.row_stride_bytes / 2;
        const float bl_mean = 0.25f * (f.black_level[0] + f.black_level[1] +
                                       f.black_level[2] + f.black_level[3]);
        const float inv_denom = 1.0f / std::max(1.0f, f.white_level - bl_mean);
        merged_bayer.resize(static_cast<size_t>(img_h) * img_w);
        for (int y = 0; y < img_h; ++y) {
            const float bl_e = f.black_level[(y & 1) * 2 + 0];
            const float bl_o = f.black_level[(y & 1) * 2 + 1];
            const uint16_t* srow = f.data + static_cast<size_t>(y) * stride_u16;
            float* drow = merged_bayer.data() + static_cast<size_t>(y) * img_w;
            for (int x = 0; x < img_w; x += 2) {
                drow[x] = std::min(1.0f, std::max(0.0f, (static_cast<float>(srow[x]) - bl_e) * inv_denom));
                drow[x + 1] = std::min(1.0f, std::max(0.0f, (static_cast<float>(srow[x + 1]) - bl_o) * inv_denom));
            }
        }
        out_n_eff = 1.0f;
        if (out_neff_map) {
            *out_neff_map = {1, 1, cfg.tile_size, cfg.tile_stride, 1, 1.0f, {1.0f}};
        }
        return true;
    }

    if (!cl_ready_) {
        auto ti = Clock::now();
        if (!init_opencl(nullptr, err)) return false;
        timings.cl_init_ms = ms_since(ti);
    }

    const auto t_total0 = Clock::now();
    const int num_alts = n_frames - 1;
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
    const int cfa_id = frames[0].cfa_id & 3;

    const float a_avg = (frames[0].noise_profile[0] + frames[0].noise_profile[2] +
                         frames[0].noise_profile[4]) / 3.0f;
    const float b_avg = (frames[0].noise_profile[1] + frames[0].noise_profile[3] +
                         frames[0].noise_profile[5]) / 3.0f;

    float win_energy = 0.0f;
    std::vector<float> win2d = build_raised_cosine_win2d(T, win_energy);

    const size_t bayer_f32_bytes = static_cast<size_t>(img_h) * img_w * sizeof(float);
    size_t max_u16_bytes = 0;
    for (int i = 0; i < n_frames; ++i) {
        size_t fb = static_cast<size_t>(img_h) * static_cast<size_t>(frames[i].row_stride_bytes);
        if (fb > max_u16_bytes) max_u16_bytes = fb;
    }
    const size_t plane = static_cast<size_t>(hp) * wp;

    auto t_alloc0 = Clock::now();
    if (!ensure_buffers(n_frames, img_h, img_w, hp, wp, ny, nx, cfg.pyramid_levels,
                        std::max(bayer_f32_bytes, max_u16_bytes), win2d, err)) {
        return false;
    }
    timings.alloc_ms = ms_since(t_alloc0);

    auto t_up0 = Clock::now();
    auto gpu_zero = [&](cl_mem buf, size_t n_floats) {
        int cnt = static_cast<int>(n_floats);
        cl_.clSetKernelArg(k_zero_, 0, sizeof(cl_mem), &buf);
        cl_.clSetKernelArg(k_zero_, 1, sizeof(int), &cnt);
        size_t zgs = ((n_floats + 255) / 256) * 256;
        size_t zls = 256;
        cl_.clEnqueueNDRangeKernel(queue_, k_zero_, 1, nullptr, &zgs, &zls, 0, nullptr, nullptr);
    };
    gpu_zero(d_acc_, 4 * plane);
    gpu_zero(d_wsum_, plane);

    auto upload_uma_u16 = [&](cl_mem buf, const void* src, size_t bytes) -> bool {
        if (cl_.clEnqueueMapBuffer && cl_.clEnqueueUnmapMemObject) {
            cl_int mrc = CL_SUCCESS;
            void* mapped = cl_.clEnqueueMapBuffer(queue_, buf, CL_TRUE, CL_MAP_WRITE_INVALIDATE_REGION,
                                                  0, bytes, 0, nullptr, nullptr, &mrc);
            if (mrc == CL_SUCCESS && mapped) {
                std::memcpy(mapped, src, bytes);
                return cl_.clEnqueueUnmapMemObject(queue_, buf, mapped, 0, nullptr, nullptr) == CL_SUCCESS;
            }
        }
        return cl_.clEnqueueWriteBuffer(queue_, buf, CL_FALSE, 0, bytes, src, 0, nullptr, nullptr) == CL_SUCCESS;
    };

    auto run_pack_u16_and_pyr = [&](const RawU16FrameDesc& f, cl_mem d_in, cl_mem d_out_base, int frame_slot,
                                    std::vector<cl_mem>& pyr) -> bool {
        const size_t upload_bytes = static_cast<size_t>(img_h) * static_cast<size_t>(f.row_stride_bytes);
        if (!upload_uma_u16(d_in, f.data, upload_bytes)) return false;
        const int stride_u16 = f.row_stride_bytes / 2;
        const float bl_mean = 0.25f * (f.black_level[0] + f.black_level[1] +
                                       f.black_level[2] + f.black_level[3]);
        const float inv_denom = 1.0f / std::max(1.0f, f.white_level - bl_mean);
        cl_uint arg = 0;
        cl_.clSetKernelArg(k_pack_u16_, arg++, sizeof(cl_mem), &d_in);
        cl_.clSetKernelArg(k_pack_u16_, arg++, sizeof(cl_mem), &d_out_base);
        cl_.clSetKernelArg(k_pack_u16_, arg++, sizeof(cl_mem), &pyr[0]);
        cl_.clSetKernelArg(k_pack_u16_, arg++, sizeof(int), &img_h);
        cl_.clSetKernelArg(k_pack_u16_, arg++, sizeof(int), &img_w);
        cl_.clSetKernelArg(k_pack_u16_, arg++, sizeof(int), &stride_u16);
        cl_.clSetKernelArg(k_pack_u16_, arg++, sizeof(int), &h2);
        cl_.clSetKernelArg(k_pack_u16_, arg++, sizeof(int), &w2);
        cl_.clSetKernelArg(k_pack_u16_, arg++, sizeof(int), &hp);
        cl_.clSetKernelArg(k_pack_u16_, arg++, sizeof(int), &wp);
        cl_.clSetKernelArg(k_pack_u16_, arg++, sizeof(int), &cfa_id);
        cl_.clSetKernelArg(k_pack_u16_, arg++, sizeof(int), &frame_slot);
        cl_.clSetKernelArg(k_pack_u16_, arg++, sizeof(float), &f.black_level[0]);
        cl_.clSetKernelArg(k_pack_u16_, arg++, sizeof(float), &f.black_level[1]);
        cl_.clSetKernelArg(k_pack_u16_, arg++, sizeof(float), &f.black_level[2]);
        cl_.clSetKernelArg(k_pack_u16_, arg++, sizeof(float), &f.black_level[3]);
        cl_.clSetKernelArg(k_pack_u16_, arg++, sizeof(float), &inv_denom);
        int dpc_flag = cfg.enable_dpc ? 1 : 0;
        cl_.clSetKernelArg(k_pack_u16_, arg++, sizeof(int), &dpc_flag);
        size_t gs[2] = {static_cast<size_t>(wp), static_cast<size_t>(hp)};
        cl_int rc = cl_.clEnqueueNDRangeKernel(queue_, k_pack_u16_, 2, nullptr, gs, nullptr, 0, nullptr, nullptr);
        if (rc != CL_SUCCESS) return false;

        for (int l = 1; l < cfg.pyramid_levels; ++l) {
            arg = 0;
            cl_.clSetKernelArg(k_down_, arg++, sizeof(cl_mem), &pyr[l - 1]);
            cl_.clSetKernelArg(k_down_, arg++, sizeof(cl_mem), &pyr[l]);
            cl_.clSetKernelArg(k_down_, arg++, sizeof(int), &pyr_h_[l - 1]);
            cl_.clSetKernelArg(k_down_, arg++, sizeof(int), &pyr_w_[l - 1]);
            cl_.clSetKernelArg(k_down_, arg++, sizeof(int), &pyr_h_[l]);
            cl_.clSetKernelArg(k_down_, arg++, sizeof(int), &pyr_w_[l]);
            size_t dgs[2] = {static_cast<size_t>(pyr_w_[l]), static_cast<size_t>(pyr_h_[l])};
            rc = cl_.clEnqueueNDRangeKernel(queue_, k_down_, 2, nullptr, dgs, nullptr, 0, nullptr, nullptr);
            if (rc != CL_SUCCESS) return false;
        }
        return true;
    };

    if (!run_pack_u16_and_pyr(frames[0], d_bayer_in_[0], d_ref_4ch_, 0, ref_pyr_)) {
        if (err) *err = "Failed packing reference u16 frame on OpenCL";
        return false;
    }
    if (cl_.clFlush) cl_.clFlush(queue_);
    timings.upload_ms = ms_since(t_up0);

    auto t_al0 = Clock::now();
    for (int k = 0; k < num_alts; ++k) {
        const cl_mem d_in = d_bayer_in_[(k + 1) & 1];
        if (!run_pack_u16_and_pyr(frames[k + 1], d_in, d_alt_stack_, k, alt_pyr_)) {
            if (err) *err = "Failed packing alt u16 frame on OpenCL";
            return false;
        }
        for (int l = cfg.pyramid_levels - 1; l >= 0; --l) {
            int scale = 1 << l;
            int t_lvl = std::max(8, T / scale);
            int rad = (l > 0) ? cfg.search_radius : 2;
            int is_coarsest = (l == cfg.pyramid_levels - 1) ? 1 : 0;
            cl_kernel ka = (t_lvl <= 16) ? k_align_coarse_ : k_align_fine_;
            cl_uint arg = 0;
            cl_.clSetKernelArg(ka, arg++, sizeof(cl_mem), &ref_pyr_[l]);
            cl_.clSetKernelArg(ka, arg++, sizeof(cl_mem), &alt_pyr_[l]);
            cl_.clSetKernelArg(ka, arg++, sizeof(cl_mem), &d_shifts_dy_);
            cl_.clSetKernelArg(ka, arg++, sizeof(cl_mem), &d_shifts_dx_);
            cl_.clSetKernelArg(ka, arg++, sizeof(cl_mem), &d_shifts_sub_dy_);
            cl_.clSetKernelArg(ka, arg++, sizeof(cl_mem), &d_shifts_sub_dx_);
            cl_.clSetKernelArg(ka, arg++, sizeof(int), &pyr_h_[l]);
            cl_.clSetKernelArg(ka, arg++, sizeof(int), &pyr_w_[l]);
            cl_.clSetKernelArg(ka, arg++, sizeof(int), &ny);
            cl_.clSetKernelArg(ka, arg++, sizeof(int), &nx);
            cl_.clSetKernelArg(ka, arg++, sizeof(int), &T);
            cl_.clSetKernelArg(ka, arg++, sizeof(int), &S);
            cl_.clSetKernelArg(ka, arg++, sizeof(int), &scale);
            cl_.clSetKernelArg(ka, arg++, sizeof(int), &t_lvl);
            cl_.clSetKernelArg(ka, arg++, sizeof(int), &rad);
            cl_.clSetKernelArg(ka, arg++, sizeof(int), &is_coarsest);
            cl_.clSetKernelArg(ka, arg++, sizeof(int), &k);
            size_t ls[2] = {64, 1};
            size_t gs[2] = {static_cast<size_t>(nx) * 64, static_cast<size_t>(ny)};
            cl_int rc = cl_.clEnqueueNDRangeKernel(queue_, ka, 2, nullptr, gs, ls, 0, nullptr, nullptr);
            if (rc != CL_SUCCESS) {
                if (err) *err = "align_pyramid kernel failed (rc=" + std::to_string(rc) + ")";
                return false;
            }
        }
        if (cl_.clFlush) cl_.clFlush(queue_);
    }
    timings.align_ms = ms_since(t_al0);

    auto t_w0 = Clock::now();
    {
        cl_uint arg = 0;
        cl_.clSetKernelArg(k_npow_, arg++, sizeof(cl_mem), &d_ref_4ch_);
        cl_.clSetKernelArg(k_npow_, arg++, sizeof(cl_mem), &d_noise_pow_);
        cl_.clSetKernelArg(k_npow_, arg++, sizeof(int), &hp);
        cl_.clSetKernelArg(k_npow_, arg++, sizeof(int), &wp);
        cl_.clSetKernelArg(k_npow_, arg++, sizeof(int), &ny);
        cl_.clSetKernelArg(k_npow_, arg++, sizeof(int), &nx);
        cl_.clSetKernelArg(k_npow_, arg++, sizeof(int), &S);
        cl_.clSetKernelArg(k_npow_, arg++, sizeof(float), &a_avg);
        cl_.clSetKernelArg(k_npow_, arg++, sizeof(float), &b_avg);
        cl_.clSetKernelArg(k_npow_, arg++, sizeof(float), &cfg.wiener_c);
        cl_.clSetKernelArg(k_npow_, arg++, sizeof(float), &win_energy);
        size_t ls[2] = {64, 1};
        size_t gs[2] = {static_cast<size_t>(nx) * 64, static_cast<size_t>(ny)};
        cl_int rc = cl_.clEnqueueNDRangeKernel(queue_, k_npow_, 2, nullptr, gs, ls, 0, nullptr, nullptr);
        if (rc != CL_SUCCESS) {
            if (err) *err = "compute_tile_noise_pow failed (rc=" + std::to_string(rc) + ")";
            return false;
        }
    }

    for (int py = 0; py < 2; ++py) {
        for (int px = 0; px < 2; ++px) {
            int ny_p = (ny - py + 1) / 2;
            int nx_p = (nx - px + 1) / 2;
            if (ny_p <= 0 || nx_p <= 0) continue;

            cl_uint arg = 0;
            cl_.clSetKernelArg(k_wiener_, arg++, sizeof(cl_mem), &d_ref_4ch_);
            cl_.clSetKernelArg(k_wiener_, arg++, sizeof(cl_mem), &d_alt_stack_);
            cl_.clSetKernelArg(k_wiener_, arg++, sizeof(cl_mem), &d_shifts_dy_);
            cl_.clSetKernelArg(k_wiener_, arg++, sizeof(cl_mem), &d_shifts_dx_);
            cl_.clSetKernelArg(k_wiener_, arg++, sizeof(cl_mem), &d_shifts_sub_dy_);
            cl_.clSetKernelArg(k_wiener_, arg++, sizeof(cl_mem), &d_shifts_sub_dx_);
            cl_.clSetKernelArg(k_wiener_, arg++, sizeof(cl_mem), &d_noise_pow_);
            cl_.clSetKernelArg(k_wiener_, arg++, sizeof(cl_mem), &d_win_);
            cl_.clSetKernelArg(k_wiener_, arg++, sizeof(cl_mem), &d_acc_);
            cl_.clSetKernelArg(k_wiener_, arg++, sizeof(cl_mem), &d_wsum_);
            cl_.clSetKernelArg(k_wiener_, arg++, sizeof(cl_mem), &d_ch_neff_);
            cl_.clSetKernelArg(k_wiener_, arg++, sizeof(int), &n_frames);
            cl_.clSetKernelArg(k_wiener_, arg++, sizeof(int), &hp);
            cl_.clSetKernelArg(k_wiener_, arg++, sizeof(int), &wp);
            cl_.clSetKernelArg(k_wiener_, arg++, sizeof(int), &ny);
            cl_.clSetKernelArg(k_wiener_, arg++, sizeof(int), &nx);
            cl_.clSetKernelArg(k_wiener_, arg++, sizeof(int), &py);
            cl_.clSetKernelArg(k_wiener_, arg++, sizeof(int), &px);
            cl_.clSetKernelArg(k_wiener_, arg++, sizeof(int), &S);
            cl_.clSetKernelArg(k_wiener_, arg++, sizeof(int), &cfg.max_shift);
            float subpx_scale = cfg.enable_subpixel_mfsr ? 1.0f : 0.0f;
            cl_.clSetKernelArg(k_wiener_, arg++, sizeof(float), &subpx_scale);

            constexpr int kChunks = 8;
            for (int ch_i = 0; ch_i < kChunks; ++ch_i) {
                int gy0 = (ny_p * ch_i) / kChunks;
                int gy1 = (ny_p * (ch_i + 1)) / kChunks;
                int chunk_ny = gy1 - gy0;
                if (chunk_ny <= 0) continue;
                cl_.clSetKernelArg(k_wiener_, arg, sizeof(int), &gy0);
                size_t ls[3] = {16, 8, 1};
                size_t gs[3] = {static_cast<size_t>(nx_p) * 16, static_cast<size_t>(chunk_ny) * 8, 2};
                cl_int rc = cl_.clEnqueueNDRangeKernel(queue_, k_wiener_, 3, nullptr, gs, ls, 0, nullptr, nullptr);
                if (rc != CL_SUCCESS) {
                    if (err) *err = "wiener_merge_32x32_fast failed (rc=" + std::to_string(rc) + ")";
                    return false;
                }
                if (cl_.clFlush) cl_.clFlush(queue_);
            }
        }
    }

    cl_uint arg = 0;
    cl_.clSetKernelArg(k_unpack_, arg++, sizeof(cl_mem), &d_acc_);
    cl_.clSetKernelArg(k_unpack_, arg++, sizeof(cl_mem), &d_wsum_);
    cl_.clSetKernelArg(k_unpack_, arg++, sizeof(cl_mem), &d_ref_4ch_);
    cl_.clSetKernelArg(k_unpack_, arg++, sizeof(cl_mem), &d_bayer_in_[0]);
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
        return false;
    }
    if (cl_.clFlush) cl_.clFlush(queue_);
    timings.wiener_ms = ms_since(t_w0);

    auto t_dl0 = Clock::now();
    merged_bayer.resize(static_cast<size_t>(img_h) * img_w);
    if (cl_.clEnqueueMapBuffer && cl_.clEnqueueUnmapMemObject) {
        cl_int mrc = CL_SUCCESS;
        void* mb = cl_.clEnqueueMapBuffer(queue_, d_bayer_in_[0], CL_TRUE, CL_MAP_READ,
                                          0, bayer_f32_bytes, 0, nullptr, nullptr, &mrc);
        if (mrc == CL_SUCCESS && mb) {
            std::memcpy(merged_bayer.data(), mb, bayer_f32_bytes);
            cl_.clEnqueueUnmapMemObject(queue_, d_bayer_in_[0], mb, 0, nullptr, nullptr);
        } else {
            cl_.clEnqueueReadBuffer(queue_, d_bayer_in_[0], CL_TRUE, 0, bayer_f32_bytes, merged_bayer.data(), 0, nullptr, nullptr);
        }
    } else {
        cl_.clEnqueueReadBuffer(queue_, d_bayer_in_[0], CL_TRUE, 0, bayer_f32_bytes, merged_bayer.data(), 0, nullptr, nullptr);
    }

    const size_t neff_cnt_u16 = static_cast<size_t>(ny) * nx * 4;
    const size_t neff_bytes_u16 = neff_cnt_u16 * sizeof(float);
    if (cl_.clEnqueueMapBuffer && cl_.clEnqueueUnmapMemObject) {
        cl_int mrc = CL_SUCCESS;
        void* mn = cl_.clEnqueueMapBuffer(queue_, d_ch_neff_, CL_TRUE, CL_MAP_READ,
                                          0, neff_bytes_u16, 0, nullptr, nullptr, &mrc);
        if (mrc == CL_SUCCESS && mn) {
            const float* ch_ptr = static_cast<const float*>(mn);
            double sum_az = 0.0;
            for (size_t i = 0; i < neff_cnt_u16; ++i) sum_az += ch_ptr[i];
            out_n_eff = static_cast<float>(1.0 + sum_az / std::max<size_t>(1, neff_cnt_u16));
            if (out_neff_map) {
                build_smoothed_neff_map(ch_ptr, ny, nx, T, S, n_frames, *out_neff_map);
            }
            cl_.clEnqueueUnmapMemObject(queue_, d_ch_neff_, mn, 0, nullptr, nullptr);
        } else {
            std::vector<float> ch_neff(neff_cnt_u16);
            cl_.clEnqueueReadBuffer(queue_, d_ch_neff_, CL_TRUE, 0, neff_bytes_u16, ch_neff.data(), 0, nullptr, nullptr);
            double sum_az = 0.0;
            for (float v : ch_neff) sum_az += v;
            out_n_eff = static_cast<float>(1.0 + sum_az / std::max<size_t>(1, neff_cnt_u16));
            if (out_neff_map) {
                build_smoothed_neff_map(ch_neff.data(), ny, nx, T, S, n_frames, *out_neff_map);
            }
        }
    } else {
        std::vector<float> ch_neff(neff_cnt_u16);
        cl_.clEnqueueReadBuffer(queue_, d_ch_neff_, CL_TRUE, 0, neff_bytes_u16, ch_neff.data(), 0, nullptr, nullptr);
        double sum_az = 0.0;
        for (float v : ch_neff) sum_az += v;
        out_n_eff = static_cast<float>(1.0 + sum_az / std::max<size_t>(1, neff_cnt_u16));
        if (out_neff_map) {
            build_smoothed_neff_map(ch_neff.data(), ny, nx, T, S, n_frames, *out_neff_map);
        }
    }
    timings.download_ms = ms_since(t_dl0);

    if (cfg.enable_mfsr_1_5x && out_mfsr != nullptr && n_frames >= 2) {
        const auto t_mfsr0 = Clock::now();
        const int out_w = ((img_w * 3) / 2) & ~1;
        const int out_h = ((img_h * 3) / 2) & ~1;
        if (buf_mfsr_w_ != out_w || buf_mfsr_h_ != out_h || !d_mfsr_y_) {
            auto rel = [&](cl_mem& m) { if (m) { cl_.clReleaseMemObject(m); m = nullptr; } };
            rel(d_mfsr_y_); rel(d_mfsr_gw_); rel(d_mfsr_detail_i16_); rel(d_mfsr_gate_u8_);
            const size_t n_out = static_cast<size_t>(out_w) * out_h;
            cl_int rc_m = CL_SUCCESS;
            d_mfsr_y_ = cl_.clCreateBuffer(ctx_, CL_MEM_READ_WRITE, n_out * sizeof(float), nullptr, &rc_m);
            d_mfsr_gw_ = cl_.clCreateBuffer(ctx_, CL_MEM_READ_WRITE, n_out * 2 * sizeof(float), nullptr, &rc_m);
            d_mfsr_detail_i16_ = cl_.clCreateBuffer(ctx_, CL_MEM_WRITE_ONLY, n_out * sizeof(int16_t), nullptr, &rc_m);
            d_mfsr_gate_u8_ = cl_.clCreateBuffer(ctx_, CL_MEM_WRITE_ONLY, n_out * sizeof(uint8_t), nullptr, &rc_m);
            if (!d_mfsr_y_ || !d_mfsr_gw_ || !d_mfsr_detail_i16_ || !d_mfsr_gate_u8_) {
                rel(d_mfsr_y_); rel(d_mfsr_gw_); rel(d_mfsr_detail_i16_); rel(d_mfsr_gate_u8_);
                buf_mfsr_w_ = buf_mfsr_h_ = 0;
                if (err) *err = "Failed allocating 1.5x MFSR OpenCL buffers";
                return false;
            }
            buf_mfsr_w_ = out_w;
            buf_mfsr_h_ = out_h;
        }

        const float wb_r = 1.0f / std::max(1e-4f, cfg.mfsr_asn[0]);
        const float wb_g = 1.0f / std::max(1e-4f, cfg.mfsr_asn[1]);
        const float wb_b = 1.0f / std::max(1e-4f, cfg.mfsr_asn[2]);

        // Precompute structure tensor at half-res (hp x wp) reusing dead d_acc_ (4*hp*wp floats == hp*wp float4)
        cl_uint targ = 0;
        cl_.clSetKernelArg(k_mfsr_tensor_, targ++, sizeof(cl_mem), &ref_pyr_[0]);
        cl_.clSetKernelArg(k_mfsr_tensor_, targ++, sizeof(int), &hp);
        cl_.clSetKernelArg(k_mfsr_tensor_, targ++, sizeof(int), &wp);
        cl_.clSetKernelArg(k_mfsr_tensor_, targ++, sizeof(cl_mem), &d_acc_);
        size_t tgs[2] = {static_cast<size_t>(wp), static_cast<size_t>(hp)};
        rc = cl_.clEnqueueNDRangeKernel(queue_, k_mfsr_tensor_, 2, nullptr, tgs, nullptr, 0, nullptr, nullptr);
        if (rc != CL_SUCCESS) {
            if (err) *err = "mfsr_structure_tensor_1_5x failed (rc=" + std::to_string(rc) + ")";
            return false;
        }

        cl_uint marg = 0;
        cl_.clSetKernelArg(k_mfsr_splat_, marg++, sizeof(cl_mem), &d_ref_4ch_);
        cl_.clSetKernelArg(k_mfsr_splat_, marg++, sizeof(cl_mem), &d_alt_stack_);
        cl_.clSetKernelArg(k_mfsr_splat_, marg++, sizeof(cl_mem), &d_acc_);
        cl_.clSetKernelArg(k_mfsr_splat_, marg++, sizeof(cl_mem), &d_shifts_dy_);
        cl_.clSetKernelArg(k_mfsr_splat_, marg++, sizeof(cl_mem), &d_shifts_dx_);
        cl_.clSetKernelArg(k_mfsr_splat_, marg++, sizeof(cl_mem), &d_shifts_sub_dy_);
        cl_.clSetKernelArg(k_mfsr_splat_, marg++, sizeof(cl_mem), &d_shifts_sub_dx_);
        cl_.clSetKernelArg(k_mfsr_splat_, marg++, sizeof(int), &n_frames);
        cl_.clSetKernelArg(k_mfsr_splat_, marg++, sizeof(int), &img_h);
        cl_.clSetKernelArg(k_mfsr_splat_, marg++, sizeof(int), &img_w);
        cl_.clSetKernelArg(k_mfsr_splat_, marg++, sizeof(int), &hp);
        cl_.clSetKernelArg(k_mfsr_splat_, marg++, sizeof(int), &wp);
        cl_.clSetKernelArg(k_mfsr_splat_, marg++, sizeof(int), &ny);
        cl_.clSetKernelArg(k_mfsr_splat_, marg++, sizeof(int), &nx);
        cl_.clSetKernelArg(k_mfsr_splat_, marg++, sizeof(int), &S);
        cl_.clSetKernelArg(k_mfsr_splat_, marg++, sizeof(int), &out_h);
        cl_.clSetKernelArg(k_mfsr_splat_, marg++, sizeof(int), &out_w);
        cl_.clSetKernelArg(k_mfsr_splat_, marg++, sizeof(int), &cfa_id);
        cl_.clSetKernelArg(k_mfsr_splat_, marg++, sizeof(float), &a_avg);
        cl_.clSetKernelArg(k_mfsr_splat_, marg++, sizeof(float), &b_avg);
        cl_.clSetKernelArg(k_mfsr_splat_, marg++, sizeof(float), &wb_r);
        cl_.clSetKernelArg(k_mfsr_splat_, marg++, sizeof(float), &wb_g);
        cl_.clSetKernelArg(k_mfsr_splat_, marg++, sizeof(float), &wb_b);
        cl_.clSetKernelArg(k_mfsr_splat_, marg++, sizeof(cl_mem), &d_mfsr_y_);
        cl_.clSetKernelArg(k_mfsr_splat_, marg++, sizeof(cl_mem), &d_mfsr_gw_);
        size_t mgs[2] = {static_cast<size_t>(out_w), static_cast<size_t>(out_h)};
        rc = cl_.clEnqueueNDRangeKernel(queue_, k_mfsr_splat_, 2, nullptr, mgs, nullptr, 0, nullptr, nullptr);
        if (rc != CL_SUCCESS) {
            if (err) *err = "mfsr_splat_1_5x failed (rc=" + std::to_string(rc) + ")";
            return false;
        }

        cl_uint darg = 0;
        cl_.clSetKernelArg(k_mfsr_detail_, darg++, sizeof(cl_mem), &d_mfsr_y_);
        cl_.clSetKernelArg(k_mfsr_detail_, darg++, sizeof(cl_mem), &d_mfsr_gw_);
        cl_.clSetKernelArg(k_mfsr_detail_, darg++, sizeof(int), &out_h);
        cl_.clSetKernelArg(k_mfsr_detail_, darg++, sizeof(int), &out_w);
        cl_.clSetKernelArg(k_mfsr_detail_, darg++, sizeof(float), &a_avg);
        cl_.clSetKernelArg(k_mfsr_detail_, darg++, sizeof(float), &b_avg);
        cl_.clSetKernelArg(k_mfsr_detail_, darg++, sizeof(cl_mem), &d_mfsr_detail_i16_);
        cl_.clSetKernelArg(k_mfsr_detail_, darg++, sizeof(cl_mem), &d_mfsr_gate_u8_);
        size_t dls[2] = {16, 16};
        size_t dgs[2] = {
            static_cast<size_t>(((out_w + 15) / 16) * 16),
            static_cast<size_t>(((out_h + 15) / 16) * 16)
        };
        rc = cl_.clEnqueueNDRangeKernel(queue_, k_mfsr_detail_, 2, nullptr, dgs, dls, 0, nullptr, nullptr);
        if (rc != CL_SUCCESS) {
            if (err) *err = "mfsr_detail_gate_1_5x failed (rc=" + std::to_string(rc) + ")";
            return false;
        }

        const size_t n_out = static_cast<size_t>(out_w) * out_h;
        out_mfsr->out_w = out_w;
        out_mfsr->out_h = out_h;
        if (cfg.mfsr_keep_on_gpu) {
            if (cfg.mfsr_async) {
                if (cl_.clFlush) cl_.clFlush(queue_);
                mfsr_async_pending_ = true;
                out_mfsr->gpu_resident = true;
                out_mfsr->detail_y_q14.clear();
                out_mfsr->gate_u8.clear();
            } else {
                cl_.clFinish(queue_);
                out_mfsr->gpu_resident = true;
                out_mfsr->detail_y_q14.clear();
                out_mfsr->gate_u8.clear();
            }
        } else {
            out_mfsr->gpu_resident = false;
            out_mfsr->detail_y_q14.resize(n_out);
            out_mfsr->gate_u8.resize(n_out);
            cl_.clEnqueueReadBuffer(queue_, d_mfsr_detail_i16_, CL_TRUE, 0, n_out * sizeof(int16_t),
                                    out_mfsr->detail_y_q14.data(), 0, nullptr, nullptr);
            cl_.clEnqueueReadBuffer(queue_, d_mfsr_gate_u8_, CL_TRUE, 0, n_out * sizeof(uint8_t),
                                    out_mfsr->gate_u8.data(), 0, nullptr, nullptr);
        }
        out_mfsr->mfsr_ms = ms_since(t_mfsr0);
    }

    timings.total_ms = ms_since(t_total0);
    return true;
}

bool HdrPlusMerger::preallocate_default_opencl(int n_frames, int img_h, int img_w, bool enable_mfsr, std::string* err) {
    if (!cl_ready_) return false;
    if (n_frames < 2 || img_h <= 0 || img_w <= 0 || (img_h & 1) || (img_w & 1)) return false;

    const int w2 = img_w / 2;
    const int h2 = img_h / 2;
    const int T = 32;
    const int S = 16;
    const int rem_h = (S - (h2 - T) % S) % S;
    const int rem_w = (S - (w2 - T) % S) % S;
    const int hp = h2 + rem_h;
    const int wp = w2 + rem_w;
    const int ny = (hp - T) / S + 1;
    const int nx = (wp - T) / S + 1;

    float win_energy = 0.0f;
    std::vector<float> win2d = build_raised_cosine_win2d(T, win_energy);
    const size_t bayer_f32_bytes = static_cast<size_t>(img_h) * static_cast<size_t>(img_w) * sizeof(float);

    if (!ensure_buffers(n_frames, img_h, img_w, hp, wp, ny, nx, 4, bayer_f32_bytes, win2d, err)) {
        return false;
    }

    if (enable_mfsr) {
        const int out_w = ((img_w * 3) / 2) & ~1;
        const int out_h = ((img_h * 3) / 2) & ~1;
        if (!d_mfsr_y_ || buf_mfsr_h_ != out_h || buf_mfsr_w_ != out_w) {
            if (d_mfsr_y_) { cl_.clReleaseMemObject(d_mfsr_y_); d_mfsr_y_ = nullptr; }
            if (d_mfsr_gw_) { cl_.clReleaseMemObject(d_mfsr_gw_); d_mfsr_gw_ = nullptr; }
            if (d_mfsr_detail_i16_) { cl_.clReleaseMemObject(d_mfsr_detail_i16_); d_mfsr_detail_i16_ = nullptr; }
            if (d_mfsr_gate_u8_) { cl_.clReleaseMemObject(d_mfsr_gate_u8_); d_mfsr_gate_u8_ = nullptr; }
            const size_t n_out = static_cast<size_t>(out_h) * static_cast<size_t>(out_w);
            cl_int rc1 = CL_SUCCESS, rc2 = CL_SUCCESS, rc3 = CL_SUCCESS, rc4 = CL_SUCCESS;
            d_mfsr_y_ = cl_.clCreateBuffer(ctx_, CL_MEM_READ_WRITE, n_out * sizeof(float), nullptr, &rc1);
            d_mfsr_gw_ = cl_.clCreateBuffer(ctx_, CL_MEM_READ_WRITE, n_out * 2 * sizeof(float), nullptr, &rc2);
            d_mfsr_detail_i16_ = cl_.clCreateBuffer(ctx_, CL_MEM_READ_WRITE, n_out * sizeof(int16_t), nullptr, &rc3);
            d_mfsr_gate_u8_ = cl_.clCreateBuffer(ctx_, CL_MEM_READ_WRITE, n_out * sizeof(uint8_t), nullptr, &rc4);
            if (rc1 != CL_SUCCESS || rc2 != CL_SUCCESS || rc3 != CL_SUCCESS || rc4 != CL_SUCCESS ||
                !d_mfsr_y_ || !d_mfsr_gw_ || !d_mfsr_detail_i16_ || !d_mfsr_gate_u8_) {
                if (err) *err = "preallocate MFSR buffers failed";
                return false;
            }
            buf_mfsr_h_ = out_h;
            buf_mfsr_w_ = out_w;
        }
    }
    return true;
}

bool HdrPlusMerger::finish_mfsr_async(Mfsr15xDetailOutput* out_mfsr, double* out_wait_ms) {
    if (!mfsr_async_pending_) {
        if (out_wait_ms) *out_wait_ms = 0.0;
        return true;
    }
    const auto t0 = Clock::now();
    if (cl_ready_ && queue_ && cl_.clFinish) {
        cl_.clFinish(queue_);
    }
    mfsr_async_pending_ = false;
    const double wms = ms_since(t0);
    if (out_wait_ms) *out_wait_ms = wms;
    if (out_mfsr) out_mfsr->mfsr_ms += wms;
    return true;
}

bool HdrPlusMerger::run_stage3_post_rcd_opencl(const Stage3PostRcdGpuArgs& a, std::string* err) {
    if (!cl_ready_ || !k_s3_catmull_ || !k_s3_develop_ ||
        (!a.bayer_01 && !a.rcd_rgb_h4) || !a.out_rgba8 || !a.ccm9) {
        if (err) *err = "run_stage3_post_rcd_opencl: OpenCL not ready or null args";
        return false;
    }
    if (a.use_mfsr_1_5x) {
        if (!d_mfsr_y_ || !d_mfsr_gw_ || !d_mfsr_detail_i16_ || !d_mfsr_gate_u8_ ||
            buf_mfsr_w_ != a.mfsr_w || buf_mfsr_h_ != a.mfsr_h) {
            if (err) *err = "run_stage3_post_rcd_opencl: MFSR GPU buffers unavailable";
            return false;
        }
    }

    auto ensure_buf = [&](cl_mem& m, size_t& cap, size_t need, cl_mem_flags flags, const char* tag) -> bool {
        if (need == 0) need = 16;
        if (m && cap >= need) return true;
        if (m) { cl_.clReleaseMemObject(m); m = nullptr; cap = 0; }
        cl_int rc = CL_SUCCESS;
        m = cl_.clCreateBuffer(ctx_, flags, need, nullptr, &rc);
        if (rc != CL_SUCCESS || !m) {
            if (err) *err = std::string("Stage-3 clCreateBuffer(") + tag + ") rc=" + std::to_string(rc);
            return false;
        }
        cap = need;
        return true;
    };

    const size_t rcd_bytes = static_cast<size_t>(a.cw) * static_cast<size_t>(a.ch) * 4 * sizeof(uint16_t);
    const size_t rgba_bytes = a.yuv420_out
        ? (static_cast<size_t>(a.out_w) * static_cast<size_t>(a.out_h) * 3 / 2)
        : (static_cast<size_t>(a.out_w) * static_cast<size_t>(a.out_h) * 4);
    const size_t gm_bytes = a.hdr_on
        ? (a.yuv420_out
            ? (static_cast<size_t>(a.out_w / 4) * static_cast<size_t>(a.out_h / 4))
            : (static_cast<size_t>(a.out_w / 2) * static_cast<size_t>(a.out_h / 2)))
        : 16;
    const size_t lsc_bytes = (a.lsc_map && a.lsc_w >= 2 && a.lsc_h >= 2)
        ? (static_cast<size_t>(a.lsc_w) * static_cast<size_t>(a.lsc_h) * 4 * sizeof(float)) : 16;
    const size_t bx_bytes = (a.base_x_grid && a.grid_w >= 4 && a.grid_h >= 4)
        ? (static_cast<size_t>(a.grid_w) * static_cast<size_t>(a.grid_h) * sizeof(float)) : 16;

    // Reuse dead Stage-1 d_alt_stack_ for rcd_rgb_h4 when large enough (saves 96 MB GPU DRAM!)
    const size_t alt_stack_bytes = (d_alt_stack_ && buf_max_frames_ >= 2)
        ? (static_cast<size_t>(buf_max_frames_ - 1) * 4 * static_cast<size_t>(buf_hp_) * static_cast<size_t>(buf_wp_) * sizeof(uint16_t))
        : 0;
    cl_mem d_rcd = nullptr;
    if (alt_stack_bytes >= rcd_bytes) {
        d_rcd = d_alt_stack_;
    } else {
        if (!ensure_buf(d_s3_rcd_h4_, buf_s3_rcd_bytes_, rcd_bytes, CL_MEM_READ_WRITE, "s3_rcd")) return false;
        d_rcd = d_s3_rcd_h4_;
    }

    if (!ensure_buf(d_s3_rgba_out_, buf_s3_rgba_bytes_, rgba_bytes, CL_MEM_WRITE_ONLY, "s3_rgba")) return false;
    if (!ensure_buf(d_s3_gm_out_, buf_s3_gm_bytes_, gm_bytes, CL_MEM_WRITE_ONLY, "s3_gm")) return false;
    if (!ensure_buf(d_s3_lsc_, buf_s3_lsc_bytes_, lsc_bytes, CL_MEM_READ_ONLY, "s3_lsc")) return false;
    if (!ensure_buf(d_s3_base_x_, buf_s3_bx_bytes_, bx_bytes, CL_MEM_READ_ONLY, "s3_bx")) return false;

    cl_int rc = CL_SUCCESS;
    if (a.lsc_map && a.lsc_w >= 2 && a.lsc_h >= 2) {
        cl_.clEnqueueWriteBuffer(queue_, d_s3_lsc_, CL_FALSE, 0, lsc_bytes, a.lsc_map, 0, nullptr, nullptr);
    }
    if (a.base_x_grid && a.grid_w >= 4 && a.grid_h >= 4) {
        cl_.clEnqueueWriteBuffer(queue_, d_s3_base_x_, CL_FALSE, 0, bx_bytes, a.base_x_grid, 0, nullptr, nullptr);
    }

    if (a.bayer_01 != nullptr) {
        // Full-GPU 12MP RCD Demosaic + Defringe + FCS directly from linear Bayer (zero CPU RCD, zero 96MB FP16 upload!)
        const size_t full_bytes = static_cast<size_t>(a.W) * static_cast<size_t>(a.H) * sizeof(float);
        const size_t crop_bytes = static_cast<size_t>(a.cw) * static_cast<size_t>(a.ch) * sizeof(float);
        const size_t aligned_rcd = (rcd_bytes + 4095u) & ~size_t(4095u);
        const size_t aligned_crop = (crop_bytes + 4095u) & ~size_t(4095u);

        const size_t ref4_bytes = (d_ref_4ch_ && buf_hp_ > 0 && buf_wp_ > 0)
            ? (4 * static_cast<size_t>(buf_hp_) * static_cast<size_t>(buf_wp_) * sizeof(uint16_t)) : 0;
        const size_t acc_bytes = (d_acc_ && buf_hp_ > 0 && buf_wp_ > 0)
            ? (4 * static_cast<size_t>(buf_hp_) * static_cast<size_t>(buf_wp_) * sizeof(float)) : 0;
        const size_t mfsr_y_bytes = (d_mfsr_y_ && buf_mfsr_h_ > 0 && buf_mfsr_w_ > 0)
            ? (static_cast<size_t>(buf_mfsr_h_) * static_cast<size_t>(buf_mfsr_w_) * sizeof(float)) : 0;
        const size_t mfsr_gw_bytes = mfsr_y_bytes * 2;

        // Assign 7 plane handles (P0..P6) reusing dead Stage-1 buffers first, with automatic fallback allocation
        cl_mem sub_p5 = nullptr, sub_p6 = nullptr;
        auto cleanup_subs = [&]() {
            if (sub_p5) { cl_.clReleaseMemObject(sub_p5); sub_p5 = nullptr; }
            if (sub_p6) { cl_.clReleaseMemObject(sub_p6); sub_p6 = nullptr; }
        };

        cl_mem p_bayer = (d_bayer_in_[0] && buf_bayer_in_bytes_ >= full_bytes) ? d_bayer_in_[0] : nullptr;
        if (!p_bayer) {
            if (!ensure_buf(d_s3_tmp_[0], buf_s3_tmp_bytes_[0], full_bytes, CL_MEM_READ_WRITE, "s3_bayer")) return false;
            p_bayer = d_s3_tmp_[0];
        }
        cl_mem p0 = (d_ref_4ch_ && ref4_bytes >= full_bytes) ? d_ref_4ch_ : nullptr;
        if (!p0) {
            if (!ensure_buf(d_s3_tmp_[1], buf_s3_tmp_bytes_[1], full_bytes, CL_MEM_READ_WRITE, "s3_p0")) return false;
            p0 = d_s3_tmp_[1];
        }
        cl_mem p1 = (d_acc_ && acc_bytes >= crop_bytes) ? d_acc_ : nullptr;
        if (!p1) {
            if (!ensure_buf(d_s3_tmp_[2], buf_s3_tmp_bytes_[2], crop_bytes, CL_MEM_READ_WRITE, "s3_p1")) return false;
            p1 = d_s3_tmp_[2];
        }
        cl_mem p2 = p_bayer; // dead immediately after Pass 0 (wb_lsc)
        cl_mem p3 = (d_mfsr_y_ && mfsr_y_bytes >= crop_bytes) ? d_mfsr_y_ : nullptr;
        if (!p3) {
            if (!ensure_buf(d_s3_tmp_[3], buf_s3_tmp_bytes_[3], crop_bytes, CL_MEM_READ_WRITE, "s3_p3")) return false;
            p3 = d_s3_tmp_[3];
        }
        cl_mem p4 = (d_mfsr_gw_ && mfsr_gw_bytes >= crop_bytes) ? d_mfsr_gw_ : nullptr;
        if (!p4 && cl_.clCreateSubBuffer && d_rcd == d_alt_stack_ &&
            alt_stack_bytes >= aligned_rcd + 3 * aligned_crop) {
            cl_buffer_region reg = {aligned_rcd + 2 * aligned_crop, crop_bytes};
            cl_int src_rc = CL_SUCCESS;
            p4 = cl_.clCreateSubBuffer(d_alt_stack_, CL_MEM_READ_WRITE, CL_BUFFER_CREATE_TYPE_REGION, &reg, &src_rc);
            if (src_rc != CL_SUCCESS) p4 = nullptr;
        }
        cl_mem p4_owned = (p4 && p4 != d_mfsr_gw_) ? p4 : nullptr;
        if (!p4) {
            if (!ensure_buf(d_s3_tmp_[0], buf_s3_tmp_bytes_[0], crop_bytes, CL_MEM_READ_WRITE, "s3_p4")) {
                return false;
            }
            // Note: only reaches here if p_bayer == d_bayer_in_ (so d_s3_tmp_[0] is unused)
            if (d_s3_tmp_[0] == p_bayer) {
                if (err) *err = "s3_rcd insufficient scratch buffers";
                return false;
            }
            p4 = d_s3_tmp_[0];
        }

        // P5 & P6: zero-copy sub-buffers of dead d_alt_stack_ past d_rcd [aligned_rcd .. aligned_rcd + 2*aligned_crop)
        cl_mem p5 = nullptr, p6 = nullptr;
        if (cl_.clCreateSubBuffer && d_rcd == d_alt_stack_ &&
            alt_stack_bytes >= aligned_rcd + 2 * aligned_crop) {
            cl_buffer_region r5 = {aligned_rcd, crop_bytes};
            cl_buffer_region r6 = {aligned_rcd + aligned_crop, crop_bytes};
            cl_int rc5 = CL_SUCCESS, rc6 = CL_SUCCESS;
            sub_p5 = cl_.clCreateSubBuffer(d_alt_stack_, CL_MEM_READ_WRITE, CL_BUFFER_CREATE_TYPE_REGION, &r5, &rc5);
            sub_p6 = cl_.clCreateSubBuffer(d_alt_stack_, CL_MEM_READ_WRITE, CL_BUFFER_CREATE_TYPE_REGION, &r6, &rc6);
            if (rc5 == CL_SUCCESS && rc6 == CL_SUCCESS && sub_p5 && sub_p6) {
                p5 = sub_p5;
                p6 = sub_p6;
            } else {
                cleanup_subs();
            }
        }
        if (!p5 || !p6) {
            if (!ensure_buf(d_s3_tmp_[4], buf_s3_tmp_bytes_[4], crop_bytes, CL_MEM_READ_WRITE, "s3_p5") ||
                !ensure_buf(d_s3_tmp_[5], buf_s3_tmp_bytes_[5], crop_bytes, CL_MEM_READ_WRITE, "s3_p6")) {
                if (p4_owned) cl_.clReleaseMemObject(p4_owned);
                cleanup_subs();
                return false;
            }
            p5 = d_s3_tmp_[4];
            p6 = d_s3_tmp_[5];
        }

        auto fail_rcd = [&](const char* msg) -> bool {
            if (p4_owned) cl_.clReleaseMemObject(p4_owned);
            cleanup_subs();
            if (err) *err = msg;
            return false;
        };

        rc = cl_.clEnqueueWriteBuffer(queue_, p_bayer, CL_FALSE, 0, full_bytes, a.bayer_01, 0, nullptr, nullptr);
        if (rc != CL_SUCCESS) return fail_rcd("s3 upload bayer_01 failed");

        const size_t gs_full[2] = {static_cast<size_t>(a.W), static_cast<size_t>(a.H)};
        const size_t gs_crop[2] = {static_cast<size_t>(a.cw), static_cast<size_t>(a.ch)};
        const int rcd_lsc_w = (a.lsc_map && a.lsc_w >= 2 && a.lsc_h >= 2) ? a.lsc_w : 0;
        const int rcd_lsc_h = (a.lsc_map && a.lsc_w >= 2 && a.lsc_h >= 2) ? a.lsc_h : 0;

        // Pass 0: Unclamped bilinear LSC + WB pre-scale on GPU (eliminates 96MB CPU 12MP LSC pass)
        {
            cl_uint k = 0;
            cl_.clSetKernelArg(k_s3_rcd_wb_lsc_, k++, sizeof(cl_mem), &p_bayer);
            cl_.clSetKernelArg(k_s3_rcd_wb_lsc_, k++, sizeof(cl_mem), &d_s3_lsc_);
            cl_.clSetKernelArg(k_s3_rcd_wb_lsc_, k++, sizeof(int), &a.W);
            cl_.clSetKernelArg(k_s3_rcd_wb_lsc_, k++, sizeof(int), &a.H);
            cl_.clSetKernelArg(k_s3_rcd_wb_lsc_, k++, sizeof(int), &a.cfa_id);
            cl_.clSetKernelArg(k_s3_rcd_wb_lsc_, k++, sizeof(int), &rcd_lsc_w);
            cl_.clSetKernelArg(k_s3_rcd_wb_lsc_, k++, sizeof(int), &rcd_lsc_h);
            cl_.clSetKernelArg(k_s3_rcd_wb_lsc_, k++, sizeof(float), &a.wb_r);
            cl_.clSetKernelArg(k_s3_rcd_wb_lsc_, k++, sizeof(float), &a.wb_g);
            cl_.clSetKernelArg(k_s3_rcd_wb_lsc_, k++, sizeof(float), &a.wb_b);
            cl_.clSetKernelArg(k_s3_rcd_wb_lsc_, k++, sizeof(cl_mem), &p0);
            rc = cl_.clEnqueueNDRangeKernel(queue_, k_s3_rcd_wb_lsc_, 2, nullptr, gs_full, nullptr, 0, nullptr, nullptr);
            if (rc != CL_SUCCESS) return fail_rcd("s3_rcd_wb_lsc failed");
        }
        // Pass 1: Fused LPF + V/H stat -> p1 (lpf), p2 (vh_raw)
        {
            cl_uint k = 0;
            cl_.clSetKernelArg(k_s3_rcd_lpf_vh_, k++, sizeof(cl_mem), &p0);
            cl_.clSetKernelArg(k_s3_rcd_lpf_vh_, k++, sizeof(int), &a.W);
            cl_.clSetKernelArg(k_s3_rcd_lpf_vh_, k++, sizeof(int), &a.H);
            cl_.clSetKernelArg(k_s3_rcd_lpf_vh_, k++, sizeof(int), &a.cx0);
            cl_.clSetKernelArg(k_s3_rcd_lpf_vh_, k++, sizeof(int), &a.cy0);
            cl_.clSetKernelArg(k_s3_rcd_lpf_vh_, k++, sizeof(int), &a.cw);
            cl_.clSetKernelArg(k_s3_rcd_lpf_vh_, k++, sizeof(int), &a.ch);
            cl_.clSetKernelArg(k_s3_rcd_lpf_vh_, k++, sizeof(int), &a.cfa_id);
            cl_.clSetKernelArg(k_s3_rcd_lpf_vh_, k++, sizeof(cl_mem), &p1);
            cl_.clSetKernelArg(k_s3_rcd_lpf_vh_, k++, sizeof(cl_mem), &p2);
            rc = cl_.clEnqueueNDRangeKernel(queue_, k_s3_rcd_lpf_vh_, 2, nullptr, gs_crop, nullptr, 0, nullptr, nullptr);
            if (rc != CL_SUCCESS) return fail_rcd("s3_rcd_lpf_vh failed");
        }
        // Pass 2: 3x3 Gaussian smooth vh_raw (p2) -> vh_disc (p3)
        {
            cl_uint k = 0;
            cl_.clSetKernelArg(k_s3_rcd_vh_disc_, k++, sizeof(cl_mem), &p2);
            cl_.clSetKernelArg(k_s3_rcd_vh_disc_, k++, sizeof(int), &a.cw);
            cl_.clSetKernelArg(k_s3_rcd_vh_disc_, k++, sizeof(int), &a.ch);
            cl_.clSetKernelArg(k_s3_rcd_vh_disc_, k++, sizeof(cl_mem), &p3);
            rc = cl_.clEnqueueNDRangeKernel(queue_, k_s3_rcd_vh_disc_, 2, nullptr, gs_crop, nullptr, 0, nullptr, nullptr);
            if (rc != CL_SUCCESS) return fail_rcd("s3_rcd_vh_disc failed");
        }
        // Pass 3: Directional Green -> g_buf (p4)
        {
            cl_uint k = 0;
            cl_.clSetKernelArg(k_s3_rcd_green_, k++, sizeof(cl_mem), &p0);
            cl_.clSetKernelArg(k_s3_rcd_green_, k++, sizeof(cl_mem), &p1);
            cl_.clSetKernelArg(k_s3_rcd_green_, k++, sizeof(cl_mem), &p3);
            cl_.clSetKernelArg(k_s3_rcd_green_, k++, sizeof(int), &a.W);
            cl_.clSetKernelArg(k_s3_rcd_green_, k++, sizeof(int), &a.H);
            cl_.clSetKernelArg(k_s3_rcd_green_, k++, sizeof(int), &a.cx0);
            cl_.clSetKernelArg(k_s3_rcd_green_, k++, sizeof(int), &a.cy0);
            cl_.clSetKernelArg(k_s3_rcd_green_, k++, sizeof(int), &a.cw);
            cl_.clSetKernelArg(k_s3_rcd_green_, k++, sizeof(int), &a.ch);
            cl_.clSetKernelArg(k_s3_rcd_green_, k++, sizeof(int), &a.cfa_id);
            cl_.clSetKernelArg(k_s3_rcd_green_, k++, sizeof(cl_mem), &p4);
            rc = cl_.clEnqueueNDRangeKernel(queue_, k_s3_rcd_green_, 2, nullptr, gs_crop, nullptr, 0, nullptr, nullptr);
            if (rc != CL_SUCCESS) return fail_rcd("s3_rcd_green failed");
        }
        // Pass 4a: Diagonal P/Q stat -> pq_raw (p2, reusing dead vh_raw)
        {
            cl_uint k = 0;
            cl_.clSetKernelArg(k_s3_rcd_pq_raw_, k++, sizeof(cl_mem), &p0);
            cl_.clSetKernelArg(k_s3_rcd_pq_raw_, k++, sizeof(cl_mem), &p4);
            cl_.clSetKernelArg(k_s3_rcd_pq_raw_, k++, sizeof(int), &a.W);
            cl_.clSetKernelArg(k_s3_rcd_pq_raw_, k++, sizeof(int), &a.H);
            cl_.clSetKernelArg(k_s3_rcd_pq_raw_, k++, sizeof(int), &a.cx0);
            cl_.clSetKernelArg(k_s3_rcd_pq_raw_, k++, sizeof(int), &a.cy0);
            cl_.clSetKernelArg(k_s3_rcd_pq_raw_, k++, sizeof(int), &a.cw);
            cl_.clSetKernelArg(k_s3_rcd_pq_raw_, k++, sizeof(int), &a.ch);
            cl_.clSetKernelArg(k_s3_rcd_pq_raw_, k++, sizeof(cl_mem), &p2);
            rc = cl_.clEnqueueNDRangeKernel(queue_, k_s3_rcd_pq_raw_, 2, nullptr, gs_crop, nullptr, 0, nullptr, nullptr);
            if (rc != CL_SUCCESS) return fail_rcd("s3_rcd_pq_raw failed");
        }
        // Pass 4b+4c: Inline 3x3 pq_disc + diagonal R/B at R/B sites -> r_buf (p1), b_buf (p5)
        {
            cl_uint k = 0;
            cl_.clSetKernelArg(k_s3_rcd_rb_diag_, k++, sizeof(cl_mem), &p0);
            cl_.clSetKernelArg(k_s3_rcd_rb_diag_, k++, sizeof(cl_mem), &p4);
            cl_.clSetKernelArg(k_s3_rcd_rb_diag_, k++, sizeof(cl_mem), &p2);
            cl_.clSetKernelArg(k_s3_rcd_rb_diag_, k++, sizeof(int), &a.W);
            cl_.clSetKernelArg(k_s3_rcd_rb_diag_, k++, sizeof(int), &a.H);
            cl_.clSetKernelArg(k_s3_rcd_rb_diag_, k++, sizeof(int), &a.cx0);
            cl_.clSetKernelArg(k_s3_rcd_rb_diag_, k++, sizeof(int), &a.cy0);
            cl_.clSetKernelArg(k_s3_rcd_rb_diag_, k++, sizeof(int), &a.cw);
            cl_.clSetKernelArg(k_s3_rcd_rb_diag_, k++, sizeof(int), &a.ch);
            cl_.clSetKernelArg(k_s3_rcd_rb_diag_, k++, sizeof(int), &a.cfa_id);
            cl_.clSetKernelArg(k_s3_rcd_rb_diag_, k++, sizeof(cl_mem), &p1);
            cl_.clSetKernelArg(k_s3_rcd_rb_diag_, k++, sizeof(cl_mem), &p5);
            rc = cl_.clEnqueueNDRangeKernel(queue_, k_s3_rcd_rb_diag_, 2, nullptr, gs_crop, nullptr, 0, nullptr, nullptr);
            if (rc != CL_SUCCESS) return fail_rcd("s3_rcd_rb_diag failed");
        }

        const bool do_fcs = (a.fcs_strength > 1e-4f);
        const bool do_defringe = (a.defringe_strength > 1e-4f);
        const int do_chroma_i = (do_fcs || do_defringe) ? 1 : 0;

        // Pass 5: Resolve R/B at G sites -> either direct half4 (d_rcd) or sqrt-WB (p0=Y, p2=u, p6=v)
        {
            cl_uint k = 0;
            cl_.clSetKernelArg(k_s3_rcd_rb_g_, k++, sizeof(cl_mem), &p1);
            cl_.clSetKernelArg(k_s3_rcd_rb_g_, k++, sizeof(cl_mem), &p4);
            cl_.clSetKernelArg(k_s3_rcd_rb_g_, k++, sizeof(cl_mem), &p5);
            cl_.clSetKernelArg(k_s3_rcd_rb_g_, k++, sizeof(cl_mem), &p3);
            cl_.clSetKernelArg(k_s3_rcd_rb_g_, k++, sizeof(int), &a.cx0);
            cl_.clSetKernelArg(k_s3_rcd_rb_g_, k++, sizeof(int), &a.cy0);
            cl_.clSetKernelArg(k_s3_rcd_rb_g_, k++, sizeof(int), &a.cw);
            cl_.clSetKernelArg(k_s3_rcd_rb_g_, k++, sizeof(int), &a.ch);
            cl_.clSetKernelArg(k_s3_rcd_rb_g_, k++, sizeof(int), &a.cfa_id);
            cl_.clSetKernelArg(k_s3_rcd_rb_g_, k++, sizeof(int), &do_chroma_i);
            cl_.clSetKernelArg(k_s3_rcd_rb_g_, k++, sizeof(cl_mem), &p0);
            cl_.clSetKernelArg(k_s3_rcd_rb_g_, k++, sizeof(cl_mem), &p2);
            cl_.clSetKernelArg(k_s3_rcd_rb_g_, k++, sizeof(cl_mem), &p6);
            cl_.clSetKernelArg(k_s3_rcd_rb_g_, k++, sizeof(cl_mem), &d_rcd);
            rc = cl_.clEnqueueNDRangeKernel(queue_, k_s3_rcd_rb_g_, 2, nullptr, gs_crop, nullptr, 0, nullptr, nullptr);
            if (rc != CL_SUCCESS) return fail_rcd("s3_rcd_rb_g failed");
        }

        if (do_chroma_i) {
            if (do_defringe) {
                cl_uint k = 0;
                cl_.clSetKernelArg(k_s3_rcd_defringe_h_, k++, sizeof(cl_mem), &p0);
                cl_.clSetKernelArg(k_s3_rcd_defringe_h_, k++, sizeof(int), &a.cw);
                cl_.clSetKernelArg(k_s3_rcd_defringe_h_, k++, sizeof(int), &a.ch);
                cl_.clSetKernelArg(k_s3_rcd_defringe_h_, k++, sizeof(cl_mem), &p1);
                cl_.clSetKernelArg(k_s3_rcd_defringe_h_, k++, sizeof(cl_mem), &p3);
                rc = cl_.clEnqueueNDRangeKernel(queue_, k_s3_rcd_defringe_h_, 2, nullptr, gs_crop, nullptr, 0, nullptr, nullptr);
                if (rc != CL_SUCCESS) return fail_rcd("s3_rcd_defringe_h failed");

                k = 0;
                cl_.clSetKernelArg(k_s3_rcd_defringe_v_, k++, sizeof(cl_mem), &p1);
                cl_.clSetKernelArg(k_s3_rcd_defringe_v_, k++, sizeof(cl_mem), &p3);
                cl_.clSetKernelArg(k_s3_rcd_defringe_v_, k++, sizeof(int), &a.cw);
                cl_.clSetKernelArg(k_s3_rcd_defringe_v_, k++, sizeof(int), &a.ch);
                cl_.clSetKernelArg(k_s3_rcd_defringe_v_, k++, sizeof(float), &a.defringe_strength);
                cl_.clSetKernelArg(k_s3_rcd_defringe_v_, k++, sizeof(cl_mem), &p2);
                cl_.clSetKernelArg(k_s3_rcd_defringe_v_, k++, sizeof(cl_mem), &p6);
                rc = cl_.clEnqueueNDRangeKernel(queue_, k_s3_rcd_defringe_v_, 2, nullptr, gs_crop, nullptr, 0, nullptr, nullptr);
                if (rc != CL_SUCCESS) return fail_rcd("s3_rcd_defringe_v failed");
            }

            const float sigma_uv = std::max(0.01f, a.fcs_sigma_uv);
            const float half_inv_2s2 = 0.25f / (sigma_uv * sigma_uv);
            const int do_fcs_i = do_fcs ? 1 : 0;

            if (do_fcs) {
                cl_uint k = 0;
                cl_.clSetKernelArg(k_s3_rcd_fcs_med_, k++, sizeof(cl_mem), &p2);
                cl_.clSetKernelArg(k_s3_rcd_fcs_med_, k++, sizeof(cl_mem), &p6);
                cl_.clSetKernelArg(k_s3_rcd_fcs_med_, k++, sizeof(int), &a.cw);
                cl_.clSetKernelArg(k_s3_rcd_fcs_med_, k++, sizeof(int), &a.ch);
                cl_.clSetKernelArg(k_s3_rcd_fcs_med_, k++, sizeof(cl_mem), &p1);
                cl_.clSetKernelArg(k_s3_rcd_fcs_med_, k++, sizeof(cl_mem), &p3);
                rc = cl_.clEnqueueNDRangeKernel(queue_, k_s3_rcd_fcs_med_, 2, nullptr, gs_crop, nullptr, 0, nullptr, nullptr);
                if (rc != CL_SUCCESS) return fail_rcd("s3_rcd_fcs_med failed");

                k = 0;
                cl_.clSetKernelArg(k_s3_rcd_fcs_bilat_h_, k++, sizeof(cl_mem), &p1);
                cl_.clSetKernelArg(k_s3_rcd_fcs_bilat_h_, k++, sizeof(cl_mem), &p3);
                cl_.clSetKernelArg(k_s3_rcd_fcs_bilat_h_, k++, sizeof(int), &a.cw);
                cl_.clSetKernelArg(k_s3_rcd_fcs_bilat_h_, k++, sizeof(int), &a.ch);
                cl_.clSetKernelArg(k_s3_rcd_fcs_bilat_h_, k++, sizeof(float), &half_inv_2s2);
                cl_.clSetKernelArg(k_s3_rcd_fcs_bilat_h_, k++, sizeof(cl_mem), &p4);
                cl_.clSetKernelArg(k_s3_rcd_fcs_bilat_h_, k++, sizeof(cl_mem), &p5);
                rc = cl_.clEnqueueNDRangeKernel(queue_, k_s3_rcd_fcs_bilat_h_, 2, nullptr, gs_crop, nullptr, 0, nullptr, nullptr);
                if (rc != CL_SUCCESS) return fail_rcd("s3_rcd_fcs_bilat_h failed");
            }

            {
                cl_uint k = 0;
                cl_.clSetKernelArg(k_s3_rcd_fcs_bilat_v_out_, k++, sizeof(cl_mem), &p0);
                cl_.clSetKernelArg(k_s3_rcd_fcs_bilat_v_out_, k++, sizeof(cl_mem), &p2);
                cl_.clSetKernelArg(k_s3_rcd_fcs_bilat_v_out_, k++, sizeof(cl_mem), &p6);
                cl_.clSetKernelArg(k_s3_rcd_fcs_bilat_v_out_, k++, sizeof(cl_mem), &p4);
                cl_.clSetKernelArg(k_s3_rcd_fcs_bilat_v_out_, k++, sizeof(cl_mem), &p5);
                cl_.clSetKernelArg(k_s3_rcd_fcs_bilat_v_out_, k++, sizeof(int), &a.cw);
                cl_.clSetKernelArg(k_s3_rcd_fcs_bilat_v_out_, k++, sizeof(int), &a.ch);
                cl_.clSetKernelArg(k_s3_rcd_fcs_bilat_v_out_, k++, sizeof(int), &do_fcs_i);
                cl_.clSetKernelArg(k_s3_rcd_fcs_bilat_v_out_, k++, sizeof(float), &a.fcs_strength);
                cl_.clSetKernelArg(k_s3_rcd_fcs_bilat_v_out_, k++, sizeof(float), &half_inv_2s2);
                cl_.clSetKernelArg(k_s3_rcd_fcs_bilat_v_out_, k++, sizeof(cl_mem), &d_rcd);
                rc = cl_.clEnqueueNDRangeKernel(queue_, k_s3_rcd_fcs_bilat_v_out_, 2, nullptr, gs_crop, nullptr, 0, nullptr, nullptr);
                if (rc != CL_SUCCESS) return fail_rcd("s3_rcd_fcs_bilat_v_out failed");
            }
        }

        if (p4_owned) cl_.clReleaseMemObject(p4_owned);
        cleanup_subs();
    } else {
        rc = cl_.clEnqueueWriteBuffer(queue_, d_rcd, CL_FALSE, 0, rcd_bytes, a.rcd_rgb_h4, 0, nullptr, nullptr);
        if (rc != CL_SUCCESS) { if (err) *err = "s3 upload rcd failed"; return false; }
    }

    // Catmull-Rom 1.5x is fused directly into s3_develop_hncs_hdr via LDS (eliminates 648 MB DRAM traffic!)
    cl_mem dev_in_rgb = d_rcd;
    cl_mem dev_up_y = d_s3_lsc_;       // unused in fused kernel (dummy non-null binding)
    cl_mem dev_mfsr_det = a.use_mfsr_1_5x ? d_mfsr_detail_i16_ : d_s3_lsc_;
    cl_mem dev_mfsr_gate = a.use_mfsr_1_5x ? d_mfsr_gate_u8_ : d_s3_lsc_;

    const int use_mfsr_i = a.use_mfsr_1_5x ? 1 : 0;
    const int hdr_on_i = a.hdr_on ? 1 : 0;
    const int yuv_mode_i = a.yuv420_out ? 1 : 0;
    const int lsc_w_i = (a.lsc_map && a.lsc_w >= 2 && a.lsc_h >= 2) ? a.lsc_w : 0;
    const int lsc_h_i = (a.lsc_map && a.lsc_w >= 2 && a.lsc_h >= 2) ? a.lsc_h : 0;
    const int grid_w_i = (a.base_x_grid && a.grid_w >= 4 && a.grid_h >= 4) ? a.grid_w : 0;
    const int grid_h_i = (a.base_x_grid && a.grid_w >= 4 && a.grid_h >= 4) ? a.grid_h : 0;

    cl_uint darg = 0;
    cl_.clSetKernelArg(k_s3_develop_, darg++, sizeof(cl_mem), &dev_in_rgb);
    cl_.clSetKernelArg(k_s3_develop_, darg++, sizeof(cl_mem), &dev_up_y);
    cl_.clSetKernelArg(k_s3_develop_, darg++, sizeof(cl_mem), &dev_mfsr_det);
    cl_.clSetKernelArg(k_s3_develop_, darg++, sizeof(cl_mem), &dev_mfsr_gate);
    cl_.clSetKernelArg(k_s3_develop_, darg++, sizeof(cl_mem), &d_s3_lsc_);
    cl_.clSetKernelArg(k_s3_develop_, darg++, sizeof(cl_mem), &d_s3_base_x_);
    cl_.clSetKernelArg(k_s3_develop_, darg++, sizeof(int), &a.W);
    cl_.clSetKernelArg(k_s3_develop_, darg++, sizeof(int), &a.H);
    cl_.clSetKernelArg(k_s3_develop_, darg++, sizeof(int), &a.cx0);
    cl_.clSetKernelArg(k_s3_develop_, darg++, sizeof(int), &a.cy0);
    cl_.clSetKernelArg(k_s3_develop_, darg++, sizeof(int), &a.cw);
    cl_.clSetKernelArg(k_s3_develop_, darg++, sizeof(int), &a.ch);
    cl_.clSetKernelArg(k_s3_develop_, darg++, sizeof(int), &a.dev_w);
    cl_.clSetKernelArg(k_s3_develop_, darg++, sizeof(int), &a.dev_h);
    cl_.clSetKernelArg(k_s3_develop_, darg++, sizeof(int), &a.out_w);
    cl_.clSetKernelArg(k_s3_develop_, darg++, sizeof(int), &a.out_h);
    cl_.clSetKernelArg(k_s3_develop_, darg++, sizeof(int), &a.rot);
    cl_.clSetKernelArg(k_s3_develop_, darg++, sizeof(int), &use_mfsr_i);
    cl_.clSetKernelArg(k_s3_develop_, darg++, sizeof(int), &a.mfsr_cx0);
    cl_.clSetKernelArg(k_s3_develop_, darg++, sizeof(int), &a.mfsr_cy0);
    cl_.clSetKernelArg(k_s3_develop_, darg++, sizeof(int), &a.mfsr_w);
    cl_.clSetKernelArg(k_s3_develop_, darg++, sizeof(int), &a.mfsr_h);
    cl_.clSetKernelArg(k_s3_develop_, darg++, sizeof(int), &lsc_w_i);
    cl_.clSetKernelArg(k_s3_develop_, darg++, sizeof(int), &lsc_h_i);
    cl_.clSetKernelArg(k_s3_develop_, darg++, sizeof(int), &grid_w_i);
    cl_.clSetKernelArg(k_s3_develop_, darg++, sizeof(int), &grid_h_i);
    cl_.clSetKernelArg(k_s3_develop_, darg++, sizeof(float), &a.inv_wb_r);
    cl_.clSetKernelArg(k_s3_develop_, darg++, sizeof(float), &a.inv_wb_g);
    cl_.clSetKernelArg(k_s3_develop_, darg++, sizeof(float), &a.inv_wb_b);
    cl_.clSetKernelArg(k_s3_develop_, darg++, sizeof(float), &a.hl_pre_thresh);
    cl_.clSetKernelArg(k_s3_develop_, darg++, sizeof(float), &a.mfsr_wb_ratio_r);
    cl_.clSetKernelArg(k_s3_develop_, darg++, sizeof(float), &a.mfsr_wb_ratio_g);
    cl_.clSetKernelArg(k_s3_develop_, darg++, sizeof(float), &a.mfsr_wb_ratio_b);
    for (int i = 0; i < 9; ++i) {
        cl_.clSetKernelArg(k_s3_develop_, darg++, sizeof(float), &a.ccm9[i]);
    }
    cl_.clSetKernelArg(k_s3_develop_, darg++, sizeof(float), &a.black_floor);
    cl_.clSetKernelArg(k_s3_develop_, darg++, sizeof(float), &a.inv_bf);
    cl_.clSetKernelArg(k_s3_develop_, darg++, sizeof(float), &a.exp_scale);
    cl_.clSetKernelArg(k_s3_develop_, darg++, sizeof(float), &a.shadow_lift_max_gain);
    cl_.clSetKernelArg(k_s3_develop_, darg++, sizeof(float), &a.sat_boost_scale);
    cl_.clSetKernelArg(k_s3_develop_, darg++, sizeof(float), &a.vibrance);
    const int ldc_enable_i = a.ldc_enable ? 1 : 0;
    const float ldc_k[4]   = {a.ldc_params[0], a.ldc_params[1], a.ldc_params[2], a.ldc_params[3]};
    const float ldc_num[4] = {a.ldc_params[4], a.ldc_params[5], a.ldc_params[6], a.ldc_params[10]};
    const float ldc_den[4] = {a.ldc_params[7], a.ldc_params[8], a.ldc_params[9], 0.0f};
    cl_.clSetKernelArg(k_s3_develop_, darg++, sizeof(int), &hdr_on_i);
    cl_.clSetKernelArg(k_s3_develop_, darg++, sizeof(int), &yuv_mode_i);
    cl_.clSetKernelArg(k_s3_develop_, darg++, sizeof(float), &a.max_hdr);
    cl_.clSetKernelArg(k_s3_develop_, darg++, sizeof(float), &a.inv_log2_rmax);
    cl_.clSetKernelArg(k_s3_develop_, darg++, sizeof(int), &ldc_enable_i);
    cl_.clSetKernelArg(k_s3_develop_, darg++, sizeof(ldc_k), ldc_k);
    cl_.clSetKernelArg(k_s3_develop_, darg++, sizeof(ldc_num), ldc_num);
    cl_.clSetKernelArg(k_s3_develop_, darg++, sizeof(ldc_den), ldc_den);
    cl_.clSetKernelArg(k_s3_develop_, darg++, sizeof(cl_mem), &d_s3_rgba_out_);
    cl_.clSetKernelArg(k_s3_develop_, darg++, sizeof(cl_mem), &d_s3_gm_out_);

    size_t dls[2] = {16, 16};
    size_t dgs[2] = {
        static_cast<size_t>(((a.dev_w + 15) / 16) * 16),
        static_cast<size_t>(((a.dev_h + 15) / 16) * 16)
    };
    rc = cl_.clEnqueueNDRangeKernel(queue_, k_s3_develop_, 2, nullptr, dgs, dls, 0, nullptr, nullptr);
    if (rc != CL_SUCCESS) { if (err) *err = "s3_develop_hncs_hdr failed"; return false; }

    rc = cl_.clEnqueueReadBuffer(queue_, d_s3_rgba_out_, CL_TRUE, 0, rgba_bytes, a.out_rgba8, 0, nullptr, nullptr);
    if (rc != CL_SUCCESS) { if (err) *err = "s3 read rgba failed"; return false; }
    if (a.hdr_on && a.out_gainmap_r8) {
        rc = cl_.clEnqueueReadBuffer(queue_, d_s3_gm_out_, CL_TRUE, 0, gm_bytes, a.out_gainmap_r8, 0, nullptr, nullptr);
        if (rc != CL_SUCCESS) { if (err) *err = "s3 read gainmap failed"; return false; }
    }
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
                              std::string* err,
                              SpatialNeffMap* out_neff_map) {
    timings = {};
    if (frames.empty()) {
        if (err) *err = "merge_cpu called with empty frame list";
        return false;
    }
    if (frames.size() == 1) {
        merged_bayer = frames[0].bayer;
        out_n_eff = 1.0f;
        if (out_neff_map) {
            *out_neff_map = {1, 1, cfg.tile_size, cfg.tile_stride, 1, 1.0f, {1.0f}};
        }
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
        std::vector<float> dpc_tmp;
        const float* bayer_ptr = img.bayer.data();
        if (cfg.enable_dpc) {
            dpc_tmp = apply_dpc_bayer_cpu(img.bayer, img_h, img_w);
            bayer_ptr = dpc_tmp.data();
        }
        std::vector<float> tmp4(static_cast<size_t>(4) * h2 * w2);
        pack_bayer_4ch_planar(bayer_ptr, img_w, img_h, img.meta.cfa, tmp4.data());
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
    std::vector<std::vector<float>> sub_dys(n_frames - 1, std::vector<float>(static_cast<size_t>(ny) * nx, 0.0f));
    std::vector<std::vector<float>> sub_dxs(n_frames - 1, std::vector<float>(static_cast<size_t>(ny) * nx, 0.0f));
    for (int k = 0; k < n_frames - 1; ++k) {
        std::vector<std::vector<float>> alt_pyr;
        std::vector<int> aph, apw;
        build_pyr(lumas[k + 1], alt_pyr, aph, apw);
        for (int l = cfg.pyramid_levels - 1; l >= 0; --l) {
            int scale = 1 << l;
            int t_lvl = std::max(8, T / scale);
            int rad = (l > 0) ? cfg.search_radius : 2;
            int hl = ph[l], wl = pw[l];
            int side = 2 * rad + 1;
            std::vector<float> err_grid(static_cast<size_t>(side) * side, 0.0f);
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
                    int best_oy = rad, best_ox = rad;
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
                            err_grid[static_cast<size_t>(oy + rad) * side + (ox + rad)] = sum;
                            if (sum < best_err) {
                                best_err = sum;
                                best_dy = cdy;
                                best_dx = cdx;
                                best_oy = oy + rad;
                                best_ox = ox + rad;
                            }
                        }
                    }
                    dys[k][tid] = best_dy;
                    dxs[k][tid] = best_dx;
                    if (l == 0) {
                        float sdy = 0.0f, sdx = 0.0f;
                        if (best_oy > 0 && best_oy < side - 1) {
                            float em = err_grid[static_cast<size_t>(best_oy - 1) * side + best_ox];
                            float e0 = err_grid[static_cast<size_t>(best_oy) * side + best_ox];
                            float ep = err_grid[static_cast<size_t>(best_oy + 1) * side + best_ox];
                            float denom = 2.0f * (em - 2.0f * e0 + ep);
                            if (denom > 1e-6f) sdy = std::min(0.5f, std::max(-0.5f, (em - ep) / denom));
                        }
                        if (best_ox > 0 && best_ox < side - 1) {
                            float em = err_grid[static_cast<size_t>(best_oy) * side + (best_ox - 1)];
                            float e0 = err_grid[static_cast<size_t>(best_oy) * side + best_ox];
                            float ep = err_grid[static_cast<size_t>(best_oy) * side + (best_ox + 1)];
                            float denom = 2.0f * (em - 2.0f * e0 + ep);
                            if (denom > 1e-6f) sdx = std::min(0.5f, std::max(-0.5f, (em - ep) / denom));
                        }
                        sub_dys[k][tid] = sdy;
                        sub_dxs[k][tid] = sdx;
                    }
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
    std::vector<float> ch_neff_cpu(static_cast<size_t>(ny) * nx * 4, 0.0f);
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
                double az_ch = 0.0;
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
                    const float sdy = cfg.enable_subpixel_mfsr ? sub_dys[k][tid] : 0.0f;
                    const float sdx = cfg.enable_subpixel_mfsr ? sub_dxs[k][tid] : 0.0f;
                    const bool do_sub = (std::fabs(sdy) > 1e-4f || std::fabs(sdx) > 1e-4f);
                    for (int i = 0; i < 1024; ++i) {
                        float ar = alt_r[i], ai = alt_i[i];
                        if (do_sub) {
                            int v = i >> 5;
                            int u = i & 31;
                            float fy = (v == 16) ? 0.0f : ((v < 16) ? static_cast<float>(v) : static_cast<float>(v - 32));
                            float fx = (u == 16) ? 0.0f : ((u < 16) ? static_cast<float>(u) : static_cast<float>(u - 32));
                            float ang = 0.19634954084936207f * (fx * sdx + fy * sdy);
                            float cs = std::cos(ang), sn = std::sin(ang);
                            float nar = ar * cs - ai * sn;
                            float nai = ar * sn + ai * cs;
                            ar = nar;
                            ai = nai;
                        }
                        float dr = ar - ref_r[i];
                        float di = ai - ref_i[i];
                        float dp = dr * dr + di * di;
                        float az = std::min(1.0f, std::max(0.0f, noise_pow / (dp + noise_pow)));
                        mrg_r[i] += az * ar + (1.0f - az) * ref_r[i];
                        mrg_i[i] += az * ai + (1.0f - az) * ref_i[i];
                        az_ch += az;
                    }
                }
                az_acc += az_ch;
                ch_neff_cpu[static_cast<size_t>(tid) * 4 + ch] = static_cast<float>(az_ch / 1024.0);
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
            const size_t idx = static_cast<size_t>(y) * wp + x;
            const float ws = wsum[idx];
            const float iw = 1.0f / std::max(ws, 1e-6f);
            const float t = std::min(1.0f, std::max(0.0f, (ws - 0.02f) / 0.23f));
            const float blend = t * t * (3.0f - 2.0f * t);
            for (int ch = 0; ch < 4; ++ch) {
                const float v_mrg = acc[ch * plane + idx] * iw;
                const float v_ref = f4[0][ch * plane + idx];
                const float v = v_ref + (v_mrg - v_ref) * blend;
                out4[ch * sp + static_cast<size_t>(y) * w2 + x] = std::min(1.0f, std::max(0.0f, v));
            }
        }
    }
    merged_bayer.resize(static_cast<size_t>(img_h) * img_w);
    unpack_bayer_4ch_planar(out4.data(), img_w, img_h, frames[0].meta.cfa, merged_bayer.data());
    out_n_eff = static_cast<float>(neff_sum / std::max(1, ny * nx));
    if (out_neff_map) {
        build_smoothed_neff_map(ch_neff_cpu.data(), ny, nx, T, S, n_frames, *out_neff_map);
    }
    timings.total_ms = ms_since(t0);
    return true;
}

bool HdrPlusMerger::merge_cpu_u16(const RawU16FrameDesc* frames,
                                  int n_frames,
                                  const HdrPlusConfig& cfg,
                                  std::vector<float>& merged_bayer,
                                  float& out_n_eff,
                                  MergeTimings& timings,
                                  std::string* err,
                                  SpatialNeffMap* out_neff_map) {
    if (!frames || n_frames <= 0) {
        if (err) *err = "merge_cpu_u16 called with empty frame list";
        return false;
    }
    static const char* kCfaNames[4] = {"GBRG", "RGGB", "GRBG", "BGGR"};
    std::vector<RawImage> imgs(n_frames);
    for (int i = 0; i < n_frames; ++i) {
        const auto& f = frames[i];
        if (!f.data || f.width <= 0 || f.height <= 0 || f.row_stride_bytes < f.width * 2) {
            if (err) *err = "merge_cpu_u16 invalid frame descriptor";
            return false;
        }
        imgs[i].width = f.width;
        imgs[i].height = f.height;
        imgs[i].meta.width = f.width;
        imgs[i].meta.height = f.height;
        imgs[i].meta.cfa = kCfaNames[f.cfa_id & 3];
        std::memcpy(imgs[i].meta.black_level, f.black_level, sizeof(f.black_level));
        imgs[i].meta.white_level = f.white_level;
        std::memcpy(imgs[i].meta.noise_profile, f.noise_profile, sizeof(f.noise_profile));
        const int stride_u16 = f.row_stride_bytes / 2;
        const float bl_mean = 0.25f * (f.black_level[0] + f.black_level[1] +
                                       f.black_level[2] + f.black_level[3]);
        const float inv_denom = 1.0f / std::max(1.0f, f.white_level - bl_mean);
        imgs[i].bayer.resize(static_cast<size_t>(f.height) * f.width);
        for (int y = 0; y < f.height; ++y) {
            const float bl_e = f.black_level[(y & 1) * 2 + 0];
            const float bl_o = f.black_level[(y & 1) * 2 + 1];
            const uint16_t* srow = f.data + static_cast<size_t>(y) * stride_u16;
            float* drow = imgs[i].bayer.data() + static_cast<size_t>(y) * f.width;
            for (int x = 0; x < f.width; x += 2) {
                drow[x] = std::min(1.0f, std::max(0.0f, (static_cast<float>(srow[x]) - bl_e) * inv_denom));
                drow[x + 1] = std::min(1.0f, std::max(0.0f, (static_cast<float>(srow[x + 1]) - bl_o) * inv_denom));
            }
        }
    }
    return merge_cpu(imgs, cfg, merged_bayer, out_n_eff, timings, err, out_neff_map);
}

}  // namespace sm8650
