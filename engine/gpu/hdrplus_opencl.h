#pragma once

#include "../core/dng_io.h"
#include "opencl_dyn.h"

#include <string>
#include <vector>

namespace sm8650 {

struct HdrPlusConfig {
    int tile_size = 32;
    int tile_stride = 16;
    int pyramid_levels = 4;
    int search_radius = 4;
    float wiener_c = 8.0f;
    int max_shift = 64;
};

struct MergeTimings {
    double cl_init_ms = 0.0;
    double alloc_ms = 0.0;
    double upload_ms = 0.0;
    double align_ms = 0.0;
    double wiener_ms = 0.0;
    double download_ms = 0.0;
    double total_ms = 0.0;
};

class HdrPlusMerger {
public:
    HdrPlusMerger() = default;
    ~HdrPlusMerger();

    HdrPlusMerger(const HdrPlusMerger&) = delete;
    HdrPlusMerger& operator=(const HdrPlusMerger&) = delete;

    // Initialize dynamic OpenCL backend & compile HDR+ kernels (Adreno 750 on device).
    bool init_opencl(std::string* device_name = nullptr, std::string* err = nullptr);
    void shutdown_opencl();
    bool is_opencl_ready() const { return cl_ready_; }

    // Run HDR+ merge on Adreno 750 OpenCL GPU.
    bool merge_opencl(const std::vector<RawImage>& frames,
                      const HdrPlusConfig& cfg,
                      std::vector<float>& merged_bayer,
                      float& out_n_eff,
                      MergeTimings& timings,
                      std::string* err = nullptr);

    // Exact CPU reference implementation (used for host unit tests & fallback).
    static bool merge_cpu(const std::vector<RawImage>& frames,
                          const HdrPlusConfig& cfg,
                          std::vector<float>& merged_bayer,
                          float& out_n_eff,
                          MergeTimings& timings,
                          std::string* err = nullptr);

    // Public helper for unit testing 32x32 2D radix-2 FFT round-trip error.
    static void cpu_fft2d_32x32(float* re, float* im, bool inverse);

private:
    void release_buffers();
    bool ensure_buffers(int n_frames, int img_h, int img_w, int hp, int wp, int ny, int nx,
                        int pyramid_levels, const std::vector<float>& win2d, std::string* err);

    OpenCLApi cl_;
    cl_context ctx_ = nullptr;
    cl_command_queue queue_ = nullptr;
    cl_device_id device_ = nullptr;
    cl_program program_ = nullptr;
    cl_kernel k_zero_ = nullptr;
    cl_kernel k_pack_ = nullptr;
    cl_kernel k_down_ = nullptr;
    cl_kernel k_align_ = nullptr;
    cl_kernel k_npow_ = nullptr;
    cl_kernel k_wiener_ = nullptr;
    cl_kernel k_unpack_ = nullptr;
    bool cl_ready_ = false;
    std::string device_name_;

    // Persistent OpenCL buffer cache (avoids ~500 MB reallocation per burst)
    int buf_n_frames_ = 0, buf_h_ = 0, buf_w_ = 0, buf_hp_ = 0, buf_wp_ = 0;
    int buf_ny_ = 0, buf_nx_ = 0, buf_levels_ = 0;
    cl_mem d_bayer_in_ = nullptr;
    cl_mem d_ref_4ch_ = nullptr;
    cl_mem d_alt_stack_ = nullptr;
    cl_mem d_acc_ = nullptr;
    cl_mem d_wsum_ = nullptr;
    cl_mem d_win_ = nullptr;
    cl_mem d_noise_pow_ = nullptr;
    cl_mem d_ch_neff_ = nullptr;
    cl_mem d_shifts_dy_ = nullptr;
    cl_mem d_shifts_dx_ = nullptr;
    std::vector<cl_mem> ref_pyr_;
    std::vector<cl_mem> alt_pyr_;
    std::vector<int> pyr_h_;
    std::vector<int> pyr_w_;
};

}  // namespace sm8650
