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
    OpenCLApi cl_;
    cl_context ctx_ = nullptr;
    cl_command_queue queue_ = nullptr;
    cl_device_id device_ = nullptr;
    cl_program program_ = nullptr;
    cl_kernel k_pack_ = nullptr;
    cl_kernel k_down_ = nullptr;
    cl_kernel k_align_ = nullptr;
    cl_kernel k_wiener_ = nullptr;
    cl_kernel k_unpack_ = nullptr;
    bool cl_ready_ = false;
    std::string device_name_;
};

}  // namespace sm8650
