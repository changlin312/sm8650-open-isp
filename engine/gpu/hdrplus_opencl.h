#pragma once

#include "../core/bayer_tiler.h"
#include "../core/dng_io.h"
#include "../develop/hdr_iso21496.h"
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
    bool enable_subpixel_mfsr = true;  // Q4: parabolic sub-pixel align + Fourier phase-shift fusion
    bool enable_dpc = true;            // P1: pre-alignment same-color 8-neighbor hot/dead pixel removal
    bool enable_mfsr_1_5x = false;     // 1.5x (27MP, 6000x4500) SNR-gated MFSR detail output
    bool mfsr_keep_on_gpu = false;     // Skip 81MB GPU->CPU readback when Stage-3 Post-RCD runs on OpenCL
    bool mfsr_async = false;           // Overlap GPU MFSR 1.5x with Stage-2 NPU (caller must call finish_mfsr_async)
    bool enable_cl_profiling = false;  // Collect per-kernel/transfer GPU timings when queue supports profiling
    float mfsr_asn[3] = {0.5f, 1.0f, 0.6f};
};

struct Mfsr15xDetailOutput {
    int out_w = 0;
    int out_h = 0;
    bool gpu_resident = false;
    std::vector<int16_t> detail_y_q14; // signed fixed-point (scale 1/16384)
    std::vector<uint8_t> gate_u8;      // SNR + robustness gate [0..255]
    double mfsr_ms = 0.0;
};

struct RawU16FrameDesc {
    const uint16_t* data = nullptr;
    int width = 0;
    int height = 0;
    int row_stride_bytes = 0;
    float black_level[4] = {64.0f, 64.0f, 64.0f, 64.0f};
    float white_level = 1023.0f;
    float noise_profile[6] = {1e-4f, 1e-6f, 1e-4f, 1e-6f, 1e-4f, 1e-6f};
    int cfa_id = 0;  // 0=GBRG, 1=RGGB, 2=GRBG, 3=BGGR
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

    // Initialize dynamic OpenCL backend & compile HDR+ + Stage-3 kernels (with optional binary disk cache).
    bool init_opencl(std::string* device_name = nullptr,
                     std::string* err = nullptr,
                     const std::string& binary_cache_path = "",
                     bool enable_profiling = false);
    void shutdown_opencl();
    bool is_opencl_ready() const { return cl_ready_; }

    // Execute Stage-3 Post-RCD (Catmull-Rom 1.5x + MFSR Detail + HNCS Display P3 + GainMap + Rotate) on Adreno 750.
    bool run_stage3_post_rcd_opencl(const Stage3PostRcdGpuArgs& args, std::string* err = nullptr);

    // Run HDR+ merge on Adreno 750 OpenCL GPU.
    bool merge_opencl(const std::vector<RawImage>& frames,
                      const HdrPlusConfig& cfg,
                      std::vector<float>& merged_bayer,
                      float& out_n_eff,
                      MergeTimings& timings,
                      std::string* err = nullptr,
                      SpatialNeffMap* out_neff_map = nullptr);

    // Run HDR+ merge on Adreno 750 OpenCL GPU directly from uint16 RAW_SENSOR memory pointers.
    // Halves host->GPU bandwidth (24 MB vs 48 MB/frame) and eliminates CPU float conversion.
    bool merge_opencl_u16(const RawU16FrameDesc* frames,
                          int n_frames,
                          const HdrPlusConfig& cfg,
                          std::vector<float>& merged_bayer,
                          float& out_n_eff,
                          MergeTimings& timings,
                          std::string* err = nullptr,
                          Mfsr15xDetailOutput* out_mfsr = nullptr,
                          SpatialNeffMap* out_neff_map = nullptr);

    // Exact CPU reference implementation (used for host unit tests & fallback).
    static bool merge_cpu(const std::vector<RawImage>& frames,
                          const HdrPlusConfig& cfg,
                          std::vector<float>& merged_bayer,
                          float& out_n_eff,
                          MergeTimings& timings,
                          std::string* err = nullptr,
                          SpatialNeffMap* out_neff_map = nullptr);

    static bool merge_cpu_u16(const RawU16FrameDesc* frames,
                              int n_frames,
                              const HdrPlusConfig& cfg,
                              std::vector<float>& merged_bayer,
                              float& out_n_eff,
                              MergeTimings& timings,
                              std::string* err = nullptr,
                              SpatialNeffMap* out_neff_map = nullptr);

    // Pre-allocate default Stage-1 + MFSR OpenCL buffers in background to eliminate cold-shot cl_alloc latency.
    bool preallocate_default_opencl(int n_frames, int img_h, int img_w, bool enable_mfsr, std::string* err = nullptr);

    // Wait for async GPU MFSR 1.5x dispatched during merge_opencl_u16 (when cfg.mfsr_async == true).
    bool finish_mfsr_async(Mfsr15xDetailOutput* out_mfsr = nullptr, double* out_wait_ms = nullptr);

    // Public helper for unit testing 32x32 2D radix-2 FFT round-trip error.
    static void cpu_fft2d_32x32(float* re, float* im, bool inverse);

private:
    void release_buffers();
    bool ensure_buffers(int n_frames, int img_h, int img_w, int hp, int wp, int ny, int nx,
                        int pyramid_levels, size_t min_bayer_in_bytes,
                        const std::vector<float>& win2d, std::string* err);

    OpenCLApi cl_;
    cl_context ctx_ = nullptr;
    cl_command_queue queue_ = nullptr;
    cl_device_id device_ = nullptr;
    cl_program program_ = nullptr;
    cl_kernel k_zero_ = nullptr;
    cl_kernel k_pack_ = nullptr;
    cl_kernel k_pack_u16_ = nullptr;
    cl_kernel k_down_ = nullptr;
    cl_kernel k_align_coarse_ = nullptr;
    cl_kernel k_align_fine_ = nullptr;
    cl_kernel k_npow_ = nullptr;
    cl_kernel k_wiener_ = nullptr;
    cl_kernel k_unpack_ = nullptr;
    cl_kernel k_mfsr_tensor_ = nullptr;
    cl_kernel k_mfsr_splat_ = nullptr;
    cl_kernel k_mfsr_detail_ = nullptr;
    cl_kernel k_s3_catmull_ = nullptr;
    cl_kernel k_s3_develop_ = nullptr;
    cl_kernel k_s3_rcd_wb_lsc_ = nullptr;
    cl_kernel k_s3_rcd_lpf_vh_ = nullptr;
    cl_kernel k_s3_rcd_vh_disc_ = nullptr;
    cl_kernel k_s3_rcd_green_ = nullptr;
    cl_kernel k_s3_rcd_pq_raw_ = nullptr;
    cl_kernel k_s3_rcd_rb_diag_ = nullptr;
    cl_kernel k_s3_rcd_rb_g_ = nullptr;
    cl_kernel k_s3_rcd_defringe_h_ = nullptr;
    cl_kernel k_s3_rcd_defringe_v_ = nullptr;
    cl_kernel k_s3_rcd_fcs_med_ = nullptr;
    cl_kernel k_s3_rcd_fcs_bilat_h_ = nullptr;
    cl_kernel k_s3_rcd_fcs_bilat_v_out_ = nullptr;
    bool cl_ready_ = false;
    bool cl_profiling_enabled_ = false;
    bool mfsr_async_pending_ = false;
    std::string device_name_;

    // Persistent OpenCL buffer cache (avoids ~500 MB reallocation per burst)
    int buf_max_frames_ = 0, buf_h_ = 0, buf_w_ = 0, buf_hp_ = 0, buf_wp_ = 0;
    int buf_ny_ = 0, buf_nx_ = 0, buf_levels_ = 0;
    size_t buf_bayer_in_bytes_ = 0;
    cl_mem d_bayer_in_[2] = {nullptr, nullptr};
    cl_mem d_ref_4ch_ = nullptr;
    cl_mem d_alt_stack_ = nullptr;
    cl_mem d_acc_ = nullptr;
    cl_mem d_wsum_ = nullptr;
    cl_mem d_win_ = nullptr;
    cl_mem d_noise_pow_ = nullptr;
    cl_mem d_ch_neff_ = nullptr;
    cl_mem d_shifts_dy_ = nullptr;
    cl_mem d_shifts_dx_ = nullptr;
    cl_mem d_shifts_sub_dy_ = nullptr;
    cl_mem d_shifts_sub_dx_ = nullptr;
    int buf_mfsr_h_ = 0, buf_mfsr_w_ = 0;
    cl_mem d_mfsr_y_ = nullptr;
    cl_mem d_mfsr_gw_ = nullptr;
    cl_mem d_mfsr_detail_i16_ = nullptr;
    cl_mem d_mfsr_gate_u8_ = nullptr;
    // Stage-3 reusable GPU output & fallback temporary planes
    size_t buf_s3_rcd_bytes_ = 0;
    size_t buf_s3_rgba_bytes_ = 0;
    size_t buf_s3_gm_bytes_ = 0;
    size_t buf_s3_lsc_bytes_ = 0;
    size_t buf_s3_bx_bytes_ = 0;
    size_t buf_s3_tmp_bytes_[6] = {0, 0, 0, 0, 0, 0};
    cl_mem d_s3_rcd_h4_ = nullptr;
    cl_mem d_s3_rgba_out_ = nullptr;
    cl_mem d_s3_gm_out_ = nullptr;
    cl_mem d_s3_lsc_ = nullptr;
    cl_mem d_s3_base_x_ = nullptr;
    cl_mem d_s3_tmp_[6] = {nullptr, nullptr, nullptr, nullptr, nullptr, nullptr};
    std::vector<cl_mem> ref_pyr_;
    std::vector<cl_mem> alt_pyr_;
    std::vector<int> pyr_h_;
    std::vector<int> pyr_w_;
};

}  // namespace sm8650
