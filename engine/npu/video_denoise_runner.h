#pragma once

#include <cstdint>
#include <string>

namespace sm8650 {

struct VideoDenoiseGlHandles {
    uint32_t fbo_curr = 0;
    uint32_t fbo_prev[2] = {0, 0};
    uint32_t tex_curr = 0;
    uint32_t tex_prev[2] = {0, 0};
    uint32_t tex_delta = 0;
    int ping_slot = 0;
    bool zero_copy_ahb = false;
};

/**
 * Dedicated zero-copy GLES 3.2 <-> QNN HTP v75 runner for VideoDenoiseNetV1
 * (`c24_nhwc W8A8`, 2x[1,540,960,12] -> [1,540,960,12], D=0.15, delta offset=-128).
 *
 * Tensor memory mapping (exact 6,220,800 bytes, zero padding):
 *   NHWC [1, 540, 960, 12] uint8 <-> linear 2880 x 540 RGBA8 (11,520 bytes/row).
 *
 * Primary transport: AHardwareBuffer -> EGLImageKHR -> GL_TEXTURE_2D
 *                                    -> DMA-BUF fd -> QnnMem_register(ION).
 * Automatic fallback: rpcmem ION buffers + glReadPixels / glTexSubImage2D.
 *
 * Must be initialized, executed, and destroyed on the thread owning the EGLContext.
 */
class VideoDenoiseRunner {
public:
    static constexpr int kPackH = 540;
    static constexpr int kPackW = 960;
    static constexpr int kPackC = 12;
    static constexpr int kTexW = kPackW * 3;  // 2880 RGBA8 texels (11,520 B/row, 256B aligned)
    static constexpr int kTexH = kPackH;      // 540
    static constexpr size_t kTensorBytes = static_cast<size_t>(kPackH) * kPackW * kPackC;

    VideoDenoiseRunner() = default;
    ~VideoDenoiseRunner();

    VideoDenoiseRunner(const VideoDenoiseRunner&) = delete;
    VideoDenoiseRunner& operator=(const VideoDenoiseRunner&) = delete;

    bool init_gl(const std::string& native_lib_dir,
                 const std::string& model_bin_path,
                 std::string* err = nullptr);
    void shutdown();

    bool is_ready() const { return ready_; }
    const std::string& mem_mode() const { return mem_mode_; }
    std::string info_string() const;
    const VideoDenoiseGlHandles& gl_handles() const { return handles_; }
    double delta_scale() const { return out_scale_; }
    int32_t delta_offset() const { return out_offset_; }

    // Execute HTP v75 inference: (curr, cold_start ? curr : prev[ping_slot]) -> delta.
    bool execute(bool cold_start, double* out_npu_ms = nullptr, std::string* err = nullptr);

    // Flip ping-pong history buffer slot after GLES writes next history into prev[1 - ping_slot].
    int swap_prev_slot();
    void reset_temporal();

private:
    bool ready_ = false;
    std::string mem_mode_ = "NONE";
    VideoDenoiseGlHandles handles_;

    double in_scale_ = 1.0 / 255.0;
    int32_t in_offset_ = 0;
    double out_scale_ = 0.15 / 127.0;
    int32_t out_offset_ = -128;

    // QNN / DSP handles (opaque to keep header clean on host builds)
    void* lib_sys_ = nullptr;
    void* lib_htp_ = nullptr;
    void* lib_rpc_ = nullptr;
    void* qnn_iface_ = nullptr;
    void* log_handle_ = nullptr;
    void* backend_handle_ = nullptr;
    void* device_handle_ = nullptr;
    void* ctx_handle_ = nullptr;
    void* graph_handle_ = nullptr;
    std::string graph_name_;

    // Tensor metadata stored as opaque heap struct
    void* tensor_meta_ = nullptr;

    uint32_t power_cfg_id_ = 0;
    bool has_power_cfg_ = false;

    // 4 persistent buffers: 0=curr, 1=prev0, 2=prev1, 3=delta
    void* ahb_[4] = {nullptr, nullptr, nullptr, nullptr};
    void* egl_img_[4] = {nullptr, nullptr, nullptr, nullptr};
    void* qnn_mem_[4] = {nullptr, nullptr, nullptr, nullptr};
    void* ion_buf_[4] = {nullptr, nullptr, nullptr, nullptr};
    int ion_fd_[4] = {-1, -1, -1, -1};
    bool is_ahb_zero_copy_ = false;
    bool is_rpcmem_ = false;
};

}  // namespace sm8650
