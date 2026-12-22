#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace sm8650 {

struct QnnTensorSpec {
    uint32_t id = 0;
    std::string name;
    uint32_t rank = 4;
    std::vector<uint32_t> dims;
    size_t num_elements = 0;
    size_t byte_size = 0;
    double scale = 1.0;
    int32_t offset = 0;
    uint32_t data_type = 0;
    uint32_t tensor_version = 1;
};

struct QnnHtpConfig {
    std::string backend_so = "libQnnHtp.so";
    std::string system_so = "libQnnSystem.so";
    std::string context_bin_path;
    bool use_ion_zero_copy = true;
    bool perf_burst = true;
    uint32_t rpc_control_latency = 100;
};

class QnnHtpRunner {
public:
    static constexpr int kNumSlots = 2;

    QnnHtpRunner() = default;
    ~QnnHtpRunner();

    QnnHtpRunner(const QnnHtpRunner&) = delete;
    QnnHtpRunner& operator=(const QnnHtpRunner&) = delete;

    // Load QNN HTP v75 backend + context binary with 2-slot double-buffered ION/RAW buffers.
    bool init(const QnnHtpConfig& cfg, std::string* err = nullptr);
    void shutdown();

    bool is_ready() const { return ready_; }
    const std::string& graph_name() const { return graph_name_; }
    const std::string& mem_mode() const { return mem_mode_; }
    const QnnTensorSpec& input_spec() const { return in_spec_; }
    const QnnTensorSpec& output_spec() const { return out_spec_; }
    double init_ms() const { return init_ms_; }

    // Direct pointers to persistent mapped input/output uFxp_16 buffers (slot 0 or 1, zero memcpy).
    uint16_t* input_buffer(int slot = 0) { return reinterpret_cast<uint16_t*>(in_buf_[slot & 1]); }
    const uint16_t* output_buffer(int slot = 0) const { return reinterpret_cast<const uint16_t*>(out_buf_[slot & 1]); }

    // Execute the persistent graph on Hexagon HTP v75 using the specified buffer slot.
    bool execute_slot(int slot, double* exec_ms = nullptr, std::string* err = nullptr);
    bool execute(double* exec_ms = nullptr, std::string* err = nullptr) { return execute_slot(0, exec_ms, err); }

private:
    bool ready_ = false;
    std::string graph_name_;
    std::string mem_mode_ = "NONE";
    QnnTensorSpec in_spec_;
    QnnTensorSpec out_spec_;
    double init_ms_ = 0.0;

    void* in_buf_[kNumSlots] = {nullptr, nullptr};
    void* out_buf_[kNumSlots] = {nullptr, nullptr};
    int in_fd_[kNumSlots] = {-1, -1};
    int out_fd_[kNumSlots] = {-1, -1};
    bool buf_is_rpcmem_ = false;

    void* lib_sys_ = nullptr;
    void* lib_htp_ = nullptr;
    void* lib_rpc_ = nullptr;
    void* qnn_iface_ = nullptr;
    void* log_handle_ = nullptr;
    void* backend_handle_ = nullptr;
    void* device_handle_ = nullptr;
    void* ctx_handle_ = nullptr;
    void* graph_handle_ = nullptr;
    void* in_mem_handle_[kNumSlots] = {nullptr, nullptr};
    void* out_mem_handle_[kNumSlots] = {nullptr, nullptr};
    uint32_t power_cfg_id_ = 0;
    bool has_power_cfg_ = false;
};

}  // namespace sm8650
