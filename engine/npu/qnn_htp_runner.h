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
    static constexpr int kMaxModels = 2;

    QnnHtpRunner() = default;
    ~QnnHtpRunner();

    QnnHtpRunner(const QnnHtpRunner&) = delete;
    QnnHtpRunner& operator=(const QnnHtpRunner&) = delete;

    // Load QNN HTP v75 backend + primary context binary (model 0) with 2-slot ION/RAW buffers.
    bool init(const QnnHtpConfig& cfg, std::string* err = nullptr);
    // Load an additional context binary (model 1, e.g. 2.0x ISZ) sharing backend/device/ION buffers.
    bool load_extra_model(const std::string& context_bin_path, std::string* err = nullptr);
    void shutdown();

    bool is_ready() const { return ready_; }
    bool has_model(int idx) const {
        return idx >= 0 && idx < kMaxModels && models_[idx].loaded;
    }
    bool set_active_model(int idx) {
        if (!has_model(idx)) return false;
        active_model_ = idx;
        return true;
    }
    int active_model() const { return active_model_; }

    const std::string& graph_name() const { return models_[active_model_].graph_name; }
    const std::string& mem_mode() const { return mem_mode_; }
    const QnnTensorSpec& input_spec() const { return models_[active_model_].in_spec; }
    const QnnTensorSpec& output_spec() const { return models_[active_model_].out_spec; }
    double init_ms() const { return models_[active_model_].init_ms; }

    // Direct pointers to persistent mapped input/output uFxp_16 buffers (slot 0 or 1, zero memcpy).
    uint16_t* input_buffer(int slot = 0) { return reinterpret_cast<uint16_t*>(in_buf_[slot & 1]); }
    const uint16_t* output_buffer(int slot = 0) const { return reinterpret_cast<const uint16_t*>(out_buf_[slot & 1]); }

    // Execute the active persistent graph on Hexagon HTP v75 using the specified buffer slot.
    bool execute_slot(int slot, double* exec_ms = nullptr, std::string* err = nullptr);
    bool execute(double* exec_ms = nullptr, std::string* err = nullptr) { return execute_slot(0, exec_ms, err); }

    // Dynamically toggle HTP burst voltage corner vs idle power-saver (avoids idle preview heat/drain).
    bool set_power_burst(bool enable);

private:
    struct ModelSlot {
        bool loaded = false;
        std::string graph_name;
        QnnTensorSpec in_spec;
        QnnTensorSpec out_spec;
        double init_ms = 0.0;
        void* ctx_handle = nullptr;
        void* graph_handle = nullptr;
        void* in_mem_handle[kNumSlots] = {nullptr, nullptr};
        void* out_mem_handle[kNumSlots] = {nullptr, nullptr};
    };

    bool ready_ = false;
    int active_model_ = 0;
    std::string mem_mode_ = "NONE";
    ModelSlot models_[kMaxModels];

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
    uint32_t power_cfg_id_ = 0;
    uint32_t rpc_control_latency_ = 100;
    bool has_power_cfg_ = false;
    bool power_burst_active_ = false;
};

}  // namespace sm8650
