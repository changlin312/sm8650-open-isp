#include "qnn_htp_runner.h"

#include "../core/dng_io.h"

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>

#if defined(__ANDROID__) && defined(ENABLE_QNN)
#include <android/log.h>
#include <dlfcn.h>

#include "HTP/QnnHtpDevice.h"
#include "HTP/QnnHtpPerfInfrastructure.h"
#include "QnnCommon.h"
#include "QnnInterface.h"
#include "QnnMem.h"
#include "QnnTypes.h"
#include "System/QnnSystemContext.h"
#include "System/QnnSystemInterface.h"
#endif

namespace sm8650 {

#if defined(__ANDROID__) && defined(ENABLE_QNN)
namespace {

using Clock = std::chrono::steady_clock;

double ms_since(Clock::time_point t0) {
    return std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
}

void qnn_log_callback(const char* fmt, QnnLog_Level_t level, uint64_t /*timestamp*/, va_list args) {
    if (level > QNN_LOG_LEVEL_ERROR) return;
    va_list args_copy;
    va_copy(args_copy, args);
    std::fprintf(stderr, "[QNN-ERR] ");
    std::vfprintf(stderr, fmt, args);
    std::fprintf(stderr, "\n");
    __android_log_vprint(ANDROID_LOG_ERROR, "OpenISP-QNN", fmt, args_copy);
    va_end(args_copy);
}

size_t datatype_bytes(Qnn_DataType_t dt) {
    switch (dt) {
        case QNN_DATATYPE_UFIXED_POINT_16:
        case QNN_DATATYPE_SFIXED_POINT_16:
        case QNN_DATATYPE_FLOAT_16:
        case QNN_DATATYPE_UINT_16:
        case QNN_DATATYPE_INT_16:
            return 2;
        case QNN_DATATYPE_FLOAT_32:
        case QNN_DATATYPE_UINT_32:
        case QNN_DATATYPE_INT_32:
            return 4;
        case QNN_DATATYPE_UFIXED_POINT_8:
        case QNN_DATATYPE_SFIXED_POINT_8:
        case QNN_DATATYPE_UINT_8:
        case QNN_DATATYPE_INT_8:
            return 1;
        default:
            return 2;
    }
}

void extract_tensor_spec(const Qnn_Tensor_t& t, QnnTensorSpec& spec) {
    spec = {};
    if (t.version == QNN_TENSOR_VERSION_2) {
        spec.tensor_version = 2;
        spec.id = t.v2.id;
        spec.name = t.v2.name ? t.v2.name : "";
        spec.rank = t.v2.rank;
        spec.data_type = static_cast<uint32_t>(t.v2.dataType);
        spec.dims.assign(t.v2.dimensions, t.v2.dimensions + t.v2.rank);
        if (t.v2.quantizeParams.quantizationEncoding == QNN_QUANTIZATION_ENCODING_SCALE_OFFSET) {
            spec.scale = static_cast<double>(t.v2.quantizeParams.scaleOffsetEncoding.scale);
            spec.offset = t.v2.quantizeParams.scaleOffsetEncoding.offset;
        }
    } else {
        spec.tensor_version = 1;
        spec.id = t.v1.id;
        spec.name = t.v1.name ? t.v1.name : "";
        spec.rank = t.v1.rank;
        spec.data_type = static_cast<uint32_t>(t.v1.dataType);
        spec.dims.assign(t.v1.dimensions, t.v1.dimensions + t.v1.rank);
        if (t.v1.quantizeParams.quantizationEncoding == QNN_QUANTIZATION_ENCODING_SCALE_OFFSET) {
            spec.scale = static_cast<double>(t.v1.quantizeParams.scaleOffsetEncoding.scale);
            spec.offset = t.v1.quantizeParams.scaleOffsetEncoding.offset;
        }
    }
    spec.num_elements = 1;
    for (uint32_t d : spec.dims) spec.num_elements *= static_cast<size_t>(d);
    spec.byte_size = spec.num_elements * datatype_bytes(static_cast<Qnn_DataType_t>(spec.data_type));
}

void fill_qnn_tensor(Qnn_Tensor_t& t,
                     const QnnTensorSpec& spec,
                     Qnn_TensorType_t type,
                     void* raw_buf,
                     Qnn_MemHandle_t mem_handle) {
    std::memset(&t, 0, sizeof(t));
    if (spec.tensor_version == 2) {
        t.version = QNN_TENSOR_VERSION_2;
        t.v2.id = spec.id;
        t.v2.name = spec.name.c_str();
        t.v2.type = type;
        t.v2.dataFormat = QNN_TENSOR_DATA_FORMAT_FLAT_BUFFER;
        t.v2.dataType = static_cast<Qnn_DataType_t>(spec.data_type);
        t.v2.quantizeParams.encodingDefinition = QNN_DEFINITION_DEFINED;
        t.v2.quantizeParams.quantizationEncoding = QNN_QUANTIZATION_ENCODING_SCALE_OFFSET;
        t.v2.quantizeParams.scaleOffsetEncoding.scale = static_cast<float>(spec.scale);
        t.v2.quantizeParams.scaleOffsetEncoding.offset = spec.offset;
        t.v2.rank = spec.rank;
        t.v2.dimensions = const_cast<uint32_t*>(spec.dims.data());
        if (mem_handle) {
            t.v2.memType = QNN_TENSORMEMTYPE_MEMHANDLE;
            t.v2.memHandle = mem_handle;
        } else {
            t.v2.memType = QNN_TENSORMEMTYPE_RAW;
            t.v2.clientBuf.data = raw_buf;
            t.v2.clientBuf.dataSize = static_cast<uint32_t>(spec.byte_size);
        }
    } else {
        t.version = QNN_TENSOR_VERSION_1;
        t.v1.id = spec.id;
        t.v1.name = spec.name.c_str();
        t.v1.type = type;
        t.v1.dataFormat = QNN_TENSOR_DATA_FORMAT_FLAT_BUFFER;
        t.v1.dataType = static_cast<Qnn_DataType_t>(spec.data_type);
        t.v1.quantizeParams.encodingDefinition = QNN_DEFINITION_DEFINED;
        t.v1.quantizeParams.quantizationEncoding = QNN_QUANTIZATION_ENCODING_SCALE_OFFSET;
        t.v1.quantizeParams.scaleOffsetEncoding.scale = static_cast<float>(spec.scale);
        t.v1.quantizeParams.scaleOffsetEncoding.offset = spec.offset;
        t.v1.rank = spec.rank;
        t.v1.dimensions = const_cast<uint32_t*>(spec.dims.data());
        if (mem_handle) {
            t.v1.memType = QNN_TENSORMEMTYPE_MEMHANDLE;
            t.v1.memHandle = mem_handle;
        } else {
            t.v1.memType = QNN_TENSORMEMTYPE_RAW;
            t.v1.clientBuf.data = raw_buf;
            t.v1.clientBuf.dataSize = static_cast<uint32_t>(spec.byte_size);
        }
    }
}

using RpcmemAllocFn = void* (*)(int heapid, uint32_t flags, int size);
using RpcmemFreeFn = void (*)(void* po);
using RpcmemToFdFn = int (*)(void* po);

}  // namespace

QnnHtpRunner::~QnnHtpRunner() {
    shutdown();
}

bool QnnHtpRunner::init(const QnnHtpConfig& cfg, std::string* err) {
    shutdown();
    auto t0 = Clock::now();

    // 1. Read context binary bytes
    std::vector<uint8_t> bin_bytes;
    if (!read_file_bytes(cfg.context_bin_path, bin_bytes, err)) return false;

    // 2. Load QNN System library and inspect context binary metadata
    lib_sys_ = dlopen(cfg.system_so.c_str(), RTLD_NOW | RTLD_LOCAL);
    if (!lib_sys_) {
        if (err) *err = "dlopen " + cfg.system_so + " failed: " + (dlerror() ? dlerror() : "unknown");
        return false;
    }
    using GetSysProvidersFn = Qnn_ErrorHandle_t (*)(const QnnSystemInterface_t***, uint32_t*);
    auto get_sys_providers = reinterpret_cast<GetSysProvidersFn>(dlsym(lib_sys_, "QnnSystemInterface_getProviders"));
    if (!get_sys_providers) {
        if (err) *err = "QnnSystemInterface_getProviders not found";
        shutdown();
        return false;
    }
    const QnnSystemInterface_t** sys_provs = nullptr;
    uint32_t num_sys_provs = 0;
    if (get_sys_providers(&sys_provs, &num_sys_provs) != QNN_SUCCESS || num_sys_provs == 0) {
        if (err) *err = "QnnSystemInterface_getProviders returned no providers";
        shutdown();
        return false;
    }
    const auto& sys_api = sys_provs[0]->QNN_SYSTEM_INTERFACE_VER_NAME;

    QnnSystemContext_Handle_t sys_ctx = nullptr;
    if (sys_api.systemContextCreate(&sys_ctx) != QNN_SUCCESS) {
        if (err) *err = "systemContextCreate failed";
        shutdown();
        return false;
    }
    const QnnSystemContext_BinaryInfo_t* bin_info = nullptr;
    Qnn_ContextBinarySize_t bin_info_sz = 0;
    if (sys_api.systemContextGetBinaryInfo(sys_ctx, bin_bytes.data(), bin_bytes.size(),
                                           &bin_info, &bin_info_sz) != QNN_SUCCESS || !bin_info) {
        sys_api.systemContextFree(sys_ctx);
        if (err) *err = "systemContextGetBinaryInfo failed";
        shutdown();
        return false;
    }

    uint32_t num_graphs = 0;
    QnnSystemContext_GraphInfo_t* graphs = nullptr;
    if (bin_info->version == QNN_SYSTEM_CONTEXT_BINARY_INFO_VERSION_3) {
        num_graphs = bin_info->contextBinaryInfoV3.numGraphs;
        graphs = bin_info->contextBinaryInfoV3.graphs;
    } else if (bin_info->version == QNN_SYSTEM_CONTEXT_BINARY_INFO_VERSION_2) {
        num_graphs = bin_info->contextBinaryInfoV2.numGraphs;
        graphs = bin_info->contextBinaryInfoV2.graphs;
    } else {
        num_graphs = bin_info->contextBinaryInfoV1.numGraphs;
        graphs = bin_info->contextBinaryInfoV1.graphs;
    }
    if (num_graphs == 0 || !graphs) {
        sys_api.systemContextFree(sys_ctx);
        if (err) *err = "No graphs found in context binary";
        shutdown();
        return false;
    }

    const QnnSystemContext_GraphInfo_t& g0 = graphs[0];
    Qnn_Tensor_t* g_ins = nullptr;
    Qnn_Tensor_t* g_outs = nullptr;
    uint32_t n_ins = 0, n_outs = 0;
    auto& m0 = models_[0];
    if (g0.version == QNN_SYSTEM_CONTEXT_GRAPH_INFO_VERSION_3) {
        m0.graph_name = g0.graphInfoV3.graphName ? g0.graphInfoV3.graphName : "";
        n_ins = g0.graphInfoV3.numGraphInputs;
        g_ins = g0.graphInfoV3.graphInputs;
        n_outs = g0.graphInfoV3.numGraphOutputs;
        g_outs = g0.graphInfoV3.graphOutputs;
    } else if (g0.version == QNN_SYSTEM_CONTEXT_GRAPH_INFO_VERSION_2) {
        m0.graph_name = g0.graphInfoV2.graphName ? g0.graphInfoV2.graphName : "";
        n_ins = g0.graphInfoV2.numGraphInputs;
        g_ins = g0.graphInfoV2.graphInputs;
        n_outs = g0.graphInfoV2.numGraphOutputs;
        g_outs = g0.graphInfoV2.graphOutputs;
    } else {
        m0.graph_name = g0.graphInfoV1.graphName ? g0.graphInfoV1.graphName : "";
        n_ins = g0.graphInfoV1.numGraphInputs;
        g_ins = g0.graphInfoV1.graphInputs;
        n_outs = g0.graphInfoV1.numGraphOutputs;
        g_outs = g0.graphInfoV1.graphOutputs;
    }
    if (n_ins != 1 || n_outs != 1) {
        sys_api.systemContextFree(sys_ctx);
        if (err) *err = "Graph must have exactly 1 input and 1 output";
        shutdown();
        return false;
    }
    extract_tensor_spec(g_ins[0], m0.in_spec);
    extract_tensor_spec(g_outs[0], m0.out_spec);
    sys_api.systemContextFree(sys_ctx);

    if (m0.in_spec.data_type != QNN_DATATYPE_UFIXED_POINT_16 ||
        m0.out_spec.data_type != QNN_DATATYPE_UFIXED_POINT_16 ||
        m0.in_spec.rank != 4 || m0.out_spec.rank != 4) {
        if (err) *err = "Primary model must be rank-4 uFxp_16 IO";
        shutdown();
        return false;
    }

    // 3. Load QNN HTP backend
    lib_htp_ = dlopen(cfg.backend_so.c_str(), RTLD_NOW | RTLD_LOCAL);
    if (!lib_htp_) {
        if (err) *err = "dlopen " + cfg.backend_so + " failed: " + (dlerror() ? dlerror() : "unknown");
        shutdown();
        return false;
    }
    using GetProvidersFn = Qnn_ErrorHandle_t (*)(const QnnInterface_t***, uint32_t*);
    auto get_providers = reinterpret_cast<GetProvidersFn>(dlsym(lib_htp_, "QnnInterface_getProviders"));
    if (!get_providers) {
        if (err) *err = "QnnInterface_getProviders not found in " + cfg.backend_so;
        shutdown();
        return false;
    }
    const QnnInterface_t** provs = nullptr;
    uint32_t num_provs = 0;
    if (get_providers(&provs, &num_provs) != QNN_SUCCESS || num_provs == 0) {
        if (err) *err = "QnnInterface_getProviders returned no providers";
        shutdown();
        return false;
    }
    const auto* iface = &provs[0]->QNN_INTERFACE_VER_NAME;
    qnn_iface_ = const_cast<void*>(static_cast<const void*>(iface));

    // 4. Create logger, backend, device
    Qnn_LogHandle_t log_h = nullptr;
    if (iface->logCreate) {
        iface->logCreate(qnn_log_callback, QNN_LOG_LEVEL_ERROR, &log_h);
        log_handle_ = log_h;
    }

    Qnn_BackendHandle_t be_h = nullptr;
    Qnn_ErrorHandle_t qrc = iface->backendCreate(log_h, nullptr, &be_h);
    if (qrc != QNN_SUCCESS || !be_h) {
        if (err) *err = "QnnBackend_create failed (rc=" + std::to_string(qrc) + ")";
        shutdown();
        return false;
    }
    backend_handle_ = be_h;

    if (iface->deviceCreate) {
        Qnn_DeviceHandle_t dev_h = nullptr;
        qrc = iface->deviceCreate(log_h, nullptr, &dev_h);
        if (qrc == QNN_SUCCESS && dev_h) {
            device_handle_ = dev_h;
        }
    }

    // 5. Create HTP power config ID (start in idle power-saver; boost dynamically per burst)
    rpc_control_latency_ = cfg.rpc_control_latency;
    if (cfg.perf_burst && iface->deviceGetInfrastructure) {
        QnnDevice_Infrastructure_t infra = nullptr;
        if (iface->deviceGetInfrastructure(&infra) == QNN_SUCCESS && infra) {
            auto* htp_infra = reinterpret_cast<QnnHtpDevice_Infrastructure_t*>(infra);
            if (htp_infra->infraType == QNN_HTP_DEVICE_INFRASTRUCTURE_TYPE_PERF) {
                const auto& perf = htp_infra->perfInfra;
                uint32_t p_id = 0;
                if (perf.createPowerConfigId && perf.setPowerConfig &&
                    perf.createPowerConfigId(0, 0, &p_id) == QNN_SUCCESS) {
                    power_cfg_id_ = p_id;
                    has_power_cfg_ = true;
                    power_burst_active_ = false;
                    set_power_burst(false);
                }
            }
        }
    }

    // 6. Create context from binary & retrieve persistent graph (model slot 0)
    Qnn_ContextHandle_t ctx_h = nullptr;
    qrc = iface->contextCreateFromBinary(
        be_h, static_cast<Qnn_DeviceHandle_t>(device_handle_), nullptr,
        bin_bytes.data(), bin_bytes.size(), &ctx_h, nullptr);
    if (qrc != QNN_SUCCESS || !ctx_h) {
        if (err) *err = "QnnContext_createFromBinary failed (rc=" + std::to_string(qrc) + ")";
        shutdown();
        return false;
    }
    m0.ctx_handle = ctx_h;

    Qnn_GraphHandle_t g_h = nullptr;
    qrc = iface->graphRetrieve(ctx_h, m0.graph_name.c_str(), &g_h);
    if (qrc != QNN_SUCCESS || !g_h) {
        if (err) *err = "QnnGraph_retrieve(" + m0.graph_name + ") failed (rc=" + std::to_string(qrc) + ")";
        shutdown();
        return false;
    }
    m0.graph_handle = g_h;

    // 7. Allocate 2-slot double-buffered persistent IO buffers: prefer rpcmem/ION zero-copy, fallback to RAW
    bool ion_ok = false;
    if (cfg.use_ion_zero_copy && iface->memRegister) {
        const char* rpc_candidates[] = {"libcdsprpc.so", "/vendor/lib64/libcdsprpc.so"};
        for (const char* p : rpc_candidates) {
            lib_rpc_ = dlopen(p, RTLD_NOW | RTLD_LOCAL);
            if (lib_rpc_) break;
        }
        if (lib_rpc_) {
            auto fn_alloc = reinterpret_cast<RpcmemAllocFn>(dlsym(lib_rpc_, "rpcmem_alloc"));
            auto fn_free = reinterpret_cast<RpcmemFreeFn>(dlsym(lib_rpc_, "rpcmem_free"));
            auto fn_to_fd = reinterpret_cast<RpcmemToFdFn>(dlsym(lib_rpc_, "rpcmem_to_fd"));
            if (fn_alloc && fn_free && fn_to_fd) {
                void* ib[kNumSlots] = {nullptr, nullptr};
                void* ob[kNumSlots] = {nullptr, nullptr};
                int ifd[kNumSlots] = {-1, -1};
                int ofd[kNumSlots] = {-1, -1};
                bool alloc_ok = true;
                for (int s = 0; s < kNumSlots; ++s) {
                    ib[s] = fn_alloc(25 /* RPCMEM_HEAP_ID_SYSTEM */, 1 /* RPCMEM_DEFAULT_FLAGS */,
                                     static_cast<int>(m0.in_spec.byte_size));
                    ob[s] = fn_alloc(25, 1, static_cast<int>(m0.out_spec.byte_size));
                    if (!ib[s] || !ob[s]) { alloc_ok = false; break; }
                    ifd[s] = fn_to_fd(ib[s]);
                    ofd[s] = fn_to_fd(ob[s]);
                    if (ifd[s] < 0 || ofd[s] < 0) { alloc_ok = false; break; }
                }
                if (alloc_ok) {
                    Qnn_MemDescriptor_t descs[kNumSlots * 2];
                    Qnn_MemHandle_t handles[kNumSlots * 2];
                    for (int s = 0; s < kNumSlots; ++s) {
                        descs[s * 2] = QNN_MEM_DESCRIPTOR_INIT;
                        descs[s * 2].memShape.numDim = m0.in_spec.rank;
                        descs[s * 2].memShape.dimSize = m0.in_spec.dims.data();
                        descs[s * 2].dataType = static_cast<Qnn_DataType_t>(m0.in_spec.data_type);
                        descs[s * 2].memType = QNN_MEM_TYPE_ION;
                        descs[s * 2].ionInfo.fd = ifd[s];

                        descs[s * 2 + 1] = QNN_MEM_DESCRIPTOR_INIT;
                        descs[s * 2 + 1].memShape.numDim = m0.out_spec.rank;
                        descs[s * 2 + 1].memShape.dimSize = m0.out_spec.dims.data();
                        descs[s * 2 + 1].dataType = static_cast<Qnn_DataType_t>(m0.out_spec.data_type);
                        descs[s * 2 + 1].memType = QNN_MEM_TYPE_ION;
                        descs[s * 2 + 1].ionInfo.fd = ofd[s];

                        handles[s * 2] = nullptr;
                        handles[s * 2 + 1] = nullptr;
                    }
                    if (iface->memRegister(ctx_h, descs, kNumSlots * 2, handles) == QNN_SUCCESS) {
                        bool all_valid = true;
                        for (int i = 0; i < kNumSlots * 2; ++i) {
                            if (!handles[i]) all_valid = false;
                        }
                        if (all_valid) {
                            for (int s = 0; s < kNumSlots; ++s) {
                                in_buf_[s] = ib[s];
                                out_buf_[s] = ob[s];
                                in_fd_[s] = ifd[s];
                                out_fd_[s] = ofd[s];
                                m0.in_mem_handle[s] = handles[s * 2];
                                m0.out_mem_handle[s] = handles[s * 2 + 1];
                            }
                            buf_is_rpcmem_ = true;
                            ion_ok = true;
                            mem_mode_ = "ION_ZERO_COPY";
                        } else if (iface->memDeRegister) {
                            for (int i = 0; i < kNumSlots * 2; ++i) {
                                if (handles[i]) iface->memDeRegister(&handles[i], 1);
                            }
                        }
                    }
                }
                if (!ion_ok) {
                    for (int s = 0; s < kNumSlots; ++s) {
                        if (ib[s]) fn_free(ib[s]);
                        if (ob[s]) fn_free(ob[s]);
                    }
                }
            }
        }
    }

    if (!ion_ok) {
        for (int s = 0; s < kNumSlots; ++s) {
            if (posix_memalign(&in_buf_[s], 64, m0.in_spec.byte_size) != 0 ||
                posix_memalign(&out_buf_[s], 64, m0.out_spec.byte_size) != 0) {
                if (err) *err = "Failed to allocate aligned RAW IO buffers";
                shutdown();
                return false;
            }
        }
        buf_is_rpcmem_ = false;
        mem_mode_ = "RAW_REUSED";
    }

    for (int s = 0; s < kNumSlots; ++s) {
        std::memset(in_buf_[s], 0, m0.in_spec.byte_size);
        std::memset(out_buf_[s], 0, m0.out_spec.byte_size);
    }

    m0.init_ms = ms_since(t0);
    m0.loaded = true;
    active_model_ = 0;
    ready_ = true;
    return true;
}

bool QnnHtpRunner::load_extra_model(const std::string& context_bin_path, std::string* err) {
    if (!ready_ || !qnn_iface_ || !lib_sys_ || !backend_handle_) {
        if (err) *err = "QnnHtpRunner::load_extra_model: primary model not initialized";
        return false;
    }
    auto& m0 = models_[0];
    auto& m1 = models_[1];
    if (m1.loaded) {
        if (err) *err = "QnnHtpRunner::load_extra_model: slot 1 already loaded";
        return false;
    }

    auto t0 = Clock::now();
    std::vector<uint8_t> bin_bytes;
    if (!read_file_bytes(context_bin_path, bin_bytes, err)) return false;

    using GetSysProvidersFn = Qnn_ErrorHandle_t (*)(const QnnSystemInterface_t***, uint32_t*);
    auto get_sys_providers = reinterpret_cast<GetSysProvidersFn>(dlsym(lib_sys_, "QnnSystemInterface_getProviders"));
    if (!get_sys_providers) {
        if (err) *err = "QnnSystemInterface_getProviders not found";
        return false;
    }
    const QnnSystemInterface_t** sys_provs = nullptr;
    uint32_t num_sys_provs = 0;
    if (get_sys_providers(&sys_provs, &num_sys_provs) != QNN_SUCCESS || num_sys_provs == 0) {
        if (err) *err = "QnnSystemInterface_getProviders returned no providers";
        return false;
    }
    const auto& sys_api = sys_provs[0]->QNN_SYSTEM_INTERFACE_VER_NAME;

    QnnSystemContext_Handle_t sys_ctx = nullptr;
    if (sys_api.systemContextCreate(&sys_ctx) != QNN_SUCCESS) {
        if (err) *err = "systemContextCreate failed (extra model)";
        return false;
    }
    const QnnSystemContext_BinaryInfo_t* bin_info = nullptr;
    Qnn_ContextBinarySize_t bin_info_sz = 0;
    if (sys_api.systemContextGetBinaryInfo(sys_ctx, bin_bytes.data(), bin_bytes.size(),
                                           &bin_info, &bin_info_sz) != QNN_SUCCESS || !bin_info) {
        sys_api.systemContextFree(sys_ctx);
        if (err) *err = "systemContextGetBinaryInfo failed (extra model)";
        return false;
    }
    uint32_t num_graphs = 0;
    QnnSystemContext_GraphInfo_t* graphs = nullptr;
    if (bin_info->version == QNN_SYSTEM_CONTEXT_BINARY_INFO_VERSION_3) {
        num_graphs = bin_info->contextBinaryInfoV3.numGraphs;
        graphs = bin_info->contextBinaryInfoV3.graphs;
    } else if (bin_info->version == QNN_SYSTEM_CONTEXT_BINARY_INFO_VERSION_2) {
        num_graphs = bin_info->contextBinaryInfoV2.numGraphs;
        graphs = bin_info->contextBinaryInfoV2.graphs;
    } else {
        num_graphs = bin_info->contextBinaryInfoV1.numGraphs;
        graphs = bin_info->contextBinaryInfoV1.graphs;
    }
    if (num_graphs == 0 || !graphs) {
        sys_api.systemContextFree(sys_ctx);
        if (err) *err = "No graphs found in extra context binary";
        return false;
    }
    const QnnSystemContext_GraphInfo_t& g0 = graphs[0];
    Qnn_Tensor_t* g_ins = nullptr;
    Qnn_Tensor_t* g_outs = nullptr;
    uint32_t n_ins = 0, n_outs = 0;
    if (g0.version == QNN_SYSTEM_CONTEXT_GRAPH_INFO_VERSION_3) {
        m1.graph_name = g0.graphInfoV3.graphName ? g0.graphInfoV3.graphName : "";
        n_ins = g0.graphInfoV3.numGraphInputs;
        g_ins = g0.graphInfoV3.graphInputs;
        n_outs = g0.graphInfoV3.numGraphOutputs;
        g_outs = g0.graphInfoV3.graphOutputs;
    } else if (g0.version == QNN_SYSTEM_CONTEXT_GRAPH_INFO_VERSION_2) {
        m1.graph_name = g0.graphInfoV2.graphName ? g0.graphInfoV2.graphName : "";
        n_ins = g0.graphInfoV2.numGraphInputs;
        g_ins = g0.graphInfoV2.graphInputs;
        n_outs = g0.graphInfoV2.numGraphOutputs;
        g_outs = g0.graphInfoV2.graphOutputs;
    } else {
        m1.graph_name = g0.graphInfoV1.graphName ? g0.graphInfoV1.graphName : "";
        n_ins = g0.graphInfoV1.numGraphInputs;
        g_ins = g0.graphInfoV1.graphInputs;
        n_outs = g0.graphInfoV1.numGraphOutputs;
        g_outs = g0.graphInfoV1.graphOutputs;
    }
    if (n_ins != 1 || n_outs != 1) {
        sys_api.systemContextFree(sys_ctx);
        if (err) *err = "Extra graph must have exactly 1 input and 1 output";
        return false;
    }
    extract_tensor_spec(g_ins[0], m1.in_spec);
    extract_tensor_spec(g_outs[0], m1.out_spec);
    sys_api.systemContextFree(sys_ctx);

    if (m1.in_spec.byte_size != m0.in_spec.byte_size ||
        m1.out_spec.byte_size != m0.out_spec.byte_size ||
        m1.in_spec.data_type != m0.in_spec.data_type ||
        m1.out_spec.data_type != m0.out_spec.data_type ||
        m1.in_spec.rank != m0.in_spec.rank ||
        m1.out_spec.rank != m0.out_spec.rank ||
        m1.in_spec.dims != m0.in_spec.dims ||
        m1.out_spec.dims != m0.out_spec.dims) {
        if (err) *err = "Extra model IO spec (dtype/rank/dims/size) mismatch vs primary model";
        return false;
    }

    const auto* iface = static_cast<const QNN_INTERFACE_VER_TYPE*>(qnn_iface_);
    Qnn_ContextHandle_t ctx_h = nullptr;
    Qnn_ErrorHandle_t qrc = iface->contextCreateFromBinary(
        static_cast<Qnn_BackendHandle_t>(backend_handle_),
        static_cast<Qnn_DeviceHandle_t>(device_handle_),
        nullptr, bin_bytes.data(), bin_bytes.size(), &ctx_h, nullptr);
    if (qrc != QNN_SUCCESS || !ctx_h) {
        if (err) *err = "Extra QnnContext_createFromBinary failed (rc=" + std::to_string(qrc) + ")";
        return false;
    }

    Qnn_GraphHandle_t g_h = nullptr;
    qrc = iface->graphRetrieve(ctx_h, m1.graph_name.c_str(), &g_h);
    if (qrc != QNN_SUCCESS || !g_h) {
        if (iface->contextFree) iface->contextFree(ctx_h, nullptr);
        if (err) *err = "Extra QnnGraph_retrieve(" + m1.graph_name + ") failed (rc=" + std::to_string(qrc) + ")";
        return false;
    }

    if (buf_is_rpcmem_ && iface->memRegister) {
        Qnn_MemDescriptor_t descs[kNumSlots * 2];
        Qnn_MemHandle_t handles[kNumSlots * 2];
        for (int s = 0; s < kNumSlots; ++s) {
            descs[s * 2] = QNN_MEM_DESCRIPTOR_INIT;
            descs[s * 2].memShape.numDim = m1.in_spec.rank;
            descs[s * 2].memShape.dimSize = m1.in_spec.dims.data();
            descs[s * 2].dataType = static_cast<Qnn_DataType_t>(m1.in_spec.data_type);
            descs[s * 2].memType = QNN_MEM_TYPE_ION;
            descs[s * 2].ionInfo.fd = in_fd_[s];

            descs[s * 2 + 1] = QNN_MEM_DESCRIPTOR_INIT;
            descs[s * 2 + 1].memShape.numDim = m1.out_spec.rank;
            descs[s * 2 + 1].memShape.dimSize = m1.out_spec.dims.data();
            descs[s * 2 + 1].dataType = static_cast<Qnn_DataType_t>(m1.out_spec.data_type);
            descs[s * 2 + 1].memType = QNN_MEM_TYPE_ION;
            descs[s * 2 + 1].ionInfo.fd = out_fd_[s];

            handles[s * 2] = nullptr;
            handles[s * 2 + 1] = nullptr;
        }
        if (iface->memRegister(ctx_h, descs, kNumSlots * 2, handles) == QNN_SUCCESS) {
            bool all_valid = true;
            for (int i = 0; i < kNumSlots * 2; ++i) {
                if (!handles[i]) all_valid = false;
            }
            if (all_valid) {
                for (int s = 0; s < kNumSlots; ++s) {
                    m1.in_mem_handle[s] = handles[s * 2];
                    m1.out_mem_handle[s] = handles[s * 2 + 1];
                }
            } else if (iface->memDeRegister) {
                for (int i = 0; i < kNumSlots * 2; ++i) {
                    if (handles[i]) iface->memDeRegister(&handles[i], 1);
                }
            }
        }
    }

    m1.ctx_handle = ctx_h;
    m1.graph_handle = g_h;
    m1.init_ms = ms_since(t0);
    m1.loaded = true;
    return true;
}

bool QnnHtpRunner::set_power_burst(bool enable) {
    if (!has_power_cfg_ || !qnn_iface_) return false;
    const auto* iface = static_cast<const QNN_INTERFACE_VER_TYPE*>(qnn_iface_);
    if (!iface->deviceGetInfrastructure) return false;
    QnnDevice_Infrastructure_t infra = nullptr;
    if (iface->deviceGetInfrastructure(&infra) != QNN_SUCCESS || !infra) return false;
    auto* htp_infra = reinterpret_cast<QnnHtpDevice_Infrastructure_t*>(infra);
    if (htp_infra->infraType != QNN_HTP_DEVICE_INFRASTRUCTURE_TYPE_PERF ||
        !htp_infra->perfInfra.setPowerConfig) {
        return false;
    }

    QnnHtpPerfInfrastructure_PowerConfig_t dcvs = QNN_HTP_PERF_INFRASTRUCTURE_POWER_CONFIG_INIT;
    dcvs.option = QNN_HTP_PERF_INFRASTRUCTURE_POWER_CONFIGOPTION_DCVS_V3;
    dcvs.dcvsV3Config.contextId = power_cfg_id_;
    dcvs.dcvsV3Config.setDcvsEnable = 1;
    dcvs.dcvsV3Config.setSleepLatency = 1;
    dcvs.dcvsV3Config.setSleepDisable = 1;
    dcvs.dcvsV3Config.setBusParams = 1;
    dcvs.dcvsV3Config.setCoreParams = 1;

    if (enable) {
        dcvs.dcvsV3Config.dcvsEnable = 0;  // Disable throttling during active Stage 2 burst
        dcvs.dcvsV3Config.powerMode = QNN_HTP_PERF_INFRASTRUCTURE_POWERMODE_PERFORMANCE_MODE;
        dcvs.dcvsV3Config.sleepLatency = 40;
        dcvs.dcvsV3Config.sleepDisable = 1;
        dcvs.dcvsV3Config.busVoltageCornerMin = DCVS_VOLTAGE_VCORNER_MAX_VOLTAGE_CORNER;
        dcvs.dcvsV3Config.busVoltageCornerTarget = DCVS_VOLTAGE_VCORNER_MAX_VOLTAGE_CORNER;
        dcvs.dcvsV3Config.busVoltageCornerMax = DCVS_VOLTAGE_VCORNER_MAX_VOLTAGE_CORNER;
        dcvs.dcvsV3Config.coreVoltageCornerMin = DCVS_VOLTAGE_VCORNER_MAX_VOLTAGE_CORNER;
        dcvs.dcvsV3Config.coreVoltageCornerTarget = DCVS_VOLTAGE_VCORNER_MAX_VOLTAGE_CORNER;
        dcvs.dcvsV3Config.coreVoltageCornerMax = DCVS_VOLTAGE_VCORNER_MAX_VOLTAGE_CORNER;

        QnnHtpPerfInfrastructure_PowerConfig_t rpc = QNN_HTP_PERF_INFRASTRUCTURE_POWER_CONFIG_INIT;
        rpc.option = QNN_HTP_PERF_INFRASTRUCTURE_POWER_CONFIGOPTION_RPC_CONTROL_LATENCY;
        rpc.rpcControlLatencyConfig = rpc_control_latency_;

        QnnHtpPerfInfrastructure_PowerConfig_t poll = QNN_HTP_PERF_INFRASTRUCTURE_POWER_CONFIG_INIT;
        poll.option = QNN_HTP_PERF_INFRASTRUCTURE_POWER_CONFIGOPTION_RPC_POLLING_TIME;
        poll.rpcPollingTimeConfig = 9999;

        const QnnHtpPerfInfrastructure_PowerConfig_t* cfgs[] = {&dcvs, &rpc, &poll, nullptr};
        if (htp_infra->perfInfra.setPowerConfig(power_cfg_id_, cfgs) == QNN_SUCCESS) {
            power_burst_active_ = true;
            return true;
        }
        return false;
    } else {
        // Release HTP/bus back to DCVS power-saver during viewfinder idle
        dcvs.dcvsV3Config.dcvsEnable = 1;
        dcvs.dcvsV3Config.powerMode = QNN_HTP_PERF_INFRASTRUCTURE_POWERMODE_POWER_SAVER_MODE;
        dcvs.dcvsV3Config.sleepLatency = 1000;
        dcvs.dcvsV3Config.sleepDisable = 0;
        dcvs.dcvsV3Config.busVoltageCornerMin = DCVS_VOLTAGE_CORNER_DISABLE;
        dcvs.dcvsV3Config.busVoltageCornerTarget = DCVS_VOLTAGE_VCORNER_NOM;
        dcvs.dcvsV3Config.busVoltageCornerMax = DCVS_VOLTAGE_VCORNER_TURBO;
        dcvs.dcvsV3Config.coreVoltageCornerMin = DCVS_VOLTAGE_CORNER_DISABLE;
        dcvs.dcvsV3Config.coreVoltageCornerTarget = DCVS_VOLTAGE_VCORNER_NOM;
        dcvs.dcvsV3Config.coreVoltageCornerMax = DCVS_VOLTAGE_VCORNER_TURBO;

        QnnHtpPerfInfrastructure_PowerConfig_t poll = QNN_HTP_PERF_INFRASTRUCTURE_POWER_CONFIG_INIT;
        poll.option = QNN_HTP_PERF_INFRASTRUCTURE_POWER_CONFIGOPTION_RPC_POLLING_TIME;
        poll.rpcPollingTimeConfig = 0;

        const QnnHtpPerfInfrastructure_PowerConfig_t* cfgs[] = {&dcvs, &poll, nullptr};
        if (htp_infra->perfInfra.setPowerConfig(power_cfg_id_, cfgs) == QNN_SUCCESS) {
            power_burst_active_ = false;
            return true;
        }
        return false;
    }
}

bool QnnHtpRunner::execute_slot(int slot, double* exec_ms, std::string* err) {
    if (!ready_ || !models_[active_model_].loaded) {
        if (err) *err = "QnnHtpRunner not initialized";
        return false;
    }
    const int s = slot & 1;
    const auto& m = models_[active_model_];
    const auto* iface = static_cast<const QNN_INTERFACE_VER_TYPE*>(qnn_iface_);
    Qnn_Tensor_t in_t, out_t;
    fill_qnn_tensor(in_t, m.in_spec, QNN_TENSOR_TYPE_APP_WRITE,
                    in_buf_[s], static_cast<Qnn_MemHandle_t>(m.in_mem_handle[s]));
    fill_qnn_tensor(out_t, m.out_spec, QNN_TENSOR_TYPE_APP_READ,
                    out_buf_[s], static_cast<Qnn_MemHandle_t>(m.out_mem_handle[s]));

    auto t0 = Clock::now();
    Qnn_ErrorHandle_t qrc = iface->graphExecute(
        static_cast<Qnn_GraphHandle_t>(m.graph_handle), &in_t, 1, &out_t, 1, nullptr, nullptr);
    double dt = ms_since(t0);
    if (exec_ms) *exec_ms = dt;
    if (qrc != QNN_SUCCESS) {
        if (err) *err = "QnnGraph_execute failed (rc=" + std::to_string(qrc) + ")";
        return false;
    }
    return true;
}

void QnnHtpRunner::shutdown() {
    if (qnn_iface_) {
        const auto* iface = static_cast<const QNN_INTERFACE_VER_TYPE*>(qnn_iface_);
        for (int mi = kMaxModels - 1; mi >= 0; --mi) {
            auto& m = models_[mi];
            Qnn_MemHandle_t handles[kNumSlots * 2];
            uint32_t cnt = 0;
            for (int s = 0; s < kNumSlots; ++s) {
                if (m.in_mem_handle[s]) handles[cnt++] = static_cast<Qnn_MemHandle_t>(m.in_mem_handle[s]);
                if (m.out_mem_handle[s]) handles[cnt++] = static_cast<Qnn_MemHandle_t>(m.out_mem_handle[s]);
                m.in_mem_handle[s] = nullptr;
                m.out_mem_handle[s] = nullptr;
            }
            if (cnt > 0 && iface->memDeRegister) iface->memDeRegister(handles, cnt);
            if (m.ctx_handle && iface->contextFree) {
                iface->contextFree(static_cast<Qnn_ContextHandle_t>(m.ctx_handle), nullptr);
                m.ctx_handle = nullptr;
            }
            m.graph_handle = nullptr;
            m.loaded = false;
        }
        if (has_power_cfg_ && iface->deviceGetInfrastructure) {
            QnnDevice_Infrastructure_t infra = nullptr;
            if (iface->deviceGetInfrastructure(&infra) == QNN_SUCCESS && infra) {
                auto* htp_infra = reinterpret_cast<QnnHtpDevice_Infrastructure_t*>(infra);
                if (htp_infra->infraType == QNN_HTP_DEVICE_INFRASTRUCTURE_TYPE_PERF &&
                    htp_infra->perfInfra.destroyPowerConfigId) {
                    htp_infra->perfInfra.destroyPowerConfigId(power_cfg_id_);
                }
            }
            has_power_cfg_ = false;
        }
        if (device_handle_ && iface->deviceFree) {
            iface->deviceFree(static_cast<Qnn_DeviceHandle_t>(device_handle_));
            device_handle_ = nullptr;
        }
        if (backend_handle_ && iface->backendFree) {
            iface->backendFree(static_cast<Qnn_BackendHandle_t>(backend_handle_));
            backend_handle_ = nullptr;
        }
        if (log_handle_ && iface->logFree) {
            iface->logFree(static_cast<Qnn_LogHandle_t>(log_handle_));
            log_handle_ = nullptr;
        }
        qnn_iface_ = nullptr;
    }

    if (buf_is_rpcmem_ && lib_rpc_) {
        auto fn_free = reinterpret_cast<RpcmemFreeFn>(dlsym(lib_rpc_, "rpcmem_free"));
        if (fn_free) {
            for (int s = 0; s < kNumSlots; ++s) {
                if (in_buf_[s]) fn_free(in_buf_[s]);
                if (out_buf_[s]) fn_free(out_buf_[s]);
            }
        }
    } else {
        for (int s = 0; s < kNumSlots; ++s) {
            std::free(in_buf_[s]);
            std::free(out_buf_[s]);
        }
    }
    for (int s = 0; s < kNumSlots; ++s) {
        in_buf_[s] = out_buf_[s] = nullptr;
        in_fd_[s] = out_fd_[s] = -1;
    }
    buf_is_rpcmem_ = false;
    active_model_ = 0;

    if (lib_rpc_) { dlclose(lib_rpc_); lib_rpc_ = nullptr; }
    if (lib_htp_) { dlclose(lib_htp_); lib_htp_ = nullptr; }
    if (lib_sys_) { dlclose(lib_sys_); lib_sys_ = nullptr; }
    ready_ = false;
    mem_mode_ = "NONE";
}

#else
// Host / non-QNN stub so core & CPU pipeline code compiles cleanly on Windows/Linux host.
QnnHtpRunner::~QnnHtpRunner() = default;
bool QnnHtpRunner::init(const QnnHtpConfig&, std::string* err) {
    if (err) *err = "QNN HTP backend is disabled in this build (ENABLE_QNN=OFF)";
    return false;
}
bool QnnHtpRunner::load_extra_model(const std::string&, std::string* err) {
    if (err) *err = "QNN HTP backend is disabled in this build (ENABLE_QNN=OFF)";
    return false;
}
void QnnHtpRunner::shutdown() {}
bool QnnHtpRunner::execute_slot(int, double*, std::string* err) {
    if (err) *err = "QNN HTP backend is disabled in this build";
    return false;
}
bool QnnHtpRunner::set_power_burst(bool) { return false; }
#endif

}  // namespace sm8650
