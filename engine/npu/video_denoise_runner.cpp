#include "video_denoise_runner.h"

#include "../core/dng_io.h"

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <sstream>
#include <vector>

#if defined(__ANDROID__) && defined(ENABLE_QNN) && defined(ENABLE_VIDEO_GL_NPU)
#include <EGL/egl.h>
#include <EGL/eglext.h>
#include <GLES3/gl3.h>
#include <GLES2/gl2ext.h>
#include <android/hardware_buffer.h>
#include <android/log.h>
#include <dlfcn.h>

namespace {
struct LocalNativeHandle {
    int version;
    int numFds;
    int numInts;
    int data[1];
};
using AhbGetNativeHandleFn = const LocalNativeHandle* (*)(const AHardwareBuffer* buffer);
}  // namespace

#include "HTP/QnnHtpDevice.h"
#include "HTP/QnnHtpPerfInfrastructure.h"
#include "QnnCommon.h"
#include "QnnInterface.h"
#include "QnnMem.h"
#include "QnnTypes.h"
#include "System/QnnSystemContext.h"
#include "System/QnnSystemInterface.h"

#define VD_LOGI(...) __android_log_print(ANDROID_LOG_INFO, "OpenISP_VideoNPU", __VA_ARGS__)
#define VD_LOGE(...) __android_log_print(ANDROID_LOG_ERROR, "OpenISP_VideoNPU", __VA_ARGS__)

namespace sm8650 {
namespace {

using Clock = std::chrono::steady_clock;

double ms_since(Clock::time_point t0) {
    return std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
}

void vd_qnn_log(const char* fmt, QnnLog_Level_t level, uint64_t, va_list args) {
    if (level > QNN_LOG_LEVEL_ERROR) return;
    __android_log_vprint(ANDROID_LOG_ERROR, "OpenISP_VideoNPU_QNN", fmt, args);
}

struct TensorSpecLocal {
    uint32_t id = 0;
    uint32_t version = 1;
    std::string name;
    uint32_t rank = 4;
    std::vector<uint32_t> dims;
    uint32_t data_type = QNN_DATATYPE_UFIXED_POINT_8;
    double scale = 1.0;
    int32_t offset = 0;
    size_t byte_size = 0;
};

struct VideoTensorMeta {
    TensorSpecLocal in_curr;
    TensorSpecLocal in_prev;
    TensorSpecLocal out_delta;
};

void extract_spec(const Qnn_Tensor_t& t, TensorSpecLocal& s) {
    s = {};
    if (t.version == QNN_TENSOR_VERSION_2) {
        s.version = 2;
        s.id = t.v2.id;
        s.name = t.v2.name ? t.v2.name : "";
        s.rank = t.v2.rank;
        s.data_type = static_cast<uint32_t>(t.v2.dataType);
        s.dims.assign(t.v2.dimensions, t.v2.dimensions + t.v2.rank);
        if (t.v2.quantizeParams.quantizationEncoding == QNN_QUANTIZATION_ENCODING_SCALE_OFFSET) {
            s.scale = static_cast<double>(t.v2.quantizeParams.scaleOffsetEncoding.scale);
            s.offset = t.v2.quantizeParams.scaleOffsetEncoding.offset;
        }
    } else {
        s.version = 1;
        s.id = t.v1.id;
        s.name = t.v1.name ? t.v1.name : "";
        s.rank = t.v1.rank;
        s.data_type = static_cast<uint32_t>(t.v1.dataType);
        s.dims.assign(t.v1.dimensions, t.v1.dimensions + t.v1.rank);
        if (t.v1.quantizeParams.quantizationEncoding == QNN_QUANTIZATION_ENCODING_SCALE_OFFSET) {
            s.scale = static_cast<double>(t.v1.quantizeParams.scaleOffsetEncoding.scale);
            s.offset = t.v1.quantizeParams.scaleOffsetEncoding.offset;
        }
    }
    size_t elems = 1;
    for (uint32_t d : s.dims) elems *= static_cast<size_t>(d);
    s.byte_size = elems;  // uint8
}

void fill_tensor(Qnn_Tensor_t& t,
                 const TensorSpecLocal& s,
                 Qnn_TensorType_t type,
                 void* raw_buf,
                 Qnn_MemHandle_t mem_handle) {
    std::memset(&t, 0, sizeof(t));
    if (s.version == 2) {
        t.version = QNN_TENSOR_VERSION_2;
        t.v2.id = s.id;
        t.v2.name = s.name.c_str();
        t.v2.type = type;
        t.v2.dataFormat = QNN_TENSOR_DATA_FORMAT_FLAT_BUFFER;
        t.v2.dataType = static_cast<Qnn_DataType_t>(s.data_type);
        t.v2.quantizeParams.encodingDefinition = QNN_DEFINITION_DEFINED;
        t.v2.quantizeParams.quantizationEncoding = QNN_QUANTIZATION_ENCODING_SCALE_OFFSET;
        t.v2.quantizeParams.scaleOffsetEncoding.scale = static_cast<float>(s.scale);
        t.v2.quantizeParams.scaleOffsetEncoding.offset = s.offset;
        t.v2.rank = s.rank;
        t.v2.dimensions = const_cast<uint32_t*>(s.dims.data());
        if (mem_handle) {
            t.v2.memType = QNN_TENSORMEMTYPE_MEMHANDLE;
            t.v2.memHandle = mem_handle;
        } else {
            t.v2.memType = QNN_TENSORMEMTYPE_RAW;
            t.v2.clientBuf.data = raw_buf;
            t.v2.clientBuf.dataSize = static_cast<uint32_t>(s.byte_size);
        }
    } else {
        t.version = QNN_TENSOR_VERSION_1;
        t.v1.id = s.id;
        t.v1.name = s.name.c_str();
        t.v1.type = type;
        t.v1.dataFormat = QNN_TENSOR_DATA_FORMAT_FLAT_BUFFER;
        t.v1.dataType = static_cast<Qnn_DataType_t>(s.data_type);
        t.v1.quantizeParams.encodingDefinition = QNN_DEFINITION_DEFINED;
        t.v1.quantizeParams.quantizationEncoding = QNN_QUANTIZATION_ENCODING_SCALE_OFFSET;
        t.v1.quantizeParams.scaleOffsetEncoding.scale = static_cast<float>(s.scale);
        t.v1.quantizeParams.scaleOffsetEncoding.offset = s.offset;
        t.v1.rank = s.rank;
        t.v1.dimensions = const_cast<uint32_t*>(s.dims.data());
        if (mem_handle) {
            t.v1.memType = QNN_TENSORMEMTYPE_MEMHANDLE;
            t.v1.memHandle = mem_handle;
        } else {
            t.v1.memType = QNN_TENSORMEMTYPE_RAW;
            t.v1.clientBuf.data = raw_buf;
            t.v1.clientBuf.dataSize = static_cast<uint32_t>(s.byte_size);
        }
    }
}

using RpcmemAllocFn = void* (*)(int heapid, uint32_t flags, int size);
using RpcmemFreeFn = void (*)(void* po);
using RpcmemToFdFn = int (*)(void* po);
using EglGetNativeClientBufferFn = EGLClientBuffer (*)(const struct AHardwareBuffer* buffer);
using EglCreateImageKhrFn = EGLImageKHR (*)(EGLDisplay dpy, EGLContext ctx, EGLenum target,
                                            EGLClientBuffer buffer, const EGLint* attrib_list);
using EglDestroyImageKhrFn = EGLBoolean (*)(EGLDisplay dpy, EGLImageKHR image);
using GlEglImageTargetTex2DFn = void (*)(GLenum target, GLeglImageOES image);

void set_tex_nearest_clamp(GLuint tex) {
    glBindTexture(GL_TEXTURE_2D, tex);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
}

void set_power_burst_internal(void* qnn_iface_ptr, uint32_t power_cfg_id, bool enable) {
    if (!qnn_iface_ptr) return;
    auto* iface = reinterpret_cast<const QNN_INTERFACE_VER_TYPE*>(qnn_iface_ptr);
    if (!iface->deviceGetInfrastructure) return;
    QnnDevice_Infrastructure_t infra = nullptr;
    if (iface->deviceGetInfrastructure(&infra) != QNN_SUCCESS || !infra) return;
    auto* htp_infra = reinterpret_cast<QnnHtpDevice_Infrastructure_t*>(infra);
    if (htp_infra->infraType != QNN_HTP_DEVICE_INFRASTRUCTURE_TYPE_PERF) return;
    const auto& perf = htp_infra->perfInfra;
    if (!perf.setPowerConfig) return;

    QnnHtpPerfInfrastructure_PowerConfig_t dcvs = QNN_HTP_PERF_INFRASTRUCTURE_POWER_CONFIG_INIT;
    dcvs.option = QNN_HTP_PERF_INFRASTRUCTURE_POWER_CONFIGOPTION_DCVS_V3;
    dcvs.dcvsV3Config.contextId = power_cfg_id;
    dcvs.dcvsV3Config.setDcvsEnable = 1;
    dcvs.dcvsV3Config.dcvsEnable = enable ? 0 : 1;
    dcvs.dcvsV3Config.powerMode = enable
        ? QNN_HTP_PERF_INFRASTRUCTURE_POWERMODE_PERFORMANCE_MODE
        : QNN_HTP_PERF_INFRASTRUCTURE_POWERMODE_POWER_SAVER_MODE;
    dcvs.dcvsV3Config.setSleepLatency = 1;
    dcvs.dcvsV3Config.sleepLatency = enable ? 40 : 1000;
    dcvs.dcvsV3Config.setBusParams = 1;
    dcvs.dcvsV3Config.busVoltageCornerMin = enable ? DCVS_VOLTAGE_VCORNER_MAX_VOLTAGE_CORNER : DCVS_VOLTAGE_VCORNER_MIN_VOLTAGE_CORNER;
    dcvs.dcvsV3Config.busVoltageCornerTarget = enable ? DCVS_VOLTAGE_VCORNER_MAX_VOLTAGE_CORNER : DCVS_VOLTAGE_VCORNER_SVS2;
    dcvs.dcvsV3Config.busVoltageCornerMax = DCVS_VOLTAGE_VCORNER_MAX_VOLTAGE_CORNER;
    dcvs.dcvsV3Config.setCoreParams = 1;
    dcvs.dcvsV3Config.coreVoltageCornerMin = enable ? DCVS_VOLTAGE_VCORNER_MAX_VOLTAGE_CORNER : DCVS_VOLTAGE_VCORNER_MIN_VOLTAGE_CORNER;
    dcvs.dcvsV3Config.coreVoltageCornerTarget = enable ? DCVS_VOLTAGE_VCORNER_MAX_VOLTAGE_CORNER : DCVS_VOLTAGE_VCORNER_SVS2;
    dcvs.dcvsV3Config.coreVoltageCornerMax = DCVS_VOLTAGE_VCORNER_MAX_VOLTAGE_CORNER;

    QnnHtpPerfInfrastructure_PowerConfig_t rpc_lat = QNN_HTP_PERF_INFRASTRUCTURE_POWER_CONFIG_INIT;
    rpc_lat.option = QNN_HTP_PERF_INFRASTRUCTURE_POWER_CONFIGOPTION_RPC_CONTROL_LATENCY;
    rpc_lat.rpcControlLatencyConfig = enable ? 100 : 1000;

    const QnnHtpPerfInfrastructure_PowerConfig_t* cfgs[] = {&dcvs, &rpc_lat, nullptr};
    perf.setPowerConfig(power_cfg_id, cfgs);
}

}  // namespace

VideoDenoiseRunner::~VideoDenoiseRunner() {
    shutdown();
}

std::string VideoDenoiseRunner::info_string() const {
    std::ostringstream oss;
    oss << mem_mode_ << " " << kPackH << "x" << kPackW << "x" << kPackC
        << " scale=" << out_scale_ << " off=" << out_offset_;
    return oss.str();
}

int VideoDenoiseRunner::swap_prev_slot() {
    handles_.ping_slot = 1 - (handles_.ping_slot & 1);
    return handles_.ping_slot;
}

void VideoDenoiseRunner::reset_temporal() {
    handles_.ping_slot = 0;
}

bool VideoDenoiseRunner::init_gl(const std::string& native_lib_dir,
                                 const std::string& model_bin_path,
                                 std::string* err) {
    shutdown();
    auto t0 = Clock::now();

    if (!native_lib_dir.empty()) {
        std::string adsp = native_lib_dir + ";/vendor/lib/rfsa/adsp;/vendor/dsp/cdsp;/system/lib/rfsa/adsp";
        setenv("ADSP_LIBRARY_PATH", adsp.c_str(), 1);
        setenv("CDSP_LIBRARY_PATH", adsp.c_str(), 1);
    }

    std::vector<uint8_t> bin_bytes;
    if (!read_file_bytes(model_bin_path, bin_bytes, err)) return false;

    const std::string sys_so = native_lib_dir.empty() ? "libQnnSystem.so" : (native_lib_dir + "/libQnnSystem.so");
    const std::string htp_so = native_lib_dir.empty() ? "libQnnHtp.so" : (native_lib_dir + "/libQnnHtp.so");

    lib_sys_ = dlopen(sys_so.c_str(), RTLD_NOW | RTLD_LOCAL);
    if (!lib_sys_) {
        if (err) *err = "dlopen libQnnSystem.so failed: " + std::string(dlerror() ? dlerror() : "?");
        return false;
    }

    using GetSysProvsFn = Qnn_ErrorHandle_t (*)(const QnnSystemInterface_t***, uint32_t*);
    auto get_sys_provs = reinterpret_cast<GetSysProvsFn>(dlsym(lib_sys_, "QnnSystemInterface_getProviders"));
    const QnnSystemInterface_t** sys_provs = nullptr;
    uint32_t num_sys = 0;
    if (!get_sys_provs || get_sys_provs(&sys_provs, &num_sys) != QNN_SUCCESS || num_sys == 0) {
        if (err) *err = "QnnSystemInterface_getProviders failed";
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
    if (sys_api.systemContextGetBinaryInfo(sys_ctx, bin_bytes.data(), bin_bytes.size(), &bin_info, &bin_info_sz) != QNN_SUCCESS || !bin_info) {
        sys_api.systemContextFree(sys_ctx);
        if (err) *err = "systemContextGetBinaryInfo failed";
        shutdown();
        return false;
    }

    QnnSystemContext_GraphInfo_t* graphs = nullptr;
    uint32_t n_graphs = 0;
    if (bin_info->version == QNN_SYSTEM_CONTEXT_BINARY_INFO_VERSION_3) {
        n_graphs = bin_info->contextBinaryInfoV3.numGraphs;
        graphs = bin_info->contextBinaryInfoV3.graphs;
    } else if (bin_info->version == QNN_SYSTEM_CONTEXT_BINARY_INFO_VERSION_2) {
        n_graphs = bin_info->contextBinaryInfoV2.numGraphs;
        graphs = bin_info->contextBinaryInfoV2.graphs;
    } else {
        n_graphs = bin_info->contextBinaryInfoV1.numGraphs;
        graphs = bin_info->contextBinaryInfoV1.graphs;
    }
    if (n_graphs == 0 || !graphs) {
        sys_api.systemContextFree(sys_ctx);
        if (err) *err = "No graphs in video denoise context binary";
        shutdown();
        return false;
    }

    Qnn_Tensor_t* g_ins = nullptr;
    Qnn_Tensor_t* g_outs = nullptr;
    uint32_t n_ins = 0, n_outs = 0;
    const auto& g0 = graphs[0];
    if (g0.version == QNN_SYSTEM_CONTEXT_GRAPH_INFO_VERSION_3) {
        graph_name_ = g0.graphInfoV3.graphName ? g0.graphInfoV3.graphName : "";
        n_ins = g0.graphInfoV3.numGraphInputs; g_ins = g0.graphInfoV3.graphInputs;
        n_outs = g0.graphInfoV3.numGraphOutputs; g_outs = g0.graphInfoV3.graphOutputs;
    } else if (g0.version == QNN_SYSTEM_CONTEXT_GRAPH_INFO_VERSION_2) {
        graph_name_ = g0.graphInfoV2.graphName ? g0.graphInfoV2.graphName : "";
        n_ins = g0.graphInfoV2.numGraphInputs; g_ins = g0.graphInfoV2.graphInputs;
        n_outs = g0.graphInfoV2.numGraphOutputs; g_outs = g0.graphInfoV2.graphOutputs;
    } else {
        graph_name_ = g0.graphInfoV1.graphName ? g0.graphInfoV1.graphName : "";
        n_ins = g0.graphInfoV1.numGraphInputs; g_ins = g0.graphInfoV1.graphInputs;
        n_outs = g0.graphInfoV1.numGraphOutputs; g_outs = g0.graphInfoV1.graphOutputs;
    }
    if (n_ins != 2 || n_outs != 1) {
        sys_api.systemContextFree(sys_ctx);
        if (err) *err = "VideoDenoiseNetV1 graph must have 2 inputs and 1 output";
        shutdown();
        return false;
    }

    auto* meta = new VideoTensorMeta();
    TensorSpecLocal i0, i1;
    extract_spec(g_ins[0], i0);
    extract_spec(g_ins[1], i1);
    if (i0.name == "input_prev") {
        meta->in_curr = i1;
        meta->in_prev = i0;
    } else {
        meta->in_curr = i0;
        meta->in_prev = i1;
    }
    extract_spec(g_outs[0], meta->out_delta);
    sys_api.systemContextFree(sys_ctx);
    tensor_meta_ = meta;

    if (meta->in_curr.byte_size != kTensorBytes ||
        meta->in_prev.byte_size != kTensorBytes ||
        meta->out_delta.byte_size != kTensorBytes ||
        meta->in_curr.data_type != QNN_DATATYPE_UFIXED_POINT_8 ||
        meta->out_delta.data_type != QNN_DATATYPE_UFIXED_POINT_8) {
        if (err) *err = "Unexpected video denoise tensor spec (expected 2x/1x 540x960x12 uint8)";
        shutdown();
        return false;
    }
    in_scale_ = meta->in_curr.scale;
    in_offset_ = meta->in_curr.offset;
    out_scale_ = meta->out_delta.scale;
    out_offset_ = meta->out_delta.offset;

    // Load QNN HTP backend
    lib_htp_ = dlopen(htp_so.c_str(), RTLD_NOW | RTLD_LOCAL);
    if (!lib_htp_) {
        if (err) *err = "dlopen libQnnHtp.so failed: " + std::string(dlerror() ? dlerror() : "?");
        shutdown();
        return false;
    }
    using GetProvsFn = Qnn_ErrorHandle_t (*)(const QnnInterface_t***, uint32_t*);
    auto get_provs = reinterpret_cast<GetProvsFn>(dlsym(lib_htp_, "QnnInterface_getProviders"));
    const QnnInterface_t** provs = nullptr;
    uint32_t n_provs = 0;
    if (!get_provs || get_provs(&provs, &n_provs) != QNN_SUCCESS || n_provs == 0) {
        if (err) *err = "QnnInterface_getProviders failed";
        shutdown();
        return false;
    }
    const auto* iface = &provs[0]->QNN_INTERFACE_VER_NAME;
    qnn_iface_ = const_cast<void*>(static_cast<const void*>(iface));

    Qnn_LogHandle_t log_h = nullptr;
    if (iface->logCreate) {
        iface->logCreate(vd_qnn_log, QNN_LOG_LEVEL_ERROR, &log_h);
        log_handle_ = log_h;
    }

    Qnn_BackendHandle_t be_h = nullptr;
    if (iface->backendCreate(log_h, nullptr, &be_h) != QNN_SUCCESS || !be_h) {
        if (err) *err = "QnnBackend_create failed";
        shutdown();
        return false;
    }
    backend_handle_ = be_h;

    if (iface->deviceCreate) {
        Qnn_DeviceHandle_t dev_h = nullptr;
        if (iface->deviceCreate(log_h, nullptr, &dev_h) == QNN_SUCCESS && dev_h) {
            device_handle_ = dev_h;
        }
    }

    if (iface->deviceGetInfrastructure) {
        QnnDevice_Infrastructure_t infra = nullptr;
        if (iface->deviceGetInfrastructure(&infra) == QNN_SUCCESS && infra) {
            auto* htp_infra = reinterpret_cast<QnnHtpDevice_Infrastructure_t*>(infra);
            if (htp_infra->infraType == QNN_HTP_DEVICE_INFRASTRUCTURE_TYPE_PERF) {
                uint32_t p_id = 0;
                if (htp_infra->perfInfra.createPowerConfigId &&
                    htp_infra->perfInfra.createPowerConfigId(0, 0, &p_id) == QNN_SUCCESS) {
                    power_cfg_id_ = p_id;
                    has_power_cfg_ = true;
                    set_power_burst_internal(qnn_iface_, power_cfg_id_, true);
                }
            }
        }
    }

    Qnn_ContextHandle_t ctx_h = nullptr;
    if (iface->contextCreateFromBinary(
            be_h, static_cast<Qnn_DeviceHandle_t>(device_handle_), nullptr,
            bin_bytes.data(), bin_bytes.size(), &ctx_h, nullptr) != QNN_SUCCESS || !ctx_h) {
        if (err) *err = "QnnContext_createFromBinary failed";
        shutdown();
        return false;
    }
    ctx_handle_ = ctx_h;

    Qnn_GraphHandle_t g_h = nullptr;
    if (iface->graphRetrieve(ctx_h, graph_name_.c_str(), &g_h) != QNN_SUCCESS || !g_h) {
        if (err) *err = "QnnGraph_retrieve failed: " + graph_name_;
        shutdown();
        return false;
    }
    graph_handle_ = g_h;

    // Create GL textures (0=curr, 1=prev0, 2=prev1, 3=delta) and FBOs (curr, prev0, prev1)
    GLuint texs[4] = {0, 0, 0, 0};
    GLuint fbos[3] = {0, 0, 0};
    glGenTextures(4, texs);
    glGenFramebuffers(3, fbos);
    handles_.tex_curr = texs[0];
    handles_.tex_prev[0] = texs[1];
    handles_.tex_prev[1] = texs[2];
    handles_.tex_delta = texs[3];
    handles_.fbo_curr = fbos[0];
    handles_.fbo_prev[0] = fbos[1];
    handles_.fbo_prev[1] = fbos[2];
    handles_.ping_slot = 0;

    // Attempt Path A: AHardwareBuffer -> EGLImageKHR -> QnnMem_register(ION) zero-copy!
    EGLDisplay dpy = eglGetCurrentDisplay();
    auto fn_get_buf = reinterpret_cast<EglGetNativeClientBufferFn>(eglGetProcAddress("eglGetNativeClientBufferANDROID"));
    auto fn_create_img = reinterpret_cast<EglCreateImageKhrFn>(eglGetProcAddress("eglCreateImageKHR"));
    auto fn_target_tex = reinterpret_cast<GlEglImageTargetTex2DFn>(eglGetProcAddress("glEGLImageTargetTexture2DOES"));
    void* lib_nw = dlopen("libnativewindow.so", RTLD_NOW | RTLD_LOCAL);
    auto fn_get_nh = lib_nw ? reinterpret_cast<AhbGetNativeHandleFn>(dlsym(lib_nw, "AHardwareBuffer_getNativeHandle")) : nullptr;
    if (!fn_get_nh) {
        fn_get_nh = reinterpret_cast<AhbGetNativeHandleFn>(dlsym(RTLD_DEFAULT, "AHardwareBuffer_getNativeHandle"));
    }
    bool ahb_ok = (dpy != EGL_NO_DISPLAY && fn_get_buf && fn_create_img && fn_target_tex && fn_get_nh && iface->memRegister);

    if (ahb_ok) {
        AHardwareBuffer_Desc desc = {};
        desc.width = kTexW;
        desc.height = kTexH;
        desc.layers = 1;
        desc.format = AHARDWAREBUFFER_FORMAT_R8G8B8A8_UNORM;
        desc.usage = AHARDWAREBUFFER_USAGE_GPU_SAMPLED_IMAGE
                   | AHARDWAREBUFFER_USAGE_GPU_COLOR_OUTPUT
                   | AHARDWAREBUFFER_USAGE_CPU_READ_RARELY
                   | AHARDWAREBUFFER_USAGE_CPU_WRITE_RARELY;

        int fds[4] = {-1, -1, -1, -1};
        for (int i = 0; i < 4; ++i) {
            AHardwareBuffer* hb = nullptr;
            if (AHardwareBuffer_allocate(&desc, &hb) != 0 || !hb) {
                ahb_ok = false;
                break;
            }
            ahb_[i] = hb;
            AHardwareBuffer_Desc actual = {};
            AHardwareBuffer_describe(hb, &actual);
            if (actual.stride != kTexW) {
                VD_LOGI("AHB stride=%u != expected %d; using ION fallback", actual.stride, kTexW);
                ahb_ok = false;
                break;
            }
            const LocalNativeHandle* nh = fn_get_nh(hb);
            if (!nh || nh->numFds < 1 || nh->data[0] < 0) {
                ahb_ok = false;
                break;
            }
            fds[i] = nh->data[0];

            EGLClientBuffer cbuf = fn_get_buf(hb);
            if (!cbuf) { ahb_ok = false; break; }
            EGLImageKHR img = fn_create_img(dpy, EGL_NO_CONTEXT, EGL_NATIVE_BUFFER_ANDROID, cbuf, nullptr);
            if (img == EGL_NO_IMAGE_KHR) { ahb_ok = false; break; }
            egl_img_[i] = img;

            set_tex_nearest_clamp(texs[i]);
            fn_target_tex(GL_TEXTURE_2D, img);
        }

        if (ahb_ok) {
            Qnn_MemDescriptor_t descs[4];
            Qnn_MemHandle_t qhs[4] = {nullptr, nullptr, nullptr, nullptr};
            for (int i = 0; i < 4; ++i) {
                descs[i] = QNN_MEM_DESCRIPTOR_INIT;
                descs[i].memShape.numDim = 4;
                descs[i].memShape.dimSize = (i == 3) ? meta->out_delta.dims.data() : meta->in_curr.dims.data();
                descs[i].dataType = QNN_DATATYPE_UFIXED_POINT_8;
                descs[i].memType = QNN_MEM_TYPE_ION;
                descs[i].ionInfo.fd = fds[i];
            }
            if (iface->memRegister(ctx_h, descs, 4, qhs) == QNN_SUCCESS &&
                qhs[0] && qhs[1] && qhs[2] && qhs[3]) {
                for (int i = 0; i < 4; ++i) {
                    qnn_mem_[i] = qhs[i];
                    ion_fd_[i] = fds[i];
                }
                is_ahb_zero_copy_ = true;
                handles_.zero_copy_ahb = true;
                mem_mode_ = "AHB_ZERO_COPY";
            } else {
                VD_LOGI("QnnMem_register on AHB fd failed; falling back to rpcmem ION");
                if (iface->memDeRegister) {
                    for (int i = 0; i < 4; ++i) {
                        if (qhs[i]) iface->memDeRegister(&qhs[i], 1);
                    }
                }
                ahb_ok = false;
            }
        }
    }

    if (!ahb_ok) {
        // Release partial AHB resources if any
        auto fn_destroy_img = reinterpret_cast<EglDestroyImageKhrFn>(eglGetProcAddress("eglDestroyImageKHR"));
        for (int i = 0; i < 4; ++i) {
            if (egl_img_[i] && fn_destroy_img && dpy != EGL_NO_DISPLAY) {
                fn_destroy_img(dpy, static_cast<EGLImageKHR>(egl_img_[i]));
                egl_img_[i] = nullptr;
            }
            if (ahb_[i]) {
                AHardwareBuffer_release(static_cast<AHardwareBuffer*>(ahb_[i]));
                ahb_[i] = nullptr;
            }
            set_tex_nearest_clamp(texs[i]);
            glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA8, kTexW, kTexH, 0, GL_RGBA, GL_UNSIGNED_BYTE, nullptr);
        }

        // Allocate rpcmem ION buffers for fallback QNN transport
        const char* rpc_cands[] = {"libcdsprpc.so", "/vendor/lib64/libcdsprpc.so"};
        for (const char* p : rpc_cands) {
            lib_rpc_ = dlopen(p, RTLD_NOW | RTLD_LOCAL);
            if (lib_rpc_) break;
        }
        bool rpc_ok = false;
        if (lib_rpc_ && iface->memRegister) {
            auto fn_alloc = reinterpret_cast<RpcmemAllocFn>(dlsym(lib_rpc_, "rpcmem_alloc"));
            auto fn_to_fd = reinterpret_cast<RpcmemToFdFn>(dlsym(lib_rpc_, "rpcmem_to_fd"));
            if (fn_alloc && fn_to_fd) {
                rpc_ok = true;
                for (int i = 0; i < 4; ++i) {
                    ion_buf_[i] = fn_alloc(25, 1, static_cast<int>(kTensorBytes));
                    if (!ion_buf_[i]) { rpc_ok = false; break; }
                    ion_fd_[i] = fn_to_fd(ion_buf_[i]);
                    if (ion_fd_[i] < 0) { rpc_ok = false; break; }
                }
                if (rpc_ok) {
                    Qnn_MemDescriptor_t descs[4];
                    Qnn_MemHandle_t qhs[4] = {nullptr, nullptr, nullptr, nullptr};
                    for (int i = 0; i < 4; ++i) {
                        descs[i] = QNN_MEM_DESCRIPTOR_INIT;
                        descs[i].memShape.numDim = 4;
                        descs[i].memShape.dimSize = (i == 3) ? meta->out_delta.dims.data() : meta->in_curr.dims.data();
                        descs[i].dataType = QNN_DATATYPE_UFIXED_POINT_8;
                        descs[i].memType = QNN_MEM_TYPE_ION;
                        descs[i].ionInfo.fd = ion_fd_[i];
                    }
                    if (iface->memRegister(ctx_h, descs, 4, qhs) == QNN_SUCCESS &&
                        qhs[0] && qhs[1] && qhs[2] && qhs[3]) {
                        for (int i = 0; i < 4; ++i) qnn_mem_[i] = qhs[i];
                        is_rpcmem_ = true;
                        mem_mode_ = "ION_READBACK_FALLBACK";
                    } else {
                        rpc_ok = false;
                    }
                }
            }
        }
        if (!rpc_ok) {
            for (int i = 0; i < 4; ++i) {
                if (!ion_buf_[i]) {
                    if (posix_memalign(&ion_buf_[i], 64, kTensorBytes) != 0) {
                        if (err) *err = "Failed allocating fallback CPU tensor buffers";
                        shutdown();
                        return false;
                    }
                }
            }
            mem_mode_ = "RAW_READBACK_FALLBACK";
        }
        handles_.zero_copy_ahb = false;
    }

    // Attach FBOs for curr, prev0, prev1
    for (int i = 0; i < 3; ++i) {
        glBindFramebuffer(GL_FRAMEBUFFER, fbos[i]);
        glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, texs[i], 0);
        if (glCheckFramebufferStatus(GL_FRAMEBUFFER) != GL_FRAMEBUFFER_COMPLETE) {
            glBindFramebuffer(GL_FRAMEBUFFER, 0);
            if (err) *err = "VideoDenoiseRunner FBO incomplete at slot " + std::to_string(i);
            shutdown();
            return false;
        }
    }
    glBindFramebuffer(GL_FRAMEBUFFER, 0);

    ready_ = true;
    VD_LOGI("VIDEO_NPU_INIT ok mode=%s init=%.1fms graph=%s delta_scale=%.6f delta_off=%d",
            mem_mode_.c_str(), ms_since(t0), graph_name_.c_str(), out_scale_, out_offset_);
    return true;
}

bool VideoDenoiseRunner::execute(bool cold_start, double* out_npu_ms, std::string* err) {
    if (!ready_ || !qnn_iface_ || !graph_handle_ || !tensor_meta_) {
        if (err) *err = "VideoDenoiseRunner not ready";
        return false;
    }
    auto* iface = reinterpret_cast<const QNN_INTERFACE_VER_TYPE*>(qnn_iface_);
    auto* meta = static_cast<VideoTensorMeta*>(tensor_meta_);
    const int prev_idx = cold_start ? 0 : (1 + (handles_.ping_slot & 1));

    if (is_ahb_zero_copy_) {
        glFinish();
    } else {
        glPixelStorei(GL_PACK_ALIGNMENT, 1);
        glBindFramebuffer(GL_FRAMEBUFFER, handles_.fbo_curr);
        glReadPixels(0, 0, kTexW, kTexH, GL_RGBA, GL_UNSIGNED_BYTE, ion_buf_[0]);
        if (!cold_start) {
            glBindFramebuffer(GL_FRAMEBUFFER, handles_.fbo_prev[handles_.ping_slot & 1]);
            glReadPixels(0, 0, kTexW, kTexH, GL_RGBA, GL_UNSIGNED_BYTE, ion_buf_[prev_idx]);
        }
        glBindFramebuffer(GL_FRAMEBUFFER, 0);
    }

    Qnn_Tensor_t ins[2];
    Qnn_Tensor_t outs[1];
    fill_tensor(ins[0], meta->in_curr, QNN_TENSOR_TYPE_APP_WRITE, ion_buf_[0], static_cast<Qnn_MemHandle_t>(qnn_mem_[0]));
    fill_tensor(ins[1], meta->in_prev, QNN_TENSOR_TYPE_APP_WRITE, ion_buf_[prev_idx], static_cast<Qnn_MemHandle_t>(qnn_mem_[prev_idx]));
    fill_tensor(outs[0], meta->out_delta, QNN_TENSOR_TYPE_APP_READ, ion_buf_[3], static_cast<Qnn_MemHandle_t>(qnn_mem_[3]));

    auto t0 = Clock::now();
    Qnn_ErrorHandle_t qrc = iface->graphExecute(
        static_cast<Qnn_GraphHandle_t>(graph_handle_), ins, 2, outs, 1, nullptr, nullptr);
    double dt = ms_since(t0);
    if (out_npu_ms) *out_npu_ms = dt;
    if (qrc != QNN_SUCCESS) {
        if (err) *err = "QnnGraph_execute failed (rc=" + std::to_string(qrc) + ")";
        return false;
    }

    if (!is_ahb_zero_copy_) {
        glPixelStorei(GL_UNPACK_ALIGNMENT, 1);
        glBindTexture(GL_TEXTURE_2D, handles_.tex_delta);
        glTexSubImage2D(GL_TEXTURE_2D, 0, 0, 0, kTexW, kTexH, GL_RGBA, GL_UNSIGNED_BYTE, ion_buf_[3]);
    }
    return true;
}

void VideoDenoiseRunner::shutdown() {
    auto* iface = qnn_iface_ ? reinterpret_cast<const QNN_INTERFACE_VER_TYPE*>(qnn_iface_) : nullptr;

    if (iface && iface->memDeRegister) {
        for (int i = 0; i < 4; ++i) {
            if (qnn_mem_[i]) {
                Qnn_MemHandle_t h = static_cast<Qnn_MemHandle_t>(qnn_mem_[i]);
                iface->memDeRegister(&h, 1);
                qnn_mem_[i] = nullptr;
            }
        }
    }

    EGLDisplay dpy = eglGetCurrentDisplay();
    auto fn_destroy_img = (dpy != EGL_NO_DISPLAY)
        ? reinterpret_cast<EglDestroyImageKhrFn>(eglGetProcAddress("eglDestroyImageKHR"))
        : nullptr;
    for (int i = 0; i < 4; ++i) {
        if (egl_img_[i] && fn_destroy_img) {
            fn_destroy_img(dpy, static_cast<EGLImageKHR>(egl_img_[i]));
        }
        egl_img_[i] = nullptr;
        if (ahb_[i]) {
            AHardwareBuffer_release(static_cast<AHardwareBuffer*>(ahb_[i]));
            ahb_[i] = nullptr;
        }
    }

    if (handles_.tex_curr || handles_.tex_prev[0] || handles_.tex_prev[1] || handles_.tex_delta) {
        GLuint texs[4] = {handles_.tex_curr, handles_.tex_prev[0], handles_.tex_prev[1], handles_.tex_delta};
        glDeleteTextures(4, texs);
    }
    if (handles_.fbo_curr || handles_.fbo_prev[0] || handles_.fbo_prev[1]) {
        GLuint fbos[3] = {handles_.fbo_curr, handles_.fbo_prev[0], handles_.fbo_prev[1]};
        glDeleteFramebuffers(3, fbos);
    }
    handles_ = {};

    if (is_rpcmem_ && lib_rpc_) {
        auto fn_free = reinterpret_cast<RpcmemFreeFn>(dlsym(lib_rpc_, "rpcmem_free"));
        if (fn_free) {
            for (int i = 0; i < 4; ++i) {
                if (ion_buf_[i]) { fn_free(ion_buf_[i]); ion_buf_[i] = nullptr; }
            }
        }
    } else {
        for (int i = 0; i < 4; ++i) {
            if (ion_buf_[i]) { std::free(ion_buf_[i]); ion_buf_[i] = nullptr; }
        }
    }
    is_ahb_zero_copy_ = false;
    is_rpcmem_ = false;

    if (iface) {
        if (has_power_cfg_) {
            set_power_burst_internal(qnn_iface_, power_cfg_id_, false);
            has_power_cfg_ = false;
        }
        if (ctx_handle_ && iface->contextFree) iface->contextFree(static_cast<Qnn_ContextHandle_t>(ctx_handle_), nullptr);
        if (device_handle_ && iface->deviceFree) iface->deviceFree(static_cast<Qnn_DeviceHandle_t>(device_handle_));
        if (backend_handle_ && iface->backendFree) iface->backendFree(static_cast<Qnn_BackendHandle_t>(backend_handle_));
        if (log_handle_ && iface->logFree) iface->logFree(static_cast<Qnn_LogHandle_t>(log_handle_));
    }
    ctx_handle_ = nullptr;
    graph_handle_ = nullptr;
    device_handle_ = nullptr;
    backend_handle_ = nullptr;
    log_handle_ = nullptr;
    qnn_iface_ = nullptr;

    if (tensor_meta_) {
        delete static_cast<VideoTensorMeta*>(tensor_meta_);
        tensor_meta_ = nullptr;
    }
    if (lib_rpc_) { dlclose(lib_rpc_); lib_rpc_ = nullptr; }
    if (lib_htp_) { dlclose(lib_htp_); lib_htp_ = nullptr; }
    if (lib_sys_) { dlclose(lib_sys_); lib_sys_ = nullptr; }
    ready_ = false;
    mem_mode_ = "NONE";
}

}  // namespace sm8650

#else  // Stub for host / headless CLI builds

namespace sm8650 {

VideoDenoiseRunner::~VideoDenoiseRunner() { shutdown(); }
std::string VideoDenoiseRunner::info_string() const { return "STUB_DISABLED"; }
int VideoDenoiseRunner::swap_prev_slot() { return 0; }
void VideoDenoiseRunner::reset_temporal() {}
bool VideoDenoiseRunner::init_gl(const std::string&, const std::string&, std::string* err) {
    if (err) *err = "VideoDenoiseRunner disabled in this build";
    return false;
}
bool VideoDenoiseRunner::execute(bool, double*, std::string* err) {
    if (err) *err = "VideoDenoiseRunner disabled in this build";
    return false;
}
void VideoDenoiseRunner::shutdown() { ready_ = false; }

}  // namespace sm8650

#endif
