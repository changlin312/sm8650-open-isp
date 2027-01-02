#include "raw_pipe_api.h"

#include "../core/bayer_tiler.h"
#include "../core/dng_io.h"
#include "../core/hp3_ksigma.h"
#include "../develop/hdr_iso21496.h"
#include "../develop/isp_stage3.h"
#include "../gpu/hdrplus_opencl.h"
#include "../npu/qnn_htp_runner.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#ifdef __ANDROID__
#include <android/log.h>
#include <sys/resource.h>
#define OPENISP_LOGI(...) __android_log_print(ANDROID_LOG_INFO, "OpenISP", __VA_ARGS__)
#define OPENISP_LOGW(...) __android_log_print(ANDROID_LOG_WARN, "OpenISP", __VA_ARGS__)
#define OPENISP_LOGE(...) __android_log_print(ANDROID_LOG_ERROR, "OpenISP", __VA_ARGS__)
#else
#define OPENISP_LOGI(...) do {} while (0)
#define OPENISP_LOGW(...) do {} while (0)
#define OPENISP_LOGE(...) do {} while (0)
#endif

namespace {

using Clock = std::chrono::steady_clock;

double ms_since(Clock::time_point t0) {
    return std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
}

void write_str_buf(char* buf, int len, const std::string& s) {
    if (!buf || len <= 0) return;
    std::snprintf(buf, static_cast<size_t>(len), "%s", s.c_str());
}

const char* cfa_id_to_str(int32_t cfa_id) {
    switch (cfa_id & 3) {
        case 0: return "GBRG";
        case 1: return "RGGB";
        case 2: return "GRBG";
        default: return "BGGR";
    }
}

std::string read_proc_attr_current() {
#ifdef __ANDROID__
    FILE* fp = std::fopen("/proc/self/attr/current", "r");
    if (!fp) return "unreadable";
    char tmp[256] = {};
    size_t n = std::fread(tmp, 1, sizeof(tmp) - 1, fp);
    std::fclose(fp);
    while (n > 0 && (tmp[n - 1] == '\n' || tmp[n - 1] == '\0' || tmp[n - 1] == '\r')) {
        tmp[--n] = '\0';
    }
    return std::string(tmp);
#else
    return "host";
#endif
}

struct HtpPowerBurstGuard {
    sm8650::QnnHtpRunner& npu;
    bool active = false;
    explicit HtpPowerBurstGuard(sm8650::QnnHtpRunner& r) : npu(r) {
        active = npu.set_power_burst(true);
    }
    ~HtpPowerBurstGuard() {
        if (active) npu.set_power_burst(false);
    }
};

}  // namespace

struct RawPipeHandle {
    std::mutex exec_mutex;
    // 3 noise profile slots: 0 = 1.0x main (anchor), 1 = 2.0x ISZ, 2 = 0.7x UW (Cam 3)
    sm8650::HP3NoiseProfile profiles[3];
    bool has_profile[3] = {true, false, false};
    sm8650::HdrPlusMerger merger;
    sm8650::QnnHtpRunner npu;
    std::string opencl_device = "DISABLED";
    bool opencl_ok = false;
    bool npu_ok = false;
    std::string native_lib_dir;

    // Reusable scratch buffers across bursts (eliminates ~200 MB/shot page-fault churn)
    std::vector<float> scratch_merged_bayer;
    std::vector<float> scratch_final_bayer;
    std::vector<float> scratch_acc;
    std::vector<float> scratch_wsum;
    std::vector<float> scratch_jdd_rgb;
    std::thread prealloc_thread;
};

extern "C" {

RawPipeHandle* raw_pipe_create(const RawPipeInitConfig* cfg, char* err_buf, int err_len) {
    if (!cfg) {
        write_str_buf(err_buf, err_len, "raw_pipe_create: cfg is NULL");
        return nullptr;
    }

    auto* h = new RawPipeHandle();
    std::string err;

    if (cfg->native_lib_dir && cfg->native_lib_dir[0] != '\0') {
        h->native_lib_dir = cfg->native_lib_dir;
#ifdef __ANDROID__
        std::string dsp_path = h->native_lib_dir +
            ";/vendor/lib/rfsa/adsp;/vendor/dsp/cdsp;/system/lib/rfsa/adsp;/system/vendor/lib/rfsa/adsp;/dsp";
        setenv("ADSP_LIBRARY_PATH", dsp_path.c_str(), 1);
        setenv("CDSP_LIBRARY_PATH", dsp_path.c_str(), 1);
        OPENISP_LOGI("Set ADSP/CDSP_LIBRARY_PATH=%s", dsp_path.c_str());
#endif
    }

    if (cfg->noise_profile_path && cfg->noise_profile_path[0] != '\0') {
        if (!sm8650::load_hp3_profile_json(cfg->noise_profile_path, h->profiles[0], &err)) {
            OPENISP_LOGW("Failed loading 1.0x noise profile (%s); using built-in HP3 defaults", err.c_str());
            err.clear();
        }
    }

    if (cfg->noise_profile_isz_path && cfg->noise_profile_isz_path[0] != '\0') {
        if (sm8650::load_hp3_profile_json(cfg->noise_profile_isz_path, h->profiles[1], &err)) {
            h->has_profile[1] = true;
            OPENISP_LOGI("Loaded 2.0x ISZ noise profile: %s (k_slope=%.3e k_int=%.4f pre=%.3f post=%.3f)",
                         cfg->noise_profile_isz_path,
                         h->profiles[1].k_slope,
                         h->profiles[1].k_int,
                         h->profiles[1].sigma_pre_e,
                         h->profiles[1].sigma_post_dn);
        } else {
            OPENISP_LOGW("Failed loading 2.0x ISZ noise profile (%s); falling back to 1.0x", err.c_str());
            err.clear();
        }
    }

    if (cfg->noise_profile_uw_path && cfg->noise_profile_uw_path[0] != '\0') {
        if (sm8650::load_hp3_profile_json(cfg->noise_profile_uw_path, h->profiles[2], &err)) {
            h->has_profile[2] = true;
            OPENISP_LOGI("Loaded 0.7x UW noise profile: %s (k_slope=%.3e k_int=%.4f pre=%.3f post=%.3f)",
                         cfg->noise_profile_uw_path,
                         h->profiles[2].k_slope,
                         h->profiles[2].k_int,
                         h->profiles[2].sigma_pre_e,
                         h->profiles[2].sigma_post_dn);
        } else {
            OPENISP_LOGW("Failed loading 0.7x UW noise profile (%s); falling back to 1.0x", err.c_str());
            err.clear();
        }
    }

    if (cfg->enable_opencl) {
        std::string dev_name;
        std::string cl_cache_path;
        if (cfg->model_bin_path && cfg->model_bin_path[0] != '\0') {
            std::string mp(cfg->model_bin_path);
            size_t slash = mp.find_last_of("/\\");
            if (slash != std::string::npos) {
                cl_cache_path = mp.substr(0, slash + 1) + "opencl_hdrplus_s3.bin";
            }
        }
        if (h->merger.init_opencl(&dev_name, &err, cl_cache_path)) {
            h->opencl_ok = true;
            h->opencl_device = dev_name;
            OPENISP_LOGI("OpenCL initialized: %s (cache=%s)", dev_name.c_str(),
                         cl_cache_path.empty() ? "none" : cl_cache_path.c_str());
        } else {
            h->opencl_ok = false;
            h->opencl_device = "FAILED: " + err;
            OPENISP_LOGE("OpenCL init FAILED: %s", err.c_str());
            err.clear();
        }
    }

    if (cfg->model_bin_path && cfg->model_bin_path[0] != '\0') {
        sm8650::QnnHtpConfig qcfg;
        if (!h->native_lib_dir.empty()) {
            qcfg.backend_so = h->native_lib_dir + "/libQnnHtp.so";
            qcfg.system_so = h->native_lib_dir + "/libQnnSystem.so";
        }
        qcfg.context_bin_path = cfg->model_bin_path;
        qcfg.use_ion_zero_copy = (cfg->enable_ion != 0);
        qcfg.perf_burst = true;
        if (h->npu.init(qcfg, &err)) {
            h->npu_ok = true;
            OPENISP_LOGI("QNN HTP v75 initialized: graph=%s mem=%s init_ms=%.2f bytes=%zu",
                         h->npu.graph_name().c_str(),
                         h->npu.mem_mode().c_str(),
                         h->npu.init_ms(),
                         h->npu.input_spec().byte_size);
            if (cfg->model_bin_isz_path && cfg->model_bin_isz_path[0] != '\0') {
                std::string isz_err;
                if (h->npu.load_extra_model(cfg->model_bin_isz_path, &isz_err)) {
                    h->npu.set_active_model(1);
                    OPENISP_LOGI("Loaded 2.0x ISZ NPU model: graph=%s init_ms=%.2f in_scale=%.6f in_off=%d",
                                 h->npu.graph_name().c_str(),
                                 h->npu.init_ms(),
                                 h->npu.input_spec().scale,
                                 h->npu.input_spec().offset);
                    h->npu.set_active_model(0);
                } else {
                    OPENISP_LOGW("Failed loading 2.0x ISZ NPU model (%s); falling back to primary model",
                                 isz_err.c_str());
                }
            }
        } else {
            h->npu_ok = false;
            OPENISP_LOGE("QNN HTP init FAILED: %s", err.c_str());
            write_str_buf(err_buf, err_len, "QNN HTP init failed: " + err);
            delete h;
            return nullptr;
        }
    } else {
        write_str_buf(err_buf, err_len, "raw_pipe_create: model_bin_path is empty");
        delete h;
        return nullptr;
    }

    // Async background pre-allocation of default 8-frame 4000x3000 + 27MP MFSR OpenCL buffers
    // so the very first shot after cold launch pays ~0ms cl_alloc instead of ~145ms.
    if (h->opencl_ok) {
        h->prealloc_thread = std::thread([h]() {
            std::lock_guard<std::mutex> lk(h->exec_mutex);
            auto t0 = Clock::now();
            std::string perr;
            if (h->merger.preallocate_default_opencl(8, 3000, 4000, true, &perr)) {
                OPENISP_LOGI("OpenCL async prealloc(8f 4000x3000+MFSR) ok in %.1f ms", ms_since(t0));
            } else {
                OPENISP_LOGW("OpenCL async prealloc skipped: %s", perr.c_str());
            }
        });
    }

    return h;
}

int raw_pipe_self_test(RawPipeHandle* handle, char* report_buf, int report_len) {
    if (!handle) {
        write_str_buf(report_buf, report_len, "FAIL: handle is NULL");
        return -1;
    }
    std::lock_guard<std::mutex> lk(handle->exec_mutex);

    const std::string selinux = read_proc_attr_current();
    double warm_ms = 0.0;
    double tile_ms = 0.0;
    std::string npu_err;
    bool npu_exec_ok = false;

    double isz_tile_ms = 0.0;
    bool isz_exec_ok = !handle->npu.has_model(1);
    if (handle->npu_ok) {
        HtpPowerBurstGuard pwr_guard(handle->npu);
        handle->npu.set_active_model(0);
        std::memset(handle->npu.input_buffer(0), 0x08, handle->npu.input_spec().byte_size);
        npu_exec_ok = handle->npu.execute_slot(0, &warm_ms, &npu_err);
        if (npu_exec_ok) {
            npu_exec_ok = handle->npu.execute_slot(0, &tile_ms, &npu_err);
        }
        if (npu_exec_ok && handle->npu.has_model(1)) {
            handle->npu.set_active_model(1);
            std::memset(handle->npu.input_buffer(0), 0x08, handle->npu.input_spec().byte_size);
            double isz_warm = 0.0;
            isz_exec_ok = handle->npu.execute_slot(0, &isz_warm, &npu_err);
            if (isz_exec_ok) {
                isz_exec_ok = handle->npu.execute_slot(0, &isz_tile_ms, &npu_err);
            }
            handle->npu.set_active_model(0);
        }
    }

    const bool all_pass = handle->opencl_ok && handle->npu_ok && npu_exec_ok && isz_exec_ok &&
                          (handle->npu.mem_mode() == "ION_ZERO_COPY");

    std::string report;
    char line[512];
    std::snprintf(line, sizeof(line),
                  "SELF_TEST=%s | selinux=%s | opencl_ok=%d dev=%s | npu_ok=%d mem=%s exec_ok=%d "
                  "init_ms=%.2f warmup_ms=%.3f tile_ms=%.3f isz_model=%d isz_tile_ms=%.3f err=%s",
                  all_pass ? "PASS" : "FAIL",
                  selinux.c_str(),
                  handle->opencl_ok ? 1 : 0,
                  handle->opencl_device.c_str(),
                  handle->npu_ok ? 1 : 0,
                  handle->npu.mem_mode().c_str(),
                  npu_exec_ok ? 1 : 0,
                  handle->npu.init_ms(),
                  warm_ms,
                  tile_ms,
                  handle->npu.has_model(1) ? (isz_exec_ok ? 1 : -1) : 0,
                  isz_tile_ms,
                  npu_err.empty() ? "none" : npu_err.c_str());
    report = line;
    write_str_buf(report_buf, report_len, report);
    OPENISP_LOGI("%s", report.c_str());
    return all_pass ? 0 : 1;
}

int raw_pipe_process_burst(RawPipeHandle* handle,
                           const RawBurstFrameView* frames,
                           int num_frames,
                           const PipelineConfig* cfg,
                           RawPipeOutput* out,
                           char* err_buf,
                           int err_len) {
    if (!handle || !frames || num_frames <= 0 || !cfg || !out) {
        write_str_buf(err_buf, err_len, "raw_pipe_process_burst: invalid NULL argument");
        return -1;
    }
    std::memset(out, 0, sizeof(*out));
    std::lock_guard<std::mutex> lk(handle->exec_mutex);

    const auto t_total0 = Clock::now();
    const int img_w = frames[0].width;
    const int img_h = frames[0].height;
    const std::string cfa = cfa_id_to_str(cfg->cfa_id);

    const double iso = std::max(50.0, static_cast<double>(cfg->iso));
    const bool hal_isz = (cfg->isz_mode == 2) ? true
                       : ((cfg->isz_mode == 1) ? false : (cfg->zoom_ratio >= 1.99f));
    const bool is_front_proxy = (cfg->profile_slot == 3);
    int active_slot = 0;
    if (is_front_proxy) {
        // Front Cam 1 (uncalibrated): use UW (1.12um-class) as Stage 2 K-Sigma proxy if loaded,
        // while keeping Stage 1 on Cam 1 HAL's own non-zero SENSOR_NOISE_PROFILE.
        active_slot = handle->has_profile[2] ? 2 : 0;
    } else if (cfg->profile_slot == 2 && handle->has_profile[2]) {
        active_slot = 2;
    } else if ((cfg->profile_slot == 1 || (cfg->profile_slot == 0 && hal_isz)) && handle->has_profile[1]) {
        active_slot = 1;
    }
    const bool use_isz = (!is_front_proxy && active_slot == 1);
    const bool override_s1_noise = (!is_front_proxy && (active_slot == 1 || active_slot == 2));
    const float eff_dz = (cfg->digital_zoom > 1.01f) ? cfg->digital_zoom : 1.0f;
    const char* profile_tag = is_front_proxy ? "front_proxy"
                            : ((active_slot == 2) ? "0.7x_uw"
                            : ((active_slot == 1) ? "2.0x_isz" : "1.0x"));
    const bool use_isz_model = (use_isz && handle->npu.has_model(1));
    handle->npu.set_active_model(use_isz_model ? 1 : 0);
    const bool is_jdd_model = (handle->npu.output_spec().num_elements == 3u * 512u * 512u);
    const char* npu_model_tag = is_jdd_model
        ? (use_isz_model ? "jdd_v2_isz" : "jdd_v2")
        : (use_isz_model ? "isz_v1" : "eld_v1");
    const sm8650::HP3NoiseProfile& src_prof = handle->profiles[active_slot];
    // Anchor matches the active NPU model's training domain:
    // - isz_v1 -> 2.0x ISZ @ ISO 1600 (src_prof)
    // - eld_v1 -> 1.0x Main @ ISO 1600 (profiles[0])
    const sm8650::HP3NoiseProfile& anchor_prof = use_isz_model ? src_prof : handle->profiles[0];

    float s1_np_a = 0.0f;
    float s1_np_b = 0.0f;
    float a_cal = 0.0f;
    float b_cal = 0.0f;
    if (override_s1_noise) {
        double k_s = 0.0, sr_s = 0.0;
        sm8650::hp3_get_params_dn(src_prof, iso, k_s, sr_s);
        const double inv_scale = 1.0 / std::max(1.0, src_prof.scale_dn);
        a_cal = static_cast<float>(k_s * inv_scale);
        b_cal = static_cast<float>((sr_s * inv_scale) * (sr_s * inv_scale));
    }

    // Stage 1: HDR+ multi-frame merge directly from uint16 RAW_SENSOR memory
    std::vector<sm8650::RawU16FrameDesc> descs(static_cast<size_t>(num_frames));
    for (int i = 0; i < num_frames; ++i) {
        descs[i].data = frames[i].data;
        descs[i].width = frames[i].width;
        descs[i].height = frames[i].height;
        descs[i].row_stride_bytes = frames[i].row_stride_bytes;
        std::memcpy(descs[i].black_level, frames[i].black_level, sizeof(descs[i].black_level));
        descs[i].white_level = frames[i].white_level;
        std::memcpy(descs[i].noise_profile, frames[i].noise_profile, sizeof(descs[i].noise_profile));
        if (override_s1_noise) {
            for (int c = 0; c < 3; ++c) {
                descs[i].noise_profile[c * 2] = std::max(descs[i].noise_profile[c * 2], a_cal);
                descs[i].noise_profile[c * 2 + 1] = std::max(descs[i].noise_profile[c * 2 + 1], b_cal);
            }
        }
        descs[i].cfa_id = cfg->cfa_id & 3;
    }
    s1_np_a = (descs[0].noise_profile[0] + descs[0].noise_profile[2] + descs[0].noise_profile[4]) / 3.0f;
    s1_np_b = (descs[0].noise_profile[1] + descs[0].noise_profile[3] + descs[0].noise_profile[5]) / 3.0f;

    sm8650::HdrPlusConfig hcfg;
    const bool want_mfsr_1_5x = (cfg->mfsr_1_5x != 0 && cfg->mode == RAW_PIPE_MODE_STANDARD_HDR &&
                                 num_frames >= 2 && handle->opencl_ok);
    hcfg.enable_mfsr_1_5x = want_mfsr_1_5x;
    hcfg.mfsr_keep_on_gpu = want_mfsr_1_5x && handle->opencl_ok;
    hcfg.mfsr_async = hcfg.mfsr_keep_on_gpu;  // Overlap GPU MFSR 1.5x (~205ms) with Stage-2 HTP (~196ms)
    std::memcpy(hcfg.mfsr_asn, cfg->as_shot_neutral, sizeof(hcfg.mfsr_asn));
    sm8650::Mfsr15xDetailOutput mfsr_out;
    sm8650::SpatialNeffMap neff_map;
    sm8650::MergeTimings mt;
    std::vector<float>& merged_bayer = handle->scratch_merged_bayer;
    float n_eff = 1.0f;
    std::string err;

    bool ok_merge = false;
    if (handle->opencl_ok) {
        ok_merge = handle->merger.merge_opencl_u16(descs.data(), num_frames, hcfg,
                                                   merged_bayer, n_eff, mt, &err,
                                                   want_mfsr_1_5x ? &mfsr_out : nullptr,
                                                   &neff_map);
        if (!ok_merge) {
            OPENISP_LOGW("OpenCL u16 merge failed (%s); falling back to CPU", err.c_str());
            err.clear();
            ok_merge = sm8650::HdrPlusMerger::merge_cpu_u16(descs.data(), num_frames, hcfg,
                                                            merged_bayer, n_eff, mt, &err,
                                                            &neff_map);
        }
    } else {
        ok_merge = sm8650::HdrPlusMerger::merge_cpu_u16(descs.data(), num_frames, hcfg,
                                                        merged_bayer, n_eff, mt, &err,
                                                        &neff_map);
    }
    if (!ok_merge) {
        write_str_buf(err_buf, err_len, "Stage 1 merge failed: " + err);
        return -2;
    }

    // Stage 2: 2-slot double-buffered ION HTP v75 overlap-tile denoise + adaptive residual blend
    // Anchor is ALWAYS locked to slot 0 (HP3 1.0x @ ISO 1600, PMRID_HP3_ELD v1 training domain).
    const sm8650::KSigmaAffine ks = sm8650::compute_ksigma_affine(
        src_prof, anchor_prof, iso, std::max(1.0, static_cast<double>(n_eff)));
    const sm8650::KSigmaSafeRange ks_safe = sm8650::compute_ksigma_safe_range(
        ks,
        handle->npu.input_spec().scale, handle->npu.input_spec().offset,
        handle->npu.output_spec().scale, handle->npu.output_spec().offset);

    auto t_s2_0 = Clock::now();
    const size_t n_px = static_cast<size_t>(img_h) * img_w;
    std::vector<float>& final_bayer = handle->scratch_final_bayer;
    final_bayer.resize(n_px);
    std::vector<float>& jdd_rgb = handle->scratch_jdd_rgb;
    bool jdd_rgb_ready = false;
    if (is_jdd_model) {
        jdd_rgb.resize(n_px * 3);
    }
    double npu_ms = 0.0;
    size_t s2_active_tiles = 0;
    size_t s2_total_tiles = 0;

    if (ks_safe.enabled && ks_safe.ramp_end <= 0.0f) {
        // Extreme low ISO: even black level exceeds uFxp_16 ceiling; bypass NPU cleanly.
        for (size_t i = 0; i < n_px; ++i) {
            float v = merged_bayer[i];
            final_bayer[i] = v < 0.0f ? 0.0f : (v > 1.0f ? 1.0f : v);
        }
    } else {
        const sm8650::TileGrid grid = sm8650::build_bayer_tile_grid(img_h, img_w, 512, 32);
        s2_total_tiles = grid.tiles.size();

        // Filter out highlight-only tiles where ks_safe forces alpha == 0.0 everywhere (bit-exact skip)
        // and compute per-tile local N_eff K-Sigma so moving regions (~N_eff=1.2) receive full
        // physical noise normalization instead of being under-denoised by global frame N_eff (~6.5).
        std::vector<sm8650::TileCoord> active_tiles;
        std::vector<sm8650::KSigmaAffine> active_ks;
        active_tiles.reserve(s2_total_tiles);
        active_ks.reserve(s2_total_tiles);
        std::vector<float> tile_neff_vals;
        tile_neff_vals.reserve(256);
        for (const auto& tc : grid.tiles) {
            if (!ks_safe.enabled ||
                sm8650::tile_needs_npu_under_ks_safe(merged_bayer.data(), img_h, img_w, tc, grid.tile_size, ks_safe)) {
                double tile_neff = std::max(1.0, static_cast<double>(n_eff));
                if (neff_map.valid() && neff_map.tile_stride > 0) {
                    const int half_t = neff_map.tile_size / 2;
                    const int y2_beg = tc.y / 2;
                    const int y2_end = (tc.y + grid.tile_size) / 2 - 1;
                    const int x2_beg = tc.x / 2;
                    const int x2_end = (tc.x + grid.tile_size) / 2 - 1;
                    const int r0 = std::max(0, std::min(neff_map.ny - 1, (y2_beg - half_t) / neff_map.tile_stride));
                    const int r1 = std::max(r0, std::min(neff_map.ny - 1, (y2_end - half_t) / neff_map.tile_stride));
                    const int c0 = std::max(0, std::min(neff_map.nx - 1, (x2_beg - half_t) / neff_map.tile_stride));
                    const int c1 = std::max(c0, std::min(neff_map.nx - 1, (x2_end - half_t) / neff_map.tile_stride));
                    tile_neff_vals.clear();
                    for (int r = r0; r <= r1; ++r) {
                        const float* row = neff_map.grid.data() + static_cast<size_t>(r) * neff_map.nx;
                        for (int c = c0; c <= c1; ++c) {
                            tile_neff_vals.push_back(row[c]);
                        }
                    }
                    if (!tile_neff_vals.empty()) {
                        const size_t q25 = tile_neff_vals.size() / 4;
                        std::nth_element(tile_neff_vals.begin(), tile_neff_vals.begin() + q25, tile_neff_vals.end());
                        const double loc = std::max(1.0, static_cast<double>(tile_neff_vals[q25]));
                        tile_neff = std::min(tile_neff, loc);
                    }
                }
                active_tiles.push_back(tc);
                active_ks.push_back(sm8650::compute_ksigma_affine(src_prof, anchor_prof, iso, tile_neff));
            }
        }
        s2_active_tiles = active_tiles.size();

        if (s2_active_tiles == 0) {
            for (size_t i = 0; i < n_px; ++i) {
                float v = merged_bayer[i];
                final_bayer[i] = v < 0.0f ? 0.0f : (v > 1.0f ? 1.0f : v);
            }
        } else {
            const size_t pad_px = static_cast<size_t>(grid.padded_h) * grid.padded_w;
            // Pre-vote HTP power burst BEFORE ~118 MB acc/wsum zero-init so DSP clocks ramp concurrently
            HtpPowerBurstGuard pwr_guard(handle->npu);
            std::vector<float>& acc = handle->scratch_acc;
            std::vector<float>& wsum = handle->scratch_wsum;
            acc.resize(is_jdd_model ? (pad_px * 3) : pad_px);
            wsum.resize(pad_px);
            {
                // Parallel 4-thread zero-init of acc+wsum buffers
                constexpr int kZThreads = 4;
                std::thread zt[kZThreads];
                for (int t = 0; t < kZThreads; ++t) {
                    const size_t s0 = (pad_px * static_cast<size_t>(t)) / kZThreads;
                    const size_t s1 = (pad_px * static_cast<size_t>(t + 1)) / kZThreads;
                    zt[t] = std::thread([&, s0, s1]() {
#ifdef __ANDROID__
                        setpriority(PRIO_PROCESS, 0, 2);
#endif
                        if (is_jdd_model) {
                            std::memset(acc.data() + s0 * 3, 0, (s1 - s0) * 3 * sizeof(float));
                        } else {
                            std::memset(acc.data() + s0, 0, (s1 - s0) * sizeof(float));
                        }
                        std::memset(wsum.data() + s0, 0, (s1 - s0) * sizeof(float));
                    });
                }
                for (int t = 0; t < kZThreads; ++t) zt[t].join();
            }

            {
                if (s2_active_tiles == 1) {
                    sm8650::pack_tile_to_nchw_u16(merged_bayer.data(), img_h, img_w, cfa, active_tiles[0], grid.tile_size,
                                                  active_ks[0], handle->npu.input_spec().scale, handle->npu.input_spec().offset,
                                                  handle->npu.input_buffer(0));
                    double ex = 0.0;
                    if (!handle->npu.execute_slot(0, &ex, &err)) {
                        write_str_buf(err_buf, err_len, "Stage 2 NPU tile 0 failed: " + err);
                        return -3;
                    }
                    npu_ms += ex;
                    if (is_jdd_model) {
                        sm8650::unpack_jdd_nchw_u16_and_accumulate(handle->npu.output_buffer(0), grid, active_tiles[0], cfa, active_ks[0],
                                                                   handle->npu.output_spec().scale, handle->npu.output_spec().offset,
                                                                   acc, wsum);
                    } else {
                        sm8650::unpack_nchw_u16_and_accumulate(handle->npu.output_buffer(0), grid, active_tiles[0], cfa, active_ks[0],
                                                               handle->npu.output_spec().scale, handle->npu.output_spec().offset,
                                                               acc, wsum);
                    }
                } else {
                    sm8650::pack_tile_to_nchw_u16(merged_bayer.data(), img_h, img_w, cfa, active_tiles[0], grid.tile_size,
                                                  active_ks[0], handle->npu.input_spec().scale, handle->npu.input_spec().offset,
                                                  handle->npu.input_buffer(0));

                    std::mutex mtx;
                    std::condition_variable cv;
                    int job_idx = -1;
                    bool job_ready = false;
                    bool stop_worker = false;

                    std::thread cpu_worker([&]() {
#ifdef __ANDROID__
                        setpriority(PRIO_PROCESS, 0, 2);
#endif
                        while (true) {
                            int i = -1;
                            {
                                std::unique_lock<std::mutex> wlk(mtx);
                                cv.wait(wlk, [&]() { return job_ready || stop_worker; });
                                if (stop_worker) return;
                                i = job_idx;
                                job_ready = false;
                            }
                            const int other = (i & 1) ^ 1;
                            if (i > 0) {
                                if (is_jdd_model) {
                                    sm8650::unpack_jdd_nchw_u16_and_accumulate(
                                        handle->npu.output_buffer(other), grid, active_tiles[i - 1], cfa, active_ks[i - 1],
                                        handle->npu.output_spec().scale, handle->npu.output_spec().offset, acc, wsum);
                                } else {
                                    sm8650::unpack_nchw_u16_and_accumulate(
                                        handle->npu.output_buffer(other), grid, active_tiles[i - 1], cfa, active_ks[i - 1],
                                        handle->npu.output_spec().scale, handle->npu.output_spec().offset, acc, wsum);
                                }
                            }
                            if (static_cast<size_t>(i + 1) < s2_active_tiles) {
                                sm8650::pack_tile_to_nchw_u16(
                                    merged_bayer.data(), img_h, img_w, cfa, active_tiles[i + 1], grid.tile_size,
                                    active_ks[i + 1], handle->npu.input_spec().scale, handle->npu.input_spec().offset,
                                    handle->npu.input_buffer(other));
                            }
                            {
                                std::lock_guard<std::mutex> wlk(mtx);
                                job_idx = -1;
                            }
                            cv.notify_one();
                        }
                    });

                    bool failed = false;
                    for (size_t i = 0; i < s2_active_tiles; ++i) {
                        {
                            std::lock_guard<std::mutex> wlk(mtx);
                            job_idx = static_cast<int>(i);
                            job_ready = true;
                        }
                        cv.notify_one();

                        double ex = 0.0;
                        bool ok_exec = handle->npu.execute_slot(static_cast<int>(i & 1), &ex, &err);
                        npu_ms += ex;

                        {
                            std::unique_lock<std::mutex> wlk(mtx);
                            cv.wait(wlk, [&]() { return job_idx == -1; });
                        }
                        if (!ok_exec) {
                            failed = true;
                            break;
                        }
                    }
                    {
                        std::lock_guard<std::mutex> wlk(mtx);
                        stop_worker = true;
                    }
                    cv.notify_one();
                    cpu_worker.join();
                    if (failed) {
                        write_str_buf(err_buf, err_len, "Stage 2 NPU execute failed: " + err);
                        return -3;
                    }
                    const int last_slot = static_cast<int>((s2_active_tiles - 1) & 1);
                    if (is_jdd_model) {
                        sm8650::unpack_jdd_nchw_u16_and_accumulate(
                            handle->npu.output_buffer(last_slot), grid, active_tiles[s2_active_tiles - 1], cfa,
                            active_ks[s2_active_tiles - 1],
                            handle->npu.output_spec().scale, handle->npu.output_spec().offset, acc, wsum);
                    } else {
                        sm8650::unpack_nchw_u16_and_accumulate(
                            handle->npu.output_buffer(last_slot), grid, active_tiles[s2_active_tiles - 1], cfa,
                            active_ks[s2_active_tiles - 1],
                            handle->npu.output_spec().scale, handle->npu.output_spec().offset, acc, wsum);
                    }
                }
            }

            const float a_sh = (cfg->alpha_shadow > 0.0f || cfg->alpha_highlight > 0.0f) ? cfg->alpha_shadow : 0.85f;
            const float a_hi = (cfg->alpha_shadow > 0.0f || cfg->alpha_highlight > 0.0f) ? cfg->alpha_highlight : 0.15f;
            // Optional coupling with Stage 3 local shadow lift / ETTR gain (strictly pre-G_ettr noise model)
            const float boost_pre = (cfg->post_raw_boost > 0.0f) ? cfg->post_raw_boost : 1.0f;
            const float sh_bias = std::min(1.0f, std::max(0.0f, std::log2(std::max(1.0f, boost_pre)) / 1.5f)) *
                                  ((cfg->hdr_headroom_stops > 0.01f) ? 1.0f : 0.45f);
            const sm8650::SnrBlendConfig snr_cfg = sm8650::make_snr_blend_config(
                src_prof, iso, neff_map.valid() ? &neff_map : nullptr, n_eff, sh_bias);
            if (is_jdd_model) {
                sm8650::finalize_and_blend_jdd_rgb(grid, acc, wsum, merged_bayer.data(), cfa,
                                                   a_sh, a_hi, 0.04f, 0.35f, jdd_rgb.data(),
                                                   &ks_safe, &snr_cfg);
                jdd_rgb_ready = true;
                std::memcpy(final_bayer.data(), merged_bayer.data(), n_px * sizeof(float));
            } else {
                sm8650::finalize_and_blend_bayer(grid, acc, wsum, merged_bayer.data(),
                                                 a_sh, a_hi, 0.04f, 0.35f, final_bayer.data(),
                                                 &ks_safe, &snr_cfg);
            }
        }
    }
    const double stage2_wall_ms = ms_since(t_s2_0);

    // Join async GPU MFSR 1.5x before Stage-3 reuses Stage-1 VRAM
    if (hcfg.mfsr_async) {
        double mfsr_wait_ms = 0.0;
        handle->merger.finish_mfsr_async(&mfsr_out, &mfsr_wait_ms);
        OPENISP_LOGI("MFSR 1.5x async overlapped with Stage-2 (tail wait=%.1f ms)", mfsr_wait_ms);
    }

    // Optional 16-bit linear Bayer output for DNG saving
    out->raw_width = img_w;
    out->raw_height = img_h;
    if (cfg->save_dng) {
        auto* raw_out = static_cast<uint16_t*>(std::malloc(n_px * sizeof(uint16_t)));
        if (!raw_out) {
            write_str_buf(err_buf, err_len, "Out of memory allocating bayer_u16_out");
            raw_pipe_free_output(out);
            return -4;
        }
        for (size_t i = 0; i < n_px; ++i) {
            float v = std::min(1.0f, std::max(0.0f, final_bayer[i]));
            raw_out[i] = static_cast<uint16_t>(std::lround(v * 65535.0f));
        }
        out->bayer_u16_out = raw_out;
    }

    // Stage 3: HNCS-inspired Display P3 + optional ISO 21496-1 Gain Map (Phase 3B)
    double stage3_ms = 0.0;
    int ccm_mode_used = -1;
    float fcs_log = 0.0f;
    float p3_mat_log[9] = {};
    if (cfg->mode == RAW_PIPE_MODE_STANDARD_HDR) {
        auto t_s3 = Clock::now();
        const bool mfsr_active = (want_mfsr_1_5x &&
                                  (mfsr_out.gpu_resident ||
                                   (!mfsr_out.detail_y_q14.empty() && !mfsr_out.gate_u8.empty())) &&
                                  mfsr_out.out_w == (((img_w * 3) / 2) & ~1) &&
                                  mfsr_out.out_h == (((img_h * 3) / 2) & ~1));
        const int max_dev_w = mfsr_active ? mfsr_out.out_w : img_w;
        const int max_dev_h = mfsr_active ? mfsr_out.out_h : img_h;
        const bool want_yuv = (cfg->yuv420_out != 0 && handle->opencl_ok &&
                               (max_dev_w & 3) == 0 && (max_dev_h & 3) == 0);
        const size_t rgba_bytes = want_yuv
            ? (static_cast<size_t>(max_dev_w) * static_cast<size_t>(max_dev_h) * 3 / 2)
            : (static_cast<size_t>(max_dev_w) * static_cast<size_t>(max_dev_h) * 4);
        const bool use_ext_rgba = (cfg->ext_rgba8_out != nullptr && cfg->ext_rgba8_cap >= rgba_bytes);
        uint8_t* rgba_out = use_ext_rgba ? cfg->ext_rgba8_out : static_cast<uint8_t*>(std::malloc(rgba_bytes));
        if (!rgba_out) {
            write_str_buf(err_buf, err_len, "Out of memory allocating sdr_rgba8_out");
            raw_pipe_free_output(out);
            return -5;
        }
        const bool want_gm = (cfg->hdr_headroom_stops > 0.01f);
        uint8_t* gm_out = nullptr;
        bool use_ext_gm = false;
        if (want_gm) {
            const size_t gm_bytes = want_yuv
                ? (static_cast<size_t>(max_dev_w / 4) * static_cast<size_t>(max_dev_h / 4))
                : (static_cast<size_t>(max_dev_w / 2) * static_cast<size_t>(max_dev_h / 2));
            use_ext_gm = (cfg->ext_gainmap_out != nullptr && cfg->ext_gainmap_cap >= gm_bytes);
            gm_out = use_ext_gm ? cfg->ext_gainmap_out : static_cast<uint8_t*>(std::malloc(gm_bytes));
            if (!gm_out) {
                if (!use_ext_rgba) std::free(rgba_out);
                write_str_buf(err_buf, err_len, "Out of memory allocating gainmap_r8_out");
                raw_pipe_free_output(out);
                return -5;
            }
        }
        sm8650::HdrDevelopParams hp;
        hp.width = img_w;
        hp.height = img_h;
        hp.cfa_id = cfg->cfa_id & 3;
        std::memcpy(hp.as_shot_neutral, cfg->as_shot_neutral, sizeof(hp.as_shot_neutral));
        std::memcpy(hp.color_matrix1, cfg->color_matrix1, sizeof(hp.color_matrix1));
        std::memcpy(hp.color_matrix2, cfg->color_matrix2, sizeof(hp.color_matrix2));
        std::memcpy(hp.color_correction_transform, cfg->color_correction_transform,
                    sizeof(hp.color_correction_transform));
        hp.lsc_map = cfg->lsc_map;
        hp.lsc_w = cfg->lsc_w;
        hp.lsc_h = cfg->lsc_h;
        hp.orientation_deg = cfg->orientation_deg;
        hp.hdr_headroom_stops = cfg->hdr_headroom_stops;
        const float boost = (cfg->post_raw_boost > 0.0f) ? cfg->post_raw_boost : 1.0f;
        if (cfg->exposure_policy == 1) {
            // LEGACY_BASELINE: old fixed 1.18x + local shadow lift + full sat boost (for A/B)
            hp.exposure_scale = std::min(4.0f, std::max(1.0f, boost * 1.18f));
            hp.local_shadow_lift = (cfg->hdr_headroom_stops > 0.01f) ? 1.0f : 0.45f;
            hp.enable_global_roi_exposure = false;
            hp.sat_boost_scale = 1.0f;
        } else if (cfg->exposure_policy == 2) {
            // MANUAL_LOCK: honor user's explicit manual ISO+Shutter or manual EV
            hp.exposure_scale = std::min(8.0f, std::max(0.5f, boost));
            hp.local_shadow_lift = 0.0f;
            hp.enable_global_roi_exposure = false;
            hp.sat_boost_scale = 0.25f;
        } else {
            // GLOBAL_ROI (default): pure global subject-anchored exposure, zero local shadow lift, restrained color
            hp.exposure_scale = std::min(8.0f, std::max(0.5f, boost));
            hp.local_shadow_lift = 0.0f;
            hp.enable_global_roi_exposure = true;
            hp.sat_boost_scale = 0.25f;
        }
        hp.roi_type = cfg->roi_type;
        if (cfg->roi_rect[2] > cfg->roi_rect[0] + 0.02f && cfg->roi_rect[3] > cfg->roi_rect[1] + 0.02f) {
            std::memcpy(hp.roi_rect, cfg->roi_rect, sizeof(hp.roi_rect));
        }
        hp.scene_bv = (cfg->scene_bv > -90.0f) ? cfg->scene_bv : 6.0f;
        hp.wb_mode = (cfg->wb_mode == 1) ? sm8650::WB_MODE_RESTORE
                   : ((cfg->wb_mode == 2) ? sm8650::WB_MODE_DAYLIGHT : sm8650::WB_MODE_ATMOSPHERE);
        hp.wb_natural_strength = cfg->has_wb_strength
            ? std::min(1.0f, std::max(0.0f, cfg->wb_natural_strength))
            : 0.50f;
        hp.vibrance = std::min(1.0f, std::max(0.0f, cfg->vibrance));
        hp.yuv420_out = want_yuv;
        if (active_slot == 2 && img_w == 4208 && img_h == 3120) {
            // Calibrated Brown-Conrady Full Rational LDC for Meizu 21 Cam 3 (0.7x UW, RMS=0.753px, lineDev=0.968px)
            hp.ldc_enable = true;
            const float uw_ldc[11] = {
                1921.73f, 1922.49f, 2117.67f, 1558.68f,
                -2.234250f, 2.310043f, -0.331342f,
                -2.180980f, 2.187322f, -0.236779f,
                0.985f
            };
            std::memcpy(hp.ldc_params, uw_ldc, sizeof(uw_ldc));
        }
        hp.pre_demosaiced_rgb_01 = jdd_rgb_ready ? jdd_rgb.data() : nullptr;
        hp.iso = static_cast<float>(iso);
        hp.digital_zoom = eff_dz;
        if (use_isz || eff_dz >= 1.5f) {
            hp.fcs_strength = 1.0f;
            hp.fcs_sigma_uv = 0.08f;
            hp.defringe_strength = 0.85f;
        } else {
            hp.fcs_strength = 0.45f;
            hp.fcs_sigma_uv = 0.06f;
            hp.defringe_strength = (active_slot == 2) ? 0.85f : 0.75f;
        }
        fcs_log = hp.fcs_strength;
        if (mfsr_active) {
            hp.mfsr_detail_y_q14 = mfsr_out.detail_y_q14.empty() ? nullptr : mfsr_out.detail_y_q14.data();
            hp.mfsr_gate_u8 = mfsr_out.gate_u8.empty() ? nullptr : mfsr_out.gate_u8.data();
            hp.mfsr_w = mfsr_out.out_w;
            hp.mfsr_h = mfsr_out.out_h;
            hp.mfsr_on_gpu_only = mfsr_out.gpu_resident;
        }
        if (handle->opencl_ok) {
            hp.gpu_post_rcd_fn = [](const sm8650::Stage3PostRcdGpuArgs& gargs, void* ctx) -> bool {
                auto* m = static_cast<sm8650::HdrPlusMerger*>(ctx);
                std::string gerr;
                if (!m->run_stage3_post_rcd_opencl(gargs, &gerr)) {
                    OPENISP_LOGW("Stage-3 OpenCL post-RCD failed (%s); falling back to CPU", gerr.c_str());
                    return false;
                }
                return true;
            };
            hp.gpu_post_rcd_ctx = &handle->merger;
        }

        int ow = 0, oh = 0;
        sm8650::HdrGainMapMeta gm_meta;
        if (!sm8650::develop_stage3_hncs_hdr(final_bayer.data(), hp, rgba_out, ow, oh, gm_out, gm_meta)) {
            if (!use_ext_rgba) std::free(rgba_out);
            if (!use_ext_gm) std::free(gm_out);
            write_str_buf(err_buf, err_len, "Stage 3 develop_stage3_hncs_hdr failed");
            raw_pipe_free_output(out);
            return -6;
        }
        out->sdr_rgba8_out = rgba_out;
        out->gainmap_r8_out = gm_out;
        out->ext_rgba8_used = use_ext_rgba ? 1 : 0;
        out->ext_gainmap_used = use_ext_gm ? 1 : 0;
        out->yuv420_used = gm_meta.yuv420_used ? 1 : 0;
        out->width = ow;
        out->height = oh;
        out->gainmap_w = gm_meta.gainmap_w;
        out->gainmap_h = gm_meta.gainmap_h;
        out->gm_ratio_min = gm_meta.ratio_min;
        out->gm_ratio_max = gm_meta.ratio_max;
        out->gm_gamma = gm_meta.gamma;
        out->gm_offset_sdr = gm_meta.eps_sdr;
        out->gm_offset_hdr = gm_meta.eps_hdr;
        out->gm_headroom_stops = gm_meta.headroom_stops;
        out->metered_roi_luma = gm_meta.metered_roi_luma;
        out->applied_global_ev = gm_meta.applied_global_ev;
        out->awb_cct_k = gm_meta.awb_cct_k;
        out->final_cct_k = gm_meta.final_cct_k;
        ccm_mode_used = gm_meta.ccm_mode_used;
        std::memcpy(p3_mat_log, gm_meta.resolved_p3_matrix, sizeof(p3_mat_log));
        stage3_ms = ms_since(t_s3);
    } else if (cfg->mode == RAW_PIPE_MODE_FILM_SIM) {
        auto t_s3 = Clock::now();
        auto* rgba_out = static_cast<uint8_t*>(std::malloc(n_px * 4));
        if (!rgba_out) {
            write_str_buf(err_buf, err_len, "Out of memory allocating sdr_rgba8_out");
            raw_pipe_free_output(out);
            return -5;
        }
        sm8650::Stage3Params sp;
        sp.width = img_w;
        sp.height = img_h;
        sp.cfa_id = cfg->cfa_id & 3;
        std::memcpy(sp.as_shot_neutral, cfg->as_shot_neutral, sizeof(sp.as_shot_neutral));
        std::memcpy(sp.color_matrix1, cfg->color_matrix1, sizeof(sp.color_matrix1));
        sp.lsc_map = cfg->lsc_map;
        sp.lsc_w = cfg->lsc_w;
        sp.lsc_h = cfg->lsc_h;
        sp.orientation_deg = cfg->orientation_deg;

        int ow = 0, oh = 0;
        if (!sm8650::develop_stage3_srgb(final_bayer.data(), sp, rgba_out, ow, oh)) {
            std::free(rgba_out);
            write_str_buf(err_buf, err_len, "Stage 3 develop_stage3_srgb failed");
            raw_pipe_free_output(out);
            return -6;
        }
        out->sdr_rgba8_out = rgba_out;
        out->width = ow;
        out->height = oh;
        stage3_ms = ms_since(t_s3);
    } else {
        out->width = img_w;
        out->height = img_h;
    }

    out->timings.cl_alloc_ms = mt.alloc_ms;
    out->timings.load_pack_ms = mt.upload_ms;
    out->timings.hdrplus_align_ms = mt.align_ms;
    out->timings.hdrplus_wiener_ms = mt.wiener_ms;
    out->timings.hdrplus_dl_ms = mt.download_ms;
    out->timings.stage2_wall_ms = stage2_wall_ms;
    out->timings.stage2_npu_ms = npu_ms;
    out->timings.stage3_develop_ms = stage3_ms;
    out->timings.total_ms = ms_since(t_total0);
    out->timings.n_eff = n_eff;

    float neff_min = n_eff, neff_max = n_eff;
    if (neff_map.valid()) {
        neff_min = neff_map.grid[0];
        neff_max = neff_map.grid[0];
        for (float v : neff_map.grid) {
            if (v < neff_min) neff_min = v;
            if (v > neff_max) neff_max = v;
        }
    }
    const char* ccm_name = (ccm_mode_used == 1) ? "DYNAMIC_CCT"
                         : ((ccm_mode_used == 2) ? "DNG_CM1_CM2_BRADFORD"
                         : ((ccm_mode_used == 0) ? "IDENTITY" : "N/A"));
    (void)ccm_name;
    OPENISP_LOGI("BURST_DONE %dx%d(%df) profile=%s npu_model=%s slot=%d isz_mode=%d zoom=%.2f dz=%.2f fcs=%.2f mfsr15=%d(%.1fms) out=%dx%d s1_np=(%.2e,%.2e) cvt_k=%.3f cvt_b=%.2f ks_safe=[%.3f,%.3f] s2_tiles=%zu/%zu n_eff=%.3f[%.2f..%.2f] ccm=%s wb_mode=%d wb_str=%.2f exp_pol=%d roi=%d bv=%.2f l_roi=%.4f dEV=%+.2f cct=%.0f->%.0fK p3_row0=[%.3f,%.3f,%.3f] p3_diag=[%.3f,%.3f,%.3f] "
                 "alloc=%.1f up=%.1f align=%.1f wiener=%.1f dl=%.1f s2=%.1f(npu=%.1f) s3=%.1f total=%.1f ms",
                 img_w, img_h, num_frames, profile_tag, npu_model_tag, active_slot, cfg->isz_mode, cfg->zoom_ratio, eff_dz, fcs_log,
                 (mfsr_out.gpu_resident || !mfsr_out.detail_y_q14.empty()) ? 1 : 0, mfsr_out.mfsr_ms,
                 out->width, out->height, s1_np_a, s1_np_b, ks.cvt_k, ks.cvt_b,
                 ks_safe.ramp_start, ks_safe.ramp_end, s2_active_tiles, s2_total_tiles, n_eff, neff_min, neff_max, ccm_name,
                 cfg->wb_mode, cfg->has_wb_strength ? cfg->wb_natural_strength : 0.50f,
                 cfg->exposure_policy, cfg->roi_type, cfg->scene_bv,
                 out->metered_roi_luma, out->applied_global_ev, out->awb_cct_k, out->final_cct_k,
                 p3_mat_log[0], p3_mat_log[1], p3_mat_log[2],
                 p3_mat_log[0], p3_mat_log[4], p3_mat_log[8],
                 mt.alloc_ms, mt.upload_ms, mt.align_ms, mt.wiener_ms, mt.download_ms,
                 stage2_wall_ms, npu_ms, stage3_ms, out->timings.total_ms);
    return 0;
}

int raw_pipe_patch_dng_mem(const uint8_t* template_dng,
                           size_t template_size,
                           const uint16_t* bayer_u16,
                           int width,
                           int height,
                           uint8_t** out_dng,
                           size_t* out_size,
                           char* err_buf,
                           int err_len) {
    if (!out_dng || !out_size) {
        write_str_buf(err_buf, err_len, "raw_pipe_patch_dng_mem: out pointers NULL");
        return -1;
    }
    *out_dng = nullptr;
    *out_size = 0;
    std::vector<uint8_t> patched;
    std::string err;
    if (!sm8650::write_bayer_dng_like_mem(template_dng, template_size, bayer_u16, width, height, patched, &err)) {
        write_str_buf(err_buf, err_len, err);
        return -2;
    }
    auto* mem = static_cast<uint8_t*>(std::malloc(patched.size()));
    if (!mem) {
        write_str_buf(err_buf, err_len, "raw_pipe_patch_dng_mem: OOM");
        return -3;
    }
    std::memcpy(mem, patched.data(), patched.size());
    *out_dng = mem;
    *out_size = patched.size();
    return 0;
}

void raw_pipe_free_output(RawPipeOutput* out) {
    if (!out) return;
    std::free(out->bayer_u16_out);
    if (!out->ext_rgba8_used) std::free(out->sdr_rgba8_out);
    if (!out->ext_gainmap_used) std::free(out->gainmap_r8_out);
    std::memset(out, 0, sizeof(*out));
}

void raw_pipe_free_buffer(void* ptr) {
    std::free(ptr);
}

void raw_pipe_destroy(RawPipeHandle* handle) {
    if (!handle) return;
    if (handle->prealloc_thread.joinable()) {
        handle->prealloc_thread.join();
    }
    delete handle;
}

}  // extern "C"
