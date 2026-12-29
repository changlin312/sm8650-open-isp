#include "api/raw_pipe_api.h"
#include "develop/uhdr_jpeg_encoder.h"
#include "npu/video_denoise_runner.h"

#include <android/log.h>
#include <jni.h>

#include <cstdlib>
#include <cstring>
#include <exception>
#include <mutex>
#include <string>
#include <unordered_set>
#include <vector>

namespace {
std::mutex g_direct_alloc_mtx;
std::unordered_set<void*> g_direct_allocs;
}  // namespace

#if defined(__ARM_NEON) || defined(__aarch64__)
#include <arm_neon.h>
#define JNI_USE_NEON 1
#else
#define JNI_USE_NEON 0
#endif

#define JNI_LOGI(...) __android_log_print(ANDROID_LOG_INFO, "OpenISP", __VA_ARGS__)
#define JNI_LOGE(...) __android_log_print(ANDROID_LOG_ERROR, "OpenISP", __VA_ARGS__)

namespace {

std::string jstr_to_std(JNIEnv* env, jstring js) {
    if (!js) return "";
    const char* c = env->GetStringUTFChars(js, nullptr);
    if (!c) return "";
    std::string out(c);
    env->ReleaseStringUTFChars(js, c);
    return out;
}

void throw_runtime_or_log(JNIEnv* env, const char* msg) {
    JNI_LOGE("%s", msg);
    jclass ex = env->FindClass("java/lang/RuntimeException");
    if (ex) env->ThrowNew(ex, msg);
}

}  // namespace

extern "C" {

JNIEXPORT jlong JNICALL
Java_com_sm8650_openisp_jni_RawPipeNative_nativeCreate(
    JNIEnv* env, jclass,
    jstring j_native_lib_dir,
    jstring j_model_bin_path,
    jstring j_model_bin_isz_path,
    jstring j_noise_profile_path,
    jstring j_noise_profile_isz_path,
    jstring j_noise_profile_uw_path,
    jboolean enable_opencl,
    jboolean enable_ion) {
    std::string lib_dir = jstr_to_std(env, j_native_lib_dir);
    std::string model_path = jstr_to_std(env, j_model_bin_path);
    std::string model_isz_path = jstr_to_std(env, j_model_bin_isz_path);
    std::string prof_path = jstr_to_std(env, j_noise_profile_path);
    std::string prof_isz_path = jstr_to_std(env, j_noise_profile_isz_path);
    std::string prof_uw_path = jstr_to_std(env, j_noise_profile_uw_path);

    RawPipeInitConfig cfg = {};
    cfg.native_lib_dir = lib_dir.c_str();
    cfg.model_bin_path = model_path.c_str();
    cfg.model_bin_isz_path = model_isz_path.empty() ? nullptr : model_isz_path.c_str();
    cfg.noise_profile_path = prof_path.c_str();
    cfg.enable_opencl = enable_opencl ? 1 : 0;
    cfg.enable_ion = enable_ion ? 1 : 0;
    cfg.noise_profile_isz_path = prof_isz_path.empty() ? nullptr : prof_isz_path.c_str();
    cfg.noise_profile_uw_path = prof_uw_path.empty() ? nullptr : prof_uw_path.c_str();

    char err[512] = {};
    RawPipeHandle* h = raw_pipe_create(&cfg, err, sizeof(err));
    if (!h) {
        JNI_LOGE("nativeCreate failed: %s", err);
        throw_runtime_or_log(env, err[0] ? err : "raw_pipe_create failed");
        return 0;
    }
    return reinterpret_cast<jlong>(h);
}

JNIEXPORT jstring JNICALL
Java_com_sm8650_openisp_jni_RawPipeNative_nativeSelfTest(
    JNIEnv* env, jclass, jlong handle_ptr) {
    auto* h = reinterpret_cast<RawPipeHandle*>(handle_ptr);
    char report[1024] = {};
    raw_pipe_self_test(h, report, sizeof(report));
    return env->NewStringUTF(report);
}

JNIEXPORT jbyteArray JNICALL
Java_com_sm8650_openisp_jni_RawPipeNative_nativeProcessBurst(
    JNIEnv* env, jclass,
    jlong handle_ptr,
    jobjectArray j_frame_bufs,
    jint width,
    jint height,
    jintArray j_row_strides,
    jfloatArray j_black_levels,
    jfloat white_level,
    jfloatArray j_noise_profiles,
    jint cfa_id,
    jfloat iso,
    jfloat zoom_ratio,
    jboolean isz_active,
    jint profile_slot,
    jfloat digital_zoom,
    jfloatArray j_as_shot_neutral,
    jfloatArray j_color_matrix1,
    jfloatArray j_color_matrix2,
    jfloatArray j_color_correction_transform,
    jobject j_lsc_buf,
    jint lsc_w,
    jint lsc_h,
    jint orientation_deg,
    jfloat alpha_shadow,
    jfloat alpha_highlight,
    jfloat hdr_headroom_stops,
    jfloat post_raw_boost,
    jint wb_mode,
    jfloat wb_natural_strength,
    jfloat vibrance,
    jint exposure_policy,
    jint roi_type,
    jfloatArray j_roi_rect,
    jfloat scene_bv,
    jboolean save_dng,
    jboolean mfsr_1_5x,
    jboolean prefer_yuv420,
    jbyteArray j_dng_template,
    jobject j_out_rgba_buf,
    jobject j_out_gainmap_buf,
    jintArray j_out_dims,
    jfloatArray j_out_gm_params,
    jdoubleArray j_out_timings) {
    auto* h = reinterpret_cast<RawPipeHandle*>(handle_ptr);
    if (!h || !j_frame_bufs || !j_out_rgba_buf || !j_out_dims || !j_out_timings) {
        throw_runtime_or_log(env, "nativeProcessBurst: null argument");
        return nullptr;
    }

    const int n_frames = env->GetArrayLength(j_frame_bufs);
    if (n_frames <= 0 || n_frames > 32 || width <= 0 || height <= 0 || (width & 1) != 0 || (height & 1) != 0) {
        throw_runtime_or_log(env, "nativeProcessBurst: invalid burst count or dimensions");
        return nullptr;
    }
    if (env->GetArrayLength(j_out_dims) < 4 || env->GetArrayLength(j_out_timings) < 10) {
        throw_runtime_or_log(env, "nativeProcessBurst: output dims/timings array too small");
        return nullptr;
    }

    std::vector<jint> strides(n_frames, width * 2);
    if (j_row_strides) {
        if (env->GetArrayLength(j_row_strides) < n_frames) {
            throw_runtime_or_log(env, "nativeProcessBurst: j_row_strides too short");
            return nullptr;
        }
        env->GetIntArrayRegion(j_row_strides, 0, n_frames, strides.data());
    }
    std::vector<jfloat> bls(static_cast<size_t>(n_frames) * 4, 64.0f);
    if (j_black_levels) {
        if (env->GetArrayLength(j_black_levels) < n_frames * 4) {
            throw_runtime_or_log(env, "nativeProcessBurst: j_black_levels too short");
            return nullptr;
        }
        env->GetFloatArrayRegion(j_black_levels, 0, n_frames * 4, bls.data());
    }
    std::vector<jfloat> nps(static_cast<size_t>(n_frames) * 6, 0.0f);
    if (j_noise_profiles) {
        if (env->GetArrayLength(j_noise_profiles) < n_frames * 6) {
            throw_runtime_or_log(env, "nativeProcessBurst: j_noise_profiles too short");
            return nullptr;
        }
        env->GetFloatArrayRegion(j_noise_profiles, 0, n_frames * 6, nps.data());
    }

    std::vector<RawBurstFrameView> views(n_frames);
    for (int i = 0; i < n_frames; ++i) {
        jobject buf = env->GetObjectArrayElement(j_frame_bufs, i);
        if (!buf) {
            throw_runtime_or_log(env, "nativeProcessBurst: frame DirectByteBuffer element is null");
            return nullptr;
        }
        auto* ptr = static_cast<uint16_t*>(env->GetDirectBufferAddress(buf));
        const jlong cap = env->GetDirectBufferCapacity(buf);
        env->DeleteLocalRef(buf);
        const jlong min_row = static_cast<jlong>(width) * 2;
        const jlong row_s = strides[i] >= min_row ? strides[i] : min_row;
        const jlong need_cap = static_cast<jlong>(height - 1) * row_s + min_row;
        if (!ptr || cap < need_cap) {
            throw_runtime_or_log(env, "nativeProcessBurst: frame DirectByteBuffer null or too small");
            return nullptr;
        }
        views[i].data = ptr;
        views[i].width = width;
        views[i].height = height;
        views[i].row_stride_bytes = static_cast<int>(row_s);
        std::memcpy(views[i].black_level, &bls[static_cast<size_t>(i) * 4], 4 * sizeof(float));
        views[i].white_level = white_level;
        std::memcpy(views[i].noise_profile, &nps[static_cast<size_t>(i) * 6], 6 * sizeof(float));
    }

    PipelineConfig pcfg = {};
    pcfg.mode = RAW_PIPE_MODE_STANDARD_HDR;
    pcfg.cfa_id = cfa_id;
    pcfg.iso = iso;
    pcfg.zoom_ratio = zoom_ratio;
    pcfg.isz_mode = isz_active ? 2 : 1;
    pcfg.profile_slot = profile_slot;
    pcfg.digital_zoom = digital_zoom;
    pcfg.as_shot_neutral[0] = 0.5f;
    pcfg.as_shot_neutral[1] = 1.0f;
    pcfg.as_shot_neutral[2] = 0.6f;
    if (j_as_shot_neutral && env->GetArrayLength(j_as_shot_neutral) >= 3) {
        env->GetFloatArrayRegion(j_as_shot_neutral, 0, 3, pcfg.as_shot_neutral);
    }
    if (j_color_matrix1 && env->GetArrayLength(j_color_matrix1) >= 9) {
        env->GetFloatArrayRegion(j_color_matrix1, 0, 9, pcfg.color_matrix1);
    }
    if (j_color_matrix2 && env->GetArrayLength(j_color_matrix2) >= 9) {
        env->GetFloatArrayRegion(j_color_matrix2, 0, 9, pcfg.color_matrix2);
    }
    if (j_color_correction_transform && env->GetArrayLength(j_color_correction_transform) >= 9) {
        env->GetFloatArrayRegion(j_color_correction_transform, 0, 9, pcfg.color_correction_transform);
    }
    if (j_lsc_buf && lsc_w >= 2 && lsc_h >= 2) {
        auto* lsc_ptr = static_cast<const float*>(env->GetDirectBufferAddress(j_lsc_buf));
        const jlong lsc_cap = env->GetDirectBufferCapacity(j_lsc_buf);
        const jlong need_lsc = static_cast<jlong>(lsc_w) * static_cast<jlong>(lsc_h) * 4 * static_cast<jlong>(sizeof(float));
        if (lsc_ptr && lsc_cap >= need_lsc) {
            pcfg.lsc_map = lsc_ptr;
            pcfg.lsc_w = lsc_w;
            pcfg.lsc_h = lsc_h;
        }
    }
    pcfg.orientation_deg = orientation_deg;
    pcfg.alpha_shadow = alpha_shadow;
    pcfg.alpha_highlight = alpha_highlight;
    pcfg.hdr_headroom_stops = (j_out_gainmap_buf != nullptr) ? hdr_headroom_stops : 0.0f;
    pcfg.post_raw_boost = post_raw_boost;
    pcfg.wb_mode = wb_mode;
    pcfg.has_wb_strength = 1;
    pcfg.wb_natural_strength = wb_natural_strength;
    pcfg.vibrance = vibrance;
    pcfg.exposure_policy = exposure_policy;
    pcfg.roi_type = roi_type;
    if (j_roi_rect && env->GetArrayLength(j_roi_rect) >= 4) {
        env->GetFloatArrayRegion(j_roi_rect, 0, 4, pcfg.roi_rect);
    }
    pcfg.scene_bv = scene_bv;
    pcfg.save_dng = (save_dng && j_dng_template != nullptr) ? 1 : 0;
    pcfg.mfsr_1_5x = mfsr_1_5x ? 1 : 0;
    pcfg.yuv420_out = prefer_yuv420 ? 1 : 0;

    // Zero-copy direct write into caller's reusable DirectByteBuffers (eliminates 48+3 MB malloc+memcpy)
    auto* dst_rgba = static_cast<uint8_t*>(env->GetDirectBufferAddress(j_out_rgba_buf));
    jlong dst_cap = env->GetDirectBufferCapacity(j_out_rgba_buf);
    if (dst_rgba && dst_cap > 0) {
        pcfg.ext_rgba8_out = dst_rgba;
        pcfg.ext_rgba8_cap = static_cast<size_t>(dst_cap);
    }
    if (j_out_gainmap_buf) {
        auto* dst_gm = static_cast<uint8_t*>(env->GetDirectBufferAddress(j_out_gainmap_buf));
        jlong gm_cap = env->GetDirectBufferCapacity(j_out_gainmap_buf);
        if (dst_gm && gm_cap > 0) {
            pcfg.ext_gainmap_out = dst_gm;
            pcfg.ext_gainmap_cap = static_cast<size_t>(gm_cap);
        }
    }

    RawPipeOutput out = {};
    char err[512] = {};
    int rc = raw_pipe_process_burst(h, views.data(), n_frames, &pcfg, &out, err, sizeof(err));
    if (rc != 0) {
        raw_pipe_free_output(&out);
        throw_runtime_or_log(env, err[0] ? err : "raw_pipe_process_burst failed");
        return nullptr;
    }

    // Copy only if engine did not write directly into caller's DirectByteBuffer
    const size_t need_bytes = out.yuv420_used
        ? (static_cast<size_t>(out.width) * static_cast<size_t>(out.height) * 3 / 2)
        : (static_cast<size_t>(out.width) * static_cast<size_t>(out.height) * 4);
    if (!out.ext_rgba8_used) {
        if (dst_rgba && out.sdr_rgba8_out && static_cast<jlong>(need_bytes) <= dst_cap) {
            std::memcpy(dst_rgba, out.sdr_rgba8_out, need_bytes);
        } else {
            raw_pipe_free_output(&out);
            throw_runtime_or_log(env, "nativeProcessBurst: output DirectByteBuffer too small");
            return nullptr;
        }
    }

    jint dims[5] = {out.width, out.height, out.raw_width, out.raw_height, out.yuv420_used};
    const jsize dims_len = env->GetArrayLength(j_out_dims);
    env->SetIntArrayRegion(j_out_dims, 0, dims_len >= 5 ? 5 : 4, dims);

    if (!out.ext_gainmap_used && j_out_gainmap_buf && out.gainmap_r8_out && out.gainmap_w > 0 && out.gainmap_h > 0) {
        auto* dst_gm = static_cast<uint8_t*>(env->GetDirectBufferAddress(j_out_gainmap_buf));
        jlong gm_cap = env->GetDirectBufferCapacity(j_out_gainmap_buf);
        const size_t gm_bytes = static_cast<size_t>(out.gainmap_w) * static_cast<size_t>(out.gainmap_h);
        if (dst_gm && static_cast<jlong>(gm_bytes) <= gm_cap) {
            std::memcpy(dst_gm, out.gainmap_r8_out, gm_bytes);
        }
    }
    if (j_out_gm_params && env->GetArrayLength(j_out_gm_params) >= 8) {
        jfloat gmp[8] = {
            static_cast<jfloat>(out.gainmap_w),
            static_cast<jfloat>(out.gainmap_h),
            out.gm_ratio_min,
            out.gm_ratio_max,
            out.gm_gamma,
            out.gm_offset_sdr,
            out.gm_offset_hdr,
            out.gm_headroom_stops
        };
        env->SetFloatArrayRegion(j_out_gm_params, 0, 8, gmp);
    }

    jdouble tm[10] = {
        out.timings.cl_alloc_ms,
        out.timings.load_pack_ms,
        out.timings.hdrplus_align_ms,
        out.timings.hdrplus_wiener_ms,
        out.timings.hdrplus_dl_ms,
        out.timings.stage2_wall_ms,
        out.timings.stage2_npu_ms,
        out.timings.stage3_develop_ms,
        out.timings.total_ms,
        static_cast<jdouble>(out.timings.n_eff)
    };
    env->SetDoubleArrayRegion(j_out_timings, 0, 10, tm);

    // Optional in-memory DNG patching
    jbyteArray j_dng_out = nullptr;
    if (pcfg.save_dng && out.bayer_u16_out && j_dng_template) {
        const jsize tpl_len = env->GetArrayLength(j_dng_template);
        jbyte* tpl_ptr = (tpl_len > 0) ? env->GetByteArrayElements(j_dng_template, nullptr) : nullptr;
        if (tpl_ptr) {
            uint8_t* dng_mem = nullptr;
            size_t dng_sz = 0;
            int prc = raw_pipe_patch_dng_mem(reinterpret_cast<const uint8_t*>(tpl_ptr),
                                             static_cast<size_t>(tpl_len),
                                             out.bayer_u16_out,
                                             out.raw_width,
                                             out.raw_height,
                                             &dng_mem,
                                             &dng_sz,
                                             err,
                                             sizeof(err));
            env->ReleaseByteArrayElements(j_dng_template, tpl_ptr, JNI_ABORT);
            if (prc == 0 && dng_mem && dng_sz > 0) {
                j_dng_out = env->NewByteArray(static_cast<jsize>(dng_sz));
                if (j_dng_out) {
                    env->SetByteArrayRegion(j_dng_out, 0, static_cast<jsize>(dng_sz),
                                            reinterpret_cast<const jbyte*>(dng_mem));
                }
                raw_pipe_free_buffer(dng_mem);
            } else {
                JNI_LOGE("raw_pipe_patch_dng_mem failed (rc=%d): %s", prc, err);
            }
        }
    }

    raw_pipe_free_output(&out);
    return j_dng_out;
}

JNIEXPORT void JNICALL
Java_com_sm8650_openisp_jni_RawPipeNative_nativeDestroy(
    JNIEnv*, jclass, jlong handle_ptr) {
    auto* h = reinterpret_cast<RawPipeHandle*>(handle_ptr);
    if (h) raw_pipe_destroy(h);
}

JNIEXPORT jboolean JNICALL
Java_com_sm8650_openisp_jni_RawPipeNative_nativeUnpackRaw10ToU16(
    JNIEnv* env, jclass,
    jobject j_src_raw10,
    jint src_row_stride_bytes,
    jobject j_dst_u16,
    jint width,
    jint height) {
    if (!j_src_raw10 || !j_dst_u16 || width <= 0 || height <= 0 || (width & 3) != 0) {
        return JNI_FALSE;
    }
    const auto* src = static_cast<const uint8_t*>(env->GetDirectBufferAddress(j_src_raw10));
    auto* dst = static_cast<uint16_t*>(env->GetDirectBufferAddress(j_dst_u16));
    const jlong src_cap = env->GetDirectBufferCapacity(j_src_raw10);
    const jlong dst_cap = env->GetDirectBufferCapacity(j_dst_u16);
    const int min_src_row = (width / 4) * 5;
    if (!src || !dst || src_row_stride_bytes < min_src_row) {
        return JNI_FALSE;
    }
    const jlong need_src = static_cast<jlong>(height - 1) * src_row_stride_bytes + min_src_row;
    const jlong need_dst = static_cast<jlong>(width) * height * 2;
    if (src_cap < need_src || dst_cap < need_dst) {
        return JNI_FALSE;
    }

    const int groups = width / 4;
    for (int y = 0; y < height; ++y) {
        const uint8_t* s = src + static_cast<size_t>(y) * src_row_stride_bytes;
        uint16_t* d = dst + static_cast<size_t>(y) * width;
        int g = 0;
#if JNI_USE_NEON
        // Process 32 pixels (8 groups of 5 bytes = 40 bytes -> 32 uint16) per iteration with ARM NEON
        const uint8x8_t v_mask3 = vdup_n_u8(0x03u);
        for (; g + 8 <= groups; g += 8) {
            uint8_t hi0[8] = {s[0], s[5], s[10], s[15], s[20], s[25], s[30], s[35]};
            uint8_t hi1[8] = {s[1], s[6], s[11], s[16], s[21], s[26], s[31], s[36]};
            uint8_t hi2[8] = {s[2], s[7], s[12], s[17], s[22], s[27], s[32], s[37]};
            uint8_t hi3[8] = {s[3], s[8], s[13], s[18], s[23], s[28], s[33], s[38]};
            uint8_t lo[8]  = {s[4], s[9], s[14], s[19], s[24], s[29], s[34], s[39]};
            uint8x8_t v_hi0 = vld1_u8(hi0);
            uint8x8_t v_hi1 = vld1_u8(hi1);
            uint8x8_t v_hi2 = vld1_u8(hi2);
            uint8x8_t v_hi3 = vld1_u8(hi3);
            uint8x8_t v_lo  = vld1_u8(lo);

            uint16x8_t p0 = vorrq_u16(vshlq_n_u16(vmovl_u8(v_hi0), 2),
                                      vmovl_u8(vand_u8(v_lo, v_mask3)));
            uint16x8_t p1 = vorrq_u16(vshlq_n_u16(vmovl_u8(v_hi1), 2),
                                      vmovl_u8(vand_u8(vshr_n_u8(v_lo, 2), v_mask3)));
            uint16x8_t p2 = vorrq_u16(vshlq_n_u16(vmovl_u8(v_hi2), 2),
                                      vmovl_u8(vand_u8(vshr_n_u8(v_lo, 4), v_mask3)));
            uint16x8_t p3 = vorrq_u16(vshlq_n_u16(vmovl_u8(v_hi3), 2),
                                      vmovl_u8(vshr_n_u8(v_lo, 6)));

            uint16x8x4_t out4 = {{p0, p1, p2, p3}};
            vst4q_u16(d, out4);
            s += 40;
            d += 32;
        }
#endif
        for (; g < groups; ++g) {
            const uint8_t b0 = s[0];
            const uint8_t b1 = s[1];
            const uint8_t b2 = s[2];
            const uint8_t b3 = s[3];
            const uint8_t lo = s[4];
            d[0] = static_cast<uint16_t>((static_cast<uint32_t>(b0) << 2) | (lo & 0x03u));
            d[1] = static_cast<uint16_t>((static_cast<uint32_t>(b1) << 2) | ((lo >> 2) & 0x03u));
            d[2] = static_cast<uint16_t>((static_cast<uint32_t>(b2) << 2) | ((lo >> 4) & 0x03u));
            d[3] = static_cast<uint16_t>((static_cast<uint32_t>(b3) << 2) | ((lo >> 6) & 0x03u));
            s += 5;
            d += 4;
        }
    }
    return JNI_TRUE;
}

JNIEXPORT jobject JNICALL
Java_com_sm8650_openisp_jni_RawPipeNative_nativeAllocDirect(
    JNIEnv* env, jclass, jint size_bytes) {
    if (size_bytes <= 0) return nullptr;
    void* ptr = std::malloc(static_cast<size_t>(size_bytes));
    if (!ptr) return nullptr;
    jobject buf = env->NewDirectByteBuffer(ptr, static_cast<jlong>(size_bytes));
    if (!buf) {
        std::free(ptr);
        return nullptr;
    }
    std::lock_guard<std::mutex> lk(g_direct_alloc_mtx);
    g_direct_allocs.insert(ptr);
    return buf;
}

JNIEXPORT void JNICALL
Java_com_sm8650_openisp_jni_RawPipeNative_nativeFreeDirect(
    JNIEnv* env, jclass, jobject j_buf) {
    if (!j_buf) return;
    void* ptr = env->GetDirectBufferAddress(j_buf);
    if (!ptr) return;
    bool owned = false;
    {
        std::lock_guard<std::mutex> lk(g_direct_alloc_mtx);
        auto it = g_direct_allocs.find(ptr);
        if (it != g_direct_allocs.end()) {
            g_direct_allocs.erase(it);
            owned = true;
        }
    }
    if (owned) {
        std::free(ptr);
    } else {
        JNI_LOGE("nativeFreeDirect ignored unknown/double-freed pointer %p", ptr);
    }
}

JNIEXPORT jboolean JNICALL
Java_com_sm8650_openisp_jni_RawPipeNative_nativeIsUhdrEncoderAvailable(JNIEnv*, jclass) {
    return sm8650::uhdr_native_encoder_available() ? JNI_TRUE : JNI_FALSE;
}

JNIEXPORT jbyteArray JNICALL
Java_com_sm8650_openisp_jni_RawPipeNative_nativeEncodeUhdrJpeg(
    JNIEnv* env, jclass,
    jobject j_pixel_buf,
    jboolean is_yuv420,
    jint width,
    jint height,
    jint quality,
    jobject j_gm_buf,
    jint gm_w,
    jint gm_h,
    jfloatArray j_gm_params,
    jstring j_make,
    jstring j_model,
    jint iso,
    jlong exposure_ns,
    jstring j_date_time,
    jfloat focal_length_mm,
    jfloat f_number,
    jint focal_length_35mm,
    jstring j_lens_model,
    jobject j_thumb_rgba_buf,
    jint thumb_size) {
    if (!j_pixel_buf || width <= 0 || height <= 0 || (width & 1) != 0 || (height & 1) != 0) {
        return nullptr;
    }
    const auto* pix = static_cast<const uint8_t*>(env->GetDirectBufferAddress(j_pixel_buf));
    const jlong pix_cap = env->GetDirectBufferCapacity(j_pixel_buf);
    const size_t y_sz = static_cast<size_t>(width) * static_cast<size_t>(height);
    const size_t c_sz = static_cast<size_t>(width >> 1) * static_cast<size_t>(height >> 1);
    const size_t need_pix = is_yuv420 ? (y_sz + 2 * c_sz) : (y_sz * 4);
    if (!pix || pix_cap < static_cast<jlong>(need_pix)) {
        JNI_LOGE("nativeEncodeUhdrJpeg: pixel buffer null or too small");
        return nullptr;
    }

    sm8650::UhdrJpegEncodeParams p;
    p.width = width;
    p.height = height;
    p.quality = quality;
    if (is_yuv420) {
        p.y_plane = pix;
        p.u_plane = pix + y_sz;
        p.v_plane = pix + y_sz + c_sz;
    } else {
        p.rgba8 = pix;
    }

    if (j_gm_buf && gm_w > 0 && gm_h > 0 && j_gm_params && env->GetArrayLength(j_gm_params) >= 8) {
        const auto* gm = static_cast<const uint8_t*>(env->GetDirectBufferAddress(j_gm_buf));
        const jlong gm_cap = env->GetDirectBufferCapacity(j_gm_buf);
        if (gm && gm_cap >= static_cast<jlong>(gm_w) * static_cast<jlong>(gm_h)) {
            jfloat gmp[8] = {};
            env->GetFloatArrayRegion(j_gm_params, 0, 8, gmp);
            p.gainmap_r8 = gm;
            p.gainmap_w = gm_w;
            p.gainmap_h = gm_h;
            p.gm_ratio_min = gmp[2];
            p.gm_ratio_max = gmp[3];
            p.gm_gamma = gmp[4];
            p.gm_offset_sdr = gmp[5];
            p.gm_offset_hdr = gmp[6];
        }
    }

    p.exif.make = jstr_to_std(env, j_make);
    p.exif.model = jstr_to_std(env, j_model);
    p.exif.date_time = jstr_to_std(env, j_date_time);
    p.exif.iso = iso;
    p.exif.exposure_ns = static_cast<int64_t>(exposure_ns);
    p.exif.focal_length_mm = static_cast<float>(focal_length_mm);
    p.exif.f_number = static_cast<float>(f_number);
    p.exif.focal_length_35mm = static_cast<int>(focal_length_35mm);
    p.exif.lens_model = jstr_to_std(env, j_lens_model);

    // Generate 192x192 square RGBA thumbnail directly from YUV420/RGBA in <0.5 ms
    if (j_thumb_rgba_buf && thumb_size > 0) {
        auto* tdst = static_cast<uint8_t*>(env->GetDirectBufferAddress(j_thumb_rgba_buf));
        const jlong tcap = env->GetDirectBufferCapacity(j_thumb_rgba_buf);
        const jlong tneed = static_cast<jlong>(thumb_size) * static_cast<jlong>(thumb_size) * 4;
        if (tdst && tcap >= tneed) {
            sm8650::generate_square_thumbnail_rgba(
                width, height, p.y_plane, p.u_plane, p.v_plane, p.rgba8, thumb_size, tdst);
        }
    }

    std::vector<uint8_t> out_jpg;
    std::string err;
    if (!sm8650::encode_uhdr_or_sdr_jpeg(p, out_jpg, &err) || out_jpg.empty()) {
        JNI_LOGE("nativeEncodeUhdrJpeg failed: %s", err.c_str());
        return nullptr;
    }

    jbyteArray j_out = env->NewByteArray(static_cast<jsize>(out_jpg.size()));
    if (!j_out) return nullptr;
    env->SetByteArrayRegion(j_out, 0, static_cast<jsize>(out_jpg.size()),
                            reinterpret_cast<const jbyte*>(out_jpg.data()));
    return j_out;
}

// ===== Video NPU Denoiser (GLES 3.2 <-> HTP v75 zero-copy AHB bridge) =====

JNIEXPORT jlong JNICALL
Java_com_sm8650_openisp_jni_RawPipeNative_nativeVideoDenoiseCreate(
    JNIEnv* env, jclass, jstring j_native_lib_dir, jstring j_model_bin_path) {
    std::string lib_dir = jstr_to_std(env, j_native_lib_dir);
    std::string model_path = jstr_to_std(env, j_model_bin_path);
    auto* runner = new sm8650::VideoDenoiseRunner();
    std::string err;
    if (!runner->init_gl(lib_dir, model_path, &err)) {
        JNI_LOGE("nativeVideoDenoiseCreate failed: %s", err.c_str());
        delete runner;
        return 0;
    }
    return reinterpret_cast<jlong>(runner);
}

JNIEXPORT jboolean JNICALL
Java_com_sm8650_openisp_jni_RawPipeNative_nativeVideoDenoiseGetGlHandles(
    JNIEnv* env, jclass, jlong handle, jintArray out_handles) {
    auto* r = reinterpret_cast<sm8650::VideoDenoiseRunner*>(handle);
    if (!r || !r->is_ready() || !out_handles || env->GetArrayLength(out_handles) < 8) {
        return JNI_FALSE;
    }
    const auto& h = r->gl_handles();
    jint vals[8] = {
        static_cast<jint>(h.fbo_curr),
        static_cast<jint>(h.fbo_prev[0]),
        static_cast<jint>(h.fbo_prev[1]),
        static_cast<jint>(h.tex_curr),
        static_cast<jint>(h.tex_prev[0]),
        static_cast<jint>(h.tex_prev[1]),
        static_cast<jint>(h.tex_delta),
        static_cast<jint>(h.ping_slot),
    };
    env->SetIntArrayRegion(out_handles, 0, 8, vals);
    return JNI_TRUE;
}

JNIEXPORT jstring JNICALL
Java_com_sm8650_openisp_jni_RawPipeNative_nativeVideoDenoiseGetInfo(
    JNIEnv* env, jclass, jlong handle) {
    auto* r = reinterpret_cast<sm8650::VideoDenoiseRunner*>(handle);
    return env->NewStringUTF(r ? r->info_string().c_str() : "NULL");
}

JNIEXPORT jboolean JNICALL
Java_com_sm8650_openisp_jni_RawPipeNative_nativeVideoDenoiseGetDeltaQuant(
    JNIEnv* env, jclass, jlong handle, jdoubleArray out_params2) {
    auto* r = reinterpret_cast<sm8650::VideoDenoiseRunner*>(handle);
    if (!r || !r->is_ready() || !out_params2 || env->GetArrayLength(out_params2) < 2) {
        return JNI_FALSE;
    }
    jdouble vals[2] = {r->delta_scale(), static_cast<jdouble>(-r->delta_offset())};
    env->SetDoubleArrayRegion(out_params2, 0, 2, vals);
    return JNI_TRUE;
}

JNIEXPORT jboolean JNICALL
Java_com_sm8650_openisp_jni_RawPipeNative_nativeVideoDenoiseExecute(
    JNIEnv* env, jclass, jlong handle, jboolean cold_start, jdoubleArray out_npu_ms) {
    auto* r = reinterpret_cast<sm8650::VideoDenoiseRunner*>(handle);
    if (!r || !r->is_ready()) return JNI_FALSE;
    double ms = 0.0;
    std::string err;
    if (!r->execute(cold_start == JNI_TRUE, &ms, &err)) {
        JNI_LOGE("nativeVideoDenoiseExecute failed: %s", err.c_str());
        return JNI_FALSE;
    }
    if (out_npu_ms && env->GetArrayLength(out_npu_ms) >= 1) {
        env->SetDoubleArrayRegion(out_npu_ms, 0, 1, &ms);
    }
    return JNI_TRUE;
}

JNIEXPORT jint JNICALL
Java_com_sm8650_openisp_jni_RawPipeNative_nativeVideoDenoiseSwapPrev(
    JNIEnv*, jclass, jlong handle) {
    auto* r = reinterpret_cast<sm8650::VideoDenoiseRunner*>(handle);
    return r ? r->swap_prev_slot() : 0;
}

JNIEXPORT void JNICALL
Java_com_sm8650_openisp_jni_RawPipeNative_nativeVideoDenoiseReset(
    JNIEnv*, jclass, jlong handle) {
    auto* r = reinterpret_cast<sm8650::VideoDenoiseRunner*>(handle);
    if (r) r->reset_temporal();
}

JNIEXPORT void JNICALL
Java_com_sm8650_openisp_jni_RawPipeNative_nativeVideoDenoiseDestroy(
    JNIEnv*, jclass, jlong handle) {
    auto* r = reinterpret_cast<sm8650::VideoDenoiseRunner*>(handle);
    delete r;
}

}  // extern "C"
