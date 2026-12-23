#include "../core/bayer_tiler.h"
#include "../core/dng_io.h"
#include "../core/hp3_ksigma.h"
#include "../develop/hdr_iso21496.h"
#include "../develop/isp_stage3.h"
#include "../develop/rcd_demosaic.h"
#include "../gpu/hdrplus_opencl.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

int main(int argc, char** argv) {
    const std::string repo_root = (argc > 1) ? argv[1] : ".";
    std::string err;

    // 1. Test HP3 profile JSON loading & KSigma affine parity
    sm8650::HP3NoiseProfile prof;
    const std::string prof_path = repo_root + "/manifests/hp3_eld_noise_profile_1.0x.json";
    if (!sm8650::load_hp3_profile_json(prof_path, prof, &err)) {
        std::fprintf(stderr, "[FAIL] load_hp3_profile_json: %s\n", err.c_str());
        return 1;
    }
    const sm8650::KSigmaAffine ks = sm8650::compute_ksigma_affine(prof, 1497.0, 6.51);
    std::printf("[TEST 1] KSigma(ISO=1497, Neff=6.51): cvt_k=%.8f cvt_b=%.8f fwd=(%.6f,%.6f) inv=(%.8f,%.8f)\n",
                ks.cvt_k, ks.cvt_b, ks.fwd_mul, ks.fwd_add, ks.inv_mul, ks.inv_add);

    // 1b. Round-trip forward -> inverse KSigma error
    float max_rt = 0.0f;
    for (int i = 0; i <= 1000; ++i) {
        float x = i / 1000.0f;
        float k = x * ks.fwd_mul + ks.fwd_add;
        float y = k * ks.inv_mul + ks.inv_add;
        max_rt = std::max(max_rt, std::fabs(x - y));
    }
    std::printf("[TEST 1b] KSigma float32 round-trip max_err=%.3e\n", max_rt);
    if (max_rt > 1e-5f) return 2;

    // 1c. Test dual-table K-Sigma (src=2.0x ISZ, anchor=1.0x @ ISO 1600)
    {
        const sm8650::KSigmaAffine ks_same = sm8650::compute_ksigma_affine(prof, prof, 1497.0, 6.51);
        if (std::fabs(ks_same.cvt_k - ks.cvt_k) > 1e-12 || std::fabs(ks_same.cvt_b - ks.cvt_b) > 1e-12) {
            std::fprintf(stderr, "[FAIL] Dual-table same-profile mismatch vs single-profile overload\n");
            return 25;
        }
        sm8650::HP3NoiseProfile prof_isz;
        const std::string isz_path = repo_root + "/manifests/hp3_eld_noise_profile_2.0x.json";
        if (!sm8650::load_hp3_profile_json(isz_path, prof_isz, &err)) {
            std::fprintf(stderr, "[FAIL] load_hp3_profile_json(2.0x): %s\n", err.c_str());
            return 26;
        }
        const sm8650::KSigmaAffine ks_1x_3200 = sm8650::compute_ksigma_affine(prof, prof, 3200.0, 6.5);
        const sm8650::KSigmaAffine ks_isz_3200 = sm8650::compute_ksigma_affine(prof_isz, prof, 3200.0, 6.5);
        const sm8650::KSigmaAffine ks_isz_6400 = sm8650::compute_ksigma_affine(prof_isz, prof, 6400.0, 6.5);
        std::printf("[TEST 1c] Dual KSigma(ISO=3200, Neff=6.5): 1x_cvt_k=%.4f vs isz_cvt_k=%.4f isz_cvt_b=%.4f | "
                    "ISO=6400 isz_cvt_k=%.4f isz_cvt_b=%.4f\n",
                    ks_1x_3200.cvt_k, ks_isz_3200.cvt_k, ks_isz_3200.cvt_b,
                    ks_isz_6400.cvt_k, ks_isz_6400.cvt_b);
        if (ks_isz_3200.cvt_k >= 0.5 * ks_1x_3200.cvt_k) {
            std::fprintf(stderr, "[FAIL] Dual-table KSigma did not scale down cvt_k by K_ISZ/K_1x\n");
            return 27;
        }
        float max_rt_isz = 0.0f;
        for (int i = 0; i <= 1000; ++i) {
            float x = i / 1000.0f;
            float k = x * ks_isz_3200.fwd_mul + ks_isz_3200.fwd_add;
            float y = k * ks_isz_3200.inv_mul + ks_isz_3200.inv_add;
            max_rt_isz = std::max(max_rt_isz, std::fabs(x - y));
        }
        if (max_rt_isz > 1e-5f) {
            std::fprintf(stderr, "[FAIL] Dual-table KSigma round-trip max_err=%.3e\n", max_rt_isz);
            return 28;
        }
        const float xk0_3200 = ks_isz_3200.fwd_add;
        const float xk1_3200 = ks_isz_3200.fwd_mul + ks_isz_3200.fwd_add;
        const float xk0_6400 = ks_isz_6400.fwd_add;
        const float xk1_6400 = ks_isz_6400.fwd_mul + ks_isz_6400.fwd_add;
        if (xk0_3200 < -0.90f || xk1_3200 > 3790.0f || xk0_6400 < -0.90f || xk1_6400 > 3790.0f) {
            std::fprintf(stderr, "[FAIL] Dual-table KSigma x_k out of uFxp_16 bounds: 3200=[%.3f,%.1f] 6400=[%.3f,%.1f]\n",
                         xk0_3200, xk1_3200, xk0_6400, xk1_6400);
            return 29;
        }
    }

    // 2. Test TileGrid count on 4000x3000
    auto grid = sm8650::build_bayer_tile_grid(3000, 4000, 512, 32);
    std::printf("[TEST 2] TileGrid(3000x4000, 512, 32): padded=%dx%d tiles=%zu\n",
                grid.padded_h, grid.padded_w, grid.tiles.size());
    if (grid.tiles.size() != 63) {
        std::fprintf(stderr, "[FAIL] Expected 63 tiles, got %zu\n", grid.tiles.size());
        return 3;
    }

    // 3. Test 32x32 2D FFT round-trip
    std::vector<float> re(1024), im(1024, 0.0f), re_orig(1024);
    for (int i = 0; i < 1024; ++i) {
        re[i] = std::sin(i * 0.13f) * 0.5f + std::cos(i * 0.07f) * 0.3f;
        re_orig[i] = re[i];
    }
    sm8650::HdrPlusMerger::cpu_fft2d_32x32(re.data(), im.data(), false);
    sm8650::HdrPlusMerger::cpu_fft2d_32x32(re.data(), im.data(), true);
    float max_fft_err = 0.0f;
    for (int i = 0; i < 1024; ++i) {
        max_fft_err = std::max(max_fft_err, std::fabs(re[i] - re_orig[i]));
        max_fft_err = std::max(max_fft_err, std::fabs(im[i]));
    }
    std::printf("[TEST 3] 32x32 2D FFT round-trip max_err=%.3e\n", max_fft_err);
    if (max_fft_err > 1e-5f) return 4;

    // 4. Optional real DNG round-trip & night tile u16 pack check
    const std::string dng_path = repo_root + "/local_data/outputs/phase1_blind_test/night/02_hdrplus_physical.dng";
    sm8650::RawImage img;
    if (sm8650::load_dng_frame(dng_path, img, 1497, &err)) {
        std::printf("[TEST 4] Loaded %dx%d %s (wl=%.1f bl=%.2f)\n",
                    img.width, img.height, img.meta.cfa.c_str(), img.meta.white_level, img.meta.black_level[0]);
        const std::string out_dng = repo_root + "/local_data/outputs/test_dng_roundtrip.dng";
        if (!sm8650::write_bayer_dng_like(dng_path, img.bayer.data(), img.width, img.height, out_dng, &err)) {
            std::fprintf(stderr, "[FAIL] write_bayer_dng_like: %s\n", err.c_str());
            return 5;
        }
        sm8650::RawImage img2;
        if (!sm8650::load_dng_frame(out_dng, img2, 1497, &err)) {
            std::fprintf(stderr, "[FAIL] reload roundtrip DNG: %s\n", err.c_str());
            return 6;
        }
        float max_dng_diff = 0.0f;
        for (size_t i = 0; i < img.bayer.size(); ++i) {
            max_dng_diff = std::max(max_dng_diff, std::fabs(img.bayer[i] - img2.bayer[i]));
        }
        std::printf("[TEST 4b] DNG round-trip max_abs_diff=%.6e (1/65535=%.6e)\n",
                    max_dng_diff, 1.0f / 65535.0f);
        if (max_dng_diff > 1.01f / 65535.0f) return 7;

        // 4c. In-memory DNG template patch round-trip
        std::vector<uint8_t> tpl_bytes;
        if (!sm8650::read_file_bytes(dng_path, tpl_bytes, &err)) {
            std::fprintf(stderr, "[FAIL] read template DNG bytes: %s\n", err.c_str());
            return 10;
        }
        std::vector<uint16_t> bayer_u16(img.bayer.size());
        for (size_t i = 0; i < img.bayer.size(); ++i) {
            float v = std::min(1.0f, std::max(0.0f, img.bayer[i]));
            bayer_u16[i] = static_cast<uint16_t>(std::lround(v * 65535.0f));
        }
        std::vector<uint8_t> mem_dng;
        if (!sm8650::write_bayer_dng_like_mem(tpl_bytes.data(), tpl_bytes.size(),
                                              bayer_u16.data(), img.width, img.height,
                                              mem_dng, &err)) {
            std::fprintf(stderr, "[FAIL] write_bayer_dng_like_mem: %s\n", err.c_str());
            return 11;
        }
        const std::string mem_dng_path = repo_root + "/local_data/outputs/test_dng_mem_roundtrip.dng";
        sm8650::write_file_bytes(mem_dng_path, mem_dng.data(), mem_dng.size(), &err);
        sm8650::RawImage img_mem;
        if (!sm8650::load_dng_frame(mem_dng_path, img_mem, 1497, &err)) {
            std::fprintf(stderr, "[FAIL] reload mem DNG: %s\n", err.c_str());
            return 12;
        }
        float max_mem_diff = 0.0f;
        for (size_t i = 0; i < img.bayer.size(); ++i) {
            max_mem_diff = std::max(max_mem_diff, std::fabs(img.bayer[i] - img_mem.bayer[i]));
        }
        std::printf("[TEST 4c] mem DNG round-trip max_abs_diff=%.6e (1/65535=%.6e)\n",
                    max_mem_diff, 1.0f / 65535.0f);
        if (max_mem_diff > 1.01f / 65535.0f) return 13;
    } else {
        std::printf("[SKIP 4] DNG not found: %s\n", dng_path.c_str());
    }

    // 5. Small synthetic HDR+ CPU merge test (2 frames of 128x128)
    std::vector<sm8650::RawImage> syn(2);
    for (int f = 0; f < 2; ++f) {
        syn[f].width = 128;
        syn[f].height = 128;
        syn[f].meta.cfa = "GBRG";
        syn[f].bayer.resize(128 * 128);
        for (int i = 0; i < 128 * 128; ++i) {
            float base = 0.25f + 0.1f * std::sin(i * 0.05f);
            float n = ((i * (f + 3) * 17) % 100 - 50) * 0.0001f;
            syn[f].bayer[i] = std::min(1.0f, std::max(0.0f, base + n));
        }
    }
    std::vector<float> mrg;
    float neff = 0.0f;
    sm8650::MergeTimings mt;
    sm8650::HdrPlusConfig hcfg;
    if (!sm8650::HdrPlusMerger::merge_cpu(syn, hcfg, mrg, neff, mt, &err)) {
        std::fprintf(stderr, "[FAIL] merge_cpu: %s\n", err.c_str());
        return 8;
    }
    std::printf("[TEST 5] CPU HDR+ 2x(128x128) merge ok: n_eff=%.3f total_ms=%.2f\n", neff, mt.total_ms);

    // 6. Test residual_blend_bayer
    std::vector<float> bl(128 * 128);
    sm8650::residual_blend_bayer(syn[0].bayer.data(), mrg.data(), 128, 128, 0.85f, 0.15f, 0.04f, 0.35f, bl.data());
    std::printf("[TEST 6] residual_blend_bayer ok: sample[0]=%.6f\n", bl[0]);

    // 7. Test pack_tile_to_nchw_u16 against saved night u16 input if present
    const std::string night_f32 = repo_root + "/local_data/qnn_calib/pmrid_eld_v1/test/test_night.raw";
    const std::string night_u16 = repo_root + "/local_data/outputs/pmrid_input_night_u16.raw";
    std::vector<uint8_t> nf_bytes, nu_bytes;
    if (sm8650::read_file_bytes(night_f32, nf_bytes) && sm8650::read_file_bytes(night_u16, nu_bytes)) {
        const float* nf = reinterpret_cast<const float*>(nf_bytes.data());
        const uint16_t* nu = reinterpret_cast<const uint16_t*>(nu_bytes.data());
        // Quantize parity check using exact context binary scale/offset
        const double scale = 0.05798729136586189;
        const double offset = -16.0;
        int max_lsb = 0;
        for (size_t i = 0; i < 4 * 256 * 256; ++i) {
            double q = std::nearbyint(static_cast<double>(nf[i]) / scale - offset);
            q = std::min(65535.0, std::max(0.0, q));
            int d = std::abs(static_cast<int>(q) - static_cast<int>(nu[i]));
            if (d > max_lsb) max_lsb = d;
        }
        std::printf("[TEST 7] uFxp_16 quantize parity vs pmrid_input_night_u16.raw: max_lsb=%d\n", max_lsb);
        if (max_lsb > 1) return 9;
    }

    // 8. Test Stage 3 sRGB develop: neutral gray + 90-deg rotation
    {
        const int W = 32, H = 24;
        std::vector<float> gray_bayer(W * H);
        // GBRG: (0,0)=G_B, (0,1)=B, (1,0)=R, (1,1)=G_R
        const float asn[3] = {0.5f, 1.0f, 0.6f};
        const float level = 0.2f;
        for (int y = 0; y < H; ++y) {
            for (int x = 0; x < W; ++x) {
                int p = ((y & 1) << 1) | (x & 1);
                float c = (p == 2) ? (level * asn[0]) : ((p == 1) ? (level * asn[2]) : (level * asn[1]));
                gray_bayer[y * W + x] = c;
            }
        }
        sm8650::Stage3Params sp;
        sp.width = W;
        sp.height = H;
        sp.cfa_id = 0;  // GBRG
        sp.as_shot_neutral[0] = asn[0];
        sp.as_shot_neutral[1] = asn[1];
        sp.as_shot_neutral[2] = asn[2];
        // Meizu 21 DNG ColorMatrix1 (XYZ_D50 -> Camera)
        const float cm1[9] = {
            191.f/128.f, -91.f/128.f, -29.f/128.f,
           -124.f/128.f, 240.f/128.f,   5.f/128.f,
              5.f/128.f, -18.f/128.f,  93.f/128.f
        };
        for (int i = 0; i < 9; ++i) sp.color_matrix1[i] = cm1[i];
        sp.orientation_deg = 90;

        std::vector<uint8_t> rgba(W * H * 4, 0);
        int ow = 0, oh = 0;
        if (!sm8650::develop_stage3_srgb(gray_bayer.data(), sp, rgba.data(), ow, oh)) {
            std::fprintf(stderr, "[FAIL] develop_stage3_srgb returned false\n");
            return 14;
        }
        if (ow != H || oh != W) {
            std::fprintf(stderr, "[FAIL] 90deg rotation dims %dx%d != expected %dx%d\n", ow, oh, H, W);
            return 15;
        }
        int cx = ow / 2, cy = oh / 2;
        const uint8_t* px = &rgba[(cy * ow + cx) * 4];
        int max_chroma = std::max(std::abs((int)px[0] - (int)px[1]),
                                  std::abs((int)px[2] - (int)px[1]));
        std::printf("[TEST 8] Stage3 neutral gray(90deg) %dx%d center RGB=(%u,%u,%u) max_chroma=%d\n",
                    ow, oh, px[0], px[1], px[2], max_chroma);
        if (max_chroma > 1) return 16;
    }

    // 9. Test Phase 3B HNCS Display P3 + ISO 21496-1 Gain Map
    {
        const int W = 64, H = 64;
        std::vector<float> bayer(W * H);
        const float asn[3] = {0.5f, 1.0f, 0.6f};
        for (int y = 0; y < H; ++y) {
            for (int x = 0; x < W; ++x) {
                float lvl = (x < W / 2) ? 0.18f : 2.5f;  // left=mid-gray, right=specular highlight
                int p = ((y & 1) << 1) | (x & 1);
                bayer[y * W + x] = (p == 2) ? (lvl * asn[0]) : ((p == 1) ? (lvl * asn[2]) : (lvl * asn[1]));
            }
        }
        sm8650::HdrDevelopParams hp;
        hp.width = W;
        hp.height = H;
        hp.cfa_id = 0;  // GBRG
        hp.as_shot_neutral[0] = asn[0];
        hp.as_shot_neutral[1] = asn[1];
        hp.as_shot_neutral[2] = asn[2];
        const float cm1[9] = {
            191.f/128.f, -91.f/128.f, -29.f/128.f,
           -124.f/128.f, 240.f/128.f,   5.f/128.f,
              5.f/128.f, -18.f/128.f,  93.f/128.f
        };
        for (int i = 0; i < 9; ++i) hp.color_matrix1[i] = cm1[i];
        hp.orientation_deg = 90;
        hp.hdr_headroom_stops = 1.8f;
        hp.exposure_scale = 1.18f;

        std::vector<uint8_t> rgba(W * H * 4, 0);
        std::vector<uint8_t> gm((W / 2) * (H / 2), 0);
        int ow = 0, oh = 0;
        sm8650::HdrGainMapMeta gm_meta;
        if (!sm8650::develop_stage3_hncs_hdr(bayer.data(), hp, rgba.data(), ow, oh, gm.data(), gm_meta)) {
            std::fprintf(stderr, "[FAIL] develop_stage3_hncs_hdr returned false\n");
            return 17;
        }
        if (ow != H || oh != W || gm_meta.gainmap_w != H / 2 || gm_meta.gainmap_h != W / 2) {
            std::fprintf(stderr, "[FAIL] HNCS HDR rotated dims mismatch\n");
            return 18;
        }
        // Check rotated coordinates: rot=90 maps (x, y) -> (dx=H-1-y, dy=x)
        const uint8_t* mid_px = &rgba[(16 * ow + 32) * 4];
        int mid_chroma = std::max(std::abs((int)mid_px[0] - (int)mid_px[1]),
                                  std::abs((int)mid_px[2] - (int)mid_px[1]));
        uint8_t gm_mid = gm[8 * gm_meta.gainmap_w + 16];
        uint8_t gm_spec = gm[24 * gm_meta.gainmap_w + 16];
        std::printf("[TEST 9] HNCS HDR(90deg) %dx%d gm=%dx%d ccmMode=%d ratioMax=%.3f headroom=%.2fEV "
                    "midRGB=(%u,%u,%u) midChroma=%d gmMid=%u gmSpec=%u\n",
                    ow, oh, gm_meta.gainmap_w, gm_meta.gainmap_h, gm_meta.ccm_mode_used,
                    gm_meta.ratio_max, gm_meta.headroom_stops,
                    mid_px[0], mid_px[1], mid_px[2], mid_chroma, gm_mid, gm_spec);
        if (mid_chroma > 1 || gm_mid != 0 || gm_meta.ratio_max <= 1.5f || gm_spec <= 120) {
            std::fprintf(stderr, "[FAIL] HNCS HDR invariant check failed\n");
            return 19;
        }

        // 9a. Test DYNAMIC_CCT priority & stronger chroma separation on a warm/red patch
        const float cm2[9] = {
            287.f/128.f, -198.f/128.f, -50.f/128.f,
           -137.f/128.f,  279.f/128.f,  -1.f/128.f,
              8.f/128.f,  -18.f/128.f, 164.f/128.f
        };
        for (int i = 0; i < 9; ++i) hp.color_matrix2[i] = cm2[i];

        // 9b. With zero color_correction_transform, expect DNG_CM1_CM2_BRADFORD (mode=2)
        if (!sm8650::develop_stage3_hncs_hdr(bayer.data(), hp, rgba.data(), ow, oh, gm.data(), gm_meta) ||
            gm_meta.ccm_mode_used != 2) {
            std::fprintf(stderr, "[FAIL] TEST 9b expected ccm_mode_used=2, got %d\n", gm_meta.ccm_mode_used);
            return 20;
        }
        const uint8_t* mid_b = &rgba[(16 * ow + 32) * 4];
        int mid_chroma_b = std::max(std::abs((int)mid_b[0] - (int)mid_b[1]),
                                    std::abs((int)mid_b[2] - (int)mid_b[1]));
        std::printf("[TEST 9b] DNG CM1+CM2 Bradford: mode=%d midRGB=(%u,%u,%u) midChroma=%d\n",
                    gm_meta.ccm_mode_used, mid_b[0], mid_b[1], mid_b[2], mid_chroma_b);
        if (mid_chroma_b > 1) return 21;

        // 9a. Red patch chroma separation: DYNAMIC_CCT vs IDENTITY
        std::vector<float> red_bayer(W * H);
        for (int y = 0; y < H; ++y) {
            for (int x = 0; x < W; ++x) {
                int p = ((y & 1) << 1) | (x & 1);
                float wr = 0.50f, wg = 0.25f, wb = 0.25f;
                red_bayer[y * W + x] = (p == 2) ? (wr * asn[0]) : ((p == 1) ? (wb * asn[2]) : (wg * asn[1]));
            }
        }
        sm8650::HdrDevelopParams hp_id = hp;
        std::memset(hp_id.color_matrix1, 0, sizeof(hp_id.color_matrix1));
        std::memset(hp_id.color_matrix2, 0, sizeof(hp_id.color_matrix2));
        std::memset(hp_id.color_correction_transform, 0, sizeof(hp_id.color_correction_transform));
        std::vector<uint8_t> rgba_id(W * H * 4, 0), rgba_cct(W * H * 4, 0);
        sm8650::HdrGainMapMeta gm_id, gm_cct;
        sm8650::develop_stage3_hncs_hdr(red_bayer.data(), hp_id, rgba_id.data(), ow, oh, gm.data(), gm_id);

        const float real_cct[9] = {
             1.65f, -0.55f, -0.10f,
            -0.20f,  1.45f, -0.25f,
             0.05f, -0.50f,  1.45f
        };
        std::memcpy(hp.color_correction_transform, real_cct, sizeof(real_cct));
        sm8650::develop_stage3_hncs_hdr(red_bayer.data(), hp, rgba_cct.data(), ow, oh, gm.data(), gm_cct);
        // Also confirm neutral gray stays neutral with DYNAMIC_CCT
        sm8650::develop_stage3_hncs_hdr(bayer.data(), hp, rgba.data(), ow, oh, gm.data(), gm_meta);
        const uint8_t* mid_a = &rgba[(16 * ow + 32) * 4];
        int mid_chroma_a = std::max(std::abs((int)mid_a[0] - (int)mid_a[1]),
                                    std::abs((int)mid_a[2] - (int)mid_a[1]));

        const uint8_t* rid = &rgba_id[(32 * ow + 32) * 4];
        const uint8_t* rcct = &rgba_cct[(32 * ow + 32) * 4];
        int sat_id = (int)rid[0] - (int)rid[1];
        int sat_cct = (int)rcct[0] - (int)rcct[1];
        std::printf("[TEST 9a] DYNAMIC_CCT: mode=%d midChroma=%d redId=(%u,%u,%u,d=%d) redCct=(%u,%u,%u,d=%d)\n",
                    gm_cct.ccm_mode_used, mid_chroma_a,
                    rid[0], rid[1], rid[2], sat_id, rcct[0], rcct[1], rcct[2], sat_cct);
        if (gm_cct.ccm_mode_used != 1 || mid_chroma_a > 1 || sat_cct <= sat_id + 15) {
            std::fprintf(stderr, "[FAIL] TEST 9a DYNAMIC_CCT check failed\n");
            return 22;
        }

        // 9c. Stage 3A pure Linear Display P3 digital negative (zero tone curve/look)
        std::vector<float> p3_lin(static_cast<size_t>(W) * H * 3, 0.0f);
        int lin_mode = -1;
        if (!sm8650::develop_linear_display_p3_f32(bayer.data(), hp, p3_lin.data(), &lin_mode, nullptr)) {
            std::fprintf(stderr, "[FAIL] TEST 9c develop_linear_display_p3_f32 returned false\n");
            return 23;
        }
        const float* lmid = &p3_lin[(32 * W + 16) * 3];
        float ldiff = std::max(std::fabs(lmid[0] - lmid[1]), std::fabs(lmid[2] - lmid[1]));
        std::printf("[TEST 9c] Stage3A linear Display P3: mode=%d mid=(%.5f,%.5f,%.5f) max_diff=%.2e\n",
                    lin_mode, lmid[0], lmid[1], lmid[2], ldiff);
        if (lin_mode != 1 || ldiff > 1e-4f) {
            std::fprintf(stderr, "[FAIL] TEST 9c neutral linear P3 check failed\n");
            return 24;
        }
    }

    // 10. Test RCD demosaic neutrality & sharp vertical edge anti-zipper (64x64 GBRG)
    {
        const int W = 64, H = 64;
        const float asn[3] = {0.5f, 1.0f, 0.6f};
        const float wb_r = 1.0f / asn[0], wb_g = 1.0f / asn[1], wb_b = 1.0f / asn[2];
        const float wb_min = std::min(wb_r, std::min(wb_g, wb_b));
        const float gr = wb_r / wb_min, gg = wb_g / wb_min, gb = wb_b / wb_min;

        // 10a. Flat neutral gray
        std::vector<float> flat(W * H);
        for (int y = 0; y < H; ++y) {
            for (int x = 0; x < W; ++x) {
                int p = ((y & 1) << 1) | (x & 1);
                float lvl = 0.25f;
                flat[y * W + x] = (p == 2) ? (lvl * asn[0]) : ((p == 1) ? (lvl * asn[2]) : (lvl * asn[1]));
            }
        }
        std::vector<float> out_flat(W * H * 3, 0.0f);
        sm8650::rcd_demosaic_wb_band(flat.data(), W, H, 0, gr, gg, gb, 0, H, 0, W, out_flat.data());
        float max_flat_err = 0.0f;
        for (int y = 4; y < H - 4; ++y) {
            for (int x = 4; x < W - 4; ++x) {
                const float* q = &out_flat[(y * W + x) * 3];
                max_flat_err = std::max(max_flat_err, std::fabs(q[0] - q[1]));
                max_flat_err = std::max(max_flat_err, std::fabs(q[2] - q[1]));
            }
        }

        // 10b. Sharp vertical neutral step edge (x < 32 -> 0.1, x >= 32 -> 0.8)
        std::vector<float> edge(W * H);
        for (int y = 0; y < H; ++y) {
            for (int x = 0; x < W; ++x) {
                int p = ((y & 1) << 1) | (x & 1);
                float lvl = (x < 32) ? 0.10f : 0.80f;
                edge[y * W + x] = (p == 2) ? (lvl * asn[0]) : ((p == 1) ? (lvl * asn[2]) : (lvl * asn[1]));
            }
        }
        std::vector<float> out_edge(W * H * 3, 0.0f);
        sm8650::rcd_demosaic_wb_band(edge.data(), W, H, 0, gr, gg, gb, 0, H, 0, W, out_edge.data());
        float max_fc = 0.0f;
        float max_step_err = 0.0f;
        for (int y = 8; y < H - 8; ++y) {
            for (int x = 8; x < W - 8; ++x) {
                const float* q = &out_edge[(y * W + x) * 3];
                max_fc = std::max(max_fc, std::fabs(q[0] - q[1]));
                max_fc = std::max(max_fc, std::fabs(q[2] - q[1]));
                float expected = (x < 32) ? 0.10f : 0.80f;
                max_step_err = std::max(max_step_err, std::fabs(q[1] - expected));
            }
        }
        // Verify strip-tiled parity across a band boundary (y=32)
        std::vector<float> strip_top(32 * W * 3), strip_bot(32 * W * 3);
        sm8650::rcd_demosaic_wb_band(edge.data(), W, H, 0, gr, gg, gb, 0, 32, 0, W, strip_top.data());
        sm8650::rcd_demosaic_wb_band(edge.data(), W, H, 0, gr, gg, gb, 32, 64, 0, W, strip_bot.data());
        float max_seam = 0.0f;
        for (int x = 0; x < W * 3; ++x) {
            max_seam = std::max(max_seam, std::fabs(strip_top[31 * W * 3 + x] - out_edge[31 * W * 3 + x]));
            max_seam = std::max(max_seam, std::fabs(strip_bot[x] - out_edge[32 * W * 3 + x]));
        }
        std::printf("[TEST 10] RCD demosaic: flat_err=%.2e edge_fc=%.4f step_err=%.4f seam_err=%.2e\n",
                    max_flat_err, max_fc, max_step_err, max_seam);
        if (max_flat_err > 1e-5f || max_fc > 0.02f || max_seam > 1e-6f) {
            std::fprintf(stderr, "[FAIL] TEST 10 RCD anti-zipper/neutrality check failed\n");
            return 30;
        }
    }

    // 11. Test Stage 3 digital crop (2.0x) + 90-deg rotation + Gain Map alignment (128x96 GBRG)
    {
        const int W = 128, H = 96;
        const float asn[3] = {0.5f, 1.0f, 0.6f};
        std::vector<float> bayer(W * H);
        for (int y = 0; y < H; ++y) {
            for (int x = 0; x < W; ++x) {
                // Inside centered 2x crop: x in [32..96), y in [24..72)
                // Left half (x < 64) mid-gray 0.18, right half (x >= 64) specular highlight 2.5
                float lvl = (x < 64) ? 0.18f : 2.5f;
                int p = ((y & 1) << 1) | (x & 1);
                bayer[y * W + x] = (p == 2) ? (lvl * asn[0]) : ((p == 1) ? (lvl * asn[2]) : (lvl * asn[1]));
            }
        }
        sm8650::HdrDevelopParams hp;
        hp.width = W;
        hp.height = H;
        hp.cfa_id = 0;
        hp.as_shot_neutral[0] = asn[0];
        hp.as_shot_neutral[1] = asn[1];
        hp.as_shot_neutral[2] = asn[2];
        const float cm1[9] = {
            191.f/128.f, -91.f/128.f, -29.f/128.f,
           -124.f/128.f, 240.f/128.f,   5.f/128.f,
              5.f/128.f, -18.f/128.f,  93.f/128.f
        };
        for (int i = 0; i < 9; ++i) hp.color_matrix1[i] = cm1[i];
        hp.hdr_headroom_stops = 1.8f;
        hp.exposure_scale = 1.18f;
        hp.digital_zoom = 2.0f;

        const struct {
            int rot;
            int exp_w, exp_h;
            int exp_gmw, exp_gmh;
            int mid_x, mid_y;
            int gm_mid_x, gm_mid_y;
            int gm_spec_x, gm_spec_y;
        } kCases[4] = {
            {  0, 64, 48, 32, 24, 16, 24,  8, 12, 24, 12},
            { 90, 48, 64, 24, 32, 24, 12, 12,  6, 12, 26},
            {180, 64, 48, 32, 24, 48, 24, 24, 12,  8, 12},
            {270, 48, 64, 24, 32, 24, 52, 12, 26, 12,  6},
        };
        for (const auto& tc : kCases) {
            hp.orientation_deg = tc.rot;
            std::vector<uint8_t> rgba(static_cast<size_t>(tc.exp_w) * tc.exp_h * 4, 0);
            std::vector<uint8_t> gm(static_cast<size_t>(tc.exp_gmw) * tc.exp_gmh, 0);
            int ow = 0, oh = 0;
            sm8650::HdrGainMapMeta gm_meta;
            if (!sm8650::develop_stage3_hncs_hdr(bayer.data(), hp, rgba.data(), ow, oh, gm.data(), gm_meta)) {
                std::fprintf(stderr, "[FAIL] TEST 11 develop_stage3_hncs_hdr(dz=2.0, rot=%d) failed\n", tc.rot);
                return 31;
            }
            if (ow != tc.exp_w || oh != tc.exp_h ||
                gm_meta.gainmap_w != tc.exp_gmw || gm_meta.gainmap_h != tc.exp_gmh) {
                std::fprintf(stderr, "[FAIL] TEST 11 rot=%d dims %dx%d gm=%dx%d != expected %dx%d / %dx%d\n",
                             tc.rot, ow, oh, gm_meta.gainmap_w, gm_meta.gainmap_h,
                             tc.exp_w, tc.exp_h, tc.exp_gmw, tc.exp_gmh);
                return 32;
            }
            const uint8_t* mid_px = &rgba[(tc.mid_y * ow + tc.mid_x) * 4];
            int mid_chroma = std::max(std::abs((int)mid_px[0] - (int)mid_px[1]),
                                      std::abs((int)mid_px[2] - (int)mid_px[1]));
            uint8_t gm_mid = gm[tc.gm_mid_y * gm_meta.gainmap_w + tc.gm_mid_x];
            uint8_t gm_spec = gm[tc.gm_spec_y * gm_meta.gainmap_w + tc.gm_spec_x];
            std::printf("[TEST 11] Crop(dz=2.0)+%ddeg: out=%dx%d gm=%dx%d midRGB=(%u,%u,%u) midChroma=%d gmMid=%u gmSpec=%u\n",
                        tc.rot, ow, oh, gm_meta.gainmap_w, gm_meta.gainmap_h,
                        mid_px[0], mid_px[1], mid_px[2], mid_chroma, gm_mid, gm_spec);
            if (mid_chroma > 1 || gm_mid != 0 || gm_spec <= 120) {
                std::fprintf(stderr, "[FAIL] TEST 11 rot=%d crop/gainmap invariant check failed\n", tc.rot);
                return 33;
            }
        }
    }

    // 12. Test RCD 5x5 P/Q + luma-invariant exposure-invariant chroma FCS
    {
        const int W = 128, H = 128;
        const float asn[3] = {0.5f, 1.0f, 0.6f};
        const float wb_r = 1.0f / asn[0], wb_g = 1.0f / asn[1], wb_b = 1.0f / asn[2];
        const float wb_min = std::min(wb_r, std::min(wb_g, wb_b));
        const float gr = wb_r / wb_min, gg = wb_g / wb_min, gb = wb_b / wb_min;
        constexpr double kTwoPi = 6.28318530717958647692;

        // 12a. 45-deg diagonal 3px-period neutral weave (strong Bayer aliasing)
        std::vector<float> weave(W * H);
        for (int y = 0; y < H; ++y) {
            for (int x = 0; x < W; ++x) {
                int p = ((y & 1) << 1) | (x & 1);
                float lvl = 0.25f + 0.18f * static_cast<float>(std::sin(kTwoPi * (x + y) / 3.0));
                weave[y * W + x] = (p == 2) ? (lvl * asn[0]) : ((p == 1) ? (lvl * asn[2]) : (lvl * asn[1]));
            }
        }
        std::vector<float> out_nofcs(W * H * 3, 0.0f);
        std::vector<float> out_fcs(W * H * 3, 0.0f);
        sm8650::rcd_demosaic_wb_band(weave.data(), W, H, 0, gr, gg, gb, 0, H, 0, W, out_nofcs.data(), 0.0f, 0.08f);
        sm8650::rcd_demosaic_wb_band(weave.data(), W, H, 0, gr, gg, gb, 0, H, 0, W, out_fcs.data(), 1.0f, 0.08f);

        auto measure_weave = [&](const std::vector<float>& img, double& out_fc, double& out_yhf) {
            double fc_sum = 0.0;
            size_t fc_cnt = 0;
            std::vector<double> lap;
            lap.reserve((H - 24) * (W - 24));
            auto luma = [&](int y, int x) {
                const float* q = &img[(y * W + x) * 3];
                return 0.299 * q[0] + 0.587 * q[1] + 0.114 * q[2];
            };
            for (int y = 12; y < H - 12; ++y) {
                for (int x = 12; x < W - 12; ++x) {
                    const float* q = &img[(y * W + x) * 3];
                    fc_sum += std::fabs(q[0] - q[1]) + std::fabs(q[2] - q[1]);
                    ++fc_cnt;
                    double l = 4.0 * luma(y, x) - luma(y - 1, x) - luma(y + 1, x) - luma(y, x - 1) - luma(y, x + 1);
                    lap.push_back(l);
                }
            }
            out_fc = fc_sum / std::max<size_t>(1, fc_cnt);
            double mean = 0.0;
            for (double v : lap) mean += v;
            mean /= std::max<size_t>(1, lap.size());
            double var = 0.0;
            for (double v : lap) var += (v - mean) * (v - mean);
            out_yhf = std::sqrt(var / std::max<size_t>(1, lap.size()));
        };
        double fc0 = 0.0, yhf0 = 0.0, fc1 = 0.0, yhf1 = 0.0;
        measure_weave(out_nofcs, fc0, yhf0);
        measure_weave(out_fcs, fc1, yhf1);
        double fc_drop = (fc0 > 1e-8) ? (1.0 - fc1 / fc0) : 0.0;
        double yhf_ratio = (yhf0 > 1e-8) ? (yhf1 / yhf0) : 0.0;

        // 12b. Saturated red-on-white edge preservation + 64-row strip seam parity
        std::vector<float> rw(W * H);
        for (int y = 0; y < H; ++y) {
            for (int x = 0; x < W; ++x) {
                int p = ((y & 1) << 1) | (x & 1);
                float r_c = (x < 64) ? 0.40f : 0.60f;
                float g_c = (x < 64) ? 0.40f : 0.15f;
                float b_c = (x < 64) ? 0.40f : 0.15f;
                rw[y * W + x] = (p == 2) ? (r_c * asn[0]) : ((p == 1) ? (b_c * asn[2]) : (g_c * asn[1]));
            }
        }
        std::vector<float> rw_nofcs(W * H * 3, 0.0f);
        std::vector<float> rw_fcs(W * H * 3, 0.0f);
        std::vector<float> rw_top(64 * W * 3, 0.0f);
        std::vector<float> rw_bot(64 * W * 3, 0.0f);
        sm8650::rcd_demosaic_wb_band(rw.data(), W, H, 0, gr, gg, gb, 0, H, 0, W, rw_nofcs.data(), 0.0f, 0.08f);
        sm8650::rcd_demosaic_wb_band(rw.data(), W, H, 0, gr, gg, gb, 0, H, 0, W, rw_fcs.data(), 1.0f, 0.08f);
        sm8650::rcd_demosaic_wb_band(rw.data(), W, H, 0, gr, gg, gb, 0, 64, 0, W, rw_top.data(), 1.0f, 0.08f);
        sm8650::rcd_demosaic_wb_band(rw.data(), W, H, 0, gr, gg, gb, 64, 128, 0, W, rw_bot.data(), 1.0f, 0.08f);

        double red0 = 0.0, red1 = 0.0;
        size_t rcnt = 0;
        for (int y = 16; y < H - 16; ++y) {
            for (int x = 80; x < W - 16; ++x) {
                const float* q0 = &rw_nofcs[(y * W + x) * 3];
                const float* q1 = &rw_fcs[(y * W + x) * 3];
                red0 += q0[0] - q0[1];
                red1 += q1[0] - q1[1];
                ++rcnt;
            }
        }
        double red_keep = (red0 > 1e-8) ? (red1 / red0) : 0.0;

        float max_seam_err = 0.0f;
        for (int y = 0; y < 64; ++y) {
            for (int x = 0; x < W * 3; ++x) {
                max_seam_err = std::max(max_seam_err, std::fabs(rw_top[y * W * 3 + x] - rw_fcs[y * W * 3 + x]));
                max_seam_err = std::max(max_seam_err, std::fabs(rw_bot[y * W * 3 + x] - rw_fcs[(y + 64) * W * 3 + x]));
            }
        }

        std::printf("[TEST 12] RCD+FCS: fc=%.4f->%.4f (-%.1f%%) y_hf=%.4f->%.4f (ratio=%.3f) red_keep=%.2f%% seam_err=%.2e\n",
                    fc0, fc1, fc_drop * 100.0, yhf0, yhf1, yhf_ratio, red_keep * 100.0, max_seam_err);
        if (fc_drop < 0.50 || yhf_ratio < 0.95 || yhf_ratio > 1.05 || red_keep < 0.98 || max_seam_err >= 1e-5f) {
            std::fprintf(stderr, "[FAIL] TEST 12 RCD+FCS check failed\n");
            return 34;
        }
    }

    std::printf("\n[ALL HOST CORE TESTS PASSED]\n");
    return 0;
}
