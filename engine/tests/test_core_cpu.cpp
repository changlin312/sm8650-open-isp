#include "../core/bayer_tiler.h"
#include "../core/dng_io.h"
#include "../core/hp3_ksigma.h"
#include "../develop/hdr_iso21496.h"
#include "../develop/isp_stage3.h"
#include "../develop/rcd_demosaic.h"
#include "../gpu/hdrplus_opencl.h"

#include <chrono>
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

    // 1d. Test 0.7x UW profile (Cam 3) anchored to 1.0x @ ISO 1600
    {
        sm8650::HP3NoiseProfile prof_uw;
        const std::string uw_path = repo_root + "/manifests/uw_eld_noise_profile_0.7x.json";
        if (!sm8650::load_hp3_profile_json(uw_path, prof_uw, &err)) {
            std::fprintf(stderr, "[FAIL] load_hp3_profile_json(0.7x UW): %s\n", err.c_str());
            return 30;
        }
        const sm8650::KSigmaAffine ks_1x_1600 = sm8650::compute_ksigma_affine(prof, prof, 1600.0, 6.5);
        const sm8650::KSigmaAffine ks_uw_100 = sm8650::compute_ksigma_affine(prof_uw, prof, 100.0, 6.5);
        const sm8650::KSigmaAffine ks_uw_1600 = sm8650::compute_ksigma_affine(prof_uw, prof, 1600.0, 6.5);
        std::printf("[TEST 1d] UW 0.7x KSigma(Neff=6.5): 1x@1600 cvt_k=%.4f vs uw@1600 cvt_k=%.4f cvt_b=%.4f fwd_add=%.3f | "
                    "uw@100 cvt_k=%.4f fwd_add=%.3f\n",
                    ks_1x_1600.cvt_k, ks_uw_1600.cvt_k, ks_uw_1600.cvt_b, ks_uw_1600.fwd_add,
                    ks_uw_100.cvt_k, ks_uw_100.fwd_add);
        if (ks_uw_1600.cvt_k >= 0.25 * ks_1x_1600.cvt_k) {
            std::fprintf(stderr, "[FAIL] UW 0.7x KSigma did not scale down cvt_k by K_UW/K_1x\n");
            return 31;
        }
        float max_rt_uw = 0.0f;
        for (int i = 0; i <= 1000; ++i) {
            float x = i / 1000.0f;
            float k = x * ks_uw_1600.fwd_mul + ks_uw_1600.fwd_add;
            float y = k * ks_uw_1600.inv_mul + ks_uw_1600.inv_add;
            max_rt_uw = std::max(max_rt_uw, std::fabs(x - y));
        }
        if (max_rt_uw > 1e-5f) {
            std::fprintf(stderr, "[FAIL] UW 0.7x KSigma round-trip max_err=%.3e\n", max_rt_uw);
            return 32;
        }
        if (ks_uw_1600.fwd_add < -0.92f || ks_uw_100.fwd_add < -0.92f) {
            std::fprintf(stderr, "[FAIL] UW 0.7x KSigma floor below uFxp_16 min: 100=%.3f 1600=%.3f\n",
                         ks_uw_100.fwd_add, ks_uw_1600.fwd_add);
            return 33;
        }
    }

    // 2. Test TileGrid count on 4000x3000 & 4208x3120 (Cam 3 UW)
    auto grid = sm8650::build_bayer_tile_grid(3000, 4000, 512, 32);
    std::printf("[TEST 2] TileGrid(3000x4000, 512, 32): padded=%dx%d tiles=%zu\n",
                grid.padded_h, grid.padded_w, grid.tiles.size());
    if (grid.tiles.size() != 63) {
        std::fprintf(stderr, "[FAIL] Expected 63 tiles, got %zu\n", grid.tiles.size());
        return 3;
    }
    auto grid_uw = sm8650::build_bayer_tile_grid(3120, 4208, 512, 32);
    std::printf("[TEST 2b] TileGrid(3120x4208 UW, 512, 32): padded=%dx%d tiles=%zu\n",
                grid_uw.padded_h, grid_uw.padded_w, grid_uw.tiles.size());
    if (grid_uw.tiles.size() != 63) {
        std::fprintf(stderr, "[FAIL] Expected 63 UW tiles, got %zu\n", grid_uw.tiles.size());
        return 34;
    }
    for (const auto& t : grid_uw.tiles) {
        if ((t.y & 1) != 0 || (t.x & 1) != 0) {
            std::fprintf(stderr, "[FAIL] UW tile coord not even: (%d,%d)\n", t.y, t.x);
            return 35;
        }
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

    // 13. Test highlight magenta-clip regression:
    //     13a. Stage 2 low-ISO K-Sigma uFxp_16 ceiling fallback (1.0x ISO100/400/1600 + 2.0x ISZ ISO160)
    //     13b. Stage 2 extreme low-ISO (ISO 50) exact passthrough
    //     13c. Stage 3 pre-LSC vs post-LSC magenta-clip guard (Stage 3A + Stage 3B)
    {
        sm8650::HP3NoiseProfile prof_isz;
        const std::string isz_path = repo_root + "/manifests/hp3_eld_noise_profile_2.0x.json";
        if (!sm8650::load_hp3_profile_json(isz_path, prof_isz, &err)) {
            std::fprintf(stderr, "[FAIL] TEST 13 load 2.0x profile: %s\n", err.c_str());
            return 35;
        }
        // Exact QNN W8A16 context binary tensor quantization specs (reports/phase2_pmrid_w8a16_compile.md)
        constexpr double kQInScale = 0.05798729136586189;
        constexpr int32_t kQInOffset = -16;
        constexpr double kQOutScale = 0.058124;
        constexpr int32_t kQOutOffset = -20;

        auto sim_stage2_identity_npu = [&](const std::vector<float>& merged, int H, int W,
                                           const sm8650::KSigmaAffine& ks,
                                           const sm8650::KSigmaSafeRange* safe_range,
                                           std::vector<float>& out) {
            const sm8650::TileGrid g = sm8650::build_bayer_tile_grid(H, W, 64, 0);
            std::vector<float> acc(static_cast<size_t>(g.padded_h) * g.padded_w, 0.0f);
            std::vector<float> wsum(static_cast<size_t>(g.padded_h) * g.padded_w, 0.0f);
            const size_t n_u16 = static_cast<size_t>(g.tile_size) * g.tile_size;
            std::vector<uint16_t> in_u16(n_u16), out_u16(n_u16);
            for (const auto& tc : g.tiles) {
                sm8650::pack_tile_to_nchw_u16(merged.data(), H, W, "GBRG", tc, g.tile_size,
                                              ks, kQInScale, kQInOffset, in_u16.data());
                // Ideal identity NPU in x_k domain quantized to output uFxp_16
                for (size_t i = 0; i < n_u16; ++i) {
                    const double xk = (static_cast<double>(in_u16[i]) + kQInOffset) * kQInScale;
                    double qo = std::nearbyint(xk / kQOutScale - kQOutOffset);
                    qo = std::min(65535.0, std::max(0.0, qo));
                    out_u16[i] = static_cast<uint16_t>(qo);
                }
                sm8650::unpack_nchw_u16_and_accumulate(out_u16.data(), g, tc, "GBRG", ks,
                                                       kQOutScale, kQOutOffset, acc, wsum);
            }
            out.resize(static_cast<size_t>(H) * W);
            sm8650::finalize_and_blend_bayer(g, acc, wsum, merged.data(),
                                             0.85f, 0.15f, 0.04f, 0.35f, out.data(), safe_range);
        };

        const int W = 64, H = 64;
        const float asn[3] = {0.5f, 1.0f, 0.6f};
        std::vector<float> scene(W * H);
        for (int y = 0; y < H; ++y) {
            for (int x = 0; x < W; ++x) {
                // Top-left: bright unsaturated overcast sky (G=0.60)
                // Top-right: clipped neutral lightbox / specular (G=1.00)
                // Bottom: shadow (G=0.02)
                float lvl = (y >= 32) ? 0.02f : ((x < 32) ? 0.60f : 1.00f);
                int p = ((y & 1) << 1) | (x & 1);
                scene[y * W + x] = (p == 2) ? (lvl * asn[0]) : ((p == 1) ? (lvl * asn[2]) : (lvl * asn[1]));
            }
        }

        const struct {
            const char* label;
            const sm8650::HP3NoiseProfile* src;
            double iso;
            double neff;
            bool expect_active;
        } kIsoCases[4] = {
            {"1.0x_ISO100",     &prof,     100.0, 6.5, true},
            {"2.0xISZ_ISO160",  &prof_isz, 160.0, 6.5, true},
            {"1.0x_ISO400",     &prof,     400.0, 6.5, true},
            {"1.0x_ISO1600",    &prof,    1600.0, 6.5, false},
        };

        for (const auto& tc : kIsoCases) {
            const sm8650::KSigmaAffine ks = sm8650::compute_ksigma_affine(*tc.src, prof, tc.iso, tc.neff);
            const sm8650::KSigmaSafeRange sr = sm8650::compute_ksigma_safe_range(
                ks, kQInScale, kQInOffset, kQOutScale, kQOutOffset);
            if (sr.enabled != tc.expect_active) {
                std::fprintf(stderr, "[FAIL] TEST 13a %s safe_range.enabled=%d expected=%d [%.4f,%.4f]\n",
                             tc.label, sr.enabled ? 1 : 0, tc.expect_active ? 1 : 0,
                             sr.ramp_start, sr.ramp_end);
                return 36;
            }

            std::vector<float> bad_out, good_out;
            sim_stage2_identity_npu(scene, H, W, ks, nullptr, bad_out);
            sim_stage2_identity_npu(scene, H, W, ks, &sr, good_out);

            // Check top-right clipped lightbox pixel quad (y=16, x=48 -> Gb, B, R, Gr)
            auto quad_wb_rgb = [&](const std::vector<float>& b, int qy, int qx, float& rw, float& gw, float& bw) {
                float gb = b[qy * W + qx];
                float bl = b[qy * W + qx + 1];
                float rd = b[(qy + 1) * W + qx];
                float gr = b[(qy + 1) * W + qx + 1];
                rw = rd / asn[0];
                gw = 0.5f * (gb + gr) / asn[1];
                bw = bl / asn[2];
            };
            float br_sky, bg_sky, bb_sky, br_lb, bg_lb, bb_lb;
            float gr_sky, gg_sky, gb_sky, gr_lb, gg_lb, gb_lb;
            quad_wb_rgb(bad_out, 16, 16, br_sky, bg_sky, bb_sky);
            quad_wb_rgb(bad_out, 16, 48, br_lb, bg_lb, bb_lb);
            quad_wb_rgb(good_out, 16, 16, gr_sky, gg_sky, gb_sky);
            quad_wb_rgb(good_out, 16, 48, gr_lb, gg_lb, gb_lb);

            std::printf("[TEST 13a] %s safe=[%.3f,%.3f] | old_sky=(%.3f,%.3f,%.3f) old_lb=(%.3f,%.3f,%.3f) | "
                        "new_sky=(%.3f,%.3f,%.3f) new_lb=(%.3f,%.3f,%.3f)\n",
                        tc.label, sr.ramp_start, sr.ramp_end,
                        br_sky, bg_sky, bb_sky, br_lb, bg_lb, bb_lb,
                        gr_sky, gg_sky, gb_sky, gr_lb, gg_lb, gb_lb);

            if (tc.expect_active) {
                // Confirm the old unprotected path really reproduces magenta (R,B > G)
                if (!(br_lb > bg_lb + 0.005f && bb_lb > bg_lb + 0.005f)) {
                    std::fprintf(stderr, "[FAIL] TEST 13a %s failed to reproduce magenta on old path!\n", tc.label);
                    return 37;
                }
                // Confirm the fixed path keeps sky & lightbox exact neutral and G unclipped
                float sky_chroma = std::max(std::fabs(gr_sky - gg_sky), std::fabs(gb_sky - gg_sky));
                float lb_chroma = std::max(std::fabs(gr_lb - gg_lb), std::fabs(gb_lb - gg_lb));
                if (sky_chroma > 1e-4f || lb_chroma > 1e-4f || gg_lb < 0.999f) {
                    std::fprintf(stderr, "[FAIL] TEST 13a %s fixed path chroma/clip check failed!\n", tc.label);
                    return 38;
                }
            }
        }

        // 13b. Extreme low ISO 50: ramp_end <= 0 -> exact passthrough of merged_01
        {
            const sm8650::KSigmaAffine ks50 = sm8650::compute_ksigma_affine(prof, prof, 50.0, 6.5);
            const sm8650::KSigmaSafeRange sr50 = sm8650::compute_ksigma_safe_range(
                ks50, kQInScale, kQInOffset, kQOutScale, kQOutOffset);
            std::vector<float> out50;
            sim_stage2_identity_npu(scene, H, W, ks50, &sr50, out50);
            float max_diff50 = 0.0f;
            for (size_t i = 0; i < scene.size(); ++i) {
                max_diff50 = std::max(max_diff50, std::fabs(out50[i] - scene[i]));
            }
            std::printf("[TEST 13b] ISO50 safe=[%.4f,%.4f] max_diff=%.2e\n",
                        sr50.ramp_start, sr50.ramp_end, max_diff50);
            if (!sr50.enabled || sr50.ramp_end > 0.0f || max_diff50 > 1e-6f) {
                std::fprintf(stderr, "[FAIL] TEST 13b ISO50 passthrough check failed\n");
                return 39;
            }
        }

        // 13c. Stage 3 pre-LSC vs post-LSC magenta-clip guard (Stage 3A linear P3 & Stage 3B HNCS HDR)
        {
            // Constant 1.8x LSC map simulates strong corner shading correction gain
            std::vector<float> lsc(2 * 2 * 4, 1.8f);
            std::vector<float> bayer(W * H);
            for (int y = 0; y < H; ++y) {
                for (int x = 0; x < W; ++x) {
                    int p = ((y & 1) << 1) | (x & 1);
                    if (x < W / 2) {
                        // Left: UNSATURATED warm highlight (G_pre=0.58 << 0.92, G_post_lsc=1.044 > 0.995!)
                        float r_raw = 0.45f, g_raw = 0.58f, b_raw = 0.15f;
                        bayer[y * W + x] = (p == 2) ? r_raw : ((p == 1) ? b_raw : g_raw);
                    } else {
                        // Right: TRUE sensor-saturated G neutral highlight (G_pre=1.0, R/B=1.30x neutral)
                        float r_raw = 0.65f, g_raw = 1.00f, b_raw = 0.78f;
                        bayer[y * W + x] = (p == 2) ? r_raw : ((p == 1) ? b_raw : g_raw);
                    }
                }
            }
            sm8650::HdrDevelopParams hp;
            hp.width = W;
            hp.height = H;
            hp.cfa_id = 0;
            hp.as_shot_neutral[0] = asn[0];
            hp.as_shot_neutral[1] = asn[1];
            hp.as_shot_neutral[2] = asn[2];
            hp.lsc_map = lsc.data();
            hp.lsc_w = 2;
            hp.lsc_h = 2;
            // Identity matrix so Stage 3A directly reflects WB + magenta-clip guard behavior
            std::memset(hp.color_matrix1, 0, sizeof(hp.color_matrix1));
            std::memset(hp.color_matrix2, 0, sizeof(hp.color_matrix2));
            std::memset(hp.color_correction_transform, 0, sizeof(hp.color_correction_transform));
            hp.hdr_headroom_stops = 1.8f;

            std::vector<float> p3_lin(static_cast<size_t>(W) * H * 3, 0.0f);
            if (!sm8650::develop_linear_display_p3_f32(bayer.data(), hp, p3_lin.data())) {
                std::fprintf(stderr, "[FAIL] TEST 13c develop_linear_display_p3_f32 failed\n");
                return 40;
            }
            // Left (unsaturated warm highlight): rw=0.45*2*1.8=1.62 > gw=0.58*1.8=1.044 MUST NOT be clamped!
            const float* lp = &p3_lin[(32 * W + 16) * 3];
            // Right (sensor-saturated G highlight): rw, bw MUST be clamped down to gw -> neutral!
            const float* rp = &p3_lin[(32 * W + 48) * 3];
            const float r_ratio = lp[0] / std::max(1e-5f, lp[1]);
            const float sat_chroma = std::max(std::fabs(rp[0] - rp[1]), std::fabs(rp[2] - rp[1]));

            std::vector<uint8_t> rgba(W * H * 4, 0), gm((W / 2) * (H / 2), 0);
            int ow = 0, oh = 0;
            sm8650::HdrGainMapMeta gmm;
            if (!sm8650::develop_stage3_hncs_hdr(bayer.data(), hp, rgba.data(), ow, oh, gm.data(), gmm)) {
                std::fprintf(stderr, "[FAIL] TEST 13c develop_stage3_hncs_hdr failed\n");
                return 41;
            }
            const uint8_t* rpx = &rgba[(32 * ow + 48) * 4];
            int s3b_sat_chroma = std::max(std::abs((int)rpx[0] - (int)rpx[1]),
                                          std::abs((int)rpx[2] - (int)rpx[1]));
            std::printf("[TEST 13c] Stage3 pre-LSC guard: unsat_R/G=%.3f (expect >1.35) "
                        "sat_lin_chroma=%.2e sat_s3b_RGB=(%u,%u,%u) chroma=%d\n",
                        r_ratio, sat_chroma, rpx[0], rpx[1], rpx[2], s3b_sat_chroma);
            if (r_ratio < 1.35f || sat_chroma > 1e-4f || s3b_sat_chroma > 1 || rp[1] < 2.2f) {
                std::fprintf(stderr, "[FAIL] TEST 13c Stage 3 pre-LSC guard check failed (rp_g=%.3f)\n", rp[1]);
                return 42;
            }
        }
    }

    // 14. Test IQ Q2: Chroma-aware Highlight Recovery + Highlight-Edge Purple-Fringe Defringe
    {
        const int W = 64, H = 64;
        const float asn[3] = {0.5f, 1.0f, 0.6f};
        const float wb_r = 1.0f / asn[0], wb_g = 1.0f / asn[1], wb_b = 1.0f / asn[2];
        const float wb_min = std::min(wb_r, std::min(wb_g, wb_b));
        const float gr = wb_r / wb_min, gg = wb_g / wb_min, gb = wb_b / wb_min;

        // 14a. Chroma-aware highlight recovery across 3 quadrants:
        //   TL: G-clipped blue sky (rw=0.70, gw=1.00 clipped, bw=1.55) -> preserve B > G > R, zero magenta
        //   TR: G-clipped golden sunset (rw=1.70, gw=1.00 clipped, bw=0.55) -> preserve R > G > B, zero magenta
        //   BL: All-3-clipped lightbox (r_raw=1.0, g_raw=1.0, b_raw=1.0) -> exact neutral (2.0, 2.0, 2.0)
        std::vector<float> hl_bayer(W * H);
        for (int y = 0; y < H; ++y) {
            for (int x = 0; x < W; ++x) {
                int p = ((y & 1) << 1) | (x & 1);
                float r_raw, g_raw, b_raw;
                if (y < 32 && x < 32) {
                    r_raw = 0.70f / gr; g_raw = 1.00f; b_raw = 1.55f / gb;
                } else if (y < 32 && x >= 32) {
                    r_raw = 1.70f / gr; g_raw = 1.00f; b_raw = 0.55f / gb;
                } else {
                    r_raw = 1.00f; g_raw = 1.00f; b_raw = 1.00f;
                }
                hl_bayer[y * W + x] = (p == 2) ? r_raw : ((p == 1) ? b_raw : g_raw);
            }
        }
        sm8650::HdrDevelopParams hp;
        hp.width = W;
        hp.height = H;
        hp.cfa_id = 0;
        hp.as_shot_neutral[0] = asn[0];
        hp.as_shot_neutral[1] = asn[1];
        hp.as_shot_neutral[2] = asn[2];
        hp.fcs_strength = 0.0f;
        hp.defringe_strength = 0.0f;
        std::memset(hp.color_matrix1, 0, sizeof(hp.color_matrix1));
        std::memset(hp.color_matrix2, 0, sizeof(hp.color_matrix2));
        std::memset(hp.color_correction_transform, 0, sizeof(hp.color_correction_transform));
        std::vector<float> hl_p3(static_cast<size_t>(W) * H * 3, 0.0f);
        if (!sm8650::develop_linear_display_p3_f32(hl_bayer.data(), hp, hl_p3.data())) {
            std::fprintf(stderr, "[FAIL] TEST 14a develop_linear_display_p3_f32 failed\n");
            return 43;
        }
        const float* sky = &hl_p3[(16 * W + 16) * 3];
        const float* sun = &hl_p3[(16 * W + 48) * 3];
        const float* lbx = &hl_p3[(48 * W + 16) * 3];
        const float lbx_chroma = std::max(std::fabs(lbx[0] - lbx[1]), std::fabs(lbx[2] - lbx[1]));
        std::printf("[TEST 14a] HLRec: sky=(%.3f,%.3f,%.3f) sun=(%.3f,%.3f,%.3f) lbx=(%.3f,%.3f,%.3f,ch=%.2e)\n",
                    sky[0], sky[1], sky[2], sun[0], sun[1], sun[2], lbx[0], lbx[1], lbx[2], lbx_chroma);
        if (!(sky[2] > sky[1] + 0.15f && sky[1] > sky[0] + 0.15f)) {
            std::fprintf(stderr, "[FAIL] TEST 14a blue sky hue not preserved\n");
            return 44;
        }
        if (!(sun[0] > sun[1] + 0.25f && sun[1] > sun[2] + 0.25f)) {
            std::fprintf(stderr, "[FAIL] TEST 14a golden sunset hue not preserved\n");
            return 45;
        }
        if (lbx_chroma > 1e-4f || lbx[1] < 1.95f) {
            std::fprintf(stderr, "[FAIL] TEST 14a all-3-clipped lightbox neutral/headroom check failed\n");
            return 46;
        }

        // 14b. Backlit dark-branch-vs-bright-sky 2px purple fringe vs uniform purple flower
        std::vector<float> pf_bayer(W * H);
        for (int y = 0; y < H; ++y) {
            for (int x = 0; x < W; ++x) {
                int p = ((y & 1) << 1) | (x & 1);
                float r_c, g_c, b_c;
                if (y < 32) {
                    // Top half: backlit branch (x < 30 dark, x in [30..31] purple fringe, x >= 32 bright sky)
                    if (x < 30) { r_c = 0.05f; g_c = 0.05f; b_c = 0.05f; }
                    else if (x < 32) { r_c = 0.28f; g_c = 0.08f; b_c = 0.30f; }
                    else { r_c = 0.90f; g_c = 0.90f; b_c = 0.90f; }
                } else {
                    // Bottom half: uniform purple flower (no bright highlight edge)
                    r_c = 0.28f; g_c = 0.08f; b_c = 0.30f;
                }
                pf_bayer[y * W + x] = (p == 2) ? (r_c * asn[0]) : ((p == 1) ? (b_c * asn[2]) : (g_c * asn[1]));
            }
        }
        std::vector<float> pf_off(W * H * 3, 0.0f), pf_on(W * H * 3, 0.0f);
        std::vector<float> pf_top(32 * W * 3, 0.0f), pf_bot(32 * W * 3, 0.0f);
        sm8650::rcd_demosaic_wb_band(pf_bayer.data(), W, H, 0, gr, gg, gb, 0, H, 0, W, pf_off.data(), 0.0f, 0.08f, 0.0f);
        sm8650::rcd_demosaic_wb_band(pf_bayer.data(), W, H, 0, gr, gg, gb, 0, H, 0, W, pf_on.data(), 0.0f, 0.08f, 0.85f);
        sm8650::rcd_demosaic_wb_band(pf_bayer.data(), W, H, 0, gr, gg, gb, 0, 32, 0, W, pf_top.data(), 0.0f, 0.08f, 0.85f);
        sm8650::rcd_demosaic_wb_band(pf_bayer.data(), W, H, 0, gr, gg, gb, 32, 64, 0, W, pf_bot.data(), 0.0f, 0.08f, 0.85f);

        auto purple_mag = [](const float* q) { return std::max(0.0f, std::min(q[0], q[2]) - q[1]); };
        double fr_off = 0.0, fr_on = 0.0, fl_off = 0.0, fl_on = 0.0;
        for (int y = 8; y < 24; ++y) {
            for (int x = 30; x < 32; ++x) {
                fr_off += purple_mag(&pf_off[(y * W + x) * 3]);
                fr_on  += purple_mag(&pf_on[(y * W + x) * 3]);
            }
        }
        for (int y = 44; y < 56; ++y) {
            for (int x = 16; x < 48; ++x) {
                fl_off += purple_mag(&pf_off[(y * W + x) * 3]);
                fl_on  += purple_mag(&pf_on[(y * W + x) * 3]);
            }
        }
        float seam_pf = 0.0f;
        for (int y = 0; y < 32; ++y) {
            for (int x = 0; x < W * 3; ++x) {
                seam_pf = std::max(seam_pf, std::fabs(pf_top[y * W * 3 + x] - pf_on[y * W * 3 + x]));
                seam_pf = std::max(seam_pf, std::fabs(pf_bot[y * W * 3 + x] - pf_on[(y + 32) * W * 3 + x]));
            }
        }
        const double fr_drop = (fr_off > 1e-8) ? (1.0 - fr_on / fr_off) : 0.0;
        const double fl_keep = (fl_off > 1e-8) ? (fl_on / fl_off) : 0.0;
        std::printf("[TEST 14b] Defringe: fringe_drop=%.1f%% flower_keep=%.2f%% seam=%.2e\n",
                    fr_drop * 100.0, fl_keep * 100.0, seam_pf);
        if (fr_drop < 0.60 || fl_keep < 0.98 || seam_pf >= 1e-5f) {
            std::fprintf(stderr, "[FAIL] TEST 14b Defringe check failed\n");
            return 47;
        }
    }

    // 15. Test IQ Q3: Google HDR+ Auto-ETTR Exposure Recovery & Adaptive Local Shadow Lift
    {
        const int W = 128, H = 96;
        const float asn[3] = {0.5f, 1.0f, 0.6f};
        // High-DR scene: top-left=dark shadow (0.04), top-right=midtone (0.18),
        // bottom-left=bright cloud (1.20), bottom-right=sunlit sky (3.20 — clips all 3ch at 0EV, unclipped at -1.25EV)
        auto build_scene = [&](float ettr_scale) {
            std::vector<float> b(W * H);
            for (int y = 0; y < H; ++y) {
                for (int x = 0; x < W; ++x) {
                    float lvl = (y < H / 2) ? ((x < W / 2) ? 0.04f : 0.18f)
                                            : ((x < W / 2) ? 1.20f : 3.20f);
                    lvl *= ettr_scale;
                    int p = ((y & 1) << 1) | (x & 1);
                    float raw = (p == 2) ? (lvl * asn[0]) : ((p == 1) ? (lvl * asn[2]) : (lvl * asn[1]));
                    // Simulate physical sensor clip at 1.0
                    b[y * W + x] = std::min(1.0f, raw);
                }
            }
            return b;
        };

        auto bayer_0ev = build_scene(1.0f);
        auto bayer_ettr = build_scene(0.420448f);  // -1.25 EV uniform underexposure

        sm8650::HdrDevelopParams hp;
        hp.width = W;
        hp.height = H;
        hp.cfa_id = 0;
        hp.as_shot_neutral[0] = asn[0];
        hp.as_shot_neutral[1] = asn[1];
        hp.as_shot_neutral[2] = asn[2];
        hp.hdr_headroom_stops = 1.8f;
        hp.orientation_deg = 0;
        std::memset(hp.color_matrix1, 0, sizeof(hp.color_matrix1));
        std::memset(hp.color_matrix2, 0, sizeof(hp.color_matrix2));
        std::memset(hp.color_correction_transform, 0, sizeof(hp.color_correction_transform));

        std::vector<uint8_t> rgba_0ev(W * H * 4), gm_0ev((W / 2) * (H / 2));
        std::vector<uint8_t> rgba_ettr(W * H * 4), gm_ettr((W / 2) * (H / 2));
        std::vector<uint8_t> rgba_nolift(W * H * 4), gm_nolift((W / 2) * (H / 2));
        int ow = 0, oh = 0;
        sm8650::HdrGainMapMeta meta_0ev, meta_ettr, meta_nolift;

        hp.exposure_scale = 1.18f;
        hp.local_shadow_lift = 0.0f;
        sm8650::develop_stage3_hncs_hdr(bayer_0ev.data(), hp, rgba_0ev.data(), ow, oh, gm_0ev.data(), meta_0ev);

        hp.exposure_scale = 1.18f * (1.0f / 0.420448f);  // 2.8065x exact recovery
        hp.local_shadow_lift = 0.0f;
        sm8650::develop_stage3_hncs_hdr(bayer_ettr.data(), hp, rgba_nolift.data(), ow, oh, gm_nolift.data(), meta_nolift);

        hp.local_shadow_lift = 1.0f;
        sm8650::develop_stage3_hncs_hdr(bayer_ettr.data(), hp, rgba_ettr.data(), ow, oh, gm_ettr.data(), meta_ettr);

        int mid_0ev = rgba_0ev[(24 * ow + 96) * 4 + 1];
        int mid_ettr = rgba_nolift[(24 * ow + 96) * 4 + 1];
        int sh_nolift = rgba_nolift[(24 * ow + 32) * 4 + 1];
        int sh_lift = rgba_ettr[(24 * ow + 32) * 4 + 1];
        int cld_0ev = rgba_0ev[(72 * ow + 32) * 4 + 1];
        int spec_0ev = rgba_0ev[(72 * ow + 96) * 4 + 1];
        int cld_ettr = rgba_ettr[(72 * ow + 32) * 4 + 1];
        int spec_ettr = rgba_ettr[(72 * ow + 96) * 4 + 1];
        std::printf("[TEST 15] ETTR(-1.25EV): mid=%d->%d sh_lift=%d->%d (+%d) | "
                    "hi_sep 0EV=%d(%d vs %d) vs ETTR=%d(%d vs %d) | rmax 0EV=%.3f vs ETTR=%.3f\n",
                    mid_0ev, mid_ettr, sh_nolift, sh_lift, sh_lift - sh_nolift,
                    spec_0ev - cld_0ev, cld_0ev, spec_0ev,
                    spec_ettr - cld_ettr, cld_ettr, spec_ettr,
                    meta_0ev.ratio_max, meta_ettr.ratio_max);
        if (std::abs(mid_ettr - mid_0ev) > 8 || (sh_lift - sh_nolift) < 6 ||
            meta_ettr.ratio_max <= meta_0ev.ratio_max + 0.15f) {
            std::fprintf(stderr, "[FAIL] TEST 15 ETTR exposure recovery / shadow lift / HDR headroom check failed\n");
            return 48;
        }

        // 15b. Regression: specular highlight ramp inside dark shadow MUST be strictly monotonic
        //      (zero contour ring / step drop around x_val = 0.24)
        std::vector<float> ramp_bayer(W * H);
        for (int y = 0; y < H; ++y) {
            for (int x = 0; x < W; ++x) {
                // Dark bush surround (0.03) + bright sky strip at bottom (3.0) + small specular ramp across center row
                float lvl = (y >= H - 16) ? 3.0f : 0.03f;
                if (y >= 36 && y < 48 && x >= 16 && x < 112) {
                    float t = static_cast<float>(x - 16) / 95.0f;
                    lvl = 0.03f + t * 0.45f;  // crosses x_val=0.24 cleanly after exp_scale=2.81
                }
                lvl *= 0.420448f;
                int p = ((y & 1) << 1) | (x & 1);
                float raw = (p == 2) ? (lvl * asn[0]) : ((p == 1) ? (lvl * asn[2]) : (lvl * asn[1]));
                ramp_bayer[y * W + x] = std::min(1.0f, raw);
            }
        }
        std::vector<uint8_t> rgba_ramp(W * H * 4), gm_ramp((W / 2) * (H / 2));
        sm8650::HdrGainMapMeta meta_ramp;
        hp.exposure_scale = 1.18f * (1.0f / 0.420448f);
        hp.local_shadow_lift = 1.0f;
        sm8650::develop_stage3_hncs_hdr(ramp_bayer.data(), hp, rgba_ramp.data(), ow, oh, gm_ramp.data(), meta_ramp);
        int max_drop = 0;
        for (int x = 20; x < 108; ++x) {
            int v0 = rgba_ramp[(42 * ow + x) * 4 + 1];
            int v1 = rgba_ramp[(42 * ow + x + 1) * 4 + 1];
            if (v0 - v1 > max_drop) max_drop = v0 - v1;
        }
        std::printf("[TEST 15b] Specular-in-shadow ramp monotonicity: max_drop=%d (expect <= 1)\n", max_drop);
        if (max_drop > 1) {
            std::fprintf(stderr, "[FAIL] TEST 15b contour ring / non-monotonic drop detected (%d)!\n", max_drop);
            return 48;
        }
    }

    // 16. Test IQ Q4: Sub-pixel Parabolic Alignment + Fourier Phase-Shift MFSR Fusion
    {
        const int W = 128, H = 128;
        constexpr double kTwoPi = 6.28318530717958647692;
        std::vector<sm8650::RawImage> burst(4);
        const float shifts_x[4] = {0.0f, 0.40f, -0.35f, 0.45f};
        const float shifts_y[4] = {0.0f, -0.30f, 0.40f, 0.35f};
        // High-frequency grating + realistic ISO 1600 noise floor to test true sub-pixel merge gain
        std::vector<float> clean_ref(W * H);
        uint32_t rng = 0x12345678u;
        auto next_noise = [&]() -> float {
            // Fast 3-uniform sum -> approx zero-mean Gaussian with std ~ 0.012
            float s = 0.0f;
            for (int k = 0; k < 3; ++k) {
                rng = rng * 1664525u + 1013904223u;
                s += static_cast<float>(rng >> 8) * (1.0f / 16777216.0f) - 0.5f;
            }
            return s * 0.024f;
        };
        for (int f = 0; f < 4; ++f) {
            burst[f].width = W;
            burst[f].height = H;
            burst[f].meta.cfa = "GBRG";
            burst[f].meta.noise_profile[0] = 3e-4f;
            burst[f].meta.noise_profile[1] = 1.5e-4f;
            burst[f].meta.noise_profile[2] = 3e-4f;
            burst[f].meta.noise_profile[3] = 1.5e-4f;
            burst[f].meta.noise_profile[4] = 3e-4f;
            burst[f].meta.noise_profile[5] = 1.5e-4f;
            burst[f].bayer.resize(W * H);
            for (int y = 0; y < H; ++y) {
                for (int x = 0; x < W; ++x) {
                    // Broadband sharp multi-frequency texture shifted by sub-pixel (shifts_x, shifts_y)
                    double gx = (x / 2) - shifts_x[f];
                    double gy = (y / 2) - shifts_y[f];
                    double v = 0.50
                        + 0.14 * std::sin(kTwoPi * gx / 5.0)
                        + 0.12 * std::cos(kTwoPi * gy / 4.0)
                        + 0.10 * std::sin(kTwoPi * (gx + gy) / 6.0)
                        + 0.08 * std::cos(kTwoPi * (gx - gy) / 3.5);
                    if (f == 0) clean_ref[y * W + x] = static_cast<float>(v);
                    burst[f].bayer[y * W + x] = std::min(1.0f, std::max(0.0f, static_cast<float>(v) + next_noise()));
                }
            }
        }
        sm8650::HdrPlusConfig cfg_int;
        cfg_int.enable_subpixel_mfsr = false;
        sm8650::HdrPlusConfig cfg_sub;
        cfg_sub.enable_subpixel_mfsr = true;

        std::vector<float> out_int, out_sub;
        float neff_int = 0.0f, neff_sub = 0.0f;
        sm8650::MergeTimings mt_i, mt_s;
        if (!sm8650::HdrPlusMerger::merge_cpu(burst, cfg_int, out_int, neff_int, mt_i, &err) ||
            !sm8650::HdrPlusMerger::merge_cpu(burst, cfg_sub, out_sub, neff_sub, mt_s, &err)) {
            std::fprintf(stderr, "[FAIL] TEST 16 merge_cpu failed: %s\n", err.c_str());
            return 49;
        }
        double mse_int = 0.0, mse_sub = 0.0;
        size_t cnt = 0;
        for (int y = 24; y < H - 24; ++y) {
            for (int x = 24; x < W - 24; ++x) {
                double ref = clean_ref[y * W + x];
                double di = out_int[y * W + x] - ref;
                double ds = out_sub[y * W + x] - ref;
                mse_int += di * di;
                mse_sub += ds * ds;
                ++cnt;
            }
        }
        mse_int /= cnt;
        mse_sub /= cnt;
        double psnr_int = 10.0 * std::log10(1.0 / std::max(mse_int, 1e-12));
        double psnr_sub = 10.0 * std::log10(1.0 / std::max(mse_sub, 1e-12));
        std::printf("[TEST 16] Sub-pixel Fourier MFSR: int(neff=%.3f, psnr=%.2fdB) -> subpx(neff=%.3f, psnr=%.2fdB, +%.2fdB)\n",
                    neff_int, psnr_int, neff_sub, psnr_sub, psnr_sub - psnr_int);
        if (neff_sub <= neff_int + 0.01f || psnr_sub <= psnr_int + 0.10) {
            std::fprintf(stderr, "[FAIL] TEST 16 Sub-pixel Fourier MFSR did not improve alignment/PSNR\n");
            return 50;
        }
    }

    // 17. Stage 3 1.5x MFSR strip-tiled upsampling + detail injection + GainMap & zero-seam check
    {
        const int W = 320, H = 240;
        const int MW = (W * 3) / 2, MH = (H * 3) / 2; // 480x360
        std::vector<float> bayer(static_cast<size_t>(W) * H, 0.25f);
        // Smooth flat region on left half (x < 160), vertical edge + texture on right half (x >= 160)
        for (int y = 0; y < H; ++y) {
            for (int x = 0; x < W; ++x) {
                if (x >= 160) {
                    bayer[y * W + x] = 0.25f + 0.12f * std::sin(0.5 * x) * std::cos(0.35 * y);
                }
            }
        }
        std::vector<int16_t> det_q14(static_cast<size_t>(MW) * MH, 0);
        std::vector<uint8_t> gate_u8(static_cast<size_t>(MW) * MH, 0);
        for (int y = 0; y < MH; ++y) {
            for (int x = 0; x < MW; ++x) {
                if (x >= 240) {
                    float d = 0.06f * std::sin(1.2f * x) * std::cos(0.9f * y);
                    det_q14[y * MW + x] = static_cast<int16_t>(std::lround(d * 16384.0f));
                    gate_u8[y * MW + x] = 240;
                }
            }
        }
        sm8650::HdrDevelopParams hp;
        hp.width = W;
        hp.height = H;
        hp.cfa_id = 0;
        hp.orientation_deg = 90;
        hp.hdr_headroom_stops = 2.3f;
        hp.as_shot_neutral[0] = 0.6f; hp.as_shot_neutral[1] = 1.0f; hp.as_shot_neutral[2] = 0.6f;
        hp.mfsr_w = MW;
        hp.mfsr_h = MH;
        hp.mfsr_detail_y_q14 = det_q14.data();
        hp.mfsr_gate_u8 = gate_u8.data();

        std::vector<uint8_t> rgba(static_cast<size_t>(MW) * MH * 4, 0);
        std::vector<uint8_t> gm(static_cast<size_t>(MW / 2) * (MH / 2), 0);
        int ow = 0, oh = 0;
        sm8650::HdrGainMapMeta gm_meta;
        if (!sm8650::develop_stage3_hncs_hdr(bayer.data(), hp, rgba.data(), ow, oh, gm.data(), gm_meta)) {
            std::fprintf(stderr, "[FAIL] TEST 17 develop_stage3_hncs_hdr 1.5x failed\n");
            return 51;
        }
        if (ow != MH || oh != MW || gm_meta.gainmap_w != MH / 2 || gm_meta.gainmap_h != MW / 2) {
            std::fprintf(stderr, "[FAIL] TEST 17 unexpected 1.5x output dims %dx%d gm=%dx%d\n",
                         ow, oh, gm_meta.gainmap_w, gm_meta.gainmap_h);
            return 52;
        }
        // Check strip boundary continuity at oy=96 (x-coord = MH - 1 - 96 in rot=90) on flat region
        int seam_diff = 0;
        for (int ox = 20; ox < 180; ++ox) {
            int p0 = rgba[(static_cast<size_t>(ox) * ow + (MH - 1 - 95)) * 4 + 1];
            int p1 = rgba[(static_cast<size_t>(ox) * ow + (MH - 1 - 96)) * 4 + 1];
            seam_diff = std::max(seam_diff, std::abs(p0 - p1));
        }
        // Check textured region has higher variance than flat region
        double var_flat = 0.0, var_tex = 0.0;
        for (int oy = 40; oy < 120; ++oy) {
            int p_f = rgba[(static_cast<size_t>(40) * ow + (MH - 1 - oy)) * 4 + 1];
            int p_f2 = rgba[(static_cast<size_t>(40) * ow + (MH - 1 - oy - 1)) * 4 + 1];
            var_flat += std::abs(p_f - p_f2);
            int p_t = rgba[(static_cast<size_t>(300) * ow + (MH - 1 - oy)) * 4 + 1];
            int p_t2 = rgba[(static_cast<size_t>(300) * ow + (MH - 1 - oy - 1)) * 4 + 1];
            var_tex += std::abs(p_t - p_t2);
        }
        std::printf("[TEST 17] Stage 3 1.5x MFSR (rot=90): out=%dx%d gm=%dx%d flat_seam=%d tex_grad=%.1f flat_grad=%.1f\n",
                    ow, oh, gm_meta.gainmap_w, gm_meta.gainmap_h, seam_diff, var_tex, var_flat);
        if (seam_diff > 2 || var_tex <= var_flat * 4.0) {
            std::fprintf(stderr, "[FAIL] TEST 17 1.5x MFSR strip seam or texture check failed\n");
            return 53;
        }
    }

    // 18. Test P0: Spatial N_eff(x, y) Map + ELD SNR_eff(x, y) -> alpha(x, y) Adaptive Blend
    {
        // 18a. build_smoothed_neff_map range & smoothing check on a step discontinuity
        const int ny_t = 12, nx_t = 16, max_f = 8;
        std::vector<float> ch_neff(static_cast<size_t>(ny_t) * nx_t * 4, 0.0f);
        for (int r = 0; r < ny_t; ++r) {
            for (int c = 0; c < nx_t; ++c) {
                float az = (c < nx_t / 2) ? 6.0f : 0.2f;  // left static (N_eff=7), right moving (N_eff=1.2)
                for (int ch = 0; ch < 4; ++ch) {
                    ch_neff[(static_cast<size_t>(r) * nx_t + c) * 4 + ch] = az;
                }
            }
        }
        sm8650::SpatialNeffMap smap;
        sm8650::build_smoothed_neff_map(ch_neff.data(), ny_t, nx_t, 32, 16, max_f, smap);
        if (!smap.valid() || smap.ny != ny_t || smap.nx != nx_t) {
            std::fprintf(stderr, "[FAIL] TEST 18a SpatialNeffMap invalid\n");
            return 54;
        }
        float min_ne = 1e9f, max_ne = -1e9f, max_step = 0.0f;
        for (int r = 0; r < ny_t; ++r) {
            for (int c = 0; c < nx_t; ++c) {
                float v = smap.grid[static_cast<size_t>(r) * nx_t + c];
                if (v < min_ne) min_ne = v;
                if (v > max_ne) max_ne = v;
                if (c + 1 < nx_t) {
                    max_step = std::max(max_step, std::fabs(v - smap.grid[static_cast<size_t>(r) * nx_t + c + 1]));
                }
            }
        }
        // Raw step was 5.8; 5-tap Gaussian [1,4,6,4,1]/16 reduces max adjacent step to 5.8 * 6/16 = 2.175
        if (min_ne < 1.0f - 1e-5f || max_ne > static_cast<float>(max_f) + 1e-5f || max_step >= 2.5f) {
            std::fprintf(stderr, "[FAIL] TEST 18a range/smoothness check failed: min=%.3f max=%.3f max_step=%.3f\n",
                         min_ne, max_ne, max_step);
            return 55;
        }

        // 18b. Stage-1 merge_cpu spatial N_eff map on static-left / moving-right 4-frame burst
        const int W = 256, H = 256;
        std::vector<sm8650::RawImage> m_burst(4);
        for (int f = 0; f < 4; ++f) {
            m_burst[f].width = W;
            m_burst[f].height = H;
            m_burst[f].meta.cfa = "GBRG";
            m_burst[f].meta.noise_profile[0] = 2e-4f; m_burst[f].meta.noise_profile[1] = 1e-6f;
            m_burst[f].meta.noise_profile[2] = 2e-4f; m_burst[f].meta.noise_profile[3] = 1e-6f;
            m_burst[f].meta.noise_profile[4] = 2e-4f; m_burst[f].meta.noise_profile[5] = 1e-6f;
            m_burst[f].bayer.resize(static_cast<size_t>(W) * H);
            for (int y = 0; y < H; ++y) {
                for (int x = 0; x < W; ++x) {
                    float v = 0.20f + 0.05f * std::sin(x * 0.15f) * std::cos(y * 0.15f);
                    if (x >= W / 2) {
                        if (f == 0) {
                            v = 0.55f + 0.08f * std::sin(x * 0.22f) * std::cos(y * 0.19f);
                        } else {
                            // Broadband non-rigid motion / occlusion in right half (rejects across FFT spectrum)
                            uint32_t h = static_cast<uint32_t>((y + f * 37) * 73856093u ^ (x + f * 53) * 19349663u ^ (f * 83492791u));
                            v = 0.05f + 0.70f * static_cast<float>(h & 0xFFu) / 255.0f;
                        }
                    }
                    m_burst[f].bayer[static_cast<size_t>(y) * W + x] = std::min(1.0f, std::max(0.0f, v));
                }
            }
        }
        std::vector<float> m_out;
        float m_neff = 0.0f;
        sm8650::MergeTimings m_mt;
        sm8650::SpatialNeffMap m_neff_map;
        sm8650::HdrPlusConfig m_hcfg;
        if (!sm8650::HdrPlusMerger::merge_cpu(m_burst, m_hcfg, m_out, m_neff, m_mt, &err, &m_neff_map)) {
            std::fprintf(stderr, "[FAIL] TEST 18b merge_cpu failed: %s\n", err.c_str());
            return 56;
        }
        const float ne_left = sm8650::sample_spatial_neff(m_neff_map, H / 4, W / 8);
        const float ne_right = sm8650::sample_spatial_neff(m_neff_map, H / 4, (W * 3) / 8);
        if (!m_neff_map.valid() || ne_left < 1.0f || ne_left > 4.0f || ne_right < 1.0f || ne_right > 4.0f ||
            ne_left <= ne_right + 0.5f) {
            std::fprintf(stderr, "[FAIL] TEST 18b spatial N_eff separation failed: left=%.3f right=%.3f\n",
                         ne_left, ne_right);
            return 57;
        }

        // 18c. SNR_eff -> alpha strict monotonicity & 4-regime reference bands (HP3 1.0x @ ISO 1600)
        const sm8650::SnrBlendConfig scfg = sm8650::make_snr_blend_config(prof, 1600.0, nullptr, 6.5f, 0.0f);
        float prev_a_luma = 2.0f;
        for (int i = 0; i <= 50; ++i) {
            float luma = 0.002f * std::pow(200.0f, i / 50.0f);
            float a = sm8650::compute_snr_adaptive_alpha(luma, 4.0f, scfg);
            if (a > prev_a_luma + 1e-6f || a < scfg.alpha_min - 1e-6f || a > scfg.alpha_max + 1e-6f) {
                std::fprintf(stderr, "[FAIL] TEST 18c luma monotonicity failed at luma=%.5f a=%.5f prev=%.5f\n",
                             luma, a, prev_a_luma);
                return 58;
            }
            prev_a_luma = a;
        }
        float prev_a_ne = 2.0f;
        for (int i = 0; i <= 28; ++i) {
            float ne = 1.0f + 0.25f * i;
            float a = sm8650::compute_snr_adaptive_alpha(0.03f, ne, scfg);
            if (a > prev_a_ne + 1e-6f) {
                std::fprintf(stderr, "[FAIL] TEST 18c N_eff monotonicity failed at ne=%.2f a=%.5f prev=%.5f\n",
                             ne, a, prev_a_ne);
                return 59;
            }
            prev_a_ne = a;
        }
        const float a_bright_static = sm8650::compute_snr_adaptive_alpha(0.35f, 6.5f, scfg);
        const float a_bright_moving = sm8650::compute_snr_adaptive_alpha(0.35f, 1.2f, scfg);
        const float a_dark_static   = sm8650::compute_snr_adaptive_alpha(0.02f, 6.5f, scfg);
        const float a_dark_moving   = sm8650::compute_snr_adaptive_alpha(0.008f, 1.2f, scfg);
        const sm8650::SnrBlendConfig scfg_lift = sm8650::make_snr_blend_config(prof, 1600.0, nullptr, 6.5f, 0.8f);
        const float a_dark_lifted = sm8650::compute_snr_adaptive_alpha(0.02f, 6.5f, scfg_lift);
        if (!(a_bright_static >= 0.10f && a_bright_static <= 0.25f) ||
            !(a_bright_moving >= 0.25f && a_bright_moving <= 0.45f) ||
            !(a_dark_static   >= 0.45f && a_dark_static   <= 0.70f) ||
            !(a_dark_moving   >= 0.85f && a_dark_moving   <= 1.00f) ||
            !(a_dark_lifted > a_dark_static + 0.02f)) {
            std::fprintf(stderr, "[FAIL] TEST 18c 4-regime alpha bands failed: bs=%.3f bm=%.3f ds=%.3f dm=%.3f ds_lift=%.3f\n",
                         a_bright_static, a_bright_moving, a_dark_static, a_dark_moving, a_dark_lifted);
            return 60;
        }

        // 18d. Multi-thread finalize_and_blend_bayer vs single-thread residual_blend_bayer exact parity
        const sm8650::TileGrid g18 = sm8650::build_bayer_tile_grid(H, W, 128, 0);
        std::vector<float> acc18(static_cast<size_t>(g18.padded_h) * g18.padded_w, 0.0f);
        std::vector<float> wsum18(static_cast<size_t>(g18.padded_h) * g18.padded_w, 1.0f);
        std::vector<float> den18(static_cast<size_t>(H) * W, 0.15f);
        for (int y = 0; y < H; ++y) {
            for (int x = 0; x < W; ++x) {
                float d = 0.15f + 0.02f * std::cos(x * 0.1f);
                den18[static_cast<size_t>(y) * W + x] = d;
                acc18[static_cast<size_t>(y) * g18.padded_w + x] = d;
            }
        }
        sm8650::SnrBlendConfig scfg_map = sm8650::make_snr_blend_config(prof, 1600.0, &m_neff_map, m_neff, 0.0f);
        std::vector<float> out_mt(static_cast<size_t>(H) * W, 0.0f);
        std::vector<float> out_st(static_cast<size_t>(H) * W, 0.0f);
        sm8650::finalize_and_blend_bayer(g18, acc18, wsum18, m_out.data(),
                                         0.85f, 0.15f, 0.04f, 0.35f, out_mt.data(), nullptr, &scfg_map);
        sm8650::residual_blend_bayer(m_out.data(), den18.data(), H, W,
                                     0.85f, 0.15f, 0.04f, 0.35f, out_st.data(), nullptr, &scfg_map);
        float max_mt_diff = 0.0f;
        for (size_t i = 0; i < out_mt.size(); ++i) {
            max_mt_diff = std::max(max_mt_diff, std::fabs(out_mt[i] - out_st[i]));
        }
        if (max_mt_diff > 1e-6f) {
            std::fprintf(stderr, "[FAIL] TEST 18d MT vs ST SNR blend parity mismatch: max_diff=%.3e\n", max_mt_diff);
            return 61;
        }

        // 18e. 12MP (4000x3000) incremental timing check (< 50 ms budget)
        const int W12 = 4000, H12 = 3000;
        const sm8650::TileGrid g12 = sm8650::build_bayer_tile_grid(H12, W12, 512, 32);
        std::vector<float> mrg12(static_cast<size_t>(H12) * W12, 0.12f);
        std::vector<float> acc12(static_cast<size_t>(g12.padded_h) * g12.padded_w, 0.11f);
        std::vector<float> wsum12(static_cast<size_t>(g12.padded_h) * g12.padded_w, 1.0f);
        std::vector<float> out12(static_cast<size_t>(H12) * W12, 0.0f);
        std::vector<float> ch12(static_cast<size_t>(93) * 124 * 4, 5.5f);
        sm8650::SpatialNeffMap map12;
        auto t_sm0 = std::chrono::steady_clock::now();
        sm8650::build_smoothed_neff_map(ch12.data(), 93, 124, 32, 16, 8, map12);
        double smooth_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_sm0).count();
        sm8650::SnrBlendConfig scfg12 = sm8650::make_snr_blend_config(prof, 1600.0, &map12, 6.5f, 0.0f);

        auto t_leg0 = std::chrono::steady_clock::now();
        sm8650::finalize_and_blend_bayer(g12, acc12, wsum12, mrg12.data(),
                                         0.85f, 0.15f, 0.04f, 0.35f, out12.data(), nullptr, nullptr);
        double legacy_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_leg0).count();

        auto t_snr0 = std::chrono::steady_clock::now();
        sm8650::finalize_and_blend_bayer(g12, acc12, wsum12, mrg12.data(),
                                         0.85f, 0.15f, 0.04f, 0.35f, out12.data(), nullptr, &scfg12);
        double snr_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_snr0).count();
        double delta_ms = (snr_ms - legacy_ms) + smooth_ms;

        std::printf("[TEST 18] P0 Spatial N_eff + ELD SNR blend: step=%.3f left/right=%.2f/%.2f | "
                    "alpha(bs/bm/ds/dm/lift)=%.3f/%.3f/%.3f/%.3f/%.3f | mt_diff=%.2e | "
                    "12MP smooth=%.2fms legacy=%.1fms snr=%.1fms delta=%.1fms\n",
                    max_step, ne_left, ne_right,
                    a_bright_static, a_bright_moving, a_dark_static, a_dark_moving, a_dark_lifted,
                    max_mt_diff, smooth_ms, legacy_ms, snr_ms, delta_ms);
        if (delta_ms >= 50.0) {
            std::fprintf(stderr, "[FAIL] TEST 18e 12MP incremental overhead %.1f ms >= 50 ms budget\n", delta_ms);
            return 62;
        }
    }

    // 19. Test P1: Pre-alignment Same-Color 8-Neighbor DPC (Hot/Dead Pixel Removal + Texture Safety)
    {
        const int W = 128, H = 128;
        // 19a. Isolated hot & dead pixels inside smooth background
        std::vector<sm8650::RawImage> dpc_burst(2);
        for (int f = 0; f < 2; ++f) {
            dpc_burst[f].width = W;
            dpc_burst[f].height = H;
            dpc_burst[f].meta.cfa = "GBRG";
            dpc_burst[f].bayer.assign(static_cast<size_t>(W) * H, 0.30f);
            // Inject isolated hot pixel at (32, 32) and isolated dead pixel at (64, 64)
            dpc_burst[f].bayer[static_cast<size_t>(32) * W + 32] = 0.98f;
            dpc_burst[f].bayer[static_cast<size_t>(64) * W + 64] = 0.00f;
        }
        sm8650::HdrPlusConfig cfg_no_dpc; cfg_no_dpc.enable_dpc = false;
        sm8650::HdrPlusConfig cfg_dpc;    cfg_dpc.enable_dpc = true;
        std::vector<float> out_nodpc, out_dpc;
        float ne0 = 0.0f, ne1 = 0.0f;
        sm8650::MergeTimings mt0, mt1;
        if (!sm8650::HdrPlusMerger::merge_cpu(dpc_burst, cfg_no_dpc, out_nodpc, ne0, mt0, &err) ||
            !sm8650::HdrPlusMerger::merge_cpu(dpc_burst, cfg_dpc, out_dpc, ne1, mt1, &err)) {
            std::fprintf(stderr, "[FAIL] TEST 19a merge_cpu failed: %s\n", err.c_str());
            return 63;
        }
        const float hot_err = std::fabs(out_dpc[static_cast<size_t>(32) * W + 32] - 0.30f);
        const float dead_err = std::fabs(out_dpc[static_cast<size_t>(64) * W + 64] - 0.30f);
        if (hot_err > 0.005f || dead_err > 0.005f ||
            out_nodpc[static_cast<size_t>(32) * W + 32] < 0.90f) {
            std::fprintf(stderr, "[FAIL] TEST 19a DPC failed to remove isolated hot/dead pixels: hot_err=%.4f dead_err=%.4f\n",
                         hot_err, dead_err);
            return 64;
        }

        // 19b. High-frequency texture safety: sharp vertical edge + 45-deg edge + 2D Nyquist checkerboard
        std::vector<sm8650::RawImage> tex_burst(2);
        for (int f = 0; f < 2; ++f) {
            tex_burst[f].width = W;
            tex_burst[f].height = H;
            tex_burst[f].meta.cfa = "GBRG";
            tex_burst[f].bayer.resize(static_cast<size_t>(W) * H);
            for (int y = 0; y < H; ++y) {
                for (int x = 0; x < W; ++x) {
                    float v = 0.20f;
                    if (y < H / 2 && x < W / 2) {
                        // Sharp 2px vertical line
                        v = ((x / 2) == 16) ? 0.85f : 0.15f;
                    } else if (y < H / 2 && x >= W / 2) {
                        // Sharp 45-deg diagonal edge
                        v = (((x - W / 2) / 2) >= (y / 2)) ? 0.80f : 0.15f;
                    } else {
                        // 2D same-color Nyquist checkerboard
                        v = ((((x / 2) + (y / 2)) & 1) == 0) ? 0.75f : 0.15f;
                    }
                    tex_burst[f].bayer[static_cast<size_t>(y) * W + x] = v;
                }
            }
        }
        std::vector<float> tex_nodpc, tex_dpc;
        sm8650::HdrPlusMerger::merge_cpu(tex_burst, cfg_no_dpc, tex_nodpc, ne0, mt0, &err);
        sm8650::HdrPlusMerger::merge_cpu(tex_burst, cfg_dpc, tex_dpc, ne1, mt1, &err);
        float max_tex_diff = 0.0f;
        for (int y = 8; y < H - 8; ++y) {
            for (int x = 8; x < W - 8; ++x) {
                max_tex_diff = std::max(max_tex_diff, std::fabs(tex_dpc[static_cast<size_t>(y) * W + x] -
                                                                tex_nodpc[static_cast<size_t>(y) * W + x]));
            }
        }
        std::printf("[TEST 19] P1 8-nb DPC: hot_err=%.2e dead_err=%.2e | HF texture max_diff=%.2e\n",
                    hot_err, dead_err, max_tex_diff);
        if (max_tex_diff > 1e-5f) {
            std::fprintf(stderr, "[FAIL] TEST 19b DPC altered high-frequency texture! max_diff=%.3e\n", max_tex_diff);
            return 65;
        }
    }

    // 20. Test P2: Stage-3 2.3 EV Soft-Shoulder & High-ISO Night Contrast Protection
    {
        const int W = 128, H = 96;
        const float asn[3] = {0.5f, 1.0f, 0.6f};
        std::vector<float> scene(static_cast<size_t>(W) * H);
        for (int y = 0; y < H; ++y) {
            for (int x = 0; x < W; ++x) {
                // Top-left: deep shadow (0.025), top-right: midtone (0.18), bottom: bright highlight (1.8)
                float lvl = (y < H / 2) ? ((x < W / 2) ? 0.025f : 0.18f) : 1.80f;
                int p = ((y & 1) << 1) | (x & 1);
                scene[static_cast<size_t>(y) * W + x] = (p == 2) ? (lvl * asn[0]) : ((p == 1) ? (lvl * asn[2]) : (lvl * asn[1]));
            }
        }
        sm8650::HdrDevelopParams hp;
        hp.width = W;
        hp.height = H;
        hp.cfa_id = 0;
        hp.as_shot_neutral[0] = asn[0]; hp.as_shot_neutral[1] = asn[1]; hp.as_shot_neutral[2] = asn[2];
        hp.hdr_headroom_stops = 2.3f;
        hp.exposure_scale = 1.18f;
        hp.local_shadow_lift = 1.0f;
        std::memset(hp.color_matrix1, 0, sizeof(hp.color_matrix1));
        std::memset(hp.color_matrix2, 0, sizeof(hp.color_matrix2));
        std::memset(hp.color_correction_transform, 0, sizeof(hp.color_correction_transform));

        std::vector<uint8_t> rgba_day(static_cast<size_t>(W) * H * 4), gm_day(static_cast<size_t>(W / 2) * (H / 2));
        std::vector<uint8_t> rgba_night(static_cast<size_t>(W) * H * 4), gm_night(static_cast<size_t>(W / 2) * (H / 2));
        int ow = 0, oh = 0;
        sm8650::HdrGainMapMeta m_day, m_night;
        hp.iso = 100.0f;
        sm8650::develop_stage3_hncs_hdr(scene.data(), hp, rgba_day.data(), ow, oh, gm_day.data(), m_day);
        hp.iso = 3200.0f;
        sm8650::develop_stage3_hncs_hdr(scene.data(), hp, rgba_night.data(), ow, oh, gm_night.data(), m_night);

        int sh_day = rgba_day[(24 * ow + 32) * 4 + 1];
        int sh_night = rgba_night[(24 * ow + 32) * 4 + 1];
        int mid_day = rgba_day[(24 * ow + 96) * 4 + 1];
        int mid_night = rgba_night[(24 * ow + 96) * 4 + 1];
        std::printf("[TEST 20] P2 Stage-3 night contrast: sh(ISO100=%d -> ISO3200=%d) mid(%d -> %d) rmax=%.3f headroom=%.2fEV\n",
                    sh_day, sh_night, mid_day, mid_night, m_day.ratio_max, m_day.headroom_stops);
        if (sh_night >= sh_day || std::abs(mid_day - mid_night) > 2 || m_day.headroom_stops < 1.2f) {
            std::fprintf(stderr, "[FAIL] TEST 20 Stage-3 night contrast / headroom check failed\n");
            return 66;
        }
    }

    // 21. Test P0: Global ROI Exposure Anchoring, <1% Spotlight Immunity, Monotonicity & Night BV Attenuation
    {
        const int gw = 72, gh = 64;
        const size_t n_cells = static_cast<size_t>(gw) * gh;
        std::vector<float> clean_grid(n_cells, 0.09f);
        const float center_roi[4] = {0.325f, 0.325f, 0.675f, 0.675f};

        // 21a. <1% area super-bright spotlights (0.7% cells = 32 cells at 50.0f) must not hijack exposure
        std::vector<float> spot_grid = clean_grid;
        for (int i = 0; i < 32; ++i) {
            spot_grid[static_cast<size_t>(i * 137) % n_cells] = 50.0f;
        }
        float l_clean = 0.0f, p99_clean = 0.0f, l_spot = 0.0f, p99_spot = 0.0f;
        float ev_clean = sm8650::compute_global_roi_ev(
            clean_grid.data(), gw, gh, sm8650::ROI_CENTER, center_roi,
            6.0f, -0.3f, 1.0f, 0.0f, true, &l_clean, &p99_clean);
        float ev_spot = sm8650::compute_global_roi_ev(
            spot_grid.data(), gw, gh, sm8650::ROI_CENTER, center_roi,
            6.0f, -0.3f, 1.0f, 0.0f, true, &l_spot, &p99_spot);
        if (std::fabs(ev_clean - ev_spot) > 0.02f || std::fabs(p99_spot - p99_clean) > 0.01f) {
            std::fprintf(stderr, "[FAIL] TEST 21a <1%% spotlight hijacked exposure: ev_clean=%.3f ev_spot=%.3f p99=%.3f/%.3f\n",
                         ev_clean, ev_spot, p99_clean, p99_spot);
            return 67;
        }

        // 21b. Monotonicity, clamps [-0.3, +1.0], and FACE target > CENTER target
        const float lvls[5] = {0.03f, 0.09f, 0.14f, 0.18f, 0.40f};
        float prev_ev = 99.0f;
        for (float lv : lvls) {
            std::vector<float> g(n_cells, lv);
            float ev = sm8650::compute_global_roi_ev(
                g.data(), gw, gh, sm8650::ROI_CENTER, center_roi, 6.0f, -0.3f, 1.0f, 0.0f, true);
            if (ev > prev_ev + 1e-5f || ev < -0.3001f || ev > 1.0001f) {
                std::fprintf(stderr, "[FAIL] TEST 21b monotonicity/clamp failed at lv=%.2f ev=%.3f prev=%.3f\n",
                             lv, ev, prev_ev);
                return 68;
            }
            prev_ev = ev;
        }
        std::vector<float> g_mid(n_cells, 0.14f);
        float ev_center = sm8650::compute_global_roi_ev(
            g_mid.data(), gw, gh, sm8650::ROI_CENTER, center_roi, 6.0f, -0.3f, 1.0f, 0.0f, true);
        float ev_face = sm8650::compute_global_roi_ev(
            g_mid.data(), gw, gh, sm8650::ROI_FACE, center_roi, 6.0f, -0.3f, 1.0f, 0.0f, true);
        if (!(ev_face > ev_center + 0.15f)) {
            std::fprintf(stderr, "[FAIL] TEST 21b FACE target should lift more than CENTER: face=%.3f center=%.3f\n",
                         ev_face, ev_center);
            return 69;
        }

        // 21c. Night BV attenuation prevents turning night scenes into gray day
        std::vector<float> g_dark(n_cells, 0.04f);
        float ev_day_dark = sm8650::compute_global_roi_ev(
            g_dark.data(), gw, gh, sm8650::ROI_CENTER, center_roi, 6.0f, -0.3f, 1.0f, 0.0f, true);
        float ev_night_dark = sm8650::compute_global_roi_ev(
            g_dark.data(), gw, gh, sm8650::ROI_CENTER, center_roi, 0.0f, -0.3f, 1.0f, 0.0f, true);
        if (!(ev_day_dark >= 0.99f && ev_night_dark <= 0.36f && ev_night_dark < ev_day_dark - 0.5f)) {
            std::fprintf(stderr, "[FAIL] TEST 21c night BV attenuation failed: day=%.3f night=%.3f\n",
                         ev_day_dark, ev_night_dark);
            return 70;
        }

        // 21d. Center-weighted geometric mean stability across a high-contrast boundary shift (6% pan)
        auto make_split_grid = [&](float split_u) {
            std::vector<float> g(n_cells);
            for (int y = 0; y < gh; ++y) {
                for (int x = 0; x < gw; ++x) {
                    float u = (x + 0.5f) / static_cast<float>(gw);
                    g[static_cast<size_t>(y) * gw + x] = (u < split_u) ? 0.03f : 0.70f;
                }
            }
            return g;
        };
        auto g_left = make_split_grid(0.47f);
        auto g_right = make_split_grid(0.53f);
        float ev_split_l = sm8650::compute_global_roi_ev(
            g_left.data(), gw, gh, sm8650::ROI_CENTER, center_roi, 6.0f, -0.3f, 1.0f, 0.0f, true);
        float ev_split_r = sm8650::compute_global_roi_ev(
            g_right.data(), gw, gh, sm8650::ROI_CENTER, center_roi, 6.0f, -0.3f, 1.0f, 0.0f, true);
        float split_jump = std::fabs(ev_split_r - ev_split_l);
        if (split_jump >= 0.35f) {
            std::fprintf(stderr, "[FAIL] TEST 21d high-contrast center pan jump too large: %.3f EV (%.3f vs %.3f)\n",
                         split_jump, ev_split_l, ev_split_r);
            return 76;
        }
        std::printf("[TEST 21] P0 Global ROI exposure: spot_diff=%.4fEV face/center=%+.2f/%+.2fEV day/night=%+.2f/%+.2fEV pan_jump=%.3fEV\n",
                    std::fabs(ev_clean - ev_spot), ev_face, ev_center, ev_day_dark, ev_night_dark, split_jump);
    }

    // 22. Test P1: CIE 1960 (CCT, Duv) Round-Trip, Mired BV Branching, Face Protection & Bradford Warm Retention
    {
        // 22a. Exact (CCT, Duv) <-> XYZ round-trip precision
        const double test_ccts[5] = {2400.0, 3200.0, 5200.0, 6500.0, 8500.0};
        const double test_duvs[3] = {-0.015, 0.0, 0.015};
        double max_cct_err = 0.0, max_duv_err = 0.0;
        for (double T : test_ccts) {
            for (double duv : test_duvs) {
                double xyz[3];
                sm8650::cct_duv_to_xyz(T, duv, xyz);
                double T_rt = 0.0, duv_rt = 0.0;
                sm8650::xyz_to_cct_duv(xyz, T_rt, duv_rt);
                max_cct_err = std::max(max_cct_err, std::fabs(T_rt - T));
                max_duv_err = std::max(max_duv_err, std::fabs(duv_rt - duv));
            }
        }
        if (max_cct_err > 2.0 || max_duv_err > 2e-4) {
            std::fprintf(stderr, "[FAIL] TEST 22a CCT/Duv round-trip err too large: dT=%.3fK dDuv=%.6f\n",
                         max_cct_err, max_duv_err);
            return 71;
        }

        // Typical HP3-like DNG CM1 (D65) & CM2 (StdA)
        const float cm1[9] = {
             0.75f, -0.22f, -0.05f,
            -0.38f,  1.22f,  0.18f,
            -0.06f,  0.18f,  0.65f
        };
        const float cm2[9] = {
             0.82f, -0.26f, -0.04f,
            -0.32f,  1.18f,  0.16f,
            -0.05f,  0.22f,  0.60f
        };
        auto synth_asn = [&](double T, double duv, float out_asn[3]) {
            double xyz[3];
            sm8650::cct_duv_to_xyz(T, duv, xyz);
            double g = ((1.0 / T) - (1.0 / 6504.0)) / ((1.0 / 2856.0) - (1.0 / 6504.0));
            g = std::min(1.0, std::max(0.0, g));
            double c[3] = {};
            for (int r = 0; r < 3; ++r) {
                for (int k = 0; k < 3; ++k) {
                    double m = (1.0 - g) * cm1[r * 3 + k] + g * cm2[r * 3 + k];
                    c[r] += m * xyz[k];
                }
            }
            out_asn[0] = static_cast<float>(c[0] / c[1]);
            out_asn[1] = 1.0f;
            out_asn[2] = static_cast<float>(c[2] / c[1]);
        };

        // 22b. BV branching, tanh soft-saturation at 2700K, face reduction, RESTORE & DAYLIGHT modes + Duv preservation
        float asn_2700[3], asn_warm[3], asn_cool[3];
        synth_asn(2700.0, +0.004, asn_2700);  // Extreme warm tungsten lamp
        synth_asn(3000.0, +0.008, asn_warm);  // Warm light with slight green LED tint
        synth_asn(7500.0, -0.004, asn_cool);  // Cool overcast shade

        auto wb_2700    = sm8650::resolve_atmosphere_wb(asn_2700, cm1, cm2, sm8650::WB_MODE_ATMOSPHERE, 3.0f, false);
        auto wb_restore = sm8650::resolve_atmosphere_wb(asn_warm, cm1, cm2, sm8650::WB_MODE_RESTORE, 3.5f, false);
        auto wb_indoor  = sm8650::resolve_atmosphere_wb(asn_warm, cm1, cm2, sm8650::WB_MODE_ATMOSPHERE, 3.5f, false);
        auto wb_face    = sm8650::resolve_atmosphere_wb(asn_warm, cm1, cm2, sm8650::WB_MODE_ATMOSPHERE, 3.5f, true);
        auto wb_sunset  = sm8650::resolve_atmosphere_wb(asn_warm, cm1, cm2, sm8650::WB_MODE_ATMOSPHERE, 9.5f, false);
        auto wb_day     = sm8650::resolve_atmosphere_wb(asn_warm, cm1, cm2, sm8650::WB_MODE_DAYLIGHT, 3.5f, false);
        auto wb_cool    = sm8650::resolve_atmosphere_wb(asn_cool, cm1, cm2, sm8650::WB_MODE_ATMOSPHERE, 7.0f, false);
        auto wb_str0    = sm8650::resolve_atmosphere_wb(asn_warm, cm1, cm2, sm8650::WB_MODE_ATMOSPHERE, 3.5f, false, 0.00f);
        auto wb_str1    = sm8650::resolve_atmosphere_wb(asn_warm, cm1, cm2, sm8650::WB_MODE_ATMOSPHERE, 3.5f, false, 1.00f);

        const double dm_2700 = std::fabs(1e6 / wb_2700.final_cct_k - 1e6 / wb_2700.awb_cct_k);
        const double dm_3000 = std::fabs(1e6 / wb_indoor.final_cct_k - 1e6 / wb_indoor.awb_cct_k);
        const double duv_shift = wb_indoor.final_duv - wb_indoor.awb_duv;
        if (std::fabs(wb_restore.final_neutral[0] - asn_warm[0]) > 1e-6f ||
            std::fabs(wb_str0.final_neutral[0] - asn_warm[0]) > 1e-6f ||
            !(wb_str1.final_cct_k > wb_indoor.final_cct_k + 120.0f) ||
            !(dm_2700 < 21.0 && dm_3000 >= 14.0 && dm_3000 <= 20.0) ||
            !(wb_sunset.final_cct_k > wb_indoor.final_cct_k + 150.0f) ||
            !(wb_indoor.final_cct_k > wb_face.final_cct_k + 30.0f) ||
            !(wb_face.final_cct_k > wb_restore.final_cct_k + 80.0f) ||
            std::fabs(wb_day.final_cct_k - 5200.0f) > 2.0f ||
            !(duv_shift > 0.0008 && duv_shift < 0.0025) ||
            !(wb_cool.final_cct_k < wb_cool.awb_cct_k && wb_cool.final_cct_k > 6500.0f)) {
            std::fprintf(stderr, "[FAIL] TEST 22b Mired WB branching failed: 2700->%.0f(dm=%.1f) restore=%.0f face=%.0f indoor=%.0f(dm=%.1f,dDuv=%.4f) sunset=%.0f day=%.0f cool=%.0f->%.0f\n",
                         wb_2700.final_cct_k, dm_2700, wb_restore.final_cct_k, wb_face.final_cct_k, wb_indoor.final_cct_k, dm_3000, duv_shift,
                         wb_sunset.final_cct_k, wb_day.final_cct_k, wb_cool.awb_cct_k, wb_cool.final_cct_k);
            return 72;
        }

        // 22c. End-to-end Stage-3 CM1/CM2+Bradford warm retention: gray card under 3000K must stay warmer in ATMOSPHERE than RESTORE
        const int W = 64, H = 64;
        std::vector<float> gray_warm(static_cast<size_t>(W) * H);
        for (int y = 0; y < H; ++y) {
            for (int x = 0; x < W; ++x) {
                int p = ((y & 1) << 1) | (x & 1);
                float v = 0.18f;
                gray_warm[static_cast<size_t>(y) * W + x] =
                    (p == 2) ? (v * asn_warm[0]) : ((p == 1) ? (v * asn_warm[2]) : (v * asn_warm[1]));
            }
        }
        sm8650::HdrDevelopParams hp;
        hp.width = W; hp.height = H; hp.cfa_id = 0;
        std::memcpy(hp.as_shot_neutral, asn_warm, sizeof(asn_warm));
        std::memcpy(hp.color_matrix1, cm1, sizeof(cm1));
        std::memcpy(hp.color_matrix2, cm2, sizeof(cm2));
        hp.hdr_headroom_stops = 2.3f;
        hp.exposure_scale = 1.0f;
        hp.local_shadow_lift = 0.0f;
        hp.sat_boost_scale = 0.25f;
        hp.scene_bv = 3.5f;

        std::vector<uint8_t> rgba_rest(static_cast<size_t>(W) * H * 4), gm_rest(static_cast<size_t>(W / 2) * (H / 2));
        std::vector<uint8_t> rgba_atmo(static_cast<size_t>(W) * H * 4), gm_atmo(static_cast<size_t>(W / 2) * (H / 2));
        int ow = 0, oh = 0;
        sm8650::HdrGainMapMeta m_rest, m_atmo;
        hp.wb_mode = sm8650::WB_MODE_RESTORE;
        sm8650::develop_stage3_hncs_hdr(gray_warm.data(), hp, rgba_rest.data(), ow, oh, gm_rest.data(), m_rest);
        hp.wb_mode = sm8650::WB_MODE_ATMOSPHERE;
        sm8650::develop_stage3_hncs_hdr(gray_warm.data(), hp, rgba_atmo.data(), ow, oh, gm_atmo.data(), m_atmo);

        const size_t cidx = (static_cast<size_t>(H / 2) * W + (W / 2)) * 4;
        int rr = rgba_rest[cidx + 0], rb = rgba_rest[cidx + 2];
        int ar = rgba_atmo[cidx + 0], ag = rgba_atmo[cidx + 1], ab = rgba_atmo[cidx + 2];
        std::printf("[TEST 22] P1 Mired WB: rt_err=(%.2fK,%.1e) | 3000K->face=%.0fK indoor=%.0fK sunset=%.0fK day=%.0fK | "
                    "cool=%.0f->%.0fK | gray_RGB rest=(%d,%d) atmo=(%d,%d,%d)\n",
                    max_cct_err, max_duv_err, wb_face.final_cct_k, wb_indoor.final_cct_k,
                    wb_sunset.final_cct_k, wb_day.final_cct_k, wb_cool.awb_cct_k, wb_cool.final_cct_k,
                    rr, rb, ar, ag, ab);
        if (!(std::abs(rr - rb) <= 4 && (ar - ab) >= 8 && (ar - ag) >= 4)) {
            std::fprintf(stderr, "[FAIL] TEST 22c Bradford warm amber retention failed: rest=(%d,%d) atmo=(%d,%d,%d)\n",
                         rr, rb, ar, ag, ab);
            return 73;
        }
    }

    // 23. Test Performance Budget: Global ROI + Mired WB overhead << 5 ms
    {
        const int gw = 72, gh = 64;
        std::vector<float> grid(static_cast<size_t>(gw) * gh, 0.11f);
        const float roi[4] = {0.325f, 0.325f, 0.675f, 0.675f};
        const float asn[3] = {0.48f, 1.0f, 0.72f};
        const float cm1[9] = {0.75f, -0.22f, -0.05f, -0.38f, 1.22f, 0.18f, -0.06f, 0.18f, 0.65f};
        const float cm2[9] = {0.82f, -0.26f, -0.04f, -0.32f, 1.18f, 0.16f, -0.05f, 0.22f, 0.60f};
        auto t0 = std::chrono::steady_clock::now();
        volatile float sink = 0.0f;
        for (int it = 0; it < 100; ++it) {
            auto wb = sm8650::resolve_atmosphere_wb(asn, cm1, cm2, sm8650::WB_MODE_ATMOSPHERE, 3.5f, false);
            float ev = sm8650::compute_global_roi_ev(grid.data(), gw, gh, sm8650::ROI_CENTER, roi, 3.5f, -0.3f, 1.0f, 0.0f, true);
            sink += wb.final_cct_k + ev;
        }
        double per_shot_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() / 100.0;
        std::printf("[TEST 23] Global ROI + Mired WB per-shot overhead: %.4f ms (budget < 5.0 ms)\n", per_shot_ms);
        if (per_shot_ms >= 5.0) {
            std::fprintf(stderr, "[FAIL] TEST 23 overhead %.3f ms >= 5.0 ms budget\n", per_shot_ms);
            return 74;
        }
    }

    // 24. Test RCD Border Bayer-Phase-Preserving Reflection (Zero Outer 1-3px False-Color Fringe)
    {
        const int W = 128, H = 96;
        const float asn[3] = {0.5f, 1.0f, 0.6f};
        const float gr = 1.0f / asn[0], gg = 1.0f / asn[1], gb = 1.0f / asn[2];
        // Neutral gradient with high-contrast stripes running all the way to all 4 borders
        std::vector<float> bayer(static_cast<size_t>(W) * H);
        for (int y = 0; y < H; ++y) {
            for (int x = 0; x < W; ++x) {
                float lvl = ((x / 4 + y / 4) & 1) ? 0.65f : 0.15f;
                int p = ((y & 1) << 1) | (x & 1);
                bayer[static_cast<size_t>(y) * W + x] =
                    (p == 2) ? (lvl * asn[0]) : ((p == 1) ? (lvl * asn[2]) : (lvl * asn[1]));
            }
        }
        std::vector<float> rgb(static_cast<size_t>(W) * H * 3, 0.0f);
        sm8650::rcd_demosaic_wb_band(bayer.data(), W, H, 0, gr, gg, gb, 0, H, 0, W, rgb.data(), 0.45f, 0.06f, 0.75f);

        float max_border_chroma = 0.0f;
        float max_interior_chroma = 0.0f;
        for (int y = 0; y < H; ++y) {
            for (int x = 0; x < W; ++x) {
                const float* q = &rgb[(static_cast<size_t>(y) * W + x) * 3];
                float ch = std::max(q[0], std::max(q[1], q[2])) - std::min(q[0], std::min(q[1], q[2]));
                if (x >= 3 && x < W - 3 && y >= 3 && y < H - 3) {
                    if (ch > max_interior_chroma) max_interior_chroma = ch;
                } else {
                    if (ch > max_border_chroma) max_border_chroma = ch;
                }
            }
        }
        // Also check smooth neutral ramp running to all 4 borders (old clamp broke Bayer phase here)
        std::vector<float> ramp(static_cast<size_t>(W) * H);
        for (int y = 0; y < H; ++y) {
            for (int x = 0; x < W; ++x) {
                float lvl = 0.15f + 0.50f * (static_cast<float>(x) / static_cast<float>(W - 1));
                int p = ((y & 1) << 1) | (x & 1);
                ramp[static_cast<size_t>(y) * W + x] =
                    (p == 2) ? (lvl * asn[0]) : ((p == 1) ? (lvl * asn[2]) : (lvl * asn[1]));
            }
        }
        std::vector<float> ramp_rgb(static_cast<size_t>(W) * H * 3, 0.0f);
        sm8650::rcd_demosaic_wb_band(ramp.data(), W, H, 0, gr, gg, gb, 0, H, 0, W, ramp_rgb.data(), 0.45f, 0.06f, 0.75f);
        float max_ramp_border_ch = 0.0f;
        for (int y = 0; y < H; ++y) {
            for (int x = 0; x < W; ++x) {
                if (x >= 3 && x < W - 3 && y >= 3 && y < H - 3) continue;
                const float* q = &ramp_rgb[(static_cast<size_t>(y) * W + x) * 3];
                float ch = std::max(q[0], std::max(q[1], q[2])) - std::min(q[0], std::min(q[1], q[2]));
                if (ch > max_ramp_border_ch) max_ramp_border_ch = ch;
            }
        }
        std::printf("[TEST 24] RCD border Bayer-reflection: checker(border=%.4f vs interior=%.4f) ramp_border=%.4f\n",
                    max_border_chroma, max_interior_chroma, max_ramp_border_ch);
        if (max_border_chroma > max_interior_chroma + 0.02f || max_ramp_border_ch >= 0.01f) {
            std::fprintf(stderr, "[FAIL] TEST 24 border false-color fringe detected: border=%.4f interior=%.4f ramp=%.4f\n",
                         max_border_chroma, max_interior_chroma, max_ramp_border_ch);
            return 75;
        }
    }

    // 25. Test JDD NEON + 4-thread unpack_jdd_nchw_u16_and_accumulate & finalize_and_blend_jdd_rgb
    //     parity vs exact scalar reference across all 4 CFA patterns and 3 blend modes.
    {
        const int W = 132, H = 98;  // non-multiple-of-8 width to exercise NEON + borders + tail
        const int T = 64, OV = 16;
        const sm8650::TileGrid g = sm8650::build_bayer_tile_grid(H, W, T, OV);
        const size_t pad_px = static_cast<size_t>(g.padded_h) * g.padded_w;
        const size_t plane_sz = static_cast<size_t>(T) * T;

        std::vector<float> merged(static_cast<size_t>(H) * W);
        for (int y = 0; y < H; ++y) {
            for (int x = 0; x < W; ++x) {
                float v = 0.02f + 0.90f * std::fabs(std::sin(x * 0.11f + y * 0.07f));
                merged[static_cast<size_t>(y) * W + x] = v;
            }
        }
        std::vector<uint16_t> tile_u16(plane_sz * 3);
        for (size_t i = 0; i < tile_u16.size(); ++i) {
            tile_u16[i] = static_cast<uint16_t>((i * 7919u + 12345u) & 0xFFFFu);
        }

        const sm8650::KSigmaAffine ks_ref = sm8650::compute_ksigma_affine(prof, 1600.0, 4.0);
        constexpr double q_scale = 0.058115184307;
        constexpr int32_t q_offset = -18;
        const float deq_mul = static_cast<float>(q_scale) * ks_ref.inv_mul;
        const float deq_add = static_cast<float>(q_scale * static_cast<double>(q_offset)) * ks_ref.inv_mul + ks_ref.inv_add;

        auto clampf_ref = [](float v, float lo, float hi) { return v < lo ? lo : (v > hi ? hi : v); };
        auto clampi_ref = [](int v, int lo, int hi) { return v < lo ? lo : (v > hi ? hi : v); };
        auto cfa_col_ref = [](int y, int x, int cfa_id) {
            static const int kLut[4][4] = {
                {1, 2, 0, 1},  // 0: GBRG
                {0, 1, 1, 2},  // 1: RGGB
                {1, 0, 2, 1},  // 2: GRBG
                {2, 1, 1, 0},  // 3: BGGR
            };
            return kLut[cfa_id & 3][((y & 1) << 1) | (x & 1)];
        };
        auto bilinear_ref = [&](int cfa_id, int y, int x, float& r, float& gr, float& b) {
            auto s = [&](int yy, int xx) {
                return merged[static_cast<size_t>(clampi_ref(yy, 0, H - 1)) * W + clampi_ref(xx, 0, W - 1)];
            };
            int col = cfa_col_ref(y, x, cfa_id);
            float cv = s(y, x);
            if (col == 0) {
                r = cv;
                gr = 0.25f * (s(y - 1, x) + s(y + 1, x) + s(y, x - 1) + s(y, x + 1));
                b = 0.25f * (s(y - 1, x - 1) + s(y - 1, x + 1) + s(y + 1, x - 1) + s(y + 1, x + 1));
            } else if (col == 2) {
                b = cv;
                gr = 0.25f * (s(y - 1, x) + s(y + 1, x) + s(y, x - 1) + s(y, x + 1));
                r = 0.25f * (s(y - 1, x - 1) + s(y - 1, x + 1) + s(y + 1, x - 1) + s(y + 1, x + 1));
            } else {
                gr = cv;
                float ha = 0.5f * (s(y, x - 1) + s(y, x + 1));
                float va = 0.5f * (s(y - 1, x) + s(y + 1, x));
                if (cfa_col_ref(y, x - 1, cfa_id) == 0) { r = ha; b = va; } else { r = va; b = ha; }
            }
        };

        // Spatial N_eff map
        const int nny = 4, nnx = 5;
        std::vector<float> raw_neff(nny * nnx * 4);
        for (size_t i = 0; i < raw_neff.size(); ++i) raw_neff[i] = 1.0f + static_cast<float>(i % 7);
        sm8650::SpatialNeffMap neff_map;
        sm8650::build_smoothed_neff_map(raw_neff.data(), nny, nnx, 16, 8, 8, neff_map);
        const sm8650::SnrBlendConfig snr_cfg = sm8650::make_snr_blend_config(prof, 1600.0, &neff_map, 4.0f, 0.2f);
        sm8650::KSigmaSafeRange sr;
        sr.ramp_start = 0.72f;
        sr.ramp_end = 0.90f;
        sr.enabled = true;

        const char* kCfas[4] = {"GBRG", "RGGB", "GRBG", "BGGR"};
        float max_acc_err = 0.0f;
        float max_wsum_err = 0.0f;
        float max_blend_err = 0.0f;

        for (int cfa_id = 0; cfa_id < 4; ++cfa_id) {
            const std::string cfa = kCfas[cfa_id];
            const bool flip_y = (cfa == "GBRG" || cfa == "BGGR");
            const bool flip_x = (cfa == "GRBG" || cfa == "BGGR");

            std::vector<float> acc_ref(pad_px * 3, 0.0f), wsum_ref(pad_px, 0.0f);
            std::vector<float> acc_opt(pad_px * 3, 0.0f), wsum_opt(pad_px, 0.0f);

            for (const auto& tc : g.tiles) {
                sm8650::unpack_jdd_nchw_u16_and_accumulate(
                    tile_u16.data(), g, tc, cfa, ks_ref, q_scale, q_offset, acc_opt, wsum_opt);

                for (int sy = 0; sy < T; ++sy) {
                    const int dy = flip_y ? (T - 1 - sy) : sy;
                    const size_t srow = static_cast<size_t>(sy) * T;
                    const size_t drow = static_cast<size_t>(tc.y + dy) * g.padded_w + tc.x;
                    const float* wrow = g.window_2d.data() + static_cast<size_t>(dy) * T;
                    for (int sx = 0; sx < T; ++sx) {
                        const int dx = flip_x ? (T - 1 - sx) : sx;
                        const float w = wrow[dx];
                        const float r = clampf_ref(static_cast<float>(tile_u16[srow + sx]) * deq_mul + deq_add, 0.0f, 1.0f);
                        const float gr = clampf_ref(static_cast<float>(tile_u16[plane_sz + srow + sx]) * deq_mul + deq_add, 0.0f, 1.0f);
                        const float b = clampf_ref(static_cast<float>(tile_u16[plane_sz * 2 + srow + sx]) * deq_mul + deq_add, 0.0f, 1.0f);
                        acc_ref[(drow + dx) * 3]     += r * w;
                        acc_ref[(drow + dx) * 3 + 1] += gr * w;
                        acc_ref[(drow + dx) * 3 + 2] += b * w;
                        wsum_ref[drow + dx]          += w;
                    }
                }
            }
            for (size_t i = 0; i < acc_ref.size(); ++i) {
                max_acc_err = std::max(max_acc_err, std::fabs(acc_ref[i] - acc_opt[i]));
            }
            for (size_t i = 0; i < wsum_ref.size(); ++i) {
                max_wsum_err = std::max(max_wsum_err, std::fabs(wsum_ref[i] - wsum_opt[i]));
            }

            // 3 blend modes: (0) SNR + SpatialNeff + KSigmaSafeRange, (1) full_ai alpha=1.0, (2) linear luma ramp
            for (int mode = 0; mode < 3; ++mode) {
                const float a_sh = (mode == 1) ? 1.0f : 0.85f;
                const float a_hi = (mode == 1) ? 1.0f : 0.15f;
                const float l_lo = 0.04f, l_hi = 0.35f;
                const sm8650::KSigmaSafeRange* p_sr = (mode == 0) ? &sr : nullptr;
                const sm8650::SnrBlendConfig* p_snr = (mode == 0) ? &snr_cfg : nullptr;

                std::vector<float> out_opt(static_cast<size_t>(H) * W * 3, 0.0f);
                sm8650::finalize_and_blend_jdd_rgb(g, acc_ref, wsum_ref, merged.data(), cfa,
                                                   a_sh, a_hi, l_lo, l_hi, out_opt.data(), p_sr, p_snr);

                // Scalar reference
                const int h2 = H / 2, w2 = W / 2;
                const bool use_snr = (p_snr && p_snr->enabled && a_sh != a_hi);
                auto q_luma = [&](int qy, int qx) {
                    const int yy = clampi_ref(qy, 0, h2 - 1) * 2;
                    const int xx = clampi_ref(qx, 0, w2 - 1) * 2;
                    return 0.25f * (merged[yy * W + xx] + merged[yy * W + xx + 1] +
                                    merged[(yy + 1) * W + xx] + merged[(yy + 1) * W + xx + 1]);
                };
                for (int y2 = 0; y2 < h2; ++y2) {
                    for (int x2 = 0; x2 < w2; ++x2) {
                        const int y = y2 * 2, x = x2 * 2;
                        const float m00 = merged[y * W + x], m01 = merged[y * W + x + 1];
                        const float m10 = merged[(y + 1) * W + x], m11 = merged[(y + 1) * W + x + 1];
                        float a = a_sh;
                        if (use_snr) {
                            float sum = 0.0f;
                            for (int ky = -1; ky <= 1; ++ky)
                                for (int kx = -1; kx <= 1; ++kx)
                                    sum += q_luma(y2 + ky, x2 + kx);
                            float ne = sm8650::sample_spatial_neff(neff_map, y2, x2);
                            a = sm8650::compute_snr_adaptive_alpha(sum / 9.0f, ne, *p_snr);
                        } else if (a_sh != a_hi) {
                            float l = 0.25f * (m00 + m01 + m10 + m11);
                            float t = clampf_ref((l - l_lo) / (l_hi - l_lo), 0.0f, 1.0f);
                            a = a_sh + (a_hi - a_sh) * t;
                        }
                        if (p_sr && p_sr->enabled) {
                            float qm = std::max(std::max(m00, m01), std::max(m10, m11));
                            if (qm >= p_sr->ramp_end) a = 0.0f;
                            else if (qm > p_sr->ramp_start) {
                                float ct = (qm - p_sr->ramp_start) / (p_sr->ramp_end - p_sr->ramp_start);
                                a *= (1.0f - ct * ct * (3.0f - 2.0f * ct));
                            }
                        }
                        for (int dy = 0; dy < 2; ++dy) {
                            for (int dx = 0; dx < 2; ++dx) {
                                const size_t prow = static_cast<size_t>(y + dy) * g.padded_w + (x + dx);
                                const size_t oidx = (static_cast<size_t>(y + dy) * W + (x + dx)) * 3;
                                float ws = wsum_ref[prow];
                                float jr = 0.0f, jg = 0.0f, jb = 0.0f;
                                if (ws > 1e-6f && a > 1e-4f) {
                                    jr = clampf_ref(acc_ref[prow * 3] / ws, 0.0f, 1.0f);
                                    jg = clampf_ref(acc_ref[prow * 3 + 1] / ws, 0.0f, 1.0f);
                                    jb = clampf_ref(acc_ref[prow * 3 + 2] / ws, 0.0f, 1.0f);
                                }
                                float er, eg, eb;
                                if (a >= 0.999f && ws > 1e-6f) {
                                    er = jr; eg = jg; eb = jb;
                                } else {
                                    float br, bg, bb;
                                    bilinear_ref(cfa_id, y + dy, x + dx, br, bg, bb);
                                    if (ws <= 1e-6f) { er = br; eg = bg; eb = bb; }
                                    else {
                                        er = clampf_ref((1.0f - a) * br + a * jr, 0.0f, 1.0f);
                                        eg = clampf_ref((1.0f - a) * bg + a * jg, 0.0f, 1.0f);
                                        eb = clampf_ref((1.0f - a) * bb + a * jb, 0.0f, 1.0f);
                                    }
                                }
                                max_blend_err = std::max(max_blend_err, std::fabs(er - out_opt[oidx]));
                                max_blend_err = std::max(max_blend_err, std::fabs(eg - out_opt[oidx + 1]));
                                max_blend_err = std::max(max_blend_err, std::fabs(eb - out_opt[oidx + 2]));
                            }
                        }
                    }
                }
            }
        }
        std::printf("[TEST 25] JDD NEON+4T parity (4 CFAs x 3 modes): acc_err=%.2e wsum_err=%.2e blend_err=%.2e\n",
                    max_acc_err, max_wsum_err, max_blend_err);
        if (max_acc_err >= 1e-4f || max_wsum_err >= 1e-4f || max_blend_err >= 1e-4f) {
            std::fprintf(stderr, "[FAIL] TEST 25 JDD NEON+4T parity error >= 1e-4\n");
            return 76;
        }
    }

    std::printf("\n[ALL HOST CORE TESTS PASSED]\n");
    return 0;
}
