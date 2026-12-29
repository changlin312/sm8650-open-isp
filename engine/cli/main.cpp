#include "../core/bayer_tiler.h"
#include "../core/dng_io.h"
#include "../core/hp3_ksigma.h"
#include "../develop/hdr_iso21496.h"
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
#include <sstream>
#include <string>
#include <thread>
#include <vector>

namespace {

using Clock = std::chrono::steady_clock;

double ms_since(Clock::time_point t0) {
    return std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
}

void print_usage() {
    std::printf(
        "sm8650-open-isp raw_pipe_cli (Phase 2C Heterogeneous C++ Engine)\n"
        "Modes:\n"
        "  1) Persistent HTP v75 tile benchmark:\n"
        "     raw_pipe_cli --bench-tile <in_u16.raw> --model <bin> [--iters 63] [--out-tile <out_u16.raw>] [--no-ion]\n"
        "  2) Stage-2 12MP denoise on pre-merged DNG:\n"
        "     raw_pipe_cli --input-dng <merged.dng> --iso <iso> --n-eff <neff> --model <bin> --out <out.dng>\n"
        "                  [--profile <hp3.json>] [--anchor-profile <hp3_1x.json>] [--full-ai | --alpha-shadow 0.85 --alpha-highlight 0.15] [--no-ion]\n"
        "  3) Full E2E multi-frame HDR+ + HTP v75 pipeline:\n"
        "     raw_pipe_cli --burst-dir <dir> --model <bin> --out <out.dng> [--save-merged <merged.dng>]\n"
        "                  [--profile <hp3.json>] [--anchor-profile <hp3_1x.json>] [--cpu-merge] [--no-ai] [--full-ai] [--no-ion]\n"
    );
}

struct CliArgs {
    std::string bench_tile;
    std::string out_tile;
    int iters = 63;

    std::string input_dng;
    std::string burst_dir;
    std::string model_path;
    std::string out_dng;
    std::string save_merged;
    std::string profile_path;
    std::string anchor_profile_path;
    std::string backend_so = "libQnnHtp.so";
    std::string system_so = "libQnnSystem.so";

    double iso = 0.0;
    double n_eff = 1.0;
    float alpha_shadow = 0.85f;
    float alpha_highlight = 0.15f;
    float luma_low = 0.04f;
    float luma_high = 0.35f;

    bool full_ai = false;
    bool legacy_luma_blend = false;
    bool no_ai = false;
    bool no_ion = false;
    bool no_pipeline = false;
    bool cpu_merge = false;
    bool cl_profile = false;
    bool no_burst = false;

    // Mode 4: Offline Stage-3 DNG develop for A/B evaluation
    std::string develop_dng;
    std::string out_ppm;
    int wb_mode = 1;         // 0=RESTORE, 1=ATMOSPHERE, 2=DAYLIGHT
    int exp_policy = 0;      // 0=GLOBAL_ROI, 1=LEGACY_BASELINE
    int roi_type = 0;        // 0=CENTER, 1=TAP, 2=FACE
    float roi_rect[4] = {0.325f, 0.325f, 0.675f, 0.675f};
    float scene_bv = 6.0f;
    float asn[3] = {0.5f, 1.0f, 0.6f};
    float cm1[9] = {};
    float cm2[9] = {};
    float hdr_headroom = 2.3f;
    float sat_scale = -1.0f; // <0 = policy default
    float post_raw_boost = 1.0f;
};

bool parse_csv_floats(const std::string& s, float* out, int n) {
    std::stringstream ss(s);
    std::string tok;
    int idx = 0;
    while (std::getline(ss, tok, ',') && idx < n) {
        out[idx++] = static_cast<float>(std::atof(tok.c_str()));
    }
    return idx == n;
}

bool parse_args(int argc, char** argv, CliArgs& a) {
    for (int i = 1; i < argc; ++i) {
        std::string k = argv[i];
        auto next = [&]() -> std::string {
            if (i + 1 >= argc) return "";
            return argv[++i];
        };
        if (k == "--help" || k == "-h") { print_usage(); return false; }
        else if (k == "--bench-tile") a.bench_tile = next();
        else if (k == "--out-tile") a.out_tile = next();
        else if (k == "--iters") a.iters = std::atoi(next().c_str());
        else if (k == "--input-dng") a.input_dng = next();
        else if (k == "--burst-dir") a.burst_dir = next();
        else if (k == "--model") a.model_path = next();
        else if (k == "--out") a.out_dng = next();
        else if (k == "--save-merged") a.save_merged = next();
        else if (k == "--profile") a.profile_path = next();
        else if (k == "--anchor-profile") a.anchor_profile_path = next();
        else if (k == "--backend-so") a.backend_so = next();
        else if (k == "--system-so") a.system_so = next();
        else if (k == "--iso") a.iso = std::atof(next().c_str());
        else if (k == "--n-eff") a.n_eff = std::atof(next().c_str());
        else if (k == "--alpha-shadow") a.alpha_shadow = static_cast<float>(std::atof(next().c_str()));
        else if (k == "--alpha-highlight") a.alpha_highlight = static_cast<float>(std::atof(next().c_str()));
        else if (k == "--luma-low") a.luma_low = static_cast<float>(std::atof(next().c_str()));
        else if (k == "--luma-high") a.luma_high = static_cast<float>(std::atof(next().c_str()));
        else if (k == "--full-ai") a.full_ai = true;
        else if (k == "--legacy-luma-blend") a.legacy_luma_blend = true;
        else if (k == "--no-ai") a.no_ai = true;
        else if (k == "--no-ion") a.no_ion = true;
        else if (k == "--no-pipeline") a.no_pipeline = true;
        else if (k == "--cpu-merge") a.cpu_merge = true;
        else if (k == "--cl-profile") a.cl_profile = true;
        else if (k == "--no-burst") a.no_burst = true;
        else if (k == "--develop-dng") a.develop_dng = next();
        else if (k == "--out-ppm") a.out_ppm = next();
        else if (k == "--wb-mode") a.wb_mode = std::atoi(next().c_str());
        else if (k == "--exp-policy") a.exp_policy = std::atoi(next().c_str());
        else if (k == "--roi-type") a.roi_type = std::atoi(next().c_str());
        else if (k == "--roi") parse_csv_floats(next(), a.roi_rect, 4);
        else if (k == "--bv") a.scene_bv = static_cast<float>(std::atof(next().c_str()));
        else if (k == "--asn") parse_csv_floats(next(), a.asn, 3);
        else if (k == "--cm1") parse_csv_floats(next(), a.cm1, 9);
        else if (k == "--cm2") parse_csv_floats(next(), a.cm2, 9);
        else if (k == "--hdr-headroom") a.hdr_headroom = static_cast<float>(std::atof(next().c_str()));
        else if (k == "--sat-scale") a.sat_scale = static_cast<float>(std::atof(next().c_str()));
        else if (k == "--post-raw-boost") a.post_raw_boost = static_cast<float>(std::atof(next().c_str()));
        else {
            std::fprintf(stderr, "Unknown argument: %s\n", k.c_str());
            return false;
        }
    }
    return true;
}

bool init_htp_runner(const CliArgs& a, sm8650::QnnHtpRunner& runner, std::string& err) {
    sm8650::QnnHtpConfig cfg;
    cfg.backend_so = a.backend_so;
    cfg.system_so = a.system_so;
    cfg.context_bin_path = a.model_path;
    cfg.use_ion_zero_copy = !a.no_ion;
    cfg.perf_burst = !a.no_burst;
    if (!runner.init(cfg, &err)) return false;
    std::printf("[QNN] graph=%s mem=%s init_ms=%.2f in_scale=%.8f in_off=%d out_scale=%.8f out_off=%d bytes=%zu\n",
                runner.graph_name().c_str(),
                runner.mem_mode().c_str(),
                runner.init_ms(),
                runner.input_spec().scale, runner.input_spec().offset,
                runner.output_spec().scale, runner.output_spec().offset,
                runner.input_spec().byte_size);
    return true;
}

int run_bench_tile(const CliArgs& a) {
    if (a.model_path.empty()) {
        std::fprintf(stderr, "--model is required\n");
        return 1;
    }
    std::vector<uint8_t> raw_in;
    std::string err;
    if (!sm8650::read_file_bytes(a.bench_tile, raw_in, &err)) {
        std::fprintf(stderr, "ERR: %s\n", err.c_str());
        return 1;
    }
    sm8650::QnnHtpRunner runner;
    if (!init_htp_runner(a, runner, err)) {
        std::fprintf(stderr, "ERR: %s\n", err.c_str());
        return 1;
    }
    if (raw_in.size() != runner.input_spec().byte_size) {
        std::fprintf(stderr, "ERR: input size %zu != expected %zu\n",
                     raw_in.size(), runner.input_spec().byte_size);
        return 1;
    }
    std::memcpy(runner.input_buffer(), raw_in.data(), raw_in.size());

    // 1 warmup iteration
    double warm_ms = 0.0;
    if (!runner.execute(&warm_ms, &err)) {
        std::fprintf(stderr, "ERR warmup: %s\n", err.c_str());
        return 1;
    }

    const int n = std::max(1, a.iters);
    std::vector<double> times(n);
    auto t_all0 = Clock::now();
    for (int i = 0; i < n; ++i) {
        if (!runner.execute(&times[i], &err)) {
            std::fprintf(stderr, "ERR iter %d: %s\n", i, err.c_str());
            return 1;
        }
    }
    double total_ms = ms_since(t_all0);
    std::sort(times.begin(), times.end());
    double sum = 0.0;
    for (double v : times) sum += v;
    double mean_ms = sum / n;
    double p50_ms = times[n / 2];

    if (!a.out_tile.empty()) {
        if (!sm8650::write_file_bytes(a.out_tile, runner.output_buffer(),
                                      runner.output_spec().byte_size, &err)) {
            std::fprintf(stderr, "ERR write out_tile: %s\n", err.c_str());
            return 1;
        }
    }
    std::printf("[TIMING] mode=bench_tile mem=%s iters=%d init_ms=%.2f warmup_ms=%.3f total_ms=%.2f "
                "mean_ms=%.3f min_ms=%.3f p50_ms=%.3f max_ms=%.3f\n",
                runner.mem_mode().c_str(), n, runner.init_ms(), warm_ms, total_ms,
                mean_ms, times.front(), p50_ms, times.back());
    return 0;
}

int run_stage2_denoise(const CliArgs& a,
                       const std::string& ref_dng_path,
                       const std::vector<float>& merged_bayer,
                       int img_h,
                       int img_w,
                       const std::string& cfa,
                       double iso,
                       double n_eff,
                       double load_ms,
                       double merge_ms,
                       double align_ms,
                       double wiener_ms,
                       const sm8650::SpatialNeffMap* neff_map = nullptr) {
    sm8650::HP3NoiseProfile prof;
    std::string err;
    if (!a.profile_path.empty()) {
        if (!sm8650::load_hp3_profile_json(a.profile_path, prof, &err)) {
            std::fprintf(stderr, "ERR profile: %s\n", err.c_str());
            return 1;
        }
    }
    sm8650::HP3NoiseProfile anchor_prof = prof;
    if (!a.anchor_profile_path.empty()) {
        if (!sm8650::load_hp3_profile_json(a.anchor_profile_path, anchor_prof, &err)) {
            std::fprintf(stderr, "ERR anchor profile: %s\n", err.c_str());
            return 1;
        }
    }
    const sm8650::KSigmaAffine ks = sm8650::compute_ksigma_affine(prof, anchor_prof, iso, n_eff);
    std::printf("[KSIGMA] iso=%.1f n_eff=%.3f dual=%d cvt_k=%.6f cvt_b=%.6f fwd=(%.5f,%.5f)\n",
                iso, n_eff, a.anchor_profile_path.empty() ? 0 : 1, ks.cvt_k, ks.cvt_b, ks.fwd_mul, ks.fwd_add);

    sm8650::QnnHtpRunner runner;
    if (!init_htp_runner(a, runner, err)) {
        std::fprintf(stderr, "ERR: %s\n", err.c_str());
        return 1;
    }

    const bool is_jdd_model = (runner.output_spec().num_elements == 3u * 512u * 512u);
    auto t_tile0 = Clock::now();
    const sm8650::TileGrid grid = sm8650::build_bayer_tile_grid(img_h, img_w, 512, 32);
    const size_t pad_px = static_cast<size_t>(grid.padded_h) * grid.padded_w;
    std::vector<float> acc(is_jdd_model ? (pad_px * 3) : pad_px);
    std::vector<float> wsum(pad_px);
    {
        constexpr int kZThreads = 4;
        std::thread zt[kZThreads];
        for (int t = 0; t < kZThreads; ++t) {
            const size_t s0 = (pad_px * static_cast<size_t>(t)) / kZThreads;
            const size_t s1 = (pad_px * static_cast<size_t>(t + 1)) / kZThreads;
            zt[t] = std::thread([&, s0, s1]() {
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

    double pack_ms = 0.0, npu_ms = 0.0, unpack_ms = 0.0;
    const size_t n_tiles = grid.tiles.size();

    if (a.no_pipeline || n_tiles <= 1) {
        uint16_t* in_ptr = runner.input_buffer(0);
        const uint16_t* out_ptr = runner.output_buffer(0);
        for (size_t i = 0; i < n_tiles; ++i) {
            const auto& coord = grid.tiles[i];
            auto tp0 = Clock::now();
            sm8650::pack_tile_to_nchw_u16(merged_bayer.data(), img_h, img_w, cfa, coord, grid.tile_size,
                                          ks, runner.input_spec().scale, runner.input_spec().offset, in_ptr);
            pack_ms += ms_since(tp0);

            double exec_ms = 0.0;
            if (!runner.execute_slot(0, &exec_ms, &err)) {
                std::fprintf(stderr, "ERR tile %zu: %s\n", i, err.c_str());
                return 1;
            }
            npu_ms += exec_ms;

            auto tu0 = Clock::now();
            if (is_jdd_model) {
                sm8650::unpack_jdd_nchw_u16_and_accumulate(out_ptr, grid, coord, cfa, ks,
                                                           runner.output_spec().scale, runner.output_spec().offset,
                                                           acc, wsum);
            } else {
                sm8650::unpack_nchw_u16_and_accumulate(out_ptr, grid, coord, cfa, ks,
                                                       runner.output_spec().scale, runner.output_spec().offset,
                                                       acc, wsum);
            }
            unpack_ms += ms_since(tu0);
        }
    } else {
        auto tp0 = Clock::now();
        sm8650::pack_tile_to_nchw_u16(merged_bayer.data(), img_h, img_w, cfa, grid.tiles[0], grid.tile_size,
                                      ks, runner.input_spec().scale, runner.input_spec().offset,
                                      runner.input_buffer(0));
        pack_ms += ms_since(tp0);

        std::mutex mtx;
        std::condition_variable cv;
        int job_idx = -1;
        bool job_ready = false;
        bool stop_worker = false;

        std::thread cpu_worker([&]() {
            while (true) {
                int i = -1;
                {
                    std::unique_lock<std::mutex> lk(mtx);
                    cv.wait(lk, [&]() { return job_ready || stop_worker; });
                    if (stop_worker) return;
                    i = job_idx;
                    job_ready = false;
                }
                const int other = (i & 1) ^ 1;
                if (i > 0) {
                    auto tu0 = Clock::now();
                    if (is_jdd_model) {
                        sm8650::unpack_jdd_nchw_u16_and_accumulate(
                            runner.output_buffer(other), grid, grid.tiles[i - 1], cfa, ks,
                            runner.output_spec().scale, runner.output_spec().offset, acc, wsum);
                    } else {
                        sm8650::unpack_nchw_u16_and_accumulate(
                            runner.output_buffer(other), grid, grid.tiles[i - 1], cfa, ks,
                            runner.output_spec().scale, runner.output_spec().offset, acc, wsum);
                    }
                    unpack_ms += ms_since(tu0);
                }
                if (static_cast<size_t>(i + 1) < n_tiles) {
                    auto tpn0 = Clock::now();
                    sm8650::pack_tile_to_nchw_u16(
                        merged_bayer.data(), img_h, img_w, cfa, grid.tiles[i + 1], grid.tile_size,
                        ks, runner.input_spec().scale, runner.input_spec().offset,
                        runner.input_buffer(other));
                    pack_ms += ms_since(tpn0);
                }
                {
                    std::lock_guard<std::mutex> lk(mtx);
                    job_idx = -1;
                }
                cv.notify_one();
            }
        });

        bool failed = false;
        for (size_t i = 0; i < n_tiles; ++i) {
            {
                std::lock_guard<std::mutex> lk(mtx);
                job_idx = static_cast<int>(i);
                job_ready = true;
            }
            cv.notify_one();

            double exec_ms = 0.0;
            bool ok_exec = runner.execute_slot(static_cast<int>(i & 1), &exec_ms, &err);
            npu_ms += exec_ms;

            {
                std::unique_lock<std::mutex> lk(mtx);
                cv.wait(lk, [&]() { return job_idx == -1; });
            }
            if (!ok_exec) {
                std::fprintf(stderr, "ERR tile %zu: %s\n", i, err.c_str());
                failed = true;
                break;
            }
        }
        {
            std::lock_guard<std::mutex> lk(mtx);
            stop_worker = true;
        }
        cv.notify_one();
        cpu_worker.join();
        if (failed) return 1;
        auto tu0 = Clock::now();
        const int last_slot = static_cast<int>((n_tiles - 1) & 1);
        if (is_jdd_model) {
            sm8650::unpack_jdd_nchw_u16_and_accumulate(
                runner.output_buffer(last_slot), grid, grid.tiles[n_tiles - 1], cfa, ks,
                runner.output_spec().scale, runner.output_spec().offset, acc, wsum);
        } else {
            sm8650::unpack_nchw_u16_and_accumulate(
                runner.output_buffer(last_slot), grid, grid.tiles[n_tiles - 1], cfa, ks,
                runner.output_spec().scale, runner.output_spec().offset, acc, wsum);
        }
        unpack_ms += ms_since(tu0);
    }

    auto tb0 = Clock::now();
    float a_sh = a.full_ai ? 1.0f : a.alpha_shadow;
    float a_hi = a.full_ai ? 1.0f : a.alpha_highlight;
    sm8650::SnrBlendConfig snr_cfg;
    if (!a.full_ai && !a.legacy_luma_blend) {
        snr_cfg = sm8650::make_snr_blend_config(prof, iso, neff_map, static_cast<float>(n_eff), 0.0f);
    }
    double write_ms = 0.0;
    double blend_ms = 0.0;
    double stage2_wall_ms = 0.0;
    if (is_jdd_model) {
        std::vector<float> jdd_rgb(static_cast<size_t>(img_h) * img_w * 3);
        sm8650::finalize_and_blend_jdd_rgb(grid, acc, wsum, merged_bayer.data(), cfa,
                                           a_sh, a_hi, a.luma_low, a.luma_high, jdd_rgb.data(),
                                           nullptr, snr_cfg.enabled ? &snr_cfg : nullptr);
        blend_ms = ms_since(tb0);
        stage2_wall_ms = ms_since(t_tile0);
        if (!a.out_ppm.empty()) {
            auto tw0 = Clock::now();
            sm8650::HdrDevelopParams hp;
            hp.width = img_w;
            hp.height = img_h;
            hp.cfa_id = (cfa == "RGGB") ? 1 : ((cfa == "GRBG") ? 2 : ((cfa == "BGGR") ? 3 : 0));
            std::memcpy(hp.as_shot_neutral, a.asn, sizeof(hp.as_shot_neutral));
            std::memcpy(hp.color_matrix1, a.cm1, sizeof(hp.color_matrix1));
            std::memcpy(hp.color_matrix2, a.cm2, sizeof(hp.color_matrix2));
            hp.hdr_headroom_stops = a.hdr_headroom;
            hp.exposure_scale = a.post_raw_boost;
            hp.enable_global_roi_exposure = (a.exp_policy == 0);
            hp.local_shadow_lift = (a.exp_policy == 1) ? 1.0f : 0.0f;
            hp.wb_mode = a.wb_mode;
            hp.scene_bv = a.scene_bv;
            hp.iso = static_cast<float>(iso);
            hp.pre_demosaiced_rgb_01 = jdd_rgb.data();
            std::vector<uint8_t> rgba(static_cast<size_t>(img_w) * img_h * 4);
            std::vector<uint8_t> gm(static_cast<size_t>(img_w / 2) * (img_h / 2));
            sm8650::HdrGainMapMeta gm_meta;
            int ow = 0, oh = 0;
            if (!sm8650::develop_stage3_hncs_hdr(merged_bayer.data(), hp, rgba.data(), ow, oh, gm.data(), gm_meta)) {
                std::fprintf(stderr, "ERR JDD Stage-3 develop failed\n");
                return 1;
            }
            FILE* fp = std::fopen(a.out_ppm.c_str(), "wb");
            if (!fp) {
                std::fprintf(stderr, "ERR open out_ppm: %s\n", a.out_ppm.c_str());
                return 1;
            }
            std::fprintf(fp, "P6\n%d %d\n255\n", ow, oh);
            std::vector<uint8_t> rgb_row(static_cast<size_t>(ow) * 3);
            for (int y = 0; y < oh; ++y) {
                const uint8_t* sr = rgba.data() + static_cast<size_t>(y) * ow * 4;
                for (int x = 0; x < ow; ++x) {
                    rgb_row[x * 3]     = sr[x * 4];
                    rgb_row[x * 3 + 1] = sr[x * 4 + 1];
                    rgb_row[x * 3 + 2] = sr[x * 4 + 2];
                }
                std::fwrite(rgb_row.data(), 1, rgb_row.size(), fp);
            }
            std::fclose(fp);
            write_ms = ms_since(tw0);
        }
    } else {
        std::vector<float> final_bayer(static_cast<size_t>(img_h) * img_w);
        sm8650::finalize_and_blend_bayer(grid, acc, wsum, merged_bayer.data(),
                                         a_sh, a_hi, a.luma_low, a.luma_high, final_bayer.data(),
                                         nullptr, snr_cfg.enabled ? &snr_cfg : nullptr);
        blend_ms = ms_since(tb0);
        stage2_wall_ms = ms_since(t_tile0);
        auto tw0 = Clock::now();
        if (!sm8650::write_bayer_dng_like(ref_dng_path, final_bayer.data(), img_w, img_h, a.out_dng, &err)) {
            std::fprintf(stderr, "ERR write DNG: %s\n", err.c_str());
            return 1;
        }
        write_ms = ms_since(tw0);
    }

    std::printf("[TIMING] mode=%s mem=%s pipe=%s tiles=%zu load_ms=%.2f merge_ms=%.2f align_ms=%.2f wiener_ms=%.2f "
                "qnn_init_ms=%.2f pack_ms=%.2f npu_ms=%.2f unpack_ms=%.2f blend_ms=%.2f "
                "stage2_ms=%.2f write_ms=%.2f n_eff=%.3f alpha=%.2f/%.2f\n",
                a.burst_dir.empty() ? "stage2_dng" : "e2e_burst",
                runner.mem_mode().c_str(),
                a.no_pipeline ? "off" : "2slot",
                grid.tiles.size(),
                load_ms, merge_ms, align_ms, wiener_ms,
                runner.init_ms(), pack_ms, npu_ms, unpack_ms, blend_ms,
                stage2_wall_ms, write_ms, n_eff, a_sh, a_hi);
    return 0;
}

}  // namespace

int main(int argc, char** argv) {
    CliArgs a;
    if (!parse_args(argc, argv, a)) return 1;

    if (!a.bench_tile.empty()) {
        return run_bench_tile(a);
    }

    if (!a.input_dng.empty()) {
        if (a.out_dng.empty() || a.model_path.empty()) {
            std::fprintf(stderr, "--input-dng requires --model and --out\n");
            return 1;
        }
        auto tl0 = Clock::now();
        sm8650::RawImage img;
        std::string err;
        int iso_ov = (a.iso > 0.0) ? static_cast<int>(a.iso) : 0;
        if (!sm8650::load_dng_frame(a.input_dng, img, iso_ov, &err)) {
            std::fprintf(stderr, "ERR load_dng: %s\n", err.c_str());
            return 1;
        }
        double load_ms = ms_since(tl0);
        double iso = (a.iso > 0.0) ? a.iso : static_cast<double>(img.meta.iso);
        return run_stage2_denoise(a, a.input_dng, img.bayer, img.height, img.width,
                                  img.meta.cfa, iso, a.n_eff, load_ms, 0.0, 0.0, 0.0);
    }

    if (!a.burst_dir.empty()) {
        if (a.out_dng.empty()) {
            std::fprintf(stderr, "--burst-dir requires --out\n");
            return 1;
        }
        auto tl0 = Clock::now();
        std::vector<sm8650::RawImage> frames;
        std::string err;
        if (!sm8650::load_burst_dir(a.burst_dir, frames, &err)) {
            std::fprintf(stderr, "ERR load_burst: %s\n", err.c_str());
            return 1;
        }
        double load_ms = ms_since(tl0);
        std::printf("[BURST] loaded %zu frames (%dx%d %s ISO=%d) in %.1f ms\n",
                    frames.size(), frames[0].width, frames[0].height,
                    frames[0].meta.cfa.c_str(), frames[0].meta.iso, load_ms);

        sm8650::HdrPlusConfig hcfg;
        sm8650::MergeTimings mt;
        sm8650::SpatialNeffMap neff_map;
        std::vector<float> merged_bayer;
        float n_eff = 1.0f;

        bool ok = false;
        if (!a.cpu_merge) {
            sm8650::HdrPlusMerger merger;
            std::string dev_name;
            hcfg.enable_cl_profiling = a.cl_profile;
            if (merger.init_opencl(&dev_name, &err, "", a.cl_profile)) {
                std::printf("[OPENCL] device=%s\n", dev_name.c_str());
                ok = merger.merge_opencl(frames, hcfg, merged_bayer, n_eff, mt, &err, &neff_map);
            } else {
                std::fprintf(stderr, "[WARN] OpenCL init failed (%s); falling back to CPU merge\n", err.c_str());
                err.clear();
                ok = sm8650::HdrPlusMerger::merge_cpu(frames, hcfg, merged_bayer, n_eff, mt, &err, &neff_map);
            }
        } else {
            ok = sm8650::HdrPlusMerger::merge_cpu(frames, hcfg, merged_bayer, n_eff, mt, &err, &neff_map);
        }
        if (!ok) {
            std::fprintf(stderr, "ERR HDR+ merge: %s\n", err.c_str());
            return 1;
        }
        std::printf("[HDR+] cl_init=%.2fms alloc=%.2fms upload=%.2fms align=%.2fms wiener=%.2fms download=%.2fms total=%.2fms n_eff=%.3f\n",
                    mt.cl_init_ms, mt.alloc_ms, mt.upload_ms, mt.align_ms, mt.wiener_ms, mt.download_ms, mt.total_ms, n_eff);

        if (!a.save_merged.empty()) {
            if (!sm8650::write_bayer_dng_like(frames[0].meta.path, merged_bayer.data(),
                                              frames[0].width, frames[0].height, a.save_merged, &err)) {
                std::fprintf(stderr, "ERR save_merged: %s\n", err.c_str());
                return 1;
            }
        }

        if (a.no_ai) {
            if (!sm8650::write_bayer_dng_like(frames[0].meta.path, merged_bayer.data(),
                                              frames[0].width, frames[0].height, a.out_dng, &err)) {
                std::fprintf(stderr, "ERR write DNG: %s\n", err.c_str());
                return 1;
            }
            return 0;
        }
        if (a.model_path.empty()) {
            std::fprintf(stderr, "--model is required unless --no-ai is set\n");
            return 1;
        }
        double iso = (a.iso > 0.0) ? a.iso : static_cast<double>(frames[0].meta.iso);
        double ne = (a.n_eff > 1.0) ? a.n_eff : static_cast<double>(n_eff);
        return run_stage2_denoise(a, frames[0].meta.path, merged_bayer,
                                  frames[0].height, frames[0].width, frames[0].meta.cfa,
                                  iso, ne, load_ms, mt.total_ms, mt.align_ms, mt.wiener_ms,
                                  neff_map.valid() ? &neff_map : nullptr);
    }

    if (!a.develop_dng.empty()) {
        sm8650::RawImage img;
        std::string err;
        if (!sm8650::load_dng_frame(a.develop_dng, img, static_cast<int>(a.iso), &err)) {
            std::fprintf(stderr, "ERR load_dng: %s\n", err.c_str());
            return 1;
        }
        sm8650::HdrDevelopParams hp;
        hp.width = img.width;
        hp.height = img.height;
        hp.cfa_id = (img.meta.cfa == "RGGB") ? 1 : ((img.meta.cfa == "GRBG") ? 2 : ((img.meta.cfa == "BGGR") ? 3 : 0));
        std::memcpy(hp.as_shot_neutral, a.asn, sizeof(hp.as_shot_neutral));
        std::memcpy(hp.color_matrix1, a.cm1, sizeof(hp.color_matrix1));
        std::memcpy(hp.color_matrix2, a.cm2, sizeof(hp.color_matrix2));
        hp.hdr_headroom_stops = a.hdr_headroom;
        hp.iso = static_cast<float>((a.iso > 0.0) ? a.iso : img.meta.iso);
        hp.scene_bv = a.scene_bv;
        hp.roi_type = a.roi_type;
        std::memcpy(hp.roi_rect, a.roi_rect, sizeof(hp.roi_rect));
        hp.wb_mode = a.wb_mode;
        if (a.exp_policy == 1) {
            hp.exposure_scale = std::min(4.0f, std::max(1.0f, a.post_raw_boost * 1.18f));
            hp.local_shadow_lift = (a.hdr_headroom > 0.01f) ? 1.0f : 0.45f;
            hp.enable_global_roi_exposure = false;
            hp.sat_boost_scale = (a.sat_scale >= 0.0f) ? a.sat_scale : 1.0f;
        } else {
            hp.exposure_scale = std::min(8.0f, std::max(0.5f, a.post_raw_boost));
            hp.local_shadow_lift = 0.0f;
            hp.enable_global_roi_exposure = true;
            hp.sat_boost_scale = (a.sat_scale >= 0.0f) ? a.sat_scale : 0.25f;
        }

        std::vector<uint8_t> rgba(static_cast<size_t>(img.width) * img.height * 4);
        std::vector<uint8_t> gm(static_cast<size_t>(img.width / 2) * (img.height / 2));
        int ow = 0, oh = 0;
        sm8650::HdrGainMapMeta gmm;
        auto t0 = Clock::now();
        if (!sm8650::develop_stage3_hncs_hdr(img.bayer.data(), hp, rgba.data(), ow, oh,
                                             (a.hdr_headroom > 0.01f) ? gm.data() : nullptr, gmm)) {
            std::fprintf(stderr, "ERR develop_stage3_hncs_hdr failed\n");
            return 1;
        }
        double s3_ms = ms_since(t0);

        // Compute sRGB luminance percentiles (P2, P50, P99) & mean R/G/B for objective A/B report
        const size_t n_px = static_cast<size_t>(ow) * oh;
        std::vector<uint8_t> lum_sub;
        lum_sub.reserve(n_px / 16 + 1);
        double sum_r = 0.0, sum_g = 0.0, sum_b = 0.0;
        size_t clipped = 0;
        for (size_t i = 0; i < n_px; ++i) {
            uint8_t r = rgba[i * 4 + 0];
            uint8_t g = rgba[i * 4 + 1];
            uint8_t b = rgba[i * 4 + 2];
            sum_r += r; sum_g += g; sum_b += b;
            if (r >= 254 && g >= 254 && b >= 254) clipped++;
            if ((i & 15) == 0) {
                uint8_t y = static_cast<uint8_t>(std::min(255.0, 0.229 * r + 0.692 * g + 0.079 * b));
                lum_sub.push_back(y);
            }
        }
        std::sort(lum_sub.begin(), lum_sub.end());
        uint8_t p2 = lum_sub[static_cast<size_t>(lum_sub.size() * 0.02)];
        uint8_t p50 = lum_sub[static_cast<size_t>(lum_sub.size() * 0.50)];
        uint8_t p99 = lum_sub[static_cast<size_t>(lum_sub.size() * 0.99)];

        std::printf("[DEVELOP_AB] policy=%d wb_mode=%d roi=%d bv=%.2f iso=%.0f l_roi=%.4f dEV=%+.3f "
                    "cct=%.0f->%.0fK duv=%+.4f s3_ms=%.1f mean_rgb=(%.1f,%.1f,%.1f) "
                    "p2=%u p50=%u p99=%u clip=%.2f%% hdr_rmax=%.2f\n",
                    a.exp_policy, a.wb_mode, a.roi_type, a.scene_bv, hp.iso,
                    gmm.metered_roi_luma, gmm.applied_global_ev,
                    gmm.awb_cct_k, gmm.final_cct_k, gmm.awb_duv, s3_ms,
                    sum_r / n_px, sum_g / n_px, sum_b / n_px,
                    p2, p50, p99, 100.0 * static_cast<double>(clipped) / n_px, gmm.ratio_max);

        if (!a.out_ppm.empty()) {
            FILE* fp = std::fopen(a.out_ppm.c_str(), "wb");
            if (!fp) {
                std::fprintf(stderr, "ERR open out_ppm: %s\n", a.out_ppm.c_str());
                return 1;
            }
            std::fprintf(fp, "P6\n%d %d\n255\n", ow, oh);
            std::vector<uint8_t> rgb(n_px * 3);
            for (size_t i = 0; i < n_px; ++i) {
                rgb[i * 3 + 0] = rgba[i * 4 + 0];
                rgb[i * 3 + 1] = rgba[i * 4 + 1];
                rgb[i * 3 + 2] = rgba[i * 4 + 2];
            }
            std::fwrite(rgb.data(), 1, rgb.size(), fp);
            std::fclose(fp);
        }
        return 0;
    }

    print_usage();
    return 1;
}
