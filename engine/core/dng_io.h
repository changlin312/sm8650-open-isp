#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace sm8650 {

struct RawFrameMeta {
    std::string path;
    int width = 0;
    int height = 0;
    std::string cfa = "GBRG";
    float black_level[4] = {64.0f, 64.0f, 64.0f, 64.0f};
    float white_level = 1023.0f;
    float noise_profile[6] = {1e-4f, 1e-6f, 1e-4f, 1e-6f, 1e-4f, 1e-6f};
    int iso = 100;
    int64_t exposure_ns = 0;
};

struct RawImage {
    int width = 0;
    int height = 0;
    std::vector<float> bayer;  // linear [0, 1], row-major H * W
    RawFrameMeta meta;
};

// Load uncompressed 16-bit Bayer DNG and normalize to linear [0, 1].
// Exact C++ port of research/src/raw_io.py::load_dng_frame.
bool load_dng_frame(const std::string& path,
                    RawImage& out,
                    int iso_override = 0,
                    std::string* err = nullptr);

// Load sorted frame_*.dng files from a burst directory; reads burst_meta.json if present.
bool load_burst_dir(const std::string& burst_dir,
                    std::vector<RawImage>& frames,
                    std::string* err = nullptr);

// Clone uncompressed 16-bit DNG metadata from ref_dng_path, write linear [0, 1] bayer as u16 [0, 65535],
// and patch BlackLevel -> 0 / WhiteLevel -> 65535 in both IFD0 and Raw SubIFD.
bool write_bayer_dng_like(const std::string& ref_dng_path,
                          const float* bayer_01,
                          int width,
                          int height,
                          const std::string& out_dng_path,
                          std::string* err = nullptr);

// In-memory variant: clone uncompressed 16-bit DNG template bytes (e.g. from Android DngCreator),
// write pre-quantized linear [0, 65535] u16 bayer pixels into raw strips, and patch
// BlackLevel -> 0 / WhiteLevel -> 65535 in both IFD0 and Raw SubIFD.
bool write_bayer_dng_like_mem(const uint8_t* template_dng_bytes,
                              size_t template_size,
                              const uint16_t* bayer_u16,
                              int width,
                              int height,
                              std::vector<uint8_t>& out_dng_bytes,
                              std::string* err = nullptr);

// Pack (H, W) Bayer into canonical planar 4-ch (4, H/2, W/2) order [R, Gr, Gb, B].
void pack_bayer_4ch_planar(const float* bayer,
                           int width,
                           int height,
                           const std::string& cfa,
                           float* out_4ch);

// Unpack canonical planar 4-ch (4, H/2, W/2) [R, Gr, Gb, B] back to (H, W) Bayer.
void unpack_bayer_4ch_planar(const float* in_4ch,
                             int width,
                             int height,
                             const std::string& cfa,
                             float* out_bayer);

// Load raw binary file into byte vector.
bool read_file_bytes(const std::string& path, std::vector<uint8_t>& out, std::string* err = nullptr);

// Write byte buffer to file (creates parent directories if possible).
bool write_file_bytes(const std::string& path, const void* data, size_t size, std::string* err = nullptr);

}  // namespace sm8650
