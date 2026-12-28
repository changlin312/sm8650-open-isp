#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace sm8650 {

struct UhdrJpegExifMeta {
    std::string make;
    std::string model;
    std::string software = "SM8650 OpenISP";
    std::string date_time;     // "YYYY:MM:DD HH:MM:SS"
    int iso = 100;
    int64_t exposure_ns = 0;   // nanoseconds
    float focal_length_mm = 0.0f;
    float f_number = 0.0f;
    int focal_length_35mm = 0;
    std::string lens_model;
};

struct UhdrJpegEncodeParams {
    int width = 0;
    int height = 0;
    // Fast path: planar BT.601 full-range YUV420 (Y: w*h, U: (w/2)*(h/2), V: (w/2)*(h/2))
    const uint8_t* y_plane = nullptr;
    const uint8_t* u_plane = nullptr;
    const uint8_t* v_plane = nullptr;
    // Fallback path: interleaved RGBA8 (w*h*4)
    const uint8_t* rgba8 = nullptr;

    int quality = 92;          // Primary JPEG quality [70..100]
    // Optional GainMap (grayscale R8, 1/4 or 1/2 scale)
    const uint8_t* gainmap_r8 = nullptr;
    int gainmap_w = 0;
    int gainmap_h = 0;
    int gainmap_quality = 85;
    float gm_ratio_min = 1.0f;
    float gm_ratio_max = 1.0f;
    float gm_gamma = 1.0f;
    float gm_offset_sdr = 1.0f / 64.0f;
    float gm_offset_hdr = 1.0f / 64.0f;

    UhdrJpegExifMeta exif;
};

// Returns true if compiled with native libjpeg-turbo + libultrahdr support.
bool uhdr_native_encoder_available();

// Encode Primary JPEG (+ optional 1/4-res GainMap ISO 21496-1 Ultra HDR + Display P3 ICC + APP1 EXIF)
// using parallel 2-thread libjpeg-turbo NEON SIMD + libultrahdr bitstream muxing.
bool encode_uhdr_or_sdr_jpeg(const UhdrJpegEncodeParams& params,
                             std::vector<uint8_t>& out_jpeg,
                             std::string* err = nullptr);

// Fast center-cropped square RGBA8 thumbnail generator directly from YUV420 or RGBA8 (<0.5 ms).
void generate_square_thumbnail_rgba(int src_w,
                                    int src_h,
                                    const uint8_t* y_plane,
                                    const uint8_t* u_plane,
                                    const uint8_t* v_plane,
                                    const uint8_t* rgba8,
                                    int thumb_size,
                                    uint8_t* out_thumb_rgba);

}  // namespace sm8650
