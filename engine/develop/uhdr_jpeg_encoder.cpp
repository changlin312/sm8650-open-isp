#include "uhdr_jpeg_encoder.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <thread>

#ifdef ENABLE_UHDR
#include <turbojpeg.h>
#include <ultrahdr_api.h>
#endif

namespace sm8650 {

namespace {

inline uint8_t clamp_u8(int v) {
    return static_cast<uint8_t>(v < 0 ? 0 : (v > 255 ? 255 : v));
}

inline void put_u16_le(std::vector<uint8_t>& b, uint16_t v) {
    b.push_back(static_cast<uint8_t>(v & 0xFF));
    b.push_back(static_cast<uint8_t>((v >> 8) & 0xFF));
}

inline void put_u32_le(std::vector<uint8_t>& b, uint32_t v) {
    b.push_back(static_cast<uint8_t>(v & 0xFF));
    b.push_back(static_cast<uint8_t>((v >> 8) & 0xFF));
    b.push_back(static_cast<uint8_t>((v >> 16) & 0xFF));
    b.push_back(static_cast<uint8_t>((v >> 24) & 0xFF));
}

inline void patch_u32_le(std::vector<uint8_t>& b, size_t pos, uint32_t v) {
    b[pos + 0] = static_cast<uint8_t>(v & 0xFF);
    b[pos + 1] = static_cast<uint8_t>((v >> 8) & 0xFF);
    b[pos + 2] = static_cast<uint8_t>((v >> 16) & 0xFF);
    b[pos + 3] = static_cast<uint8_t>((v >> 24) & 0xFF);
}

// Builds APP1 EXIF payload starting with "Exif\0\0" + valid Little-Endian TIFF IFD0 + ExifIFD.
std::vector<uint8_t> build_exif_app1_payload(const UhdrJpegExifMeta& meta) {
    struct Entry {
        uint16_t tag;
        uint16_t type;   // 2=ASCII, 3=SHORT, 4=LONG, 5=RATIONAL, 7=UNDEFINED
        uint32_t count;
        std::vector<uint8_t> data; // raw bytes (<=4 inline, >4 offset)
    };

    auto make_ascii = [](uint16_t tag, const std::string& s) -> Entry {
        Entry e{tag, 2, static_cast<uint32_t>(s.size() + 1), {}};
        e.data.assign(s.begin(), s.end());
        e.data.push_back(0);
        return e;
    };
    auto make_short = [](uint16_t tag, uint16_t val) -> Entry {
        Entry e{tag, 3, 1, {}};
        put_u16_le(e.data, val);
        return e;
    };
    auto make_long = [](uint16_t tag, uint32_t val) -> Entry {
        Entry e{tag, 4, 1, {}};
        put_u32_le(e.data, val);
        return e;
    };
    auto make_rational = [](uint16_t tag, uint32_t num, uint32_t den) -> Entry {
        Entry e{tag, 5, 1, {}};
        put_u32_le(e.data, num);
        put_u32_le(e.data, den);
        return e;
    };

    std::vector<Entry> ifd0;
    if (!meta.make.empty()) ifd0.push_back(make_ascii(0x010F, meta.make));
    if (!meta.model.empty()) ifd0.push_back(make_ascii(0x0110, meta.model));
    ifd0.push_back(make_short(0x0112, 1)); // Orientation = Normal (already rotated in pixel domain)
    if (!meta.software.empty()) ifd0.push_back(make_ascii(0x0131, meta.software));
    if (!meta.date_time.empty()) ifd0.push_back(make_ascii(0x0132, meta.date_time));
    ifd0.push_back(make_long(0x8769, 0)); // ExifIFDPointer placeholder (patched below)

    std::vector<Entry> exif_ifd;
    if (meta.exposure_ns > 0) {
        if (meta.exposure_ns < 500000000LL) {
            uint32_t den = static_cast<uint32_t>(
                std::max<long long>(1LL, std::llround(1e9 / static_cast<double>(meta.exposure_ns))));
            exif_ifd.push_back(make_rational(0x829A, 1u, den));
        } else {
            uint32_t num = static_cast<uint32_t>(std::max<int64_t>(1, meta.exposure_ns / 1000LL));
            exif_ifd.push_back(make_rational(0x829A, num, 1000000u));
        }
    }
    if (meta.f_number > 0.1f) {
        uint32_t num = static_cast<uint32_t>(std::llround(meta.f_number * 100.0));
        exif_ifd.push_back(make_rational(0x829D, num, 100u));
    }
    if (meta.iso > 0) {
        uint16_t iso16 = static_cast<uint16_t>(std::min(65535, std::max(1, meta.iso)));
        exif_ifd.push_back(make_short(0x8827, iso16));
    }
    {
        Entry ver{0x9000, 7, 4, {'0', '2', '3', '2'}}; // ExifVersion 0232
        exif_ifd.push_back(ver);
    }
    if (!meta.date_time.empty()) {
        exif_ifd.push_back(make_ascii(0x9003, meta.date_time)); // DateTimeOriginal
        exif_ifd.push_back(make_ascii(0x9004, meta.date_time)); // DateTimeDigitized
    }
    if (meta.focal_length_mm > 0.1f) {
        uint32_t num = static_cast<uint32_t>(std::llround(meta.focal_length_mm * 100.0));
        exif_ifd.push_back(make_rational(0x920A, num, 100u));
    }
    exif_ifd.push_back(make_short(0xA001, 0xFFFF)); // ColorSpace = Uncalibrated (Display P3 ICC)
    if (meta.focal_length_35mm > 0) {
        uint16_t fl35 = static_cast<uint16_t>(std::min(65535, meta.focal_length_35mm));
        exif_ifd.push_back(make_short(0xA405, fl35)); // FocalLengthIn35mmFilm
    }
    if (!meta.lens_model.empty()) {
        exif_ifd.push_back(make_ascii(0xA434, meta.lens_model)); // LensModel
    }

    auto sort_by_tag = [](std::vector<Entry>& v) {
        std::sort(v.begin(), v.end(), [](const Entry& a, const Entry& b) { return a.tag < b.tag; });
    };
    sort_by_tag(ifd0);
    sort_by_tag(exif_ifd);

    std::vector<uint8_t> tiff;
    tiff.reserve(512);
    // TIFF Header (8 bytes)
    tiff.push_back('I'); tiff.push_back('I');
    put_u16_le(tiff, 42);
    put_u32_le(tiff, 8); // IFD0 offset

    auto write_ifd = [&](const std::vector<Entry>& entries, size_t* exif_ptr_val_pos) {
        put_u16_le(tiff, static_cast<uint16_t>(entries.size()));
        std::vector<std::pair<size_t, size_t>> patch_list;
        for (size_t i = 0; i < entries.size(); ++i) {
            const auto& e = entries[i];
            put_u16_le(tiff, e.tag);
            put_u16_le(tiff, e.type);
            put_u32_le(tiff, e.count);
            const size_t val_pos = tiff.size();
            if (e.tag == 0x8769 && exif_ptr_val_pos) {
                *exif_ptr_val_pos = val_pos;
            }
            if (e.data.size() <= 4) {
                for (size_t k = 0; k < 4; ++k) {
                    tiff.push_back(k < e.data.size() ? e.data[k] : 0);
                }
            } else {
                put_u32_le(tiff, 0);
                patch_list.push_back({i, val_pos});
            }
        }
        put_u32_le(tiff, 0); // Next IFD = 0
        for (const auto& p : patch_list) {
            if (tiff.size() & 1) tiff.push_back(0);
            patch_u32_le(tiff, p.second, static_cast<uint32_t>(tiff.size()));
            const auto& d = entries[p.first].data;
            tiff.insert(tiff.end(), d.begin(), d.end());
        }
    };

    size_t exif_ptr_pos = 0;
    write_ifd(ifd0, &exif_ptr_pos);
    if (tiff.size() & 1) tiff.push_back(0);
    const uint32_t exif_ifd_off = static_cast<uint32_t>(tiff.size());
    patch_u32_le(tiff, exif_ptr_pos, exif_ifd_off);
    write_ifd(exif_ifd, nullptr);

    std::vector<uint8_t> payload;
    payload.reserve(6 + tiff.size());
    const uint8_t hdr[6] = {'E', 'x', 'i', 'f', 0, 0};
    payload.insert(payload.end(), hdr, hdr + 6);
    payload.insert(payload.end(), tiff.begin(), tiff.end());
    return payload;
}

// Insert an APP1 EXIF segment right after SOI (FF D8) of a JPEG bitstream.
std::vector<uint8_t> inject_exif_after_soi(const uint8_t* jpg, size_t jpg_sz,
                                           const std::vector<uint8_t>& exif_payload) {
    if (!jpg || jpg_sz < 2 || jpg[0] != 0xFF || jpg[1] != 0xD8 || exif_payload.empty() ||
        exif_payload.size() + 2 > 0xFFFF) {
        return jpg && jpg_sz > 0 ? std::vector<uint8_t>(jpg, jpg + jpg_sz) : std::vector<uint8_t>{};
    }
    const size_t seg_len = exif_payload.size() + 2;
    std::vector<uint8_t> out;
    out.reserve(jpg_sz + 2 + seg_len);
    out.push_back(0xFF);
    out.push_back(0xD8);
    out.push_back(0xFF);
    out.push_back(0xE1);
    out.push_back(static_cast<uint8_t>((seg_len >> 8) & 0xFF));
    out.push_back(static_cast<uint8_t>(seg_len & 0xFF));
    out.insert(out.end(), exif_payload.begin(), exif_payload.end());
    out.insert(out.end(), jpg + 2, jpg + jpg_sz);
    return out;
}

}  // namespace

bool uhdr_native_encoder_available() {
#ifdef ENABLE_UHDR
    return true;
#else
    return false;
#endif
}

bool encode_uhdr_or_sdr_jpeg(const UhdrJpegEncodeParams& p,
                             std::vector<uint8_t>& out_jpeg,
                             std::string* err) {
#ifndef ENABLE_UHDR
    (void)p;
    (void)out_jpeg;
    if (err) *err = "Native libultrahdr/libjpeg-turbo encoder not enabled in this build";
    return false;
#else
    if (p.width <= 0 || p.height <= 0 || (p.width & 1) != 0 || (p.height & 1) != 0) {
        if (err) *err = "encode_uhdr_or_sdr_jpeg: invalid dimensions";
        return false;
    }
    const bool use_yuv = (p.y_plane != nullptr && p.u_plane != nullptr && p.v_plane != nullptr);
    if (!use_yuv && !p.rgba8) {
        if (err) *err = "encode_uhdr_or_sdr_jpeg: null pixel source";
        return false;
    }
    const int q_main = std::max(70, std::min(100, p.quality));
    const int q_gm = std::max(60, std::min(98, p.gainmap_quality));
    const bool has_gm = (p.gainmap_r8 != nullptr && p.gainmap_w > 0 && p.gainmap_h > 0 &&
                         p.gm_ratio_max > 1.01f);

    // Parallel 2-thread libjpeg-turbo NEON SIMD encode:
    //   Thread 1: Primary JPEG (directly from GPU YUV420 planes -> zero RGB->YUV & zero downsample)
    //   Thread 2: 1/4-res Grayscale GainMap JPEG (~5 ms, completely hidden behind Primary JPEG)
    unsigned char* gm_buf = nullptr;
    size_t gm_sz = 0;
    std::string gm_err;
    std::thread gm_thread;
    if (has_gm) {
        gm_thread = std::thread([&]() {
            tjhandle tj = tj3Init(TJINIT_COMPRESS);
            if (!tj) {
                gm_err = "tj3Init(gm) failed";
                return;
            }
            tj3Set(tj, TJPARAM_QUALITY, q_gm);
            tj3Set(tj, TJPARAM_SUBSAMP, TJSAMP_GRAY);
            if (tj3Compress8(tj, p.gainmap_r8, p.gainmap_w, p.gainmap_w, p.gainmap_h,
                             TJPF_GRAY, &gm_buf, &gm_sz) != 0) {
                const char* s = tj3GetErrorStr(tj);
                gm_err = s ? s : "tj3Compress8(gm) failed";
            }
            tj3Destroy(tj);
        });
    }

    unsigned char* base_buf = nullptr;
    size_t base_sz = 0;
    std::string base_err;
    {
        tjhandle tj = tj3Init(TJINIT_COMPRESS);
        if (!tj) {
            base_err = "tj3Init(base) failed";
        } else {
            tj3Set(tj, TJPARAM_QUALITY, q_main);
            tj3Set(tj, TJPARAM_SUBSAMP, TJSAMP_420);
            int rc = -1;
            if (use_yuv) {
                const unsigned char* planes[3] = {p.y_plane, p.u_plane, p.v_plane};
                const int strides[3] = {p.width, p.width / 2, p.width / 2};
                rc = tj3CompressFromYUVPlanes8(tj, planes, p.width, strides, p.height,
                                               &base_buf, &base_sz);
            } else {
                rc = tj3Compress8(tj, p.rgba8, p.width, p.width * 4, p.height,
                                  TJPF_RGBA, &base_buf, &base_sz);
            }
            if (rc != 0) {
                const char* s = tj3GetErrorStr(tj);
                base_err = s ? s : "tj3Compress(base) failed";
            }
            tj3Destroy(tj);
        }
    }

    if (gm_thread.joinable()) gm_thread.join();

    if (!base_err.empty() || !base_buf || base_sz < 4) {
        if (base_buf) tj3Free(base_buf);
        if (gm_buf) tj3Free(gm_buf);
        if (err) *err = base_err.empty() ? "Primary JPEG encode failed" : base_err;
        return false;
    }

    // Inject APP1 EXIF into base JPEG right after SOI.
    // libultrahdr's appendGainMap() automatically extracts APP1 EXIF from base_img and re-emits it
    // with exact APP2 MPF + Display P3 ICC + ISO 21496-1 + XMP!
    const std::vector<uint8_t> exif_payload = build_exif_app1_payload(p.exif);
    std::vector<uint8_t> base_with_exif = inject_exif_after_soi(base_buf, base_sz, exif_payload);
    tj3Free(base_buf);
    base_buf = nullptr;

    if (!has_gm || !gm_err.empty() || !gm_buf || gm_sz < 4) {
        if (gm_buf) tj3Free(gm_buf);
        out_jpeg = std::move(base_with_exif);
        return true;
    }

    uhdr_codec_private_t* enc = uhdr_create_encoder();
    if (!enc) {
        tj3Free(gm_buf);
        if (err) *err = "uhdr_create_encoder failed";
        return false;
    }

    uhdr_compressed_image_t base_img = {};
    base_img.data = base_with_exif.data();
    base_img.data_sz = base_with_exif.size();
    base_img.capacity = base_with_exif.size();
    base_img.cg = UHDR_CG_DISPLAY_P3;
    base_img.ct = UHDR_CT_SRGB;
    base_img.range = UHDR_CR_FULL_RANGE;

    uhdr_compressed_image_t gm_img = {};
    gm_img.data = gm_buf;
    gm_img.data_sz = gm_sz;
    gm_img.capacity = gm_sz;
    gm_img.cg = UHDR_CG_UNSPECIFIED;
    gm_img.ct = UHDR_CT_UNSPECIFIED;
    gm_img.range = UHDR_CR_FULL_RANGE;

    uhdr_gainmap_metadata_t gm_meta = {};
    for (int c = 0; c < 3; ++c) {
        gm_meta.min_content_boost[c] = p.gm_ratio_min;
        gm_meta.max_content_boost[c] = p.gm_ratio_max;
        gm_meta.gamma[c] = p.gm_gamma;
        gm_meta.offset_sdr[c] = p.gm_offset_sdr;
        gm_meta.offset_hdr[c] = p.gm_offset_hdr;
    }
    gm_meta.hdr_capacity_min = 1.0f;
    gm_meta.hdr_capacity_max = p.gm_ratio_max;
    gm_meta.use_base_cg = 1;

    uhdr_error_info_t st = uhdr_enc_set_compressed_image(enc, &base_img, UHDR_BASE_IMG);
    if (st.error_code == UHDR_CODEC_OK) {
        st = uhdr_enc_set_gainmap_image(enc, &gm_img, &gm_meta);
    }
    if (st.error_code == UHDR_CODEC_OK) {
        st = uhdr_encode(enc);
    }

    bool ok = false;
    if (st.error_code == UHDR_CODEC_OK) {
        uhdr_compressed_image_t* stream = uhdr_get_encoded_stream(enc);
        if (stream && stream->data && stream->data_sz > 0) {
            const auto* bytes = static_cast<const uint8_t*>(stream->data);
            out_jpeg.assign(bytes, bytes + stream->data_sz);
            ok = true;
        } else {
            if (err) *err = "uhdr_get_encoded_stream returned empty";
        }
    } else {
        if (err) *err = st.has_detail ? std::string(st.detail) : "uhdr_encode failed";
    }

    uhdr_release_encoder(enc);
    tj3Free(gm_buf);
    return ok;
#endif
}

void generate_square_thumbnail_rgba(int src_w,
                                    int src_h,
                                    const uint8_t* y_plane,
                                    const uint8_t* u_plane,
                                    const uint8_t* v_plane,
                                    const uint8_t* rgba8,
                                    int thumb_size,
                                    uint8_t* out_thumb_rgba) {
    if (!out_thumb_rgba || thumb_size <= 0 || src_w <= 0 || src_h <= 0) return;
    const int side = std::min(src_w, src_h);
    const int x0 = (src_w - side) / 2;
    const int y0 = (src_h - side) / 2;
    const bool use_yuv = (y_plane != nullptr && u_plane != nullptr && v_plane != nullptr);
    const int cw = src_w >> 1;

    for (int ty = 0; ty < thumb_size; ++ty) {
        const int sy = std::min(src_h - 1, y0 + (ty * side + side / 2) / thumb_size);
        for (int tx = 0; tx < thumb_size; ++tx) {
            const int sx = std::min(src_w - 1, x0 + (tx * side + side / 2) / thumb_size);
            uint8_t* dst = out_thumb_rgba + (static_cast<size_t>(ty) * thumb_size + tx) * 4;
            if (use_yuv) {
                const float yv = static_cast<float>(y_plane[static_cast<size_t>(sy) * src_w + sx]);
                const size_t cidx = static_cast<size_t>(sy >> 1) * cw + (sx >> 1);
                const float uv = static_cast<float>(u_plane[cidx]) - 128.0f;
                const float vv = static_cast<float>(v_plane[cidx]) - 128.0f;
                dst[0] = clamp_u8(static_cast<int>(std::lrintf(yv + 1.402f * vv)));
                dst[1] = clamp_u8(static_cast<int>(std::lrintf(yv - 0.344136f * uv - 0.714136f * vv)));
                dst[2] = clamp_u8(static_cast<int>(std::lrintf(yv + 1.772f * uv)));
                dst[3] = 255;
            } else if (rgba8) {
                const uint8_t* s = rgba8 + (static_cast<size_t>(sy) * src_w + sx) * 4;
                dst[0] = s[0]; dst[1] = s[1]; dst[2] = s[2]; dst[3] = 255;
            }
        }
    }
}

}  // namespace sm8650
