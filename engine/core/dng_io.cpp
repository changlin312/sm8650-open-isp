#include "dng_io.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dirent.h>
#include <fstream>
#include <map>
#include <sys/stat.h>
#include <thread>

#ifdef _WIN32
#include <direct.h>
#endif

namespace sm8650 {

namespace {

inline uint16_t read_u16(const uint8_t* p, bool le) {
    if (le) return static_cast<uint16_t>(p[0]) | (static_cast<uint16_t>(p[1]) << 8);
    return (static_cast<uint16_t>(p[0]) << 8) | static_cast<uint16_t>(p[1]);
}

inline uint32_t read_u32(const uint8_t* p, bool le) {
    if (le) {
        return static_cast<uint32_t>(p[0]) | (static_cast<uint32_t>(p[1]) << 8) |
               (static_cast<uint32_t>(p[2]) << 16) | (static_cast<uint32_t>(p[3]) << 24);
    }
    return (static_cast<uint32_t>(p[0]) << 24) | (static_cast<uint32_t>(p[1]) << 16) |
           (static_cast<uint32_t>(p[2]) << 8) | static_cast<uint32_t>(p[3]);
}

inline int32_t read_i32(const uint8_t* p, bool le) {
    uint32_t u = read_u32(p, le);
    int32_t s = 0;
    std::memcpy(&s, &u, sizeof(s));
    return s;
}

inline void write_u16(uint8_t* p, uint16_t v, bool le) {
    if (le) {
        p[0] = static_cast<uint8_t>(v & 0xFF);
        p[1] = static_cast<uint8_t>((v >> 8) & 0xFF);
    } else {
        p[0] = static_cast<uint8_t>((v >> 8) & 0xFF);
        p[1] = static_cast<uint8_t>(v & 0xFF);
    }
}

inline void write_u32(uint8_t* p, uint32_t v, bool le) {
    if (le) {
        p[0] = static_cast<uint8_t>(v & 0xFF);
        p[1] = static_cast<uint8_t>((v >> 8) & 0xFF);
        p[2] = static_cast<uint8_t>((v >> 16) & 0xFF);
        p[3] = static_cast<uint8_t>((v >> 24) & 0xFF);
    } else {
        p[0] = static_cast<uint8_t>((v >> 24) & 0xFF);
        p[1] = static_cast<uint8_t>((v >> 16) & 0xFF);
        p[2] = static_cast<uint8_t>((v >> 8) & 0xFF);
        p[3] = static_cast<uint8_t>(v & 0xFF);
    }
}

size_t tiff_type_size(uint16_t ftype) {
    switch (ftype) {
        case 1: case 2: case 6: case 7: return 1;
        case 3: case 8: return 2;
        case 4: case 9: case 11: return 4;
        case 5: case 10: case 12: return 8;
        default: return 0;
    }
}

struct IfdEntry {
    uint16_t tag = 0;
    uint16_t ftype = 0;
    uint32_t count = 0;
    size_t entry_pos = 0;
};

std::vector<IfdEntry> parse_ifd_entries(const std::vector<uint8_t>& buf, bool le, size_t ifd_off) {
    std::vector<IfdEntry> entries;
    if (ifd_off + 2 > buf.size()) return entries;
    uint16_t n = read_u16(buf.data() + ifd_off, le);
    size_t pos = ifd_off + 2;
    entries.reserve(n);
    for (uint16_t i = 0; i < n && pos + 12 <= buf.size(); ++i, pos += 12) {
        IfdEntry e;
        e.tag = read_u16(buf.data() + pos, le);
        e.ftype = read_u16(buf.data() + pos + 2, le);
        e.count = read_u32(buf.data() + pos + 4, le);
        e.entry_pos = pos;
        entries.push_back(e);
    }
    return entries;
}

const uint8_t* entry_data_ptr(const std::vector<uint8_t>& buf, bool le, const IfdEntry& e, size_t& out_bytes) {
    size_t sz = tiff_type_size(e.ftype);
    if (sz == 0 || e.count == 0 || static_cast<size_t>(e.count) > (SIZE_MAX / sz)) {
        out_bytes = 0;
        return nullptr;
    }
    out_bytes = sz * static_cast<size_t>(e.count);
    if (out_bytes <= 4) {
        if (e.entry_pos + 8 > buf.size() || out_bytes > buf.size() - (e.entry_pos + 8)) return nullptr;
        return buf.data() + e.entry_pos + 8;
    }
    if (e.entry_pos + 12 > buf.size()) return nullptr;
    size_t off = static_cast<size_t>(read_u32(buf.data() + e.entry_pos + 8, le));
    if (off > buf.size() || out_bytes > buf.size() - off) return nullptr;
    return buf.data() + off;
}

std::vector<double> read_entry_as_doubles(const std::vector<uint8_t>& buf, bool le, const IfdEntry& e) {
    std::vector<double> out;
    size_t total = 0;
    const uint8_t* p = entry_data_ptr(buf, le, e, total);
    if (!p) return out;
    out.reserve(e.count);
    for (uint32_t i = 0; i < e.count; ++i) {
        switch (e.ftype) {
            case 1: out.push_back(static_cast<double>(p[i])); break;
            case 3: out.push_back(static_cast<double>(read_u16(p + i * 2, le))); break;
            case 4: out.push_back(static_cast<double>(read_u32(p + i * 4, le))); break;
            case 5: {
                uint32_t num = read_u32(p + i * 8, le);
                uint32_t den = read_u32(p + i * 8 + 4, le);
                out.push_back(den ? static_cast<double>(num) / static_cast<double>(den) : 0.0);
                break;
            }
            case 10: {
                int32_t num = read_i32(p + i * 8, le);
                int32_t den = read_i32(p + i * 8 + 4, le);
                out.push_back(den ? static_cast<double>(num) / static_cast<double>(den) : 0.0);
                break;
            }
            case 11: {
                uint32_t u = read_u32(p + i * 4, le);
                float f = 0.0f;
                std::memcpy(&f, &u, sizeof(f));
                out.push_back(static_cast<double>(f));
                break;
            }
            case 12: {
                uint64_t u = 0;
                for (int b = 0; b < 8; ++b) {
                    u |= static_cast<uint64_t>(p[i * 8 + (le ? b : 7 - b)]) << (b * 8);
                }
                double d = 0.0;
                std::memcpy(&d, &u, sizeof(d));
                out.push_back(d);
                break;
            }
            default: break;
        }
    }
    return out;
}

std::vector<uint32_t> read_entry_as_u32(const std::vector<uint8_t>& buf, bool le, const IfdEntry& e) {
    std::vector<uint32_t> out;
    size_t total = 0;
    const uint8_t* p = entry_data_ptr(buf, le, e, total);
    if (!p) return out;
    out.reserve(e.count);
    for (uint32_t i = 0; i < e.count; ++i) {
        if (e.ftype == 1) out.push_back(p[i]);
        else if (e.ftype == 3) out.push_back(read_u16(p + i * 2, le));
        else if (e.ftype == 4) out.push_back(read_u32(p + i * 4, le));
    }
    return out;
}

std::map<uint16_t, IfdEntry> ifd_to_map(const std::vector<IfdEntry>& entries) {
    std::map<uint16_t, IfdEntry> m;
    for (const auto& e : entries) m[e.tag] = e;
    return m;
}

bool find_raw_ifd(const std::vector<uint8_t>& buf,
                  bool le,
                  size_t ifd0_off,
                  size_t& out_raw_ifd_off,
                  std::map<uint16_t, IfdEntry>& out_ifd0,
                  std::map<uint16_t, IfdEntry>& out_raw_ifd) {
    out_ifd0 = ifd_to_map(parse_ifd_entries(buf, le, ifd0_off));
    out_raw_ifd_off = ifd0_off;
    out_raw_ifd = out_ifd0;

    auto it = out_ifd0.find(330);  // SubIFDs
    if (it == out_ifd0.end()) return true;
    auto subs = read_entry_as_u32(buf, le, it->second);
    for (uint32_t sub_off : subs) {
        auto cand = ifd_to_map(parse_ifd_entries(buf, le, sub_off));
        bool is_cfa = false;
        auto pit = cand.find(262);
        if (pit != cand.end()) {
            auto pv = read_entry_as_u32(buf, le, pit->second);
            if (!pv.empty() && pv[0] == 32803) is_cfa = true;
        }
        if (cand.count(33422)) is_cfa = true;
        if (is_cfa) {
            out_raw_ifd_off = sub_off;
            out_raw_ifd = cand;
            auto wit = cand.find(256);
            if (wit != cand.end()) {
                auto wv = read_entry_as_u32(buf, le, wit->second);
                if (!wv.empty() && wv[0] > 1000) break;
            }
        }
    }
    return true;
}

std::string cfa_bytes_to_string(const std::vector<uint32_t>& vals) {
    static const char kMap[3] = {'R', 'G', 'B'};
    std::string s;
    for (uint32_t v : vals) {
        s.push_back(v < 3 ? kMap[v] : '?');
    }
    return s;
}

bool make_parent_dir(const std::string& path) {
    size_t pos = path.find_last_of("/\\");
    if (pos == std::string::npos) return true;
    std::string dir = path.substr(0, pos);
    if (dir.empty()) return true;
#ifdef _WIN32
    return _mkdir(dir.c_str()) == 0 || errno == EEXIST;
#else
    return mkdir(dir.c_str(), 0755) == 0 || errno == EEXIST;
#endif
}

int parse_json_int_after(const std::string& text, const std::string& key, size_t start_pos, int fallback) {
    std::string needle = "\"" + key + "\"";
    size_t pos = text.find(needle, start_pos);
    if (pos == std::string::npos) return fallback;
    size_t colon = text.find(':', pos + needle.size());
    if (colon == std::string::npos) return fallback;
    return std::atoi(text.c_str() + colon + 1);
}

void patch_ifd_levels(std::vector<uint8_t>& buf, bool le, size_t ifd_off) {
    for (const auto& e : parse_ifd_entries(buf, le, ifd_off)) {
        if (e.tag != 50714 && e.tag != 50717) continue;
        const bool is_black = (e.tag == 50714);
        const uint32_t target = is_black ? 0u : 65535u;
        size_t elem_sz = tiff_type_size(e.ftype);
        if (elem_sz == 0 || e.count == 0 || static_cast<size_t>(e.count) > (SIZE_MAX / elem_sz)) continue;
        size_t total = elem_sz * static_cast<size_t>(e.count);
        if (e.entry_pos + 12 > buf.size()) continue;
        size_t off = (total <= 4) ? (e.entry_pos + 8)
                                  : static_cast<size_t>(read_u32(buf.data() + e.entry_pos + 8, le));
        if (off > buf.size() || total > buf.size() - off) continue;
        uint8_t* ptr = buf.data() + off;
        for (uint32_t i = 0; i < e.count; ++i) {
            if (e.ftype == 5) {  // RATIONAL
                write_u32(ptr + i * 8, target, le);
                write_u32(ptr + i * 8 + 4, 1u, le);
            } else if (e.ftype == 4) {  // LONG
                write_u32(ptr + i * 4, target, le);
            } else if (e.ftype == 3) {  // SHORT
                write_u16(ptr + i * 2, static_cast<uint16_t>(target), le);
            }
        }
    }
}

bool patch_bayer_dng_buffer(std::vector<uint8_t>& buf,
                            const uint16_t* bayer_u16,
                            int width,
                            int height,
                            const char* tag_label,
                            std::string* err) {
    if (buf.size() < 8) {
        if (err) *err = std::string("DNG template too small: ") + tag_label;
        return false;
    }
    const bool le = (buf[0] == 'I' && buf[1] == 'I');
    if (!le && !(buf[0] == 'M' && buf[1] == 'M')) {
        if (err) *err = std::string("Invalid TIFF endian marker: ") + tag_label;
        return false;
    }
    uint32_t ifd0_off = read_u32(buf.data() + 4, le);
    size_t raw_ifd_off = 0;
    std::map<uint16_t, IfdEntry> ifd0, raw_ifd;
    find_raw_ifd(buf, le, ifd0_off, raw_ifd_off, ifd0, raw_ifd);

    if (!raw_ifd.count(256) || !raw_ifd.count(257)) {
        if (err) *err = std::string("DNG template missing width/height tags: ") + tag_label;
        return false;
    }
    auto rw_v = read_entry_as_u32(buf, le, raw_ifd[256]);
    auto rh_v = read_entry_as_u32(buf, le, raw_ifd[257]);
    if (rw_v.empty() || rh_v.empty()) {
        if (err) *err = std::string("DNG template has invalid width/height tags: ") + tag_label;
        return false;
    }
    const int rw = static_cast<int>(rw_v[0]);
    const int rh = static_cast<int>(rh_v[0]);
    if (rw != width || rh != height) {
        if (err) {
            *err = "write_bayer_dng_like shape mismatch: expected " + std::to_string(rw) + "x" +
                   std::to_string(rh) + ", got " + std::to_string(width) + "x" + std::to_string(height);
        }
        return false;
    }

    if (!raw_ifd.count(273) || !raw_ifd.count(279)) {
        if (err) *err = std::string("Reference DNG is not strip-based: ") + tag_label;
        return false;
    }
    auto offs = read_entry_as_u32(buf, le, raw_ifd[273]);
    auto cnts = read_entry_as_u32(buf, le, raw_ifd[279]);
    const size_t n_px = static_cast<size_t>(width) * static_cast<size_t>(height);
    const size_t expected_bytes = n_px * 2;
    size_t cursor = 0;
    for (size_t i = 0; i < offs.size() && i < cnts.size(); ++i) {
        const size_t o = static_cast<size_t>(offs[i]);
        const size_t c = static_cast<size_t>(cnts[i]);
        if (o > buf.size() || c > buf.size() - o || cursor > expected_bytes || c > expected_bytes - cursor) {
            if (err) *err = "Strip write out of bounds";
            return false;
        }
        if (le) {
            std::memcpy(buf.data() + offs[i],
                        reinterpret_cast<const uint8_t*>(bayer_u16) + cursor,
                        cnts[i]);
        } else {
            const size_t px_start = cursor / 2;
            const size_t px_cnt = cnts[i] / 2;
            uint8_t* dst = buf.data() + offs[i];
            for (size_t p = 0; p < px_cnt; ++p) {
                write_u16(dst + p * 2, bayer_u16[px_start + p], false);
            }
        }
        cursor += cnts[i];
    }
    if (cursor != expected_bytes) {
        if (err) *err = "Strip byte total mismatch";
        return false;
    }

    patch_ifd_levels(buf, le, ifd0_off);
    if (raw_ifd_off != ifd0_off) {
        patch_ifd_levels(buf, le, raw_ifd_off);
    }
    return true;
}

}  // namespace

bool read_file_bytes(const std::string& path, std::vector<uint8_t>& out, std::string* err) {
    std::ifstream ifs(path, std::ios::binary | std::ios::ate);
    if (!ifs) {
        if (err) *err = "Failed to open file for read: " + path;
        return false;
    }
    std::streamsize sz = ifs.tellg();
    if (sz < 0) {
        if (err) *err = "Failed to get file size: " + path;
        return false;
    }
    ifs.seekg(0, std::ios::beg);
    out.resize(static_cast<size_t>(sz));
    if (sz > 0 && !ifs.read(reinterpret_cast<char*>(out.data()), sz)) {
        if (err) *err = "Failed to read file bytes: " + path;
        return false;
    }
    return true;
}

bool write_file_bytes(const std::string& path, const void* data, size_t size, std::string* err) {
    make_parent_dir(path);
    std::ofstream ofs(path, std::ios::binary | std::ios::trunc);
    if (!ofs) {
        if (err) *err = "Failed to open file for write: " + path;
        return false;
    }
    if (size > 0 && !ofs.write(reinterpret_cast<const char*>(data), static_cast<std::streamsize>(size))) {
        if (err) *err = "Failed to write file bytes: " + path;
        return false;
    }
    return true;
}

bool load_dng_frame(const std::string& path, RawImage& out, int iso_override, std::string* err) {
    std::vector<uint8_t> buf;
    if (!read_file_bytes(path, buf, err)) return false;
    if (buf.size() < 8) {
        if (err) *err = "DNG too small: " + path;
        return false;
    }
    const bool le = (buf[0] == 'I' && buf[1] == 'I');
    if (!le && !(buf[0] == 'M' && buf[1] == 'M')) {
        if (err) *err = "Invalid TIFF endian marker: " + path;
        return false;
    }
    uint32_t ifd0_off = read_u32(buf.data() + 4, le);
    size_t raw_ifd_off = 0;
    std::map<uint16_t, IfdEntry> ifd0, raw_ifd;
    find_raw_ifd(buf, le, ifd0_off, raw_ifd_off, ifd0, raw_ifd);

    if (!raw_ifd.count(256) || !raw_ifd.count(257)) {
        if (err) *err = "DNG missing width/height tags: " + path;
        return false;
    }
    auto w_v = read_entry_as_u32(buf, le, raw_ifd[256]);
    auto h_v = read_entry_as_u32(buf, le, raw_ifd[257]);
    if (w_v.empty() || h_v.empty()) {
        if (err) *err = "DNG invalid width/height tags: " + path;
        return false;
    }
    const int w = static_cast<int>(w_v[0]);
    const int h = static_cast<int>(h_v[0]);
    if (w <= 0 || h <= 0 || (w % 2) != 0 || (h % 2) != 0) {
        if (err) *err = "DNG dimensions must be positive and even: " + path;
        return false;
    }
    if (raw_ifd.count(258)) {
        auto bps = read_entry_as_u32(buf, le, raw_ifd[258]);
        if (!bps.empty() && bps[0] != 16) {
            if (err) *err = "Unsupported BitsPerSample=" + std::to_string(bps[0]) + " (expected 16): " + path;
            return false;
        }
    }
    if (raw_ifd.count(277)) {
        auto spp = read_entry_as_u32(buf, le, raw_ifd[277]);
        if (!spp.empty() && spp[0] != 1) {
            if (err) *err = "Unsupported SamplesPerPixel=" + std::to_string(spp[0]) + " (expected 1): " + path;
            return false;
        }
    }

    // Check compression tag (259): we only support uncompressed (1)
    if (raw_ifd.count(259)) {
        auto cv = read_entry_as_u32(buf, le, raw_ifd[259]);
        if (!cv.empty() && cv[0] != 1) {
            if (err) *err = "Compressed DNG not supported (Compression=" + std::to_string(cv[0]) + "): " + path;
            return false;
        }
    }

    std::vector<uint16_t> raw_u16(static_cast<size_t>(w) * static_cast<size_t>(h), 0);
    if (raw_ifd.count(273) && raw_ifd.count(279)) {
        auto offs = read_entry_as_u32(buf, le, raw_ifd[273]);
        auto cnts = read_entry_as_u32(buf, le, raw_ifd[279]);
        size_t dst_byte = 0;
        const size_t total_bytes = raw_u16.size() * 2;
        uint8_t* dst = reinterpret_cast<uint8_t*>(raw_u16.data());
        for (size_t i = 0; i < offs.size() && i < cnts.size(); ++i) {
            const size_t o = static_cast<size_t>(offs[i]);
            const size_t c = static_cast<size_t>(cnts[i]);
            if (o > buf.size() || c > buf.size() - o) {
                if (err) *err = "DNG strip out of bounds: " + path;
                return false;
            }
            size_t copy_n = std::min(c, total_bytes - dst_byte);
            std::memcpy(dst + dst_byte, buf.data() + o, copy_n);
            dst_byte += copy_n;
        }
        if (!le) {
            for (auto& px : raw_u16) {
                px = static_cast<uint16_t>((px >> 8) | (px << 8));
            }
        }
    } else if (raw_ifd.count(322) && raw_ifd.count(323) && raw_ifd.count(324) && raw_ifd.count(325)) {
        auto tw_v = read_entry_as_u32(buf, le, raw_ifd[322]);
        auto th_v = read_entry_as_u32(buf, le, raw_ifd[323]);
        if (tw_v.empty() || th_v.empty()) {
            if (err) *err = "DNG invalid tile dimensions: " + path;
            return false;
        }
        int tw = static_cast<int>(tw_v[0]);
        int th = static_cast<int>(th_v[0]);
        if (tw <= 0 || th <= 0) {
            if (err) *err = "DNG non-positive tile dimensions: " + path;
            return false;
        }
        auto offs = read_entry_as_u32(buf, le, raw_ifd[324]);
        auto cnts = read_entry_as_u32(buf, le, raw_ifd[325]);
        int nx = (w + tw - 1) / tw;
        for (size_t ti = 0; ti < offs.size() && ti < cnts.size(); ++ti) {
            const size_t o = static_cast<size_t>(offs[ti]);
            const size_t c = static_cast<size_t>(cnts[ti]);
            if (o > buf.size() || c > buf.size() - o) {
                if (err) *err = "DNG tile out of bounds: " + path;
                return false;
            }
            int tx = static_cast<int>(ti % nx) * tw;
            int ty = static_cast<int>(ti / nx) * th;
            const uint8_t* src = buf.data() + o;
            for (int r = 0; r < th && (ty + r) < h; ++r) {
                for (int c_i = 0; c_i < tw && (tx + c_i) < w; ++c_i) {
                    size_t si = (static_cast<size_t>(r) * tw + c_i) * 2;
                    if (si + 2 <= c) {
                        raw_u16[static_cast<size_t>(ty + r) * w + (tx + c_i)] = read_u16(src + si, le);
                    }
                }
            }
        }
    } else {
        if (err) *err = "DNG missing strip/tile tags: " + path;
        return false;
    }

    RawFrameMeta meta;
    meta.path = path;
    meta.width = w;
    meta.height = h;

    if (raw_ifd.count(33422)) {
        meta.cfa = cfa_bytes_to_string(read_entry_as_u32(buf, le, raw_ifd[33422]));
    } else if (ifd0.count(33422)) {
        meta.cfa = cfa_bytes_to_string(read_entry_as_u32(buf, le, ifd0[33422]));
    } else {
        meta.cfa = "GBRG";
    }

    const IfdEntry* bl_entry = nullptr;
    if (raw_ifd.count(50714)) bl_entry = &raw_ifd[50714];
    else if (ifd0.count(50714)) bl_entry = &ifd0[50714];
    if (bl_entry) {
        auto blv = read_entry_as_doubles(buf, le, *bl_entry);
        if (blv.size() == 1) {
            for (int i = 0; i < 4; ++i) meta.black_level[i] = static_cast<float>(blv[0]);
        } else if (blv.size() >= 4) {
            for (int i = 0; i < 4; ++i) meta.black_level[i] = static_cast<float>(blv[i]);
        }
    }

    const IfdEntry* wl_entry = nullptr;
    if (raw_ifd.count(50717)) wl_entry = &raw_ifd[50717];
    else if (ifd0.count(50717)) wl_entry = &ifd0[50717];
    if (wl_entry) {
        auto wlv = read_entry_as_doubles(buf, le, *wl_entry);
        if (!wlv.empty()) meta.white_level = static_cast<float>(wlv[0]);
    }

    if (ifd0.count(51041)) {
        auto npv = read_entry_as_doubles(buf, le, ifd0[51041]);
        for (size_t i = 0; i < std::min<size_t>(6, npv.size()); ++i) {
            meta.noise_profile[i] = static_cast<float>(npv[i]);
        }
    }

    if (iso_override > 0) {
        meta.iso = iso_override;
    } else if (ifd0.count(34855)) {
        auto iv = read_entry_as_u32(buf, le, ifd0[34855]);
        if (!iv.empty()) meta.iso = static_cast<int>(iv[0]);
    }

    if (ifd0.count(33434)) {
        auto ev = read_entry_as_doubles(buf, le, ifd0[33434]);
        if (!ev.empty()) meta.exposure_ns = static_cast<int64_t>(std::llround(ev[0] * 1e9));
    }

    const float bl_mean = 0.25f * (meta.black_level[0] + meta.black_level[1] +
                                   meta.black_level[2] + meta.black_level[3]);
    const float inv_denom = 1.0f / std::max(1.0f, meta.white_level - bl_mean);

    out.width = w;
    out.height = h;
    out.meta = meta;
    out.bayer.resize(static_cast<size_t>(w) * static_cast<size_t>(h));
    for (int y = 0; y < h; ++y) {
        const float bl_even = meta.black_level[(y & 1) * 2 + 0];
        const float bl_odd = meta.black_level[(y & 1) * 2 + 1];
        const size_t row_off = static_cast<size_t>(y) * w;
        for (int x = 0; x < w; x += 2) {
            float v0 = (static_cast<float>(raw_u16[row_off + x]) - bl_even) * inv_denom;
            float v1 = (static_cast<float>(raw_u16[row_off + x + 1]) - bl_odd) * inv_denom;
            out.bayer[row_off + x] = std::min(1.0f, std::max(0.0f, v0));
            out.bayer[row_off + x + 1] = std::min(1.0f, std::max(0.0f, v1));
        }
    }
    return true;
}

bool load_burst_dir(const std::string& burst_dir, std::vector<RawImage>& frames, std::string* err) {
    frames.clear();
    DIR* dp = opendir(burst_dir.c_str());
    if (!dp) {
        if (err) *err = "Failed to open burst directory: " + burst_dir;
        return false;
    }
    std::vector<std::string> names;
    while (struct dirent* ent = readdir(dp)) {
        std::string name(ent->d_name);
        if (name.size() > 10 && name.rfind("frame_", 0) == 0 &&
            name.compare(name.size() - 4, 4, ".dng") == 0) {
            names.push_back(name);
        }
    }
    closedir(dp);
    std::sort(names.begin(), names.end());
    if (names.empty()) {
        if (err) *err = "No frame_*.dng found in: " + burst_dir;
        return false;
    }

    // Optional burst_meta.json parsing for exact ISO
    int locked_iso = 0;
    std::map<std::string, int> per_frame_iso;
    std::vector<uint8_t> meta_bytes;
    std::string meta_path = burst_dir + "/burst_meta.json";
    if (read_file_bytes(meta_path, meta_bytes, nullptr)) {
        std::string text(reinterpret_cast<const char*>(meta_bytes.data()), meta_bytes.size());
        locked_iso = parse_json_int_after(text, "lockedIso", 0, 0);
        for (const auto& name : names) {
            size_t pos = text.find("\"" + name + "\"");
            if (pos != std::string::npos) {
                int f_iso = parse_json_int_after(text, "iso", pos, locked_iso);
                if (f_iso > 0) per_frame_iso[name] = f_iso;
            }
        }
    }

    frames.resize(names.size());
    const size_t n_frames = names.size();
    const size_t n_threads = std::min<size_t>(4, std::max<size_t>(1, n_frames));
    std::vector<std::string> errs(n_frames);
    std::vector<uint8_t> oks(n_frames, 0);

    auto worker = [&](size_t t_id) {
        for (size_t i = t_id; i < n_frames; i += n_threads) {
            const auto& name = names[i];
            int iso_ov = per_frame_iso.count(name) ? per_frame_iso[name] : locked_iso;
            std::string fpath = burst_dir + "/" + name;
            oks[i] = load_dng_frame(fpath, frames[i], iso_ov, &errs[i]) ? 1 : 0;
        }
    };

    if (n_threads <= 1) {
        worker(0);
    } else {
        std::vector<std::thread> threads;
        threads.reserve(n_threads);
        for (size_t t = 0; t < n_threads; ++t) threads.emplace_back(worker, t);
        for (auto& th : threads) th.join();
    }
    for (size_t i = 0; i < n_frames; ++i) {
        if (!oks[i]) {
            if (err) *err = errs[i];
            return false;
        }
    }
    return true;
}

bool write_bayer_dng_like(const std::string& ref_dng_path,
                          const float* bayer_01,
                          int width,
                          int height,
                          const std::string& out_dng_path,
                          std::string* err) {
    std::vector<uint8_t> buf;
    if (!read_file_bytes(ref_dng_path, buf, err)) return false;

    const size_t n_px = static_cast<size_t>(width) * static_cast<size_t>(height);
    std::vector<uint16_t> raw_u16(n_px);
    for (size_t i = 0; i < n_px; ++i) {
        float v = std::min(1.0f, std::max(0.0f, bayer_01[i]));
        raw_u16[i] = static_cast<uint16_t>(std::lround(v * 65535.0f));
    }

    if (!patch_bayer_dng_buffer(buf, raw_u16.data(), width, height, ref_dng_path.c_str(), err)) {
        return false;
    }
    return write_file_bytes(out_dng_path, buf.data(), buf.size(), err);
}

bool write_bayer_dng_like_mem(const uint8_t* template_dng_bytes,
                              size_t template_size,
                              const uint16_t* bayer_u16,
                              int width,
                              int height,
                              std::vector<uint8_t>& out_dng_bytes,
                              std::string* err) {
    if (!template_dng_bytes || template_size < 8 || !bayer_u16) {
        if (err) *err = "write_bayer_dng_like_mem invalid null/small argument";
        return false;
    }
    out_dng_bytes.assign(template_dng_bytes, template_dng_bytes + template_size);
    return patch_bayer_dng_buffer(out_dng_bytes, bayer_u16, width, height, "<mem_template>", err);
}

void pack_bayer_4ch_planar(const float* bayer,
                           int width,
                           int height,
                           const std::string& cfa,
                           float* out_4ch) {
    const int h2 = height / 2;
    const int w2 = width / 2;
    const size_t plane = static_cast<size_t>(h2) * w2;
    // Order: [R, Gr, Gb, B]
    int r_idx = 2, gr_idx = 0, gb_idx = 3, b_idx = 1;  // GBRG default: p00=Gr, p01=B, p10=R, p11=Gb
    if (cfa == "RGGB") { r_idx = 0; gr_idx = 1; gb_idx = 2; b_idx = 3; }
    else if (cfa == "GRBG") { r_idx = 1; gr_idx = 0; gb_idx = 3; b_idx = 2; }
    else if (cfa == "BGGR") { r_idx = 3; gr_idx = 2; gb_idx = 1; b_idx = 0; }

    float* pR = out_4ch;
    float* pGr = out_4ch + plane;
    float* pGb = out_4ch + 2 * plane;
    float* pB = out_4ch + 3 * plane;

    for (int y = 0; y < h2; ++y) {
        const float* row0 = bayer + static_cast<size_t>(y * 2) * width;
        const float* row1 = bayer + static_cast<size_t>(y * 2 + 1) * width;
        const size_t dst = static_cast<size_t>(y) * w2;
        for (int x = 0; x < w2; ++x) {
            float p[4] = {row0[x * 2], row0[x * 2 + 1], row1[x * 2], row1[x * 2 + 1]};
            pR[dst + x] = p[r_idx];
            pGr[dst + x] = p[gr_idx];
            pGb[dst + x] = p[gb_idx];
            pB[dst + x] = p[b_idx];
        }
    }
}

void unpack_bayer_4ch_planar(const float* in_4ch,
                             int width,
                             int height,
                             const std::string& cfa,
                             float* out_bayer) {
    const int h2 = height / 2;
    const int w2 = width / 2;
    const size_t plane = static_cast<size_t>(h2) * w2;
    int r_idx = 2, gr_idx = 0, gb_idx = 3, b_idx = 1;  // GBRG
    if (cfa == "RGGB") { r_idx = 0; gr_idx = 1; gb_idx = 2; b_idx = 3; }
    else if (cfa == "GRBG") { r_idx = 1; gr_idx = 0; gb_idx = 3; b_idx = 2; }
    else if (cfa == "BGGR") { r_idx = 3; gr_idx = 2; gb_idx = 1; b_idx = 0; }

    const float* pR = in_4ch;
    const float* pGr = in_4ch + plane;
    const float* pGb = in_4ch + 2 * plane;
    const float* pB = in_4ch + 3 * plane;

    for (int y = 0; y < h2; ++y) {
        float* row0 = out_bayer + static_cast<size_t>(y * 2) * width;
        float* row1 = out_bayer + static_cast<size_t>(y * 2 + 1) * width;
        const size_t src = static_cast<size_t>(y) * w2;
        for (int x = 0; x < w2; ++x) {
            float p[4];
            p[r_idx] = pR[src + x];
            p[gr_idx] = pGr[src + x];
            p[gb_idx] = pGb[src + x];
            p[b_idx] = pB[src + x];
            row0[x * 2] = p[0];
            row0[x * 2 + 1] = p[1];
            row1[x * 2] = p[2];
            row1[x * 2 + 1] = p[3];
        }
    }
}

}  // namespace sm8650
