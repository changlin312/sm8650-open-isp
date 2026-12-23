#include "hp3_ksigma.h"

#include "dng_io.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <string>
#include <vector>

namespace sm8650 {

namespace {

bool extract_json_number_in_scope(const std::string& text,
                                  const std::string& scope_key,
                                  const std::string& field_key,
                                  double& out) {
    size_t start = 0;
    size_t end = text.size();
    if (!scope_key.empty()) {
        std::string needle = "\"" + scope_key + "\"";
        size_t pos = text.find(needle);
        if (pos == std::string::npos) return false;
        size_t brace = text.find('{', pos);
        if (brace == std::string::npos) return false;
        int depth = 0;
        size_t close = brace;
        for (; close < text.size(); ++close) {
            if (text[close] == '{') ++depth;
            else if (text[close] == '}') {
                --depth;
                if (depth == 0) break;
            }
        }
        start = brace;
        end = close + 1;
    }

    std::string needle = "\"" + field_key + "\"";
    size_t pos = text.find(needle, start);
    if (pos == std::string::npos || pos >= end) return false;
    size_t colon = text.find(':', pos + needle.size());
    if (colon == std::string::npos || colon >= end) return false;
    size_t val_pos = colon + 1;
    while (val_pos < end && (text[val_pos] == ' ' || text[val_pos] == '\t' ||
                             text[val_pos] == '\n' || text[val_pos] == '\r')) {
        ++val_pos;
    }
    char* end_ptr = nullptr;
    double val = std::strtod(text.c_str() + val_pos, &end_ptr);
    if (end_ptr == text.c_str() + val_pos) return false;
    out = val;
    return true;
}

}  // namespace

bool load_hp3_profile_json(const std::string& path, HP3NoiseProfile& out, std::string* err) {
    std::vector<uint8_t> bytes;
    if (!read_file_bytes(path, bytes, err)) return false;
    std::string text(reinterpret_cast<const char*>(bytes.data()), bytes.size());

    HP3NoiseProfile p;
    extract_json_number_in_scope(text, "", "scale_dn", p.scale_dn);
    if (!extract_json_number_in_scope(text, "k_linear_dn", "slope", p.k_slope) ||
        !extract_json_number_in_scope(text, "k_linear_dn", "intercept", p.k_int)) {
        if (err) *err = "Missing k_linear_dn.slope/intercept in " + path;
        return false;
    }
    if (extract_json_number_in_scope(text, "sigma_read_quad_dn", "sigma_pre_e", p.sigma_pre_e) &&
        extract_json_number_in_scope(text, "sigma_read_quad_dn", "sigma_post_dn", p.sigma_post_dn)) {
        p.use_quad_read = true;
    } else if (extract_json_number_in_scope(text, "sigma_read_log_k_dn", "a", p.sr_a) &&
               extract_json_number_in_scope(text, "sigma_read_log_k_dn", "b", p.sr_b)) {
        p.use_quad_read = false;
    } else {
        if (err) *err = "Missing sigma_read model in " + path;
        return false;
    }
    out = p;
    return true;
}

void hp3_get_params_dn(const HP3NoiseProfile& p, double iso, double& out_k_dn, double& out_sr_dn) {
    const double k = std::max(1e-4, p.k_slope * iso + p.k_int);
    double sr = 1e-4;
    if (p.use_quad_read) {
        sr = std::max(1e-4, std::hypot(p.sigma_pre_e * k, p.sigma_post_dn));
    } else {
        sr = std::max(1e-4, std::exp(p.sr_a * std::log(k) + p.sr_b));
    }
    out_k_dn = k;
    out_sr_dn = sr;
}

KSigmaAffine compute_ksigma_affine(const HP3NoiseProfile& src_profile,
                                   const HP3NoiseProfile& anchor_profile,
                                   double iso,
                                   double n_eff) {
    double k_s = 0.0, sr_s = 0.0;
    double k_a = 0.0, sr_a = 0.0;
    hp3_get_params_dn(src_profile, iso, k_s, sr_s);
    hp3_get_params_dn(anchor_profile, anchor_profile.anchor_iso, k_a, sr_a);

    const double ne = std::max(1.0, n_eff);
    const double k_eff = std::max(1e-5, k_s / ne);
    const double var_eff = (sr_s * sr_s) / ne;
    const double var_a = sr_a * sr_a;

    const double cvt_k = k_a / k_eff;
    const double cvt_b = (var_eff / (k_eff * k_eff) - var_a / (k_a * k_a)) * k_a;
    const double denom_k = std::max(cvt_k, 1e-8);

    const double s_src = std::max(1.0, src_profile.scale_dn);
    const double s_anc = std::max(1.0, anchor_profile.scale_dn);
    const double inp_scale = anchor_profile.inp_scale;

    KSigmaAffine a;
    a.cvt_k = cvt_k;
    a.cvt_b = cvt_b;
    a.fwd_mul = static_cast<float>((cvt_k * s_src / s_anc) * inp_scale);
    a.fwd_add = static_cast<float>((cvt_b / s_anc) * inp_scale);
    a.inv_mul = static_cast<float>(s_anc / (inp_scale * denom_k * s_src));
    a.inv_add = static_cast<float>(-cvt_b / (denom_k * s_src));
    return a;
}

KSigmaAffine compute_ksigma_affine(const HP3NoiseProfile& p, double iso, double n_eff) {
    return compute_ksigma_affine(p, p, iso, n_eff);
}

}  // namespace sm8650
