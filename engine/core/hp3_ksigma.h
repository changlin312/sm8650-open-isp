#pragma once

#include <string>

namespace sm8650 {

// Samsung HP3 (Meizu 21 Cam 0, 1.0x) ELD physical noise profile.
// Defaults match manifests/hp3_eld_noise_profile_1.0x.json.
struct HP3NoiseProfile {
    double scale_dn = 959.0;
    double k_slope = 0.0001358297517544444;
    double k_int = -0.0007733645696223566;
    double sigma_pre_e = 1.4499292238706698;
    double sigma_post_dn = 0.8933361188639835;
    double sr_a = 0.15555368446963988;
    double sr_b = 0.4357120710806976;
    bool use_quad_read = true;
    double anchor_iso = 1600.0;
    double inp_scale = 256.0;
};

struct KSigmaAffine {
    double cvt_k = 1.0;
    double cvt_b = 0.0;
    // Fused forward: x_k = x_01 * fwd_mul + fwd_add  (equivalent to ksigma_transform(x, inv=false) * inp_scale)
    float fwd_mul = 256.0f;
    float fwd_add = 0.0f;
    // Fused inverse: x_01 = x_k * inv_mul + inv_add  (equivalent to ksigma_transform(x_k / inp_scale, inv=true))
    float inv_mul = 1.0f / 256.0f;
    float inv_add = 0.0f;
};

// Load HP3 ELD noise profile JSON (lightweight parser, zero external dependencies).
bool load_hp3_profile_json(const std::string& path, HP3NoiseProfile& out, std::string* err = nullptr);

// Compute (K_dn, sigma_read_dn) at given ISO.
void hp3_get_params_dn(const HP3NoiseProfile& p, double iso, double& out_k_dn, double& out_sr_dn);

// Exact double-precision port of HP3ELDNoiseSynthesizer::ksigma_transform.
// Maps source noise profile at (iso, N_eff) into anchor_profile's anchor_iso domain
// (keeping PMRID_HP3_ELD v1 anchored on 1.0x @ ISO 1600 when switching to 2.0x ISZ).
KSigmaAffine compute_ksigma_affine(const HP3NoiseProfile& src_profile,
                                   const HP3NoiseProfile& anchor_profile,
                                   double iso,
                                   double n_eff);

// Convenience single-profile overload (src_profile == anchor_profile).
// Accounts for post-merge effective frame count N_eff >= 1.0 (AGENTS.md Pitfall #3).
KSigmaAffine compute_ksigma_affine(const HP3NoiseProfile& p, double iso, double n_eff);

}  // namespace sm8650
