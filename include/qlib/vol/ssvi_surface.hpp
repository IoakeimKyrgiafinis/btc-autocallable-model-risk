#pragma once
#include <vector>

namespace qlib::vol {

struct SSVIParams {
    double rho{-0.3};  // spot-vol correlation, in (-1, 1)
    double eta{1.0};   // curvature level, > 0
    double gamma{0.5}; // power-law decay, in (0, 0.5]
};

// Gatheral-Jacquier SSVI surface with the power-law curvature
// phi(theta) = eta * theta^-gamma * (1 + theta)^(gamma - 1).
//
// w(k, T) = theta_T / 2 * (1 + rho phi k + sqrt((phi k + rho)^2 + 1 - rho^2)),
// k = ln(K / F_T). theta_T (ATM total variance) is linear between pillars,
// linear from 0 to the first pillar and flat-forward after the last one.
class SSVISurface {
public:
    SSVISurface(std::vector<double> expiries, std::vector<double> atm_total_vars, SSVIParams params);

    [[nodiscard]] double total_variance(double k, double T) const;
    [[nodiscard]] double implied_vol(double k, double T) const;

    // Exact partial derivatives (used by Dupire and the butterfly check).
    [[nodiscard]] double dw_dk(double k, double T) const;
    [[nodiscard]] double d2w_dk2(double k, double T) const;
    [[nodiscard]] double dw_dT(double k, double T) const;

    // Gatheral's density factor g(k); g > 0 everywhere <=> no butterfly arbitrage.
    [[nodiscard]] double butterfly_g(double k, double T) const;

    // Sufficient conditions (Gatheral-Jacquier 2014, Thm 4.2 / Cor 4.1) for the
    // power-law phi with gamma in (0, 1/2]: eta^2 (1 + |rho|) <= 4 rules out
    // butterfly arbitrage and theta non-decreasing rules out calendar arbitrage.
    [[nodiscard]] bool is_static_arbitrage_free() const;

    [[nodiscard]] double atm_total_variance(double T) const { return interp_theta(T); }
    [[nodiscard]] const SSVIParams& params() const noexcept { return params_; }
    [[nodiscard]] const std::vector<double>& expiries() const noexcept { return expiries_; }
    [[nodiscard]] const std::vector<double>& atm_total_variances() const noexcept { return theta_; }

private:
    std::vector<double> expiries_;
    std::vector<double> theta_;
    SSVIParams params_;

    [[nodiscard]] double interp_theta(double T) const;
    [[nodiscard]] double dtheta_dT(double T) const;
    [[nodiscard]] double phi(double th) const noexcept;
    [[nodiscard]] double dphi_dtheta(double th) const noexcept;
};

} // namespace qlib::vol
