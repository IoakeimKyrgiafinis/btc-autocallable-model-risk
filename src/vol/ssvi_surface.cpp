#include "qlib/vol/ssvi_surface.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace qlib::vol {

SSVISurface::SSVISurface(std::vector<double> expiries, std::vector<double> atm_total_vars,
                         SSVIParams params)
    : expiries_(std::move(expiries)), theta_(std::move(atm_total_vars)), params_(params) {
    if (expiries_.size() != theta_.size() || expiries_.empty()) {
        throw std::invalid_argument("Expiries and ATM total variances must be non-empty and equal size.");
    }
    if (!(params_.rho > -1.0 && params_.rho < 1.0)) {
        throw std::invalid_argument("SSVI rho must be strictly in (-1, 1).");
    }
    if (!(params_.eta > 0.0) || !(params_.gamma > 0.0) || params_.gamma > 0.5) {
        throw std::invalid_argument("SSVI needs eta > 0 and gamma in (0, 0.5].");
    }
    for (std::size_t i = 0; i < expiries_.size(); ++i) {
        if (!(expiries_[i] > 0.0) || !(theta_[i] > 0.0)) {
            throw std::invalid_argument("Expiries and ATM total variances must be positive.");
        }
        if (i > 0 && (expiries_[i] <= expiries_[i - 1] || theta_[i] < theta_[i - 1])) {
            throw std::invalid_argument(
                "Expiries must increase and ATM total variance must be non-decreasing (calendar arbitrage).");
        }
    }
}

double SSVISurface::phi(double th) const noexcept {
    return params_.eta * std::pow(th, -params_.gamma) * std::pow(1.0 + th, params_.gamma - 1.0);
}

double SSVISurface::dphi_dtheta(double th) const noexcept {
    return phi(th) * (-params_.gamma / th + (params_.gamma - 1.0) / (1.0 + th));
}

double SSVISurface::interp_theta(double T) const {
    if (T <= expiries_.front()) return theta_.front() * (T / expiries_.front());
    const std::size_t n = expiries_.size();
    if (T >= expiries_.back()) {
        if (n == 1) return theta_[0] * (T / expiries_[0]);
        const double fwd_var = (theta_[n - 1] - theta_[n - 2]) / (expiries_[n - 1] - expiries_[n - 2]);
        return theta_[n - 1] + fwd_var * (T - expiries_[n - 1]);
    }
    const auto it = std::upper_bound(expiries_.begin(), expiries_.end(), T);
    const auto idx = static_cast<std::size_t>(it - expiries_.begin());
    const double alpha = (T - expiries_[idx - 1]) / (expiries_[idx] - expiries_[idx - 1]);
    return theta_[idx - 1] + alpha * (theta_[idx] - theta_[idx - 1]);
}

double SSVISurface::dtheta_dT(double T) const {
    const std::size_t n = expiries_.size();
    if (T <= expiries_.front()) return theta_.front() / expiries_.front();
    if (T >= expiries_.back()) {
        if (n == 1) return theta_[0] / expiries_[0];
        return (theta_[n - 1] - theta_[n - 2]) / (expiries_[n - 1] - expiries_[n - 2]);
    }
    const auto it = std::upper_bound(expiries_.begin(), expiries_.end(), T);
    const auto idx = static_cast<std::size_t>(it - expiries_.begin());
    return (theta_[idx] - theta_[idx - 1]) / (expiries_[idx] - expiries_[idx - 1]);
}

double SSVISurface::total_variance(double k, double T) const {
    const double th = interp_theta(T);
    const double p = phi(th);
    const double pk_rho = p * k + params_.rho;
    const double disc = std::sqrt(pk_rho * pk_rho + (1.0 - params_.rho * params_.rho));
    return 0.5 * th * (1.0 + params_.rho * p * k + disc);
}

double SSVISurface::implied_vol(double k, double T) const {
    if (!(T > 0.0)) throw std::invalid_argument("Expiry T must be positive.");
    return std::sqrt(total_variance(k, T) / T);
}

double SSVISurface::dw_dk(double k, double T) const {
    const double th = interp_theta(T);
    const double p = phi(th);
    const double pk_rho = p * k + params_.rho;
    const double disc = std::sqrt(pk_rho * pk_rho + (1.0 - params_.rho * params_.rho));
    return 0.5 * th * p * (params_.rho + pk_rho / disc);
}

double SSVISurface::d2w_dk2(double k, double T) const {
    const double th = interp_theta(T);
    const double p = phi(th);
    const double pk_rho = p * k + params_.rho;
    const double one_minus_rho2 = 1.0 - params_.rho * params_.rho;
    const double disc = std::sqrt(pk_rho * pk_rho + one_minus_rho2);
    return 0.5 * th * p * p * one_minus_rho2 / (disc * disc * disc);
}

double SSVISurface::dw_dT(double k, double T) const {
    const double th = interp_theta(T);
    const double p = phi(th);
    const double pk_rho = p * k + params_.rho;
    const double disc = std::sqrt(pk_rho * pk_rho + (1.0 - params_.rho * params_.rho));
    const double dw_dtheta_fixed_phi = 0.5 * (1.0 + params_.rho * p * k + disc);
    const double dw_dphi = 0.5 * th * k * (params_.rho + pk_rho / disc);
    return (dw_dtheta_fixed_phi + dw_dphi * dphi_dtheta(th)) * dtheta_dT(T);
}

double SSVISurface::butterfly_g(double k, double T) const {
    const double w = total_variance(k, T);
    const double wk = dw_dk(k, T);
    const double wkk = d2w_dk2(k, T);
    const double term1 = 1.0 - k * wk / (2.0 * w);
    return term1 * term1 - 0.25 * wk * wk * (1.0 / w + 0.25) + 0.5 * wkk;
}

bool SSVISurface::is_static_arbitrage_free() const {
    // Calendar monotonicity is enforced in the constructor.
    return params_.eta * params_.eta * (1.0 + std::abs(params_.rho)) <= 4.0 + 1e-12;
}

} // namespace qlib::vol
