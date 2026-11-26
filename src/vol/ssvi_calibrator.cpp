#include "qlib/vol/ssvi_calibrator.hpp"

#include "qlib/math/optimize.hpp"

#include <cmath>
#include <stdexcept>

namespace qlib::vol {

namespace {

SSVIParams unpack(const Eigen::VectorXd& u) {
    const double rho = 0.98 * std::tanh(u(0));
    const double max_eta = 2.0 / std::sqrt(1.0 + std::abs(rho)); // eta^2 (1+|rho|) <= 4
    const double eta = 0.999 * max_eta / (1.0 + std::exp(-u(1)));
    const double gamma = 0.01 + 0.49 / (1.0 + std::exp(-u(2)));
    return SSVIParams{rho, eta, gamma};
}

} // namespace

SSVICalibration calibrate_ssvi(const std::vector<double>& expiries, const std::vector<double>& atm_vols,
                               const std::vector<MarketQuote>& quotes, int max_iter, double tol) {
    if (expiries.size() != atm_vols.size() || expiries.empty()) {
        throw std::invalid_argument("Expiries and ATM vols must match and be non-empty.");
    }
    if (quotes.empty()) throw std::invalid_argument("SSVI calibration needs at least one quote.");

    std::vector<double> theta(expiries.size());
    for (std::size_t i = 0; i < expiries.size(); ++i) theta[i] = atm_vols[i] * atm_vols[i] * expiries[i];

    double weight_sum = 0.0;
    for (const auto& q : quotes) weight_sum += q.weight;

    auto objective = [&](const Eigen::VectorXd& u) {
        const SSVISurface surf(expiries, theta, unpack(u));
        double loss = 0.0;
        for (const auto& q : quotes) {
            const double k = std::log(q.strike / q.forward);
            const double err = surf.total_variance(k, q.expiry) - q.implied_vol * q.implied_vol * q.expiry;
            loss += q.weight * err * err;
        }
        return loss;
    };

    Eigen::VectorXd u0(3);
    u0 << -0.3, 0.0, 0.0;
    const auto res = math::nelder_mead(objective, u0, 0.6, max_iter, tol);
    SSVISurface surface(expiries, theta, unpack(res.x));

    double sse = 0.0;
    for (const auto& q : quotes) {
        const double err = surface.implied_vol(std::log(q.strike / q.forward), q.expiry) - q.implied_vol;
        sse += q.weight * err * err;
    }
    return SSVICalibration{std::move(surface), std::sqrt(sse / weight_sum), res.iterations, res.converged};
}

} // namespace qlib::vol
