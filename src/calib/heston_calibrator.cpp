#include "qlib/calib/heston_calibrator.hpp"

#include "qlib/math/normal.hpp"
#include "qlib/math/optimize.hpp"

#include <algorithm>
#include <cmath>
#include <map>
#include <stdexcept>

namespace qlib::calib {

namespace {

// Box constraints, imposed through smooth log-logistic maps so LM stays unconstrained.
// Without them crypto surfaces drive the fit into degenerate corners: kappa -> 0
// with theta -> infinity (only kappa*theta is identified), or kappa, xi -> 1e5.
struct Bound {
    double lo, hi;
};
constexpr Bound kBounds[4] = {
    {1e-4, 4.0},  // v0    (vol up to 200%)
    {0.05, 50.0}, // kappa (variance half-life >= 5 days)
    {1e-4, 4.0},  // theta
    {0.01, 10.0}, // xi
};
constexpr double kRhoMax = 0.99;

double to_box(double u, const Bound& b) {
    const double s = 1.0 / (1.0 + std::exp(-u));
    return std::exp(std::log(b.lo) + s * (std::log(b.hi) - std::log(b.lo)));
}

double from_box(double x, const Bound& b) {
    double s = (std::log(x) - std::log(b.lo)) / (std::log(b.hi) - std::log(b.lo));
    s = std::clamp(s, 1e-6, 1.0 - 1e-6); // a guess outside the box starts at its edge
    return std::log(s / (1.0 - s));
}

pricing::HestonParams unpack(const Eigen::VectorXd& u) {
    return pricing::HestonParams{to_box(u(0), kBounds[0]), to_box(u(1), kBounds[1]), to_box(u(2), kBounds[2]),
                                 to_box(u(3), kBounds[3]), kRhoMax * std::tanh(u(4))};
}

Eigen::VectorXd pack(const pricing::HestonParams& p) {
    Eigen::VectorXd u(5);
    u << from_box(p.v0, kBounds[0]), from_box(p.kappa, kBounds[1]), from_box(p.theta, kBounds[2]),
        from_box(p.xi, kBounds[3]), std::atanh(std::clamp(p.rho / kRhoMax, -0.999, 0.999));
    return u;
}

} // namespace

HestonCalibration calibrate_heston(double spot, double rate, double dividend,
                                   const std::vector<VolQuote>& quotes,
                                   const pricing::HestonParams& initial_guess, int max_iter) {
    if (quotes.size() < 5) throw std::invalid_argument("Heston calibration needs at least 5 quotes.");

    // Group quotes by expiry so each slice shares characteristic-function evaluations.
    std::map<double, std::vector<std::size_t>> slices;
    for (std::size_t i = 0; i < quotes.size(); ++i) slices[quotes[i].expiry].push_back(i);

    std::vector<double> mkt_price(quotes.size()), scale(quotes.size());
    for (std::size_t i = 0; i < quotes.size(); ++i) {
        const auto& q = quotes[i];
        const auto g = pricing::bs_greeks(spot, q.strike, q.expiry, rate, dividend, q.implied_vol,
                                          pricing::OptionType::Call);
        mkt_price[i] = g.price;
        // Floor vega so deep-OTM quotes cannot dominate the fit.
        const double vega_floor = 0.02 * spot * std::sqrt(q.expiry) * 0.3989422804;
        scale[i] = std::sqrt(q.weight) / std::max(g.vega, vega_floor);
    }

    auto residuals = [&](const Eigen::VectorXd& u) {
        Eigen::VectorXd r(static_cast<Eigen::Index>(quotes.size()));
        const auto p = unpack(u);
        for (const auto& [T, idx] : slices) {
            std::vector<double> strikes(idx.size());
            for (std::size_t j = 0; j < idx.size(); ++j) strikes[j] = quotes[idx[j]].strike;
            const auto model = pricing::heston_call_prices(spot, rate, dividend, T, strikes, p);
            for (std::size_t j = 0; j < idx.size(); ++j) {
                const std::size_t i = idx[j];
                const double v = (model[j] - mkt_price[i]) * scale[i];
                r(static_cast<Eigen::Index>(i)) = std::isfinite(v) ? v : 1e3;
            }
        }
        return r;
    };

    // Two starts: the caller's guess (often the previous fit) and a neutral one built
    // from the quotes' average variance. A warm start alone can stay trapped in a
    // poor basin after a regime change; keep whichever ends with the smaller error.
    double mean_var = 0.0;
    for (const auto& q : quotes) mean_var += q.implied_vol * q.implied_vol / static_cast<double>(quotes.size());
    const pricing::HestonParams neutral{mean_var, 3.0, mean_var, 1.5, -0.2};
    auto res = math::levenberg_marquardt(residuals, pack(initial_guess), max_iter, 1e-12, 1e-6);
    const auto alt = math::levenberg_marquardt(residuals, pack(neutral), max_iter, 1e-12, 1e-6);
    if (!(res.fx <= alt.fx)) res = alt; // also replaces a NaN objective
    const auto params = unpack(res.x);

    double sse = 0.0, wsum = 0.0;
    for (const auto& [T, idx] : slices) {
        std::vector<double> strikes(idx.size());
        for (std::size_t j = 0; j < idx.size(); ++j) strikes[j] = quotes[idx[j]].strike;
        const auto model = pricing::heston_call_prices(spot, rate, dividend, T, strikes, params);
        for (std::size_t j = 0; j < idx.size(); ++j) {
            const auto& q = quotes[idx[j]];
            double iv = 0.0;
            try {
                iv = pricing::bs_implied_vol(model[j], spot, q.strike, T, rate, dividend,
                                             pricing::OptionType::Call);
            } catch (const std::exception&) {
                iv = 0.0; // price outside arbitrage bounds: count the full vol as error
            }
            sse += q.weight * (iv - q.implied_vol) * (iv - q.implied_vol);
            wsum += q.weight;
        }
    }
    return HestonCalibration{params, std::sqrt(sse / wsum), res.iterations, res.converged};
}

std::vector<VolQuote> sample_surface(const vol::SSVISurface& surface, double spot, double rate,
                                     double dividend, const std::vector<double>& expiries,
                                     const std::vector<double>& log_moneyness) {
    std::vector<VolQuote> out;
    out.reserve(expiries.size() * log_moneyness.size());
    for (double T : expiries) {
        const double fwd = spot * std::exp((rate - dividend) * T);
        for (double k : log_moneyness) {
            // Scale the strike range with sqrt(T) so short expiries are not all wings.
            const double kk = k * std::sqrt(std::min(1.0, std::max(T, 0.05)));
            out.push_back(VolQuote{T, fwd * std::exp(kk), surface.implied_vol(kk, T), 1.0});
        }
    }
    return out;
}

} // namespace qlib::calib
