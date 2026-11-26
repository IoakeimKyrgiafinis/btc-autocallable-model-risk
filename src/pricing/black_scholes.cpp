#include "qlib/pricing/black_scholes.hpp"

#include "qlib/math/normal.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace qlib::pricing {

namespace {
void validate_inputs(double spot, double strike, double expiry, double vol) {
    if (!(spot > 0.0) || !(strike > 0.0)) {
        throw std::invalid_argument("Spot and strike must be strictly positive.");
    }
    if (expiry < 0.0 || vol < 0.0) {
        throw std::invalid_argument("Expiry and volatility cannot be negative.");
    }
}

struct D12 {
    double d1, d2;
};

D12 d12(double spot, double strike, double expiry, double rate, double dividend, double vol) {
    const double s = vol * std::sqrt(expiry);
    const double d1 = (std::log(spot / strike) + (rate - dividend) * expiry) / s + 0.5 * s;
    return {d1, d1 - s};
}
} // namespace

double bs_price(double spot, double strike, double expiry, double rate, double dividend,
                double vol, OptionType type) {
    validate_inputs(spot, strike, expiry, vol);
    const double df_r = std::exp(-rate * expiry);
    const double df_q = std::exp(-dividend * expiry);

    if (expiry == 0.0 || vol == 0.0) {
        const double fwd = spot * df_q / df_r;
        const double intrinsic = (type == OptionType::Call) ? std::max(0.0, fwd - strike)
                                                            : std::max(0.0, strike - fwd);
        return df_r * intrinsic;
    }

    const auto [d1, d2] = d12(spot, strike, expiry, rate, dividend, vol);
    if (type == OptionType::Call) {
        return spot * df_q * math::norm_cdf(d1) - strike * df_r * math::norm_cdf(d2);
    }
    return strike * df_r * math::norm_cdf(-d2) - spot * df_q * math::norm_cdf(-d1);
}

Greeks bs_greeks(double spot, double strike, double expiry, double rate, double dividend,
                 double vol, OptionType type) {
    validate_inputs(spot, strike, expiry, vol);
    Greeks g{};
    g.price = bs_price(spot, strike, expiry, rate, dividend, vol, type);
    if (expiry == 0.0 || vol == 0.0) return g;

    const double sqrt_t = std::sqrt(expiry);
    const double df_r = std::exp(-rate * expiry);
    const double df_q = std::exp(-dividend * expiry);
    const auto [d1, d2] = d12(spot, strike, expiry, rate, dividend, vol);
    const double pdf_d1 = math::norm_pdf(d1);

    g.gamma = df_q * pdf_d1 / (spot * vol * sqrt_t);
    g.vega = spot * df_q * pdf_d1 * sqrt_t;
    const double common_theta = -spot * df_q * pdf_d1 * vol / (2.0 * sqrt_t);

    if (type == OptionType::Call) {
        g.delta = df_q * math::norm_cdf(d1);
        g.theta = common_theta - rate * strike * df_r * math::norm_cdf(d2) +
                  dividend * spot * df_q * math::norm_cdf(d1);
        g.rho = strike * expiry * df_r * math::norm_cdf(d2);
    } else {
        g.delta = -df_q * math::norm_cdf(-d1);
        g.theta = common_theta + rate * strike * df_r * math::norm_cdf(-d2) -
                  dividend * spot * df_q * math::norm_cdf(-d1);
        g.rho = -strike * expiry * df_r * math::norm_cdf(-d2);
    }
    return g;
}

double bs_implied_vol(double target_price, double spot, double strike, double expiry,
                      double rate, double dividend, OptionType type, double tol, int max_iter) {
    validate_inputs(spot, strike, expiry, 0.0);
    if (!(expiry > 0.0)) throw std::invalid_argument("Expiry must be positive for implied vol.");

    const double df_r = std::exp(-rate * expiry);
    const double df_q = std::exp(-dividend * expiry);
    const double lower = (type == OptionType::Call) ? std::max(0.0, spot * df_q - strike * df_r)
                                                    : std::max(0.0, strike * df_r - spot * df_q);
    const double upper = (type == OptionType::Call) ? spot * df_q : strike * df_r;
    if (!(target_price > lower)) {
        throw std::domain_error("Option price is at or below its no-arbitrage lower bound.");
    }
    if (!(target_price < upper)) {
        throw std::domain_error("Option price is at or above its no-arbitrage upper bound.");
    }

    auto price_at = [&](double s) {
        return bs_price(spot, strike, expiry, rate, dividend, s, type);
    };

    double lo = 1e-8;
    double hi = 1.0;
    while (price_at(hi) < target_price) {
        hi *= 2.0;
        if (hi > 64.0) throw std::domain_error("Implied vol above 6400%: price not invertible.");
    }

    // Brenner-Subrahmanyam ATM guess, clamped into the bracket.
    double sigma = std::sqrt(2.0 * 3.141592653589793 / expiry) * target_price / (spot * df_q);
    if (!(sigma > lo && sigma < hi)) sigma = 0.5 * (lo + hi);

    // Relative tolerance: deep-OTM prices can be 1e-50 and still have a well-defined vol.
    const double price_tol = tol * target_price;
    for (int i = 0; i < max_iter; ++i) {
        const double s_sqrt = sigma * std::sqrt(expiry);
        const double d1 = (std::log(spot / strike) + (rate - dividend) * expiry) / s_sqrt + 0.5 * s_sqrt;
        const double diff = price_at(sigma) - target_price;
        if (std::abs(diff) < price_tol || hi - lo < 1e-15) return sigma;

        if (diff > 0.0) hi = sigma;
        else lo = sigma;

        const double vega = spot * df_q * math::norm_pdf(d1) * std::sqrt(expiry);
        if (vega > 1e-300) {
            const double candidate = sigma - diff / vega;
            if (candidate > lo && candidate < hi) {
                sigma = candidate;
                continue;
            }
        }
        sigma = 0.5 * (lo + hi);
    }
    throw std::runtime_error("Implied volatility solver failed to converge.");
}

} // namespace qlib::pricing
