#pragma once
#include "qlib/pricing/black_scholes.hpp"

#include <complex>
#include <span>
#include <vector>

namespace qlib::pricing {

struct HestonParams {
    double v0{0.36};    // initial variance
    double kappa{2.0};  // mean-reversion speed
    double theta{0.36}; // long-run variance
    double xi{0.8};     // vol of vol
    double rho{-0.5};   // spot-variance correlation
};

// E[exp(i u X_T)] with X_T = ln(S_T / F_T), in the "little trap" form of
// Albrecher et al. (2007), which has no branch-cut discontinuities.
[[nodiscard]] std::complex<double> heston_cf(std::complex<double> u, double T, const HestonParams& p);

// European call prices for many strikes at one expiry via the Lewis (2001)
// single-integral formula. Characteristic-function values are shared across
// strikes, which is what makes calibration fast.
[[nodiscard]] std::vector<double> heston_call_prices(double spot, double rate, double dividend,
                                                     double expiry, std::span<const double> strikes,
                                                     const HestonParams& p);

[[nodiscard]] double heston_price(double spot, double strike, double expiry, double rate,
                                  double dividend, const HestonParams& p, OptionType type);

} // namespace qlib::pricing
