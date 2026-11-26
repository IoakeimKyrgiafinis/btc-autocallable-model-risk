#pragma once
#include "qlib/pricing/heston.hpp"
#include "qlib/vol/ssvi_surface.hpp"

#include <vector>

namespace qlib::calib {

struct VolQuote {
    double expiry{};
    double strike{};
    double implied_vol{};
    double weight{1.0};
};

struct HestonCalibration {
    pricing::HestonParams params;
    double rmse_vol{}; // RMSE of model vs market implied vols
    int iterations{};
    bool converged{};
};

// Levenberg-Marquardt (Eigen) on vega-scaled price errors, which approximate
// implied-vol errors without inverting Black-Scholes inside the loop.
// Parameters live in a box (v0, theta in [1e-4, 4]; kappa in [0.05, 50];
// xi in [0.01, 10]; |rho| < 0.99), mapped to unconstrained coordinates by
// log-logistic transforms. LM runs from the caller's guess and from a neutral
// start and keeps the better fit. The Feller condition is not imposed: crypto surfaces usually
// violate it, and the MC engine uses full truncation.
[[nodiscard]] HestonCalibration calibrate_heston(double spot, double rate, double dividend,
                                                 const std::vector<VolQuote>& quotes,
                                                 const pricing::HestonParams& initial_guess,
                                                 int max_iter = 100);

// Samples a smooth SSVI surface on a (expiry x log-moneyness) grid.
[[nodiscard]] std::vector<VolQuote> sample_surface(const vol::SSVISurface& surface, double spot,
                                                   double rate, double dividend,
                                                   const std::vector<double>& expiries,
                                                   const std::vector<double>& log_moneyness);

} // namespace qlib::calib
