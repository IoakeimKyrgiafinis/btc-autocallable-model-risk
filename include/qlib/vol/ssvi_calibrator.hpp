#pragma once
#include "qlib/vol/ssvi_surface.hpp"

#include <vector>

namespace qlib::vol {

struct MarketQuote {
    double expiry{};
    double strike{};
    double forward{};
    double implied_vol{};
    double weight{1.0}; // e.g. vega or 1 / bid-ask spread
};

struct SSVICalibration {
    SSVISurface surface;
    double rmse_vol{};  // weighted RMSE in implied-vol units
    int iterations{};
    bool converged{};
};

// Fits (rho, eta, gamma) by Nelder-Mead on total-variance errors, with the ATM
// total-variance curve taken from atm_vols. The parameters are mapped from R^3
// onto the no-butterfly-arbitrage region, so the optimiser can never return an
// arbitrageable surface.
[[nodiscard]] SSVICalibration calibrate_ssvi(const std::vector<double>& expiries,
                                             const std::vector<double>& atm_vols,
                                             const std::vector<MarketQuote>& quotes,
                                             int max_iter = 2000, double tol = 1e-14);

} // namespace qlib::vol
