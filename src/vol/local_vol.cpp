#include "qlib/vol/local_vol.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace qlib::vol {

FlatVol::FlatVol(double sigma) : sigma_(sigma) {
    if (!(sigma > 0.0)) throw std::invalid_argument("Flat vol must be positive.");
}

DupireLocalVol::DupireLocalVol(SSVISurface surface, double spot, double rate, double dividend)
    : surface_(std::move(surface)), spot_(spot), rate_(rate), dividend_(dividend) {
    if (!(spot_ > 0.0)) throw std::invalid_argument("Spot must be positive.");
}

double DupireLocalVol::local_vol(double S, double t) const {
    const double T = std::max(t, 1e-4); // regularise the t -> 0 limit
    const double fwd = spot_ * std::exp((rate_ - dividend_) * T);
    const double k = std::log(std::max(S, 1e-12) / fwd);

    const double dw_dt = surface_.dw_dT(k, T);
    const double g = surface_.butterfly_g(k, T);
    if (!(g > 1e-10) || !(dw_dt > 0.0)) {
        // Only reachable far in the wings if the surface were arbitrageable.
        return surface_.implied_vol(k, T);
    }
    return std::sqrt(std::clamp(dw_dt / g, 1e-6, 25.0)); // 0.1% .. 500% vol
}

} // namespace qlib::vol
