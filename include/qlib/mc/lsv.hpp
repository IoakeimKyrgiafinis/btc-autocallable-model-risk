#pragma once
#include "qlib/pricing/heston.hpp"
#include "qlib/vol/local_vol.hpp"

#include <cstddef>
#include <cstdint>
#include <vector>

namespace qlib::mc {

// Leverage function L(S, t) of a local-stochastic vol model
//   dS/S = (r - q) dt + L(S, t) sqrt(v) dW_S.
// Stored per calibration time (piecewise constant in t), linear in ln S
// between nodes, flat beyond the outermost nodes.
class LeverageFunction {
public:
    LeverageFunction(std::vector<double> times, std::vector<std::vector<double>> log_spot_nodes,
                     std::vector<std::vector<double>> values);

    [[nodiscard]] double operator()(double spot, double t) const;

    [[nodiscard]] const std::vector<double>& times() const noexcept { return times_; }
    [[nodiscard]] const std::vector<std::vector<double>>& log_spot_nodes() const noexcept { return nodes_; }
    [[nodiscard]] const std::vector<std::vector<double>>& values() const noexcept { return values_; }

private:
    std::vector<double> times_;
    std::vector<std::vector<double>> nodes_;
    std::vector<std::vector<double>> values_;
};

struct LSVCalibrationConfig {
    std::size_t particles{20000};
    std::size_t bins{50};
    std::size_t steps_per_year{252};
    std::uint64_t seed{7};
};

// Particle-method calibration (Guyon & Henry-Labordere 2012):
//   L(S, t) = sigma_LV(S, t) / sqrt(E[v_t | S_t = S]).
// Particles are simulated forward under the LSV dynamics; at each step the
// conditional expectation is estimated by equal-count bins in ln S. With this
// L the LSV model reprices the vanilla surface behind sigma_LV, unlike the
// sigma_LV / sqrt(theta) shortcut, which does not.
[[nodiscard]] LeverageFunction calibrate_leverage(double spot, double rate, double dividend, double horizon,
                                                  const vol::LocalVolSurface& local_vol,
                                                  const pricing::HestonParams& heston,
                                                  const LSVCalibrationConfig& cfg = {});

} // namespace qlib::mc
