#pragma once
#include "qlib/mc/lsv.hpp"
#include "qlib/mc/payoffs.hpp"
#include "qlib/pricing/heston.hpp"
#include "qlib/vol/local_vol.hpp"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

namespace qlib::mc {

enum class Model { LocalVol, Heston, LSV };

enum class RngKind {
    SobolBrownianBridge,    // randomised QMC: digitally shifted Sobol + Brownian bridge
    PseudoRandomAntithetic, // Mersenne Twister with antithetic pairs
};

struct MCConfig {
    std::size_t num_paths{1u << 15};
    std::size_t steps_per_year{252};
    std::uint64_t seed{42};
    RngKind rng{RngKind::SobolBrownianBridge};
    // Independent batches. For Sobol each batch has its own digital shift and the
    // standard error comes from the spread of batch means (the honest RQMC error).
    // Batches also run in parallel under OpenMP; results do not depend on the
    // thread count.
    std::size_t batches{16};
};

struct ModelSpec {
    Model model{Model::LocalVol};
    std::shared_ptr<const vol::LocalVolSurface> local_vol; // LocalVol and LSV
    pricing::HestonParams heston;                          // Heston and LSV
    std::shared_ptr<const LeverageFunction> leverage;      // LSV
};

struct MCResult {
    double price{0.0};
    double std_error{0.0};
    double avg_life{0.0};
    double early_redemption_prob{0.0};
    double knock_in_prob{0.0};
    std::size_t num_paths{0};
};

// Uniform grid with steps_per_year resolution merged with the event times.
[[nodiscard]] std::vector<double> build_time_grid(double horizon, std::size_t steps_per_year,
                                                  const std::vector<double>& event_times);

[[nodiscard]] MCResult price_mc(double spot, double rate, double dividend, const PathPayoff& payoff,
                                const ModelSpec& model, const MCConfig& cfg = {});

} // namespace qlib::mc
