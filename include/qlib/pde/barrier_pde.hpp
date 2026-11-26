#pragma once
#include "qlib/pricing/barrier_analytic.hpp"
#include "qlib/pricing/black_scholes.hpp"
#include "qlib/vol/local_vol.hpp"

#include <cstddef>

namespace qlib::pde {

struct BarrierSpec {
    pricing::OptionType type{pricing::OptionType::Call};
    pricing::BarrierKind kind{pricing::BarrierKind::DownAndOut};
    double strike{100.0};
    double barrier{80.0};
    double rebate{0.0}; // paid at the moment of the hit
    double expiry{1.0};
};

struct PDEGridConfig {
    std::size_t space_steps{400};
    std::size_t time_steps{200};
    double std_dev_width{5.0}; // far boundary at this many std devs from spot/strike
    std::size_t rannacher_steps{4}; // implicit quarter-steps at expiry to damp the payoff kink
};

// Continuously monitored knock-out option under a local-vol model, solved in
// x = ln S with Rannacher start-up followed by Crank-Nicolson. The barrier sits
// exactly on a grid boundary (Dirichlet = rebate).
[[nodiscard]] double price_barrier_pde(double spot, double rate, double dividend,
                                       const BarrierSpec& spec, const vol::LocalVolSurface& local_vol,
                                       const PDEGridConfig& cfg = {});

} // namespace qlib::pde
