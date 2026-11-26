#pragma once
#include "qlib/pricing/black_scholes.hpp"

namespace qlib::pricing {

enum class BarrierKind { DownAndOut, UpAndOut };

// Closed-form continuously monitored knock-out options under flat Black-Scholes
// (Reiner-Rubinstein / Haug). The rebate is paid at the moment of the hit.
// Used as the known-answer oracle for the PDE and Monte Carlo engines.
[[nodiscard]] double barrier_out_price(double spot, double strike, double barrier, double expiry,
                                       double rate, double dividend, double vol,
                                       OptionType type, BarrierKind kind, double rebate = 0.0);

} // namespace qlib::pricing
