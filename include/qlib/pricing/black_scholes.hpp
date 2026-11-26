#pragma once

namespace qlib::pricing {

enum class OptionType { Call, Put };

struct Greeks {
    double price{};
    double delta{};
    double gamma{};
    double vega{};  // per 1.00 (100 vol points) move
    double theta{}; // dV/dt per calendar year (time decay, usually negative)
    double rho{};   // per 1.00 rate move
};

[[nodiscard]] double bs_price(double spot, double strike, double expiry, double rate,
                              double dividend, double vol, OptionType type);

[[nodiscard]] Greeks bs_greeks(double spot, double strike, double expiry, double rate,
                               double dividend, double vol, OptionType type);

// Safeguarded Newton (falls back to bisection) on a bracket that is widened
// as needed, so it also works for crypto-level vols of 100-300%.
[[nodiscard]] double bs_implied_vol(double target_price, double spot, double strike,
                                    double expiry, double rate, double dividend,
                                    OptionType type, double tol = 1e-10, int max_iter = 200);

} // namespace qlib::pricing
