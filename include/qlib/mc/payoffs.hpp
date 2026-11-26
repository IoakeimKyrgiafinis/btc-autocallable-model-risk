#pragma once
#include "qlib/pricing/barrier_analytic.hpp"
#include "qlib/pricing/black_scholes.hpp"

#include <span>
#include <vector>

namespace qlib::mc {

struct PathOutcome {
    double pv{0.0};             // discounted cash flows of this path
    double life{0.0};           // time of final cash flow
    bool early_redeemed{false}; // autocalled before maturity
    bool knocked_in{false};
};

// A payoff evaluated on one simulated path.
// times[0] = 0 and spots[0] = today's spot; step_vols[i] is the instantaneous
// vol the model used over (times[i], times[i+1]) (for Brownian-bridge barrier
// corrections). Implementations must be thread-safe (const, no shared state).
class PathPayoff {
public:
    virtual ~PathPayoff() = default;
    [[nodiscard]] virtual double maturity() const = 0;
    // Times that must lie exactly on the simulation grid.
    [[nodiscard]] virtual std::vector<double> event_times() const = 0;
    [[nodiscard]] virtual PathOutcome evaluate(std::span<const double> times, std::span<const double> spots,
                                               std::span<const double> step_vols, double rate) const = 0;
};

class EuropeanPayoff final : public PathPayoff {
public:
    EuropeanPayoff(double strike, double expiry, pricing::OptionType type);
    [[nodiscard]] double maturity() const override { return expiry_; }
    [[nodiscard]] std::vector<double> event_times() const override { return {expiry_}; }
    [[nodiscard]] PathOutcome evaluate(std::span<const double> times, std::span<const double> spots,
                                       std::span<const double> step_vols, double rate) const override;

private:
    double strike_, expiry_;
    pricing::OptionType type_;
};

// Continuously monitored knock-out (no rebate). Between grid points the
// barrier-crossing probability of a Brownian bridge is applied analytically,
// which removes the discrete-monitoring bias without extra time steps.
class BarrierOutPayoff final : public PathPayoff {
public:
    BarrierOutPayoff(double strike, double barrier, double expiry, pricing::OptionType type,
                     pricing::BarrierKind kind);
    [[nodiscard]] double maturity() const override { return expiry_; }
    [[nodiscard]] std::vector<double> event_times() const override { return {expiry_}; }
    [[nodiscard]] PathOutcome evaluate(std::span<const double> times, std::span<const double> spots,
                                       std::span<const double> step_vols, double rate) const override;

private:
    double strike_, barrier_, expiry_;
    pricing::OptionType type_;
    pricing::BarrierKind kind_;
};

struct AutocallableSpec {
    double notional{100.0};
    double initial_spot{65000.0};          // strike fixing S_0 of the note
    std::vector<double> obs_times{0.25, 0.50, 0.75, 1.00};
    double autocall_barrier_pct{1.00};
    double coupon_barrier_pct{0.80};
    double ki_barrier_pct{0.70};
    double coupon_rate{0.04};              // per observation period
    bool memory_coupon{true};              // missed coupons are paid later if the barrier is met
    bool ki_daily_monitoring{false};       // false: KI checked at maturity only (European KI)
};

// Phoenix autocallable with memory coupon and down-and-in put on the notional.
class AutocallablePayoff final : public PathPayoff {
public:
    explicit AutocallablePayoff(AutocallableSpec spec);
    [[nodiscard]] double maturity() const override { return spec_.obs_times.back(); }
    [[nodiscard]] std::vector<double> event_times() const override { return spec_.obs_times; }
    [[nodiscard]] PathOutcome evaluate(std::span<const double> times, std::span<const double> spots,
                                       std::span<const double> step_vols, double rate) const override;
    [[nodiscard]] const AutocallableSpec& spec() const noexcept { return spec_; }

private:
    AutocallableSpec spec_;
};

} // namespace qlib::mc
