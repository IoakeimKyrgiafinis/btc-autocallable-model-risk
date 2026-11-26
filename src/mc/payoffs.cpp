#include "qlib/mc/payoffs.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace qlib::mc {

namespace {

std::size_t grid_index(std::span<const double> times, double t) {
    const auto it = std::lower_bound(times.begin(), times.end(), t - 1e-8);
    if (it == times.end() || std::abs(*it - t) > 1e-8) {
        throw std::logic_error("Payoff event time is not on the simulation grid.");
    }
    return static_cast<std::size_t>(it - times.begin());
}

double vanilla(double S, double K, pricing::OptionType type) {
    return type == pricing::OptionType::Call ? std::max(0.0, S - K) : std::max(0.0, K - S);
}

} // namespace

EuropeanPayoff::EuropeanPayoff(double strike, double expiry, pricing::OptionType type)
    : strike_(strike), expiry_(expiry), type_(type) {
    if (!(strike > 0.0) || !(expiry > 0.0)) throw std::invalid_argument("Invalid European payoff.");
}

PathOutcome EuropeanPayoff::evaluate(std::span<const double> times, std::span<const double> spots,
                                     std::span<const double>, double rate) const {
    const std::size_t i = grid_index(times, expiry_);
    return {std::exp(-rate * expiry_) * vanilla(spots[i], strike_, type_), expiry_, false, false};
}

BarrierOutPayoff::BarrierOutPayoff(double strike, double barrier, double expiry, pricing::OptionType type,
                                   pricing::BarrierKind kind)
    : strike_(strike), barrier_(barrier), expiry_(expiry), type_(type), kind_(kind) {
    if (!(strike > 0.0) || !(barrier > 0.0) || !(expiry > 0.0)) throw std::invalid_argument("Invalid barrier payoff.");
}

PathOutcome BarrierOutPayoff::evaluate(std::span<const double> times, std::span<const double> spots,
                                       std::span<const double> step_vols, double rate) const {
    const std::size_t last = grid_index(times, expiry_);
    const bool down = kind_ == pricing::BarrierKind::DownAndOut;
    const double log_b = std::log(barrier_);
    double survival = 1.0;
    for (std::size_t i = 0; i < last; ++i) {
        const double s0 = spots[i], s1 = spots[i + 1];
        if (down ? (s0 <= barrier_ || s1 <= barrier_) : (s0 >= barrier_ || s1 >= barrier_)) {
            return {0.0, times[i + 1], false, true};
        }
        const double sig = step_vols[i];
        const double dt = times[i + 1] - times[i];
        if (sig > 0.0) {
            const double d0 = std::log(s0) - log_b;
            const double d1 = std::log(s1) - log_b;
            survival *= 1.0 - std::exp(-2.0 * d0 * d1 / (sig * sig * dt)); // d0*d1 > 0 on both sides
        }
    }
    return {survival * std::exp(-rate * expiry_) * vanilla(spots[last], strike_, type_), expiry_, false, false};
}

AutocallablePayoff::AutocallablePayoff(AutocallableSpec spec) : spec_(std::move(spec)) {
    if (spec_.obs_times.empty()) throw std::invalid_argument("Autocallable needs at least one observation date.");
    if (!std::is_sorted(spec_.obs_times.begin(), spec_.obs_times.end()) || !(spec_.obs_times.front() > 0.0)) {
        throw std::invalid_argument("Observation times must be positive and increasing.");
    }
    if (!(spec_.initial_spot > 0.0) || !(spec_.notional > 0.0)) throw std::invalid_argument("Invalid autocallable.");
}

PathOutcome AutocallablePayoff::evaluate(std::span<const double> times, std::span<const double> spots,
                                         std::span<const double>, double rate) const {
    const auto& c = spec_;
    const double ac_level = c.initial_spot * c.autocall_barrier_pct;
    const double cpn_level = c.initial_spot * c.coupon_barrier_pct;
    const double ki_level = c.initial_spot * c.ki_barrier_pct;
    const double cpn_cash = c.notional * c.coupon_rate;

    double pv = 0.0;
    double unpaid = 0.0;
    const std::size_t n_obs = c.obs_times.size();
    for (std::size_t k = 0; k < n_obs; ++k) {
        const double t = c.obs_times[k];
        const double S = spots[grid_index(times, t)];
        const double df = std::exp(-rate * t);
        if (S >= cpn_level) {
            pv += df * (cpn_cash + unpaid);
            unpaid = 0.0;
        } else if (c.memory_coupon) {
            unpaid += cpn_cash;
        }
        if (k + 1 < n_obs && S >= ac_level) {
            pv += df * c.notional;
            return {pv, t, true, false};
        }
    }

    const double T = c.obs_times.back();
    const std::size_t iT = grid_index(times, T);
    const double S_T = spots[iT];
    bool knocked = false;
    bool loss = false;
    if (c.ki_daily_monitoring) {
        knocked = std::any_of(spots.begin() + 1, spots.begin() + static_cast<std::ptrdiff_t>(iT) + 1,
                              [&](double s) { return s < ki_level; });
        loss = knocked && S_T < c.initial_spot;
    } else {
        knocked = S_T < ki_level;
        loss = knocked;
    }
    pv += std::exp(-rate * T) * c.notional * (loss ? S_T / c.initial_spot : 1.0);
    return {pv, T, false, knocked};
}

} // namespace qlib::mc
