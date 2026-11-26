#include "qlib/pde/barrier_pde.hpp"

#include "qlib/pde/tridiagonal.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <vector>

namespace qlib::pde {

using pricing::BarrierKind;
using pricing::OptionType;

double price_barrier_pde(double spot, double rate, double dividend, const BarrierSpec& spec,
                         const vol::LocalVolSurface& local_vol, const PDEGridConfig& cfg) {
    if (!(spot > 0.0) || !(spec.strike > 0.0) || !(spec.barrier > 0.0) || !(spec.expiry > 0.0)) {
        throw std::invalid_argument("Spot, strike, barrier and expiry must be positive.");
    }
    if (cfg.space_steps < 10 || cfg.time_steps < 2) throw std::invalid_argument("PDE grid too coarse.");

    const bool down = spec.kind == BarrierKind::DownAndOut;
    if (down ? spot <= spec.barrier : spot >= spec.barrier) return spec.rebate;

    const double ref_vol = local_vol.local_vol(spot, 0.5 * spec.expiry);
    const double span = cfg.std_dev_width * ref_vol * std::sqrt(spec.expiry);

    double x_min = 0.0, x_max = 0.0;
    if (down) {
        x_min = std::log(spec.barrier);
        x_max = std::log(std::max(spot, spec.strike)) + span;
    } else {
        x_max = std::log(spec.barrier);
        x_min = std::log(std::min(spot, spec.strike)) - span;
    }

    const std::size_t N = cfg.space_steps;
    const double dx = (x_max - x_min) / static_cast<double>(N);
    const double dt = spec.expiry / static_cast<double>(cfg.time_steps);
    const bool call = spec.type == OptionType::Call;

    std::vector<double> x(N + 1), S(N + 1), V(N + 1);
    for (std::size_t i = 0; i <= N; ++i) {
        x[i] = x_min + static_cast<double>(i) * dx;
        S[i] = std::exp(x[i]);
        V[i] = call ? std::max(0.0, S[i] - spec.strike) : std::max(0.0, spec.strike - S[i]);
    }
    if (down) V[0] = spec.rebate;
    else V[N] = spec.rebate;

    const std::size_t n_int = N - 1;
    std::vector<double> a(n_int), b(n_int), c(n_int), rhs(n_int), V_int(n_int);
    TridiagonalSolver solver(n_int);

    // Far-boundary value (the side without the barrier) at time-to-expiry tau.
    auto far_value = [&](double tau) {
        if (down) {
            const double s_max = S[N];
            return call ? std::max(0.0, s_max * std::exp(-dividend * tau) - spec.strike * std::exp(-rate * tau)) : 0.0;
        }
        const double s_min = S[0];
        return call ? 0.0 : std::max(0.0, spec.strike * std::exp(-rate * tau) - s_min * std::exp(-dividend * tau));
    };

    // One theta-scheme step from calendar time t_curr back to t_curr - step.
    // theta = 1: fully implicit (Rannacher); theta = 0.5: Crank-Nicolson.
    auto step_back = [&](double t_curr, double step, double theta) {
        const double t_prev = std::max(0.0, t_curr - step);
        const double t_mid = 0.5 * (t_curr + t_prev);
        const double tau_prev = spec.expiry - t_prev;
        const double bc_low = down ? spec.rebate : far_value(tau_prev);
        const double bc_high = down ? far_value(tau_prev) : spec.rebate;

        for (std::size_t j = 0; j < n_int; ++j) {
            const std::size_t i = j + 1;
            const double sig = local_vol.local_vol(S[i], t_mid);
            const double sig2 = sig * sig;
            const double drift = rate - dividend - 0.5 * sig2;
            const double alpha = 0.5 * sig2 / (dx * dx) - drift / (2.0 * dx);
            const double beta = -sig2 / (dx * dx) - rate;
            const double gamma = 0.5 * sig2 / (dx * dx) + drift / (2.0 * dx);

            a[j] = -theta * step * alpha;
            b[j] = 1.0 - theta * step * beta;
            c[j] = -theta * step * gamma;
            const double ex = 1.0 - theta;
            rhs[j] = ex * step * alpha * V[i - 1] + (1.0 + ex * step * beta) * V[i] + ex * step * gamma * V[i + 1];
            if (j == 0) rhs[j] -= a[j] * bc_low;
            if (j == n_int - 1) rhs[j] -= c[j] * bc_high;
        }
        solver.solve(a, b, c, rhs, V_int);
        V[0] = bc_low;
        V[N] = bc_high;
        std::copy(V_int.begin(), V_int.end(), V.begin() + 1);
    };

    // Rannacher: replace the first CN step with `rannacher_steps` implicit sub-steps.
    double t = spec.expiry;
    const std::size_t r_steps = std::max<std::size_t>(1, cfg.rannacher_steps);
    const double sub = dt / static_cast<double>(r_steps);
    for (std::size_t r = 0; r < r_steps; ++r) {
        step_back(t, sub, 1.0);
        t -= sub;
    }
    for (std::size_t m = 1; m < cfg.time_steps; ++m) {
        step_back(t, dt, 0.5);
        t -= dt;
    }

    // Quadratic (3-point Lagrange) interpolation at ln(spot).
    const double pos = (std::log(spot) - x_min) / dx;
    const std::size_t i0 = std::clamp<std::size_t>(static_cast<std::size_t>(std::llround(pos)), 1, N - 1);
    const double u = pos - static_cast<double>(i0);
    return V[i0 - 1] * 0.5 * u * (u - 1.0) + V[i0] * (1.0 - u * u) + V[i0 + 1] * 0.5 * u * (u + 1.0);
}

} // namespace qlib::pde
