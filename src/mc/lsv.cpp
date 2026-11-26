#include "qlib/mc/lsv.hpp"

#include "qlib/mc/mc_engine.hpp"

#include <algorithm>
#include <cmath>
#include <numeric>
#include <random>
#include <stdexcept>

namespace qlib::mc {

namespace {
double interp_flat(const std::vector<double>& xs, const std::vector<double>& ys, double x) {
    if (xs.size() == 1 || x <= xs.front()) return ys.front();
    if (x >= xs.back()) return ys.back();
    const auto it = std::upper_bound(xs.begin(), xs.end(), x);
    const auto i = static_cast<std::size_t>(it - xs.begin());
    const double w = (x - xs[i - 1]) / (xs[i] - xs[i - 1]);
    return ys[i - 1] + w * (ys[i] - ys[i - 1]);
}
} // namespace

LeverageFunction::LeverageFunction(std::vector<double> times, std::vector<std::vector<double>> log_spot_nodes,
                                   std::vector<std::vector<double>> values)
    : times_(std::move(times)), nodes_(std::move(log_spot_nodes)), values_(std::move(values)) {
    if (times_.empty() || times_.size() != nodes_.size() || times_.size() != values_.size()) {
        throw std::invalid_argument("Leverage function: inconsistent sizes.");
    }
    for (std::size_t i = 0; i < times_.size(); ++i) {
        if (nodes_[i].empty() || nodes_[i].size() != values_[i].size()) {
            throw std::invalid_argument("Leverage function: empty or mismatched slice.");
        }
    }
}

double LeverageFunction::operator()(double spot, double t) const {
    const auto it = std::upper_bound(times_.begin(), times_.end(), t + 1e-12);
    const std::size_t i = it == times_.begin() ? 0 : static_cast<std::size_t>(it - times_.begin()) - 1;
    return interp_flat(nodes_[i], values_[i], std::log(spot));
}

LeverageFunction calibrate_leverage(double spot, double rate, double dividend, double horizon,
                                    const vol::LocalVolSurface& local_vol, const pricing::HestonParams& h,
                                    const LSVCalibrationConfig& cfg) {
    if (cfg.particles < 2 * cfg.bins || cfg.bins < 2) throw std::invalid_argument("LSV: too few particles per bin.");
    const auto grid = build_time_grid(horizon, cfg.steps_per_year, {});
    const std::size_t n_steps = grid.size() - 1;
    const std::size_t P = cfg.particles;

    std::vector<double> x(P, std::log(spot)), v(P, h.v0);
    std::vector<std::size_t> order(P);
    std::mt19937_64 rng(cfg.seed);
    std::normal_distribution<double> norm(0.0, 1.0);
    const double rho_bar = std::sqrt(1.0 - h.rho * h.rho);

    std::vector<double> times;
    std::vector<std::vector<double>> nodes, values;
    times.reserve(n_steps);

    for (std::size_t step = 0; step < n_steps; ++step) {
        const double t = grid[step];
        std::vector<double> node_x, node_l;
        if (step == 0) {
            node_x = {std::log(spot)};
            node_l = {local_vol.local_vol(spot, t) / std::sqrt(std::max(h.v0, 1e-8))};
        } else {
            std::iota(order.begin(), order.end(), std::size_t{0});
            std::sort(order.begin(), order.end(), [&](std::size_t a, std::size_t b) { return x[a] < x[b]; });
            node_x.resize(cfg.bins);
            node_l.resize(cfg.bins);
            for (std::size_t b = 0; b < cfg.bins; ++b) {
                const std::size_t lo = b * P / cfg.bins, hi = (b + 1) * P / cfg.bins;
                double sx = 0.0, sv = 0.0;
                for (std::size_t j = lo; j < hi; ++j) {
                    sx += x[order[j]];
                    sv += std::max(v[order[j]], 0.0);
                }
                const double m = static_cast<double>(hi - lo);
                node_x[b] = sx / m;
                const double ev = std::max(sv / m, 1e-8);
                node_l[b] = std::clamp(local_vol.local_vol(std::exp(node_x[b]), t) / std::sqrt(ev), 0.01, 10.0);
            }
        }
        times.push_back(t);
        nodes.push_back(node_x);
        values.push_back(node_l);

        // Evolve particles over [t, t + dt] with the leverage just estimated.
        const double dt = grid[step + 1] - t;
        const double sq = std::sqrt(dt);
        for (std::size_t p = 0; p < P; ++p) {
            const double z1 = norm(rng), z2 = norm(rng);
            const double vp = std::max(v[p], 0.0);
            const double sig = interp_flat(node_x, node_l, x[p]) * std::sqrt(vp);
            x[p] += (rate - dividend - 0.5 * sig * sig) * dt + sig * sq * z1;
            v[p] += h.kappa * (h.theta - vp) * dt + h.xi * std::sqrt(vp) * sq * (h.rho * z1 + rho_bar * z2);
        }
    }
    return LeverageFunction(std::move(times), std::move(nodes), std::move(values));
}

} // namespace qlib::mc
