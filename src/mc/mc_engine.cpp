#include "qlib/mc/mc_engine.hpp"

#include "qlib/math/brownian_bridge.hpp"
#include "qlib/math/normal.hpp"
#include "qlib/math/sobol.hpp"

#include <algorithm>
#include <cmath>
#include <exception>
#include <mutex>
#include <random>
#include <stdexcept>

namespace qlib::mc {

namespace {

std::uint64_t splitmix64(std::uint64_t x) {
    x += 0x9E3779B97F4A7C15ull;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ull;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBull;
    return x ^ (x >> 31);
}

struct BatchStats {
    double sum{0.0}, sum2{0.0};
    std::size_t samples{0};
    std::size_t paths{0};
    double life{0.0};
    std::size_t early{0}, knocked{0};

    void add_path(const PathOutcome& o) {
        ++paths;
        life += o.life;
        early += o.early_redeemed ? 1u : 0u;
        knocked += o.knocked_in ? 1u : 0u;
    }
    void add_sample(double x) {
        sum += x;
        sum2 += x * x;
        ++samples;
    }
};

void validate(const ModelSpec& m) {
    if (m.model == Model::LocalVol && !m.local_vol) {
        throw std::invalid_argument("Local-vol model needs a local vol surface.");
    }
    if (m.model == Model::LSV && !m.leverage) throw std::invalid_argument("LSV model needs a leverage function.");
    if (m.model != Model::LocalVol) {
        const auto& h = m.heston;
        if (!(h.v0 >= 0.0) || !(h.kappa > 0.0) || !(h.theta > 0.0) || !(h.xi >= 0.0) || !(std::abs(h.rho) < 1.0)) {
            throw std::invalid_argument("Invalid Heston parameters for Monte Carlo.");
        }
    }
}

} // namespace

std::vector<double> build_time_grid(double horizon, std::size_t steps_per_year, const std::vector<double>& event_times) {
    if (!(horizon > 0.0)) throw std::invalid_argument("Simulation horizon must be positive.");
    if (steps_per_year == 0) throw std::invalid_argument("steps_per_year must be positive.");
    const auto n = std::max<std::size_t>(1, static_cast<std::size_t>(std::ceil(horizon * static_cast<double>(steps_per_year) - 1e-9)));
    std::vector<double> g;
    g.reserve(n + 1 + event_times.size());
    for (std::size_t i = 0; i <= n; ++i) g.push_back(horizon * static_cast<double>(i) / static_cast<double>(n));
    for (double e : event_times) {
        if (e > 0.0 && e < horizon) g.push_back(e);
    }
    std::sort(g.begin(), g.end());
    std::vector<double> out;
    out.reserve(g.size());
    for (double t : g) {
        if (out.empty() || t - out.back() > 1e-9) out.push_back(t);
    }
    out.back() = horizon;
    return out;
}

MCResult price_mc(double spot, double rate, double dividend, const PathPayoff& payoff, const ModelSpec& spec,
                  const MCConfig& cfg) {
    validate(spec);
    if (!(spot > 0.0)) throw std::invalid_argument("Spot must be positive.");
    if (cfg.num_paths < 2) throw std::invalid_argument("Need at least two paths.");

    const auto grid = build_time_grid(payoff.maturity(), cfg.steps_per_year, payoff.event_times());
    const std::size_t n = grid.size() - 1;
    const std::size_t factors = spec.model == Model::LocalVol ? 1 : 2;
    const std::size_t dims = n * factors;
    const bool sobol = cfg.rng == RngKind::SobolBrownianBridge;
    const std::size_t batches = std::clamp<std::size_t>(cfg.batches, 1, cfg.num_paths);
    std::size_t per_batch = (cfg.num_paths + batches - 1) / batches;
    if (!sobol && per_batch % 2 == 1) ++per_batch; // whole antithetic pairs

    const math::BrownianBridge bridge(std::vector<double>(grid.begin() + 1, grid.end()));
    const auto& h = spec.heston;
    const double rho_bar = std::sqrt(std::max(0.0, 1.0 - h.rho * h.rho));
    const double drift = rate - dividend;

    std::vector<BatchStats> stats(batches);
    std::exception_ptr error;
    std::mutex error_mutex;

#pragma omp parallel for schedule(dynamic)
    for (long long bi = 0; bi < static_cast<long long>(batches); ++bi) {
        try {
            const auto b = static_cast<std::size_t>(bi);
            std::vector<double> u(dims), z(n), w(dims), spots(n + 1), vols(n);
            auto& st = stats[b];

            auto simulate = [&](double sign) {
                double x = std::log(spot);
                double v = h.v0;
                spots[0] = spot;
                for (std::size_t i = 0; i < n; ++i) {
                    const double t = grid[i];
                    const double dt = grid[i + 1] - t;
                    const double sq = std::sqrt(dt);
                    const double z1 = sign * w[i];
                    double sig = 0.0;
                    if (spec.model == Model::LocalVol) {
                        sig = spec.local_vol->local_vol(spots[i], t);
                    } else {
                        const double z2 = sign * w[n + i];
                        const double vp = std::max(v, 0.0);
                        const double sv = std::sqrt(vp);
                        sig = spec.model == Model::LSV ? (*spec.leverage)(spots[i], t) * sv : sv;
                        v += h.kappa * (h.theta - vp) * dt + h.xi * sv * sq * (h.rho * z1 + rho_bar * z2);
                    }
                    x += (drift - 0.5 * sig * sig) * dt + sig * sq * z1;
                    spots[i + 1] = std::exp(x);
                    vols[i] = sig;
                }
                return payoff.evaluate(grid, spots, vols, rate);
            };

            if (sobol) {
                math::SobolSequence seq(dims, splitmix64(cfg.seed ^ (0xA5A5A5A5ull + b * 0x9E3779B97F4A7C15ull)) | 1u);
                for (std::size_t p = 0; p < per_batch; ++p) {
                    seq.next(u);
                    for (std::size_t f = 0; f < factors; ++f) {
                        // Dimension 2i+f drives bridge point i of factor f, so the
                        // coarse path shape gets the best Sobol dimensions.
                        for (std::size_t i = 0; i < n; ++i) z[i] = math::inv_norm_cdf(u[i * factors + f]);
                        bridge.transform(z, std::span<double>(w).subspan(f * n, n));
                    }
                    const auto o = simulate(1.0);
                    st.add_path(o);
                    st.add_sample(o.pv);
                }
            } else {
                std::mt19937_64 rng(splitmix64(cfg.seed + b));
                std::normal_distribution<double> norm(0.0, 1.0);
                for (std::size_t p = 0; p < per_batch / 2; ++p) {
                    for (auto& wi : w) wi = norm(rng);
                    const auto o1 = simulate(1.0);
                    const auto o2 = simulate(-1.0); // same draws, mirrored
                    st.add_path(o1);
                    st.add_path(o2);
                    st.add_sample(0.5 * (o1.pv + o2.pv));
                }
            }
        } catch (...) {
            const std::lock_guard<std::mutex> lock(error_mutex);
            if (!error) error = std::current_exception();
        }
    }
    if (error) std::rethrow_exception(error);

    BatchStats tot;
    for (const auto& s : stats) {
        tot.sum += s.sum;
        tot.sum2 += s.sum2;
        tot.samples += s.samples;
        tot.paths += s.paths;
        tot.life += s.life;
        tot.early += s.early;
        tot.knocked += s.knocked;
    }
    const double mean = tot.sum / static_cast<double>(tot.samples);
    double se = 0.0;
    if (sobol && batches > 1) {
        double acc = 0.0;
        for (const auto& s : stats) {
            const double m = s.sum / static_cast<double>(s.samples);
            acc += (m - mean) * (m - mean);
        }
        se = std::sqrt(acc / static_cast<double>(batches - 1) / static_cast<double>(batches));
    } else {
        const double ns = static_cast<double>(tot.samples);
        const double var = std::max(0.0, (tot.sum2 / ns - mean * mean) * ns / (ns - 1.0));
        se = std::sqrt(var / ns);
    }

    const double np = static_cast<double>(tot.paths);
    return MCResult{mean, se, tot.life / np, static_cast<double>(tot.early) / np,
                    static_cast<double>(tot.knocked) / np, tot.paths};
}

} // namespace qlib::mc
