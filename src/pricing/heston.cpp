#include "qlib/pricing/heston.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <numbers>
#include <stdexcept>

namespace qlib::pricing {

namespace {

constexpr int kGLOrder = 32;
constexpr int kPanels = 16;

struct GaussLegendre {
    std::array<double, kGLOrder> x{};
    std::array<double, kGLOrder> w{};
    GaussLegendre() {
        // Nodes/weights on [-1, 1] by Newton iteration on P_n.
        for (int i = 0; i < kGLOrder; ++i) {
            double z = std::cos(std::numbers::pi * (i + 0.75) / (kGLOrder + 0.5));
            double dp = 0.0;
            for (int it = 0; it < 100; ++it) {
                double p0 = 1.0, p1 = 0.0;
                for (int j = 1; j <= kGLOrder; ++j) {
                    const double p2 = p1;
                    p1 = p0;
                    p0 = ((2.0 * j - 1.0) * z * p1 - (j - 1.0) * p2) / j;
                }
                dp = kGLOrder * (z * p0 - p1) / (z * z - 1.0);
                const double dz = p0 / dp;
                z -= dz;
                if (std::abs(dz) < 1e-15) break;
            }
            x[static_cast<std::size_t>(i)] = z;
            w[static_cast<std::size_t>(i)] = 2.0 / ((1.0 - z * z) * dp * dp);
        }
    }
};

const GaussLegendre& gauss_legendre() {
    static const GaussLegendre gl;
    return gl;
}

void validate(const HestonParams& p) {
    if (!(p.v0 >= 0.0) || !(p.kappa > 0.0) || !(p.theta > 0.0) || !(p.xi > 0.0) ||
        !(p.rho > -1.0 && p.rho < 1.0)) {
        throw std::invalid_argument("Invalid Heston parameters.");
    }
}

} // namespace

std::complex<double> heston_cf(std::complex<double> u, double T, const HestonParams& p) {
    using cd = std::complex<double>;
    const cd i(0.0, 1.0);
    const cd iu = i * u;
    const double xi2 = p.xi * p.xi;
    const cd beta = p.kappa - p.rho * p.xi * iu;
    const cd d = std::sqrt(beta * beta + xi2 * (iu + u * u));
    const cd g = (beta - d) / (beta + d);
    const cd e = std::exp(-d * T);
    const cd D = (beta - d) / xi2 * (1.0 - e) / (1.0 - g * e);
    const cd C = p.kappa * p.theta / xi2 * ((beta - d) * T - 2.0 * std::log((1.0 - g * e) / (1.0 - g)));
    return std::exp(C + D * p.v0);
}

std::vector<double> heston_call_prices(double spot, double rate, double dividend, double expiry,
                                       std::span<const double> strikes, const HestonParams& p) {
    validate(p);
    if (!(spot > 0.0) || !(expiry > 0.0)) throw std::invalid_argument("Heston: spot and expiry must be positive.");

    const double fwd = spot * std::exp((rate - dividend) * expiry);
    const double df_r = std::exp(-rate * expiry);
    const double df_q = std::exp(-dividend * expiry);

    // Map u in [0, inf) to x in [0, 1): u = scale * x / (1 - x). The scale tracks
    // the width of the characteristic function, ~ 1 / sqrt(total variance).
    const double w_ref = std::max(0.5 * (p.v0 + p.theta) * expiry, 1e-4);
    const double scale = 1.0 / std::sqrt(w_ref);

    const auto& gl = gauss_legendre();
    const std::size_t n_nodes = static_cast<std::size_t>(kGLOrder * kPanels);
    std::vector<double> u_nodes(n_nodes), weights(n_nodes);
    std::vector<std::complex<double>> cf_vals(n_nodes);
    const double panel = 1.0 / kPanels;
    for (int pnl = 0; pnl < kPanels; ++pnl) {
        const double a = pnl * panel;
        for (int j = 0; j < kGLOrder; ++j) {
            const auto idx = static_cast<std::size_t>(pnl * kGLOrder + j);
            const double x = a + 0.5 * panel * (gl.x[static_cast<std::size_t>(j)] + 1.0);
            const double u = scale * x / (1.0 - x);
            const double jac = scale / ((1.0 - x) * (1.0 - x));
            u_nodes[idx] = u;
            weights[idx] = 0.5 * panel * gl.w[static_cast<std::size_t>(j)] * jac / (u * u + 0.25);
            cf_vals[idx] = heston_cf(std::complex<double>(u, -0.5), expiry, p);
        }
    }

    std::vector<double> prices(strikes.size());
    for (std::size_t s = 0; s < strikes.size(); ++s) {
        const double K = strikes[s];
        if (!(K > 0.0)) throw std::invalid_argument("Heston: strikes must be positive.");
        const double k = std::log(fwd / K);
        double integral = 0.0;
        for (std::size_t n = 0; n < n_nodes; ++n) {
            const std::complex<double> e(std::cos(u_nodes[n] * k), std::sin(u_nodes[n] * k));
            integral += weights[n] * (e * cf_vals[n]).real();
        }
        // Lewis: C = S e^{-qT} - sqrt(S K) e^{-(r+q)T/2} / pi * integral
        const double call = spot * df_q - std::sqrt(spot * K) * std::sqrt(df_r * df_q) / std::numbers::pi * integral;
        const double intrinsic = std::max(0.0, spot * df_q - K * df_r);
        prices[s] = std::max(call, intrinsic);
    }
    return prices;
}

double heston_price(double spot, double strike, double expiry, double rate, double dividend,
                    const HestonParams& p, OptionType type) {
    const double K[1] = {strike};
    const double call = heston_call_prices(spot, rate, dividend, expiry, K, p)[0];
    if (type == OptionType::Call) return call;
    return call - spot * std::exp(-dividend * expiry) + strike * std::exp(-rate * expiry);
}

} // namespace qlib::pricing
