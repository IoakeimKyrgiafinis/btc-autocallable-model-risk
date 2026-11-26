#include "qlib/pricing/barrier_analytic.hpp"

#include "qlib/math/normal.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace qlib::pricing {

double barrier_out_price(double S, double K, double H, double T, double r, double q, double vol,
                         OptionType type, BarrierKind kind, double rebate) {
    if (!(S > 0.0) || !(K > 0.0) || !(H > 0.0) || T < 0.0 || !(vol > 0.0)) {
        throw std::invalid_argument("barrier_out_price: invalid inputs.");
    }
    const bool down = kind == BarrierKind::DownAndOut;
    if (down ? S <= H : S >= H) return rebate; // already knocked out
    if (T == 0.0) {
        return type == OptionType::Call ? std::max(0.0, S - K) : std::max(0.0, K - S);
    }

    using math::norm_cdf;
    const double eta = down ? 1.0 : -1.0;
    const double phi = type == OptionType::Call ? 1.0 : -1.0;
    const double vol2 = vol * vol;
    const double sig_sqrt = vol * std::sqrt(T);
    const double mu = (r - q - 0.5 * vol2) / vol2;
    const double lambda_sq = mu * mu + 2.0 * r / vol2;
    if (lambda_sq < 0.0) throw std::domain_error("barrier_out_price: rebate term undefined for this rate.");
    const double lambda = std::sqrt(lambda_sq);

    const double x1 = std::log(S / K) / sig_sqrt + (1.0 + mu) * sig_sqrt;
    const double x2 = std::log(S / H) / sig_sqrt + (1.0 + mu) * sig_sqrt;
    const double y1 = std::log(H * H / (S * K)) / sig_sqrt + (1.0 + mu) * sig_sqrt;
    const double y2 = std::log(H / S) / sig_sqrt + (1.0 + mu) * sig_sqrt;
    const double z = std::log(H / S) / sig_sqrt + lambda * sig_sqrt;

    const double dq = std::exp(-q * T);
    const double dr = std::exp(-r * T);
    const double hs = H / S;

    const double A = phi * S * dq * norm_cdf(phi * x1) - phi * K * dr * norm_cdf(phi * x1 - phi * sig_sqrt);
    const double B = phi * S * dq * norm_cdf(phi * x2) - phi * K * dr * norm_cdf(phi * x2 - phi * sig_sqrt);
    const double C = phi * S * dq * std::pow(hs, 2.0 * (mu + 1.0)) * norm_cdf(eta * y1) -
                     phi * K * dr * std::pow(hs, 2.0 * mu) * norm_cdf(eta * y1 - eta * sig_sqrt);
    const double D = phi * S * dq * std::pow(hs, 2.0 * (mu + 1.0)) * norm_cdf(eta * y2) -
                     phi * K * dr * std::pow(hs, 2.0 * mu) * norm_cdf(eta * y2 - eta * sig_sqrt);
    const double F = rebate * (std::pow(hs, mu + lambda) * norm_cdf(eta * z) +
                               std::pow(hs, mu - lambda) * norm_cdf(eta * z - 2.0 * eta * lambda * sig_sqrt));

    const bool call = type == OptionType::Call;
    if (down && call) return (K > H) ? A - C + F : B - D + F;
    if (down && !call) return (K > H) ? A - B + C - D + F : F;
    if (!down && call) return (K > H) ? F : A - B + C - D + F;
    return (K > H) ? B - D + F : A - C + F; // up-and-out put
}

} // namespace qlib::pricing
