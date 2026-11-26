#include "qlib/calib/heston_calibrator.hpp"
#include "qlib/pricing/black_scholes.hpp"
#include "qlib/pricing/heston.hpp"

#include <gtest/gtest.h>

#include <cmath>

using namespace qlib;
using pricing::HestonParams;
using pricing::OptionType;

TEST(HestonCF, IsMartingaleNormalised) {
    const HestonParams p{0.3, 1.5, 0.4, 0.9, -0.6};
    const auto v = pricing::heston_cf({0.0, -1.0}, 1.3, p); // E[exp(X_T)] = 1
    EXPECT_NEAR(v.real(), 1.0, 1e-13);
    EXPECT_NEAR(v.imag(), 0.0, 1e-13);
}

TEST(HestonPricer, SmallVolOfVolMatchesBlackScholes) {
    // xi -> 0 with rho = 0: variance is deterministic, integrated variance has a
    // closed form. (With rho != 0 there is a genuine O(rho*xi) skew correction.)
    const HestonParams p{0.25, 3.0, 0.49, 1e-3, 0.0};
    const double S = 100.0, r = 0.03, q = 0.01;
    for (double T : {0.05, 0.5, 2.0}) {
        const double int_var = p.theta * T + (p.v0 - p.theta) * (1.0 - std::exp(-p.kappa * T)) / p.kappa;
        const double vol = std::sqrt(int_var / T);
        for (double K : {60.0, 90.0, 100.0, 115.0, 160.0}) {
            const double bs = pricing::bs_price(S, K, T, r, q, vol, OptionType::Call);
            const double h = pricing::heston_price(S, K, T, r, q, p, OptionType::Call);
            EXPECT_NEAR(h, bs, 2e-4) << "T=" << T << " K=" << K;
        }
    }
}

TEST(HestonPricer, PutCallParityAndSkew) {
    const HestonParams p{0.36, 2.0, 0.4, 1.0, -0.6};
    const double S = 65000, T = 0.5, r = 0.04, q = 0.0;
    const double c = pricing::heston_price(S, 70000, T, r, q, p, OptionType::Call);
    const double put = pricing::heston_price(S, 70000, T, r, q, p, OptionType::Put);
    EXPECT_NEAR(c - put, S - 70000 * std::exp(-r * T), 1e-6);
    // Negative rho -> downside implied vol above upside.
    const double iv_lo = pricing::bs_implied_vol(pricing::heston_price(S, 50000, T, r, q, p, OptionType::Put), S, 50000, T, r, q, OptionType::Put);
    const double iv_hi = pricing::bs_implied_vol(pricing::heston_price(S, 80000, T, r, q, p, OptionType::Call), S, 80000, T, r, q, OptionType::Call);
    EXPECT_GT(iv_lo, iv_hi);
}

TEST(HestonCalibration, RecoversSyntheticParameters) {
    const HestonParams truth{0.30, 2.5, 0.42, 0.9, -0.55};
    const double S = 65000, r = 0.03, q = 0.0;
    std::vector<calib::VolQuote> quotes;
    for (double T : {0.1, 0.25, 0.5, 1.0}) {
        const double F = S * std::exp(r * T);
        for (double k : {-0.4, -0.2, -0.1, 0.0, 0.1, 0.2, 0.4}) {
            const double K = F * std::exp(k * std::sqrt(T));
            const double price = pricing::heston_price(S, K, T, r, q, truth, OptionType::Call);
            quotes.push_back({T, K, pricing::bs_implied_vol(price, S, K, T, r, q, OptionType::Call), 1.0});
        }
    }
    const auto cal = calib::calibrate_heston(S, r, q, quotes, HestonParams{0.4, 1.0, 0.3, 0.5, -0.2});
    EXPECT_LT(cal.rmse_vol, 1e-4);
    EXPECT_NEAR(cal.params.v0, truth.v0, 5e-3);
    EXPECT_NEAR(cal.params.rho, truth.rho, 2e-2);
    EXPECT_NEAR(cal.params.xi, truth.xi, 5e-2);
}

TEST(HestonCalibration, AbsurdWarmStartStaysInBoxAndRecovers) {
    // Regression: on real BTC surfaces (Apr 2020) a warm start from the previous
    // month ran away to kappa ~ 1e6, xi ~ 3e5 and broke LSV. The bounded
    // parameterisation plus the neutral second start must still find the truth.
    const HestonParams truth{0.30, 2.5, 0.42, 0.9, -0.55};
    const double S = 65000, r = 0.03, q = 0.0;
    std::vector<calib::VolQuote> quotes;
    for (double T : {0.1, 0.25, 0.5, 1.0}) {
        const double F = S * std::exp(r * T);
        for (double k : {-0.4, -0.2, -0.1, 0.0, 0.1, 0.2, 0.4}) {
            const double K = F * std::exp(k * std::sqrt(T));
            const double price = pricing::heston_price(S, K, T, r, q, truth, OptionType::Call);
            quotes.push_back({T, K, pricing::bs_implied_vol(price, S, K, T, r, q, OptionType::Call), 1.0});
        }
    }
    const auto cal = calib::calibrate_heston(S, r, q, quotes, HestonParams{50.0, 1e6, 1e-6, 3e5, 0.9});
    EXPECT_LT(cal.rmse_vol, 1e-3);
    EXPECT_LE(cal.params.kappa, 50.0);
    EXPECT_LE(cal.params.xi, 10.0);
    EXPECT_NEAR(cal.params.rho, truth.rho, 5e-2);
}
