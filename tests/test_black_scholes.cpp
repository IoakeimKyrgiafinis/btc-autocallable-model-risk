#include "qlib/math/normal.hpp"
#include "qlib/pricing/black_scholes.hpp"

#include <gtest/gtest.h>

#include <cmath>
#include <stdexcept>

using namespace qlib::pricing;

TEST(Normal, InverseCdfRoundTrip) {
    for (double u : {1e-12, 1e-6, 0.01, 0.2, 0.5, 0.8, 0.99, 1 - 1e-6}) {
        EXPECT_NEAR(qlib::math::norm_cdf(qlib::math::inv_norm_cdf(u)), u, 1e-14 + 1e-12 * u);
    }
    EXPECT_DOUBLE_EQ(qlib::math::inv_norm_cdf(0.5), 0.0);
}

TEST(BlackScholes, PutCallParityAndImpliedVolRoundTrip) {
    const double S = 65000.0, K = 70000.0, T = 0.25, r = 0.05, q = 0.01, vol = 0.65;
    const double call = bs_price(S, K, T, r, q, vol, OptionType::Call);
    const double put = bs_price(S, K, T, r, q, vol, OptionType::Put);
    EXPECT_NEAR(call - put, S * std::exp(-q * T) - K * std::exp(-r * T), 1e-8);
    EXPECT_NEAR(bs_implied_vol(call, S, K, T, r, q, OptionType::Call), vol, 1e-9);
    EXPECT_NEAR(bs_implied_vol(put, S, K, T, r, q, OptionType::Put), vol, 1e-9);
}

TEST(BlackScholes, ImpliedVolHandlesCryptoLevels) {
    for (double vol : {0.05, 0.8, 1.5, 3.0}) {
        const double p = bs_price(100.0, 130.0, 0.1, 0.0, 0.0, vol, OptionType::Call);
        EXPECT_NEAR(bs_implied_vol(p, 100.0, 130.0, 0.1, 0.0, 0.0, OptionType::Call), vol, 1e-8);
    }
}

TEST(BlackScholes, ImpliedVolRejectsArbitrage) {
    EXPECT_THROW((void)bs_implied_vol(0.0, 100, 100, 1, 0, 0, OptionType::Call), std::domain_error);
    EXPECT_THROW((void)bs_implied_vol(101.0, 100, 100, 1, 0, 0, OptionType::Call), std::domain_error);
}

TEST(BlackScholes, GreeksMatchFiniteDifferences) {
    const double S = 100.0, K = 95.0, T = 0.7, r = 0.03, q = 0.01, vol = 0.25;
    for (auto type : {OptionType::Call, OptionType::Put}) {
        const Greeks g = bs_greeks(S, K, T, r, q, vol, type);
        auto p = [&](double s, double t, double rr, double v) { return bs_price(s, K, t, rr, q, v, type); };
        const double h = 1e-3;
        EXPECT_NEAR(g.delta, (p(S + h, T, r, vol) - p(S - h, T, r, vol)) / (2 * h), 1e-7);
        EXPECT_NEAR(g.gamma, (p(S + h, T, r, vol) - 2 * p(S, T, r, vol) + p(S - h, T, r, vol)) / (h * h), 1e-5);
        EXPECT_NEAR(g.vega, (p(S, T, r, vol + 1e-5) - p(S, T, r, vol - 1e-5)) / 2e-5, 1e-5);
        EXPECT_NEAR(g.rho, (p(S, T, r + 1e-5, vol) - p(S, T, r - 1e-5, vol)) / 2e-5, 1e-5);
        // theta = dV/dt = -dV/dT
        EXPECT_NEAR(g.theta, -(p(S, T + 1e-5, r, vol) - p(S, T - 1e-5, r, vol)) / 2e-5, 1e-5);
    }
}
