#include "qlib/pricing/black_scholes.hpp"
#include "qlib/vol/local_vol.hpp"
#include "qlib/vol/ssvi_calibrator.hpp"
#include "qlib/vol/ssvi_surface.hpp"

#include <gtest/gtest.h>

#include <cmath>
#include <random>

using namespace qlib::vol;

namespace {
SSVISurface btc_like_surface(SSVIParams p = {-0.25, 1.2, 0.45}) {
    const std::vector<double> T{0.08, 0.25, 0.5, 1.0};
    const std::vector<double> iv{0.55, 0.58, 0.61, 0.64};
    std::vector<double> th(T.size());
    for (std::size_t i = 0; i < T.size(); ++i) th[i] = iv[i] * iv[i] * T[i];
    return SSVISurface(T, th, p);
}
} // namespace

TEST(SSVI, AtmTotalVarianceMatchesPillars) {
    const auto s = btc_like_surface();
    EXPECT_NEAR(s.total_variance(0.0, 0.25), 0.58 * 0.58 * 0.25, 1e-14);
    EXPECT_NEAR(s.implied_vol(0.0, 1.0), 0.64, 1e-14);
}

TEST(SSVI, AnalyticDerivativesMatchFiniteDifferences) {
    const auto s = btc_like_surface();
    for (double T : {0.05, 0.3, 0.7, 1.5}) {
        for (double k : {-0.8, -0.2, 0.0, 0.3, 1.0}) {
            const double h = 1e-5;
            EXPECT_NEAR(s.dw_dk(k, T), (s.total_variance(k + h, T) - s.total_variance(k - h, T)) / (2 * h), 1e-8);
            EXPECT_NEAR(s.d2w_dk2(k, T),
                        (s.total_variance(k + h, T) - 2 * s.total_variance(k, T) + s.total_variance(k - h, T)) / (h * h),
                        1e-4);
            // dw/dT: theta is piecewise linear, so avoid differencing across a pillar.
            EXPECT_NEAR(s.dw_dT(k, T), (s.total_variance(k, T + h) - s.total_variance(k, T - h)) / (2 * h), 1e-6);
        }
    }
}

TEST(SSVI, ArbitrageFreeRegionHasPositiveDensity) {
    // eta at the bound eta^2 (1+|rho|) = 4: g(k) must stay positive everywhere.
    const double rho = -0.6;
    const auto s = btc_like_surface({rho, 2.0 / std::sqrt(1.0 + std::abs(rho)), 0.5});
    EXPECT_TRUE(s.is_static_arbitrage_free());
    for (double T : {0.01, 0.1, 0.5, 2.0}) {
        for (double k = -3.0; k <= 3.0; k += 0.05) EXPECT_GT(s.butterfly_g(k, T), 0.0) << "k=" << k << " T=" << T;
    }
}

TEST(SSVI, CalibrationRecoversParameters) {
    const SSVIParams truth{-0.35, 1.1, 0.4};
    const auto s = btc_like_surface(truth);
    std::vector<MarketQuote> quotes;
    for (double T : s.expiries()) {
        for (double k = -0.6; k <= 0.61; k += 0.15) {
            quotes.push_back({T, 100.0 * std::exp(k), 100.0, s.implied_vol(k, T), 1.0});
        }
    }
    const auto cal = calibrate_ssvi(s.expiries(), {0.55, 0.58, 0.61, 0.64}, quotes);
    EXPECT_NEAR(cal.surface.params().rho, truth.rho, 1e-4);
    EXPECT_NEAR(cal.surface.params().eta, truth.eta, 1e-4);
    EXPECT_NEAR(cal.surface.params().gamma, truth.gamma, 1e-4);
    EXPECT_LT(cal.rmse_vol, 1e-5);
}

TEST(Dupire, FlatSmileGivesFlatLocalVol) {
    // eta -> 0 makes w(k,T) = theta_T: a flat smile with term structure.
    const std::vector<double> T{0.5, 1.0};
    const std::vector<double> th{0.3 * 0.3 * 0.5, 0.3 * 0.3 * 0.5 + 0.4 * 0.4 * 0.5};
    const DupireLocalVol lv(SSVISurface(T, th, {0.0, 1e-9, 0.5}), 100.0, 0.02, 0.0);
    EXPECT_NEAR(lv.local_vol(80.0, 0.25), 0.3, 1e-6);
    EXPECT_NEAR(lv.local_vol(130.0, 0.75), 0.4, 1e-6); // forward vol between pillars
}

TEST(Dupire, NegativeSkewGivesDownsideLocalVolAboveUpside) {
    const DupireLocalVol lv(btc_like_surface(), 65000.0, 0.03, 0.0);
    EXPECT_GT(lv.local_vol(50000.0, 0.5), lv.local_vol(80000.0, 0.5));
    for (double S : {20000.0, 65000.0, 200000.0}) {
        const double v = lv.local_vol(S, 0.5);
        EXPECT_GT(v, 0.05);
        EXPECT_LT(v, 5.0);
    }
}
