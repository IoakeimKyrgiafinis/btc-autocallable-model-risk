#include "qlib/mc/mc_engine.hpp"
#include "qlib/mc/lsv.hpp"
#include "qlib/mc/payoffs.hpp"
#include "qlib/pricing/barrier_analytic.hpp"
#include "qlib/pricing/heston.hpp"
#include "qlib/vol/local_vol.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <memory>

using namespace qlib;
using pricing::OptionType;

namespace {

std::shared_ptr<vol::DupireLocalVol> btc_local_vol(double spot, double r) {
    const std::vector<double> T{0.08, 0.25, 0.5, 1.0};
    const std::vector<double> iv{0.55, 0.58, 0.61, 0.64};
    std::vector<double> th(T.size());
    for (std::size_t i = 0; i < T.size(); ++i) th[i] = iv[i] * iv[i] * T[i];
    return std::make_shared<vol::DupireLocalVol>(vol::SSVISurface(T, th, {-0.3, 1.2, 0.45}), spot, r, 0.0);
}

mc::MCConfig cfg(std::size_t paths, mc::RngKind kind = mc::RngKind::SobolBrownianBridge) {
    mc::MCConfig c;
    c.num_paths = paths;
    c.rng = kind;
    c.steps_per_year = 252;
    return c;
}

double implied(double price, double S, double K, double T, double r, OptionType t) {
    return pricing::bs_implied_vol(price, S, K, T, r, 0.0, t);
}

} // namespace

TEST(TimeGrid, ContainsEventTimesExactly) {
    const auto g = mc::build_time_grid(1.0, 12, {0.3, 0.5, 1.0});
    EXPECT_DOUBLE_EQ(g.front(), 0.0);
    EXPECT_DOUBLE_EQ(g.back(), 1.0);
    EXPECT_NE(std::find(g.begin(), g.end(), 0.3), g.end());
    EXPECT_TRUE(std::is_sorted(g.begin(), g.end()));
}

TEST(MonteCarlo, FlatVolVanillaMatchesBlackScholes) {
    const double S = 100, K = 105, T = 1.0, r = 0.03, vol = 0.4;
    mc::ModelSpec spec{mc::Model::LocalVol, std::make_shared<vol::FlatVol>(vol), {}, nullptr};
    const mc::EuropeanPayoff call(K, T, OptionType::Call);
    for (auto kind : {mc::RngKind::SobolBrownianBridge, mc::RngKind::PseudoRandomAntithetic}) {
        const auto res = mc::price_mc(S, r, 0.0, call, spec, cfg(1 << 14, kind));
        const double bs = pricing::bs_price(S, K, T, r, 0.0, vol, OptionType::Call);
        EXPECT_NEAR(res.price, bs, 4.0 * res.std_error + 1e-3) << "se=" << res.std_error;
    }
}

TEST(MonteCarlo, QmcBeatsPseudoRandom) {
    mc::ModelSpec spec{mc::Model::LocalVol, std::make_shared<vol::FlatVol>(0.5), {}, nullptr};
    const mc::EuropeanPayoff call(100, 1.0, OptionType::Call);
    const auto q = mc::price_mc(100, 0.0, 0.0, call, spec, cfg(1 << 14));
    const auto p = mc::price_mc(100, 0.0, 0.0, call, spec, cfg(1 << 14, mc::RngKind::PseudoRandomAntithetic));
    EXPECT_LT(q.std_error, 0.5 * p.std_error) << "qmc " << q.std_error << " vs pseudo " << p.std_error;
}

TEST(MonteCarlo, DeterministicForFixedSeed) {
    mc::ModelSpec spec{mc::Model::LocalVol, std::make_shared<vol::FlatVol>(0.5), {}, nullptr};
    const mc::EuropeanPayoff call(100, 0.5, OptionType::Call);
    EXPECT_EQ(mc::price_mc(100, 0, 0, call, spec, cfg(4096)).price, mc::price_mc(100, 0, 0, call, spec, cfg(4096)).price);
}

TEST(MonteCarlo, BarrierWithBridgeCorrectionMatchesAnalytic) {
    const double S = 100, K = 100, H = 85, T = 1.0, r = 0.03, vol = 0.35;
    mc::ModelSpec spec{mc::Model::LocalVol, std::make_shared<vol::FlatVol>(vol), {}, nullptr};
    // Coarse monthly steps: without the bridge correction the bias would be large.
    auto c = cfg(1 << 15);
    c.steps_per_year = 252;
    const mc::BarrierOutPayoff doc(K, H, T, OptionType::Call, pricing::BarrierKind::DownAndOut);
    const auto res = mc::price_mc(S, r, 0.0, doc, spec, c);
    const double exact = pricing::barrier_out_price(S, K, H, T, r, 0.0, vol, OptionType::Call, pricing::BarrierKind::DownAndOut);
    EXPECT_NEAR(res.price, exact, 4.0 * res.std_error + 0.02);
}

TEST(MonteCarlo, HestonMatchesFourierPricer) {
    const pricing::HestonParams h{0.36, 2.0, 0.40, 0.8, -0.6};
    mc::ModelSpec spec{mc::Model::Heston, nullptr, h, nullptr};
    const double S = 100, T = 1.0, r = 0.02;
    auto c = cfg(1 << 15);
    c.steps_per_year = 252;
    for (double K : {80.0, 100.0, 125.0}) {
        const auto type = K < S ? OptionType::Put : OptionType::Call;
        const auto res = mc::price_mc(S, r, 0.0, mc::EuropeanPayoff(K, T, type), spec, c);
        const double exact = pricing::heston_price(S, K, T, r, 0.0, h, type);
        // Full-truncation Euler has a small discretisation bias: compare in vol terms.
        EXPECT_NEAR(implied(res.price, S, K, T, r, type), implied(exact, S, K, T, r, type), 0.004) << "K=" << K;
    }
}

TEST(MonteCarlo, DupireLocalVolRepricesSsviSmile) {
    const double S = 65000, r = 0.03;
    const auto lv = btc_local_vol(S, r);
    mc::ModelSpec spec{mc::Model::LocalVol, lv, {}, nullptr};
    auto c = cfg(1 << 15);
    for (double T : {0.25, 1.0}) {
        const double F = S * std::exp(r * T);
        for (double k : {-0.4, 0.0, 0.3}) {
            const double K = F * std::exp(k);
            const auto type = k < 0 ? OptionType::Put : OptionType::Call;
            const auto res = mc::price_mc(S, r, 0.0, mc::EuropeanPayoff(K, T, type), spec, c);
            EXPECT_NEAR(implied(res.price, S, K, T, r, type), lv->surface().implied_vol(k, T), 0.004)
                << "T=" << T << " k=" << k;
        }
    }
}

TEST(MonteCarlo, LsvRepricesSsviSmile) {
    const double S = 65000, r = 0.03, T = 1.0;
    const auto lv = btc_local_vol(S, r);
    const pricing::HestonParams h{0.36, 2.0, 0.40, 0.8 * 0.5, -0.5};
    mc::LSVCalibrationConfig lc;
    lc.steps_per_year = 252;
    lc.particles = 40000;
    auto lev = std::make_shared<mc::LeverageFunction>(mc::calibrate_leverage(S, r, 0.0, T, *lv, h, lc));
    mc::ModelSpec spec{mc::Model::LSV, lv, h, lev};
    const auto c = cfg(1 << 15);
    const double F = S * std::exp(r * T);
    for (double k : {-0.4, 0.0, 0.3}) {
        const double K = F * std::exp(k);
        const auto type = k < 0 ? OptionType::Put : OptionType::Call;
        const auto res = mc::price_mc(S, r, 0.0, mc::EuropeanPayoff(K, T, type), spec, c);
        EXPECT_NEAR(implied(res.price, S, K, T, r, type), lv->surface().implied_vol(k, T), 0.008) << "k=" << k;
    }
}

TEST(Autocallable, DeterministicPathLogic) {
    mc::AutocallableSpec s;
    s.notional = 100;
    s.initial_spot = 100;
    s.obs_times = {0.5, 1.0};
    s.coupon_rate = 0.05;
    const mc::AutocallablePayoff note(s);
    const std::vector<double> t{0.0, 0.5, 1.0}, vols{0.0, 0.0};

    // Called at the first date: coupon + notional.
    auto o = note.evaluate(t, std::vector<double>{100, 101, 50}, vols, 0.0);
    EXPECT_TRUE(o.early_redeemed);
    EXPECT_DOUBLE_EQ(o.pv, 105.0);
    EXPECT_DOUBLE_EQ(o.life, 0.5);

    // Missed coupon remembered, paid at maturity with the second coupon.
    o = note.evaluate(t, std::vector<double>{100, 75, 90}, vols, 0.0);
    EXPECT_FALSE(o.early_redeemed);
    EXPECT_DOUBLE_EQ(o.pv, 110.0);

    // First coupon paid (90 >= 80), then below KI at maturity: loses with the underlying.
    o = note.evaluate(t, std::vector<double>{100, 90, 60}, vols, 0.0);
    EXPECT_TRUE(o.knocked_in);
    EXPECT_DOUBLE_EQ(o.pv, 5.0 + 60.0);
}
