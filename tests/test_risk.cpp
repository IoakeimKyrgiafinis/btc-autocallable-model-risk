#include "qlib/risk/exotic_risk.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>

using namespace qlib;

namespace {

risk::MarketState market() {
    risk::MarketState m;
    m.spot = 65000;
    m.rate = 0.03;
    m.expiries = {0.08, 0.25, 0.5, 1.0};
    m.atm_vols = {0.55, 0.58, 0.61, 0.64};
    m.ssvi = {-0.3, 1.2, 0.45};
    return m;
}

mc::AutocallableSpec note() {
    mc::AutocallableSpec s;
    s.initial_spot = 65000;
    s.obs_times = {0.25, 0.5, 0.75, 1.0};
    s.coupon_rate = 0.045;
    return s;
}

mc::MCConfig fast() {
    mc::MCConfig c;
    c.num_paths = 1 << 13;
    c.steps_per_year = 52;
    return c;
}

risk::ModelSettings settings() {
    risk::ModelSettings s;
    s.heston = {0.33, 2.0, 0.42, 0.8, -0.4};
    s.lsv.steps_per_year = 52;
    s.lsv.particles = 10000;
    return s;
}

} // namespace

TEST(PnLExplain, TaylorArithmetic) {
    const risk::ExoticGreeks g{100.0, 0.5, 0.01, -20.0, -3.65, 10.0, 0.3, 40.0};
    const auto r = risk::explain_daily_pnl(g, 99.0, -2.0, 0.01, 0.0, 1.0 / 365.0);
    EXPECT_DOUBLE_EQ(r.actual_pnl, -1.0);
    EXPECT_DOUBLE_EQ(r.delta_pnl, -1.0);
    EXPECT_DOUBLE_EQ(r.gamma_pnl, 0.02);
    EXPECT_DOUBLE_EQ(r.vega_pnl, -0.2);
    EXPECT_NEAR(r.vanna_pnl, 0.3 * -2.0 * 0.01, 1e-15);
    EXPECT_NEAR(r.volga_pnl, 0.5 * 40.0 * 0.01 * 0.01, 1e-15);
    EXPECT_NEAR(r.theta_pnl, -0.01, 1e-15);
    EXPECT_NEAR(r.unexplained_pnl, r.actual_pnl - r.explained_pnl, 1e-15);
}

TEST(ModelReserve, ZeroMixingLsvEqualsLocalVol) {
    // With zero vol-of-vol the LSV variance is deterministic and the leverage
    // turns it back into local vol, so the two prices must agree.
    auto s = settings();
    s.lsv_mixing = 0.0;
    const auto lv = risk::price_autocallable(market(), s, note(), mc::Model::LocalVol, fast());
    const auto lsv = risk::price_autocallable(market(), s, note(), mc::Model::LSV, fast());
    EXPECT_NEAR(lsv.price, lv.price, 0.15) << "lv=" << lv.price << " lsv=" << lsv.price;
}

TEST(ModelReserve, ReportIsConsistent) {
    const auto rep = risk::compute_model_reserve(market(), settings(), note(), fast(), {0.5, 1.0});
    ASSERT_EQ(rep.prices.size(), 4u);
    EXPECT_EQ(rep.mark_model, "LSV(mix=0.50)");
    double lo = 1e300, hi = -1e300;
    for (const auto& p : rep.prices) {
        lo = std::min(lo, p.price);
        hi = std::max(hi, p.price);
        EXPECT_GT(p.price, 50.0);
        EXPECT_LT(p.price, 120.0);
    }
    EXPECT_NEAR(rep.spread, hi - lo, 1e-12);
    EXPECT_NEAR(rep.reserve_short, hi - rep.mark_price, 1e-12);
    EXPECT_NEAR(rep.reserve_long, rep.mark_price - lo, 1e-12);
}

TEST(Greeks, AutocallableSigns) {
    const auto g = risk::compute_autocallable_greeks(market(), settings(), note(), mc::Model::LocalVol, fast());
    EXPECT_GT(g.delta, 0.0); // investor is short a down-and-in put
    EXPECT_LT(g.vega, 0.0);  // ... so higher vol hurts the note
    EXPECT_TRUE(std::isfinite(g.gamma));
    EXPECT_TRUE(std::isfinite(g.theta));
}
