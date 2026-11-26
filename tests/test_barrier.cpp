#include "qlib/pde/barrier_pde.hpp"
#include "qlib/pricing/barrier_analytic.hpp"
#include "qlib/vol/local_vol.hpp"

#include <gtest/gtest.h>

using namespace qlib;
using pricing::BarrierKind;
using pricing::OptionType;

TEST(BarrierAnalytic, FarBarrierEqualsVanilla) {
    const double v = pricing::bs_price(100, 100, 1, 0.03, 0.01, 0.3, OptionType::Call);
    EXPECT_NEAR(pricing::barrier_out_price(100, 100, 1e-6, 1, 0.03, 0.01, 0.3, OptionType::Call,
                                           BarrierKind::DownAndOut), v, 1e-10);
    const double p = pricing::bs_price(100, 100, 1, 0.03, 0.01, 0.3, OptionType::Put);
    EXPECT_NEAR(pricing::barrier_out_price(100, 100, 1e6, 1, 0.03, 0.01, 0.3, OptionType::Put,
                                           BarrierKind::UpAndOut), p, 1e-10);
}

TEST(BarrierAnalytic, OutOptionCheaperThanVanilla) {
    const double v = pricing::bs_price(100, 100, 1, 0.03, 0.0, 0.3, OptionType::Call);
    const double b = pricing::barrier_out_price(100, 100, 85, 1, 0.03, 0.0, 0.3, OptionType::Call,
                                                BarrierKind::DownAndOut);
    EXPECT_GT(b, 0.0);
    EXPECT_LT(b, v);
}

struct PDECase {
    OptionType type;
    BarrierKind kind;
    double strike, barrier, rebate;
};

class BarrierPDEvsAnalytic : public ::testing::TestWithParam<PDECase> {};

TEST_P(BarrierPDEvsAnalytic, Agree) {
    const auto c = GetParam();
    const double S = 100.0, T = 1.0, r = 0.04, q = 0.01, vol = 0.35;
    const vol::FlatVol lv(vol);
    pde::BarrierSpec spec{c.type, c.kind, c.strike, c.barrier, c.rebate, T};
    pde::PDEGridConfig cfg;
    cfg.space_steps = 800;
    cfg.time_steps = 400;
    const double pde_price = pde::price_barrier_pde(S, r, q, spec, lv, cfg);
    const double exact = pricing::barrier_out_price(S, c.strike, c.barrier, T, r, q, vol, c.type, c.kind, c.rebate);
    EXPECT_NEAR(pde_price, exact, 2e-3) << "pde=" << pde_price << " exact=" << exact;
}

INSTANTIATE_TEST_SUITE_P(
    Cases, BarrierPDEvsAnalytic,
    ::testing::Values(PDECase{OptionType::Call, BarrierKind::DownAndOut, 100, 80, 0},
                      PDECase{OptionType::Call, BarrierKind::DownAndOut, 90, 95, 0},
                      PDECase{OptionType::Put, BarrierKind::DownAndOut, 100, 75, 0},
                      PDECase{OptionType::Put, BarrierKind::UpAndOut, 100, 125, 0},
                      PDECase{OptionType::Call, BarrierKind::UpAndOut, 95, 140, 0},
                      PDECase{OptionType::Call, BarrierKind::DownAndOut, 100, 80, 3.0}));
