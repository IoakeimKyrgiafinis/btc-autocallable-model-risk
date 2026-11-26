// End-to-end desk run on a synthetic BTC market:
// SSVI fit -> Dupire -> Heston calibration -> validation checks ->
// autocallable model reserve -> Greeks -> one-day P&L explain.
#include "qlib/pde/barrier_pde.hpp"
#include "qlib/pricing/barrier_analytic.hpp"
#include "qlib/risk/exotic_risk.hpp"
#include "qlib/vol/ssvi_calibrator.hpp"

#include <chrono>
#include <cmath>
#include <cstdio>
#include <random>

using namespace qlib;

namespace {
double seconds_since(std::chrono::steady_clock::time_point t0) {
    return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
}
} // namespace

int main() {
    const auto t_start = std::chrono::steady_clock::now();
    const double spot = 65000.0, rate = 0.03, div = 0.0;
    const std::vector<double> expiries{0.08, 0.25, 0.5, 1.0};
    const std::vector<double> atm_vols{0.55, 0.58, 0.61, 0.64};

    // 1. Synthetic noisy quotes from a "true" SSVI surface, then fit.
    std::vector<double> th(expiries.size());
    for (std::size_t i = 0; i < th.size(); ++i) th[i] = atm_vols[i] * atm_vols[i] * expiries[i];
    const vol::SSVISurface truth(expiries, th, {-0.30, 1.20, 0.45});
    std::mt19937_64 rng(1);
    std::normal_distribution<double> noise(0.0, 0.004); // 0.4 vol point quote noise
    std::vector<vol::MarketQuote> quotes;
    for (double T : expiries) {
        const double F = spot * std::exp(rate * T);
        for (double k = -0.6; k <= 0.61; k += 0.1) {
            const double kk = k * std::sqrt(T);
            quotes.push_back({T, F * std::exp(kk), F, truth.implied_vol(kk, T) + noise(rng), 1.0});
        }
    }
    const auto ssvi = vol::calibrate_ssvi(expiries, atm_vols, quotes);
    const auto& sp = ssvi.surface.params();
    std::printf("SSVI fit   rho=%.3f eta=%.3f gamma=%.3f  rmse=%.2f vol pts  arb-free=%s\n", sp.rho, sp.eta,
                sp.gamma, 100 * ssvi.rmse_vol, ssvi.surface.is_static_arbitrage_free() ? "yes" : "NO");

    risk::MarketState mkt{spot, rate, div, expiries, atm_vols, sp};

    // 2. Heston calibrated to the same surface.
    const auto hc = risk::calibrate_heston_to_market(mkt, {0.36, 2.0, 0.40, 0.8, -0.4});
    const auto& h = hc.params;
    std::printf("Heston fit v0=%.3f kappa=%.2f theta=%.3f xi=%.2f rho=%.2f  rmse=%.2f vol pts\n", h.v0, h.kappa,
                h.theta, h.xi, h.rho, 100 * hc.rmse_vol);

    // 3. Validation: PDE vs MC for a down-and-out call under Dupire local vol.
    const auto lv = mkt.local_vol();
    pde::BarrierSpec bspec{pricing::OptionType::Call, pricing::BarrierKind::DownAndOut, 65000, 52000, 0.0, 0.5};
    const double pde_px = pde::price_barrier_pde(spot, rate, div, bspec, *lv, {800, 400});
    mc::MCConfig mcfg;
    mcfg.num_paths = 1 << 16;
    const auto mc_px = mc::price_mc(spot, rate, div,
                                    mc::BarrierOutPayoff(65000, 52000, 0.5, pricing::OptionType::Call,
                                                         pricing::BarrierKind::DownAndOut),
                                    mc::ModelSpec{mc::Model::LocalVol, lv, {}, nullptr}, mcfg);
    std::printf("DOC 6M K=65k B=52k under local vol:  PDE %.2f  |  MC %.2f +- %.2f\n", pde_px, mc_px.price,
                mc_px.std_error);

    // 4. Phoenix autocallable: model reserve.
    mc::AutocallableSpec note;
    note.initial_spot = spot;
    note.obs_times = {0.25, 0.5, 0.75, 1.0};
    note.coupon_rate = 0.045;
    risk::ModelSettings settings;
    settings.heston = h;
    settings.lsv_mixing = 0.5;

    mc::MCConfig cfg;
    cfg.num_paths = 1 << 15;
    const auto rep = risk::compute_model_reserve(mkt, settings, note, cfg);
    std::printf("\nPhoenix autocallable, 1Y quarterly, notional 100\n");
    for (const auto& p : rep.prices) std::printf("  %-15s %8.4f  (+- %.4f)\n", p.model.c_str(), p.price, p.std_error);
    std::printf("  mark %s = %.4f, spread %.4f\n", rep.mark_model.c_str(), rep.mark_price, rep.spread);
    std::printf("  reserve if desk is short the note: %.4f   long: %.4f\n", rep.reserve_short, rep.reserve_long);

    // 5. Greeks under the marking model and a one-day explain.
    const auto g = risk::compute_autocallable_greeks(mkt, settings, note, mc::Model::LSV, cfg);
    std::printf("\nGreeks (LSV): price %.4f delta %.6f/USD gamma %.3e vega %.3f theta %.3f/yr rho %.3f\n", g.price,
                g.delta, g.gamma, g.vega, g.theta, g.rho);
    std::printf("              vanna %.3e /USD/vol  volga %.3f\n", g.vanna, g.volga);

    const double d_spot = -0.04 * spot, d_vol = 0.03, dt = 1.0 / 365.0;
    risk::MarketState mkt1 = mkt;
    mkt1.spot += d_spot;
    for (double& v : mkt1.atm_vols) v += d_vol;
    risk::ModelSettings s1 = settings;
    s1.heston = risk::calibrate_heston_to_market(mkt1, h).params;
    mc::AutocallableSpec note1 = note;
    for (double& t : note1.obs_times) t -= dt;
    const double v1 = risk::price_autocallable(mkt1, s1, note1, mc::Model::LSV, cfg).price;
    const auto pnl = risk::explain_daily_pnl(g, v1, d_spot, d_vol, 0.0, dt);
    std::printf("\nDay move: spot -4%%, ATM vols +3 pts\n");
    std::printf("  actual %+.4f | delta %+.4f gamma %+.4f vega %+.4f vanna %+.4f volga %+.4f theta %+.4f"
                " | unexplained %+.4f\n",
                pnl.actual_pnl, pnl.delta_pnl, pnl.gamma_pnl, pnl.vega_pnl, pnl.vanna_pnl, pnl.volga_pnl,
                pnl.theta_pnl, pnl.unexplained_pnl);
    std::printf("\nTotal run time %.1f s\n", seconds_since(t_start));
    return 0;
}
