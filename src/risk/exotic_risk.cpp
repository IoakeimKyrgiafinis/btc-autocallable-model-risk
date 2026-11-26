#include "qlib/risk/exotic_risk.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <stdexcept>

namespace qlib::risk {

vol::SSVISurface MarketState::surface() const {
    if (expiries.size() != atm_vols.size()) throw std::invalid_argument("MarketState: expiries/atm_vols mismatch.");
    std::vector<double> theta(expiries.size());
    for (std::size_t i = 0; i < expiries.size(); ++i) theta[i] = atm_vols[i] * atm_vols[i] * expiries[i];
    return vol::SSVISurface(expiries, theta, ssvi);
}

std::shared_ptr<vol::DupireLocalVol> MarketState::local_vol() const {
    return std::make_shared<vol::DupireLocalVol>(surface(), spot, rate, dividend);
}

std::vector<calib::VolQuote> market_quotes(const MarketState& m) {
    static const std::vector<double> k_grid = {-0.6, -0.4, -0.25, -0.12, 0.0, 0.12, 0.25, 0.4, 0.6};
    return calib::sample_surface(m.surface(), m.spot, m.rate, m.dividend, m.expiries, k_grid);
}

calib::HestonCalibration calibrate_heston_to_market(const MarketState& m, const pricing::HestonParams& guess) {
    return calib::calibrate_heston(m.spot, m.rate, m.dividend, market_quotes(m), guess);
}

mc::ModelSpec build_model(const MarketState& m, const ModelSettings& s, mc::Model model, double horizon) {
    mc::ModelSpec spec;
    spec.model = model;
    spec.heston = s.heston;
    if (model == mc::Model::LocalVol || model == mc::Model::LSV) spec.local_vol = m.local_vol();
    if (model == mc::Model::LSV) {
        if (s.lsv_mixing < 0.0) throw std::invalid_argument("LSV mixing must be non-negative.");
        spec.heston.xi = s.heston.xi * s.lsv_mixing;
        spec.leverage = std::make_shared<mc::LeverageFunction>(mc::calibrate_leverage(
            m.spot, m.rate, m.dividend, horizon, *spec.local_vol, spec.heston, s.lsv));
    }
    return spec;
}

mc::MCResult price_autocallable(const MarketState& m, const ModelSettings& s, const mc::AutocallableSpec& note,
                                mc::Model model, const mc::MCConfig& cfg) {
    const mc::AutocallablePayoff payoff(note);
    const auto spec = build_model(m, s, model, payoff.maturity());
    return mc::price_mc(m.spot, m.rate, m.dividend, payoff, spec, cfg);
}

ExoticGreeks compute_autocallable_greeks(const MarketState& m, const ModelSettings& s,
                                         const mc::AutocallableSpec& note, mc::Model model,
                                         const mc::MCConfig& cfg) {
    auto price = [&](const MarketState& mk, const ModelSettings& st, const mc::AutocallableSpec& n) {
        return price_autocallable(mk, st, n, model, cfg).price;
    };
    const double v0 = price(m, s, note);

    // Delta / gamma: +-1% spot, central differences.
    const double ds = 0.01 * m.spot;
    MarketState up = m, dn = m;
    up.spot += ds;
    dn.spot -= ds;
    const double v_up = price(up, s, note);
    const double v_dn = price(dn, s, note);

    // Vega: +1 vol point on every ATM pillar; Heston recalibrated for SV models.
    const double dvol = 0.01;
    MarketState vb = m;
    for (double& v : vb.atm_vols) v += dvol;
    ModelSettings sb = s;
    if (model != mc::Model::LocalVol) sb.heston = calibrate_heston_to_market(vb, s.heston).params;
    const double v_vol = price(vb, sb, note);

    // Vanna: the spot ladder again on the vol-bumped market (same seeds), so
    // vanna = (delta(vol+) - delta(vol)) / dvol.
    MarketState vb_up = vb, vb_dn = vb;
    vb_up.spot += ds;
    vb_dn.spot -= ds;
    const double v_vol_up = price(vb_up, sb, note);
    const double v_vol_dn = price(vb_dn, sb, note);

    // Volga: matching -1 point bump, Heston recalibrated again.
    MarketState vd = m;
    for (double& v : vd.atm_vols) v -= dvol;
    ModelSettings sd = s;
    if (model != mc::Model::LocalVol) sd.heston = calibrate_heston_to_market(vd, s.heston).params;
    const double v_vol_down = price(vd, sd, note);

    // Rho: +10bp. Heston prices depend on r only through the forward, so its
    // parameters (in moneyness terms) are unchanged.
    const double dr = 0.001;
    MarketState rb = m;
    rb.rate += dr;
    const double v_r = price(rb, s, note);

    // Theta: one calendar day passes, market unchanged in time-to-expiry terms.
    const double dt = 1.0 / 365.0;
    mc::AutocallableSpec rolled = note;
    for (double& t : rolled.obs_times) {
        t -= dt;
        if (!(t > 0.0)) throw std::invalid_argument("Theta: an observation date is less than a day away.");
    }
    const double v_t = price(m, s, rolled);

    return ExoticGreeks{v0,
                        (v_up - v_dn) / (2.0 * ds),
                        (v_up - 2.0 * v0 + v_dn) / (ds * ds),
                        (v_vol - v0) / dvol,
                        (v_t - v0) / dt,
                        (v_r - v0) / dr,
                        ((v_vol_up - v_vol_dn) - (v_up - v_dn)) / (2.0 * ds * dvol),
                        (v_vol - 2.0 * v0 + v_vol_down) / (dvol * dvol)};
}

PnLExplainResult explain_daily_pnl(const ExoticGreeks& g, double price_t1, double d_spot, double d_atm_vol,
                                   double d_rate, double dt_years) {
    PnLExplainResult r;
    r.actual_pnl = price_t1 - g.price;
    r.delta_pnl = g.delta * d_spot;
    r.gamma_pnl = 0.5 * g.gamma * d_spot * d_spot;
    r.vega_pnl = g.vega * d_atm_vol;
    r.vanna_pnl = g.vanna * d_spot * d_atm_vol;
    r.volga_pnl = 0.5 * g.volga * d_atm_vol * d_atm_vol;
    r.theta_pnl = g.theta * dt_years;
    r.rho_pnl = g.rho * d_rate;
    r.explained_pnl = r.delta_pnl + r.gamma_pnl + r.vega_pnl + r.vanna_pnl + r.volga_pnl + r.theta_pnl + r.rho_pnl;
    r.unexplained_pnl = r.actual_pnl - r.explained_pnl;
    return r;
}

ModelReserveReport compute_model_reserve(const MarketState& m, const ModelSettings& s,
                                         const mc::AutocallableSpec& note, const mc::MCConfig& cfg,
                                         const std::vector<double>& lsv_mixings) {
    ModelReserveReport rep;
    auto add = [&](const std::string& name, const mc::MCResult& r) {
        rep.prices.push_back({name, r.price, r.std_error});
        rep.max_std_error = std::max(rep.max_std_error, r.std_error);
    };
    add("LocalVol", price_autocallable(m, s, note, mc::Model::LocalVol, cfg));
    add("Heston", price_autocallable(m, s, note, mc::Model::Heston, cfg));

    char buf[32];
    std::vector<double> mixes = lsv_mixings;
    if (std::none_of(mixes.begin(), mixes.end(), [&](double x) { return std::abs(x - s.lsv_mixing) < 1e-12; })) {
        mixes.push_back(s.lsv_mixing);
    }
    for (double mix : mixes) {
        ModelSettings sm = s;
        sm.lsv_mixing = mix;
        std::snprintf(buf, sizeof(buf), "LSV(mix=%.2f)", mix);
        add(buf, price_autocallable(m, sm, note, mc::Model::LSV, cfg));
        if (std::abs(mix - s.lsv_mixing) < 1e-12) {
            rep.mark_model = buf;
            rep.mark_price = rep.prices.back().price;
        }
    }

    double lo = rep.prices.front().price, hi = lo;
    for (const auto& p : rep.prices) {
        lo = std::min(lo, p.price);
        hi = std::max(hi, p.price);
    }
    rep.spread = hi - lo;
    rep.reserve_short = std::max(0.0, hi - rep.mark_price);
    rep.reserve_long = std::max(0.0, rep.mark_price - lo);
    return rep;
}

} // namespace qlib::risk
