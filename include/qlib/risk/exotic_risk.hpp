#pragma once
#include "qlib/calib/heston_calibrator.hpp"
#include "qlib/mc/mc_engine.hpp"
#include "qlib/mc/payoffs.hpp"
#include "qlib/vol/local_vol.hpp"
#include "qlib/vol/ssvi_surface.hpp"

#include <memory>
#include <string>
#include <vector>

namespace qlib::risk {

// Everything that defines the market for one valuation date.
struct MarketState {
    double spot{65000.0};
    double rate{0.0};
    double dividend{0.0};
    std::vector<double> expiries;
    std::vector<double> atm_vols;
    vol::SSVIParams ssvi;

    [[nodiscard]] vol::SSVISurface surface() const;
    [[nodiscard]] std::shared_ptr<vol::DupireLocalVol> local_vol() const;
};

struct ModelSettings {
    pricing::HestonParams heston;  // calibrated to the same market
    double lsv_mixing{0.5};        // LSV vol-of-vol = mixing * Heston xi; 0 reproduces local vol
    mc::LSVCalibrationConfig lsv;
};

// A smooth grid of (expiry, strike, vol) quotes sampled from the SSVI surface.
[[nodiscard]] std::vector<calib::VolQuote> market_quotes(const MarketState& m);

[[nodiscard]] calib::HestonCalibration calibrate_heston_to_market(const MarketState& m,
                                                                  const pricing::HestonParams& guess);

// Builds the model ready for pricing; LSV calibrates its leverage function here.
[[nodiscard]] mc::ModelSpec build_model(const MarketState& m, const ModelSettings& s, mc::Model model,
                                        double horizon);

[[nodiscard]] mc::MCResult price_autocallable(const MarketState& m, const ModelSettings& s,
                                              const mc::AutocallableSpec& note, mc::Model model,
                                              const mc::MCConfig& cfg);

struct ExoticGreeks {
    double price{0.0};
    double delta{0.0}; // dV/dS
    double gamma{0.0}; // d2V/dS2
    double vega{0.0};  // dV/d(parallel ATM vol), per 1.00
    double theta{0.0}; // dV/dt per calendar year (surface fixed in time-to-expiry)
    double rho{0.0};   // dV/dr per 1.00
    double vanna{0.0}; // d2V/dS d(ATM vol), per USD per 1.00 vol
    double volga{0.0}; // d2V/d(ATM vol)2, per 1.00 vol squared
};

// Bump-and-reprice Greeks with common random numbers (same seeds in every
// revaluation) so Monte Carlo noise largely cancels in the differences.
// Spot is sticky-moneyness (the smile moves with spot). Vega bumps every ATM
// vol by +1 point and, for Heston/LSV, recalibrates Heston to the bumped surface.
// Vanna comes from the spot ladder repeated on the vol-bumped market; volga from
// a matching -1 point bump. Cost: 9 revaluations, 2 Heston recalibrations.
[[nodiscard]] ExoticGreeks compute_autocallable_greeks(const MarketState& m, const ModelSettings& s,
                                                       const mc::AutocallableSpec& note, mc::Model model,
                                                       const mc::MCConfig& cfg);

struct PnLExplainResult {
    double actual_pnl{0.0};
    double delta_pnl{0.0};
    double gamma_pnl{0.0};
    double vega_pnl{0.0};
    double vanna_pnl{0.0}; // vanna * dS * dvol: the spot/vol cross term
    double volga_pnl{0.0}; // 0.5 * volga * dvol^2
    double theta_pnl{0.0};
    double rho_pnl{0.0};
    double explained_pnl{0.0};
    double unexplained_pnl{0.0};
};

// Second-order Taylor explain of the move from t to t+1, including the spot/vol
// cross term (vanna) and vol convexity (volga).
[[nodiscard]] PnLExplainResult explain_daily_pnl(const ExoticGreeks& t0, double price_t1, double d_spot,
                                                 double d_atm_vol, double d_rate,
                                                 double dt_years = 1.0 / 365.0);

struct ModelPrice {
    std::string model;
    double price{0.0};
    double std_error{0.0};
};

struct ModelReserveReport {
    std::vector<ModelPrice> prices;
    std::string mark_model;
    double mark_price{0.0};
    double spread{0.0};        // max - min across models
    double reserve_short{0.0}; // holder SHORT the note (issuer desk): max(0, max price - mark)
    double reserve_long{0.0};  // holder LONG the note: max(0, mark - min price)
    double max_std_error{0.0}; // largest MC error among the prices, for scale
};

// Prices the note under local vol, pure Heston and LSV at several mixing levels,
// all calibrated to the same vanilla surface. The desk marks with LSV at
// s.lsv_mixing; the reserve is the distance from the mark to the most adverse
// model for the position. Heston's vanilla calibration error is part of the
// spread; see the heston rmse when reading the number.
[[nodiscard]] ModelReserveReport compute_model_reserve(const MarketState& m, const ModelSettings& s,
                                                       const mc::AutocallableSpec& note, const mc::MCConfig& cfg,
                                                       const std::vector<double>& lsv_mixings = {0.25, 0.5, 0.75, 1.0});

} // namespace qlib::risk
