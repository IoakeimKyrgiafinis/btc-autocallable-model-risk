#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include "qlib/calib/heston_calibrator.hpp"
#include "qlib/math/sobol.hpp"
#include "qlib/mc/lsv.hpp"
#include "qlib/mc/mc_engine.hpp"
#include "qlib/mc/payoffs.hpp"
#include "qlib/pde/barrier_pde.hpp"
#include "qlib/pricing/barrier_analytic.hpp"
#include "qlib/pricing/black_scholes.hpp"
#include "qlib/pricing/heston.hpp"
#include "qlib/risk/exotic_risk.hpp"
#include "qlib/vol/local_vol.hpp"
#include "qlib/vol/ssvi_calibrator.hpp"
#include "qlib/vol/ssvi_surface.hpp"

namespace py = pybind11;
using namespace qlib;

PYBIND11_MODULE(_qlib, m) {
    m.doc() = "qlib: C++20 exotic-derivatives pricing, PDE/MC engines and model-reserve tools";

    // ---------------- pricing ----------------
    py::enum_<pricing::OptionType>(m, "OptionType")
        .value("Call", pricing::OptionType::Call)
        .value("Put", pricing::OptionType::Put);
    py::enum_<pricing::BarrierKind>(m, "BarrierKind")
        .value("DownAndOut", pricing::BarrierKind::DownAndOut)
        .value("UpAndOut", pricing::BarrierKind::UpAndOut);

    py::class_<pricing::Greeks>(m, "Greeks")
        .def_readonly("price", &pricing::Greeks::price)
        .def_readonly("delta", &pricing::Greeks::delta)
        .def_readonly("gamma", &pricing::Greeks::gamma)
        .def_readonly("vega", &pricing::Greeks::vega)
        .def_readonly("theta", &pricing::Greeks::theta)
        .def_readonly("rho", &pricing::Greeks::rho);

    m.def("bs_price", &pricing::bs_price, py::arg("spot"), py::arg("strike"), py::arg("expiry"), py::arg("rate"),
          py::arg("dividend"), py::arg("vol"), py::arg("type"));
    m.def("bs_greeks", &pricing::bs_greeks, py::arg("spot"), py::arg("strike"), py::arg("expiry"), py::arg("rate"),
          py::arg("dividend"), py::arg("vol"), py::arg("type"));
    m.def("bs_implied_vol", &pricing::bs_implied_vol, py::arg("target_price"), py::arg("spot"), py::arg("strike"),
          py::arg("expiry"), py::arg("rate"), py::arg("dividend"), py::arg("type"), py::arg("tol") = 1e-10,
          py::arg("max_iter") = 200);
    m.def("barrier_out_price", &pricing::barrier_out_price, py::arg("spot"), py::arg("strike"), py::arg("barrier"),
          py::arg("expiry"), py::arg("rate"), py::arg("dividend"), py::arg("vol"), py::arg("type"), py::arg("kind"),
          py::arg("rebate") = 0.0);

    py::class_<pricing::HestonParams>(m, "HestonParams")
        .def(py::init([](double v0, double kappa, double theta, double xi, double rho) {
                 return pricing::HestonParams{v0, kappa, theta, xi, rho};
             }),
             py::arg("v0") = 0.36, py::arg("kappa") = 2.0, py::arg("theta") = 0.36, py::arg("xi") = 0.8,
             py::arg("rho") = -0.5)
        .def_readwrite("v0", &pricing::HestonParams::v0)
        .def_readwrite("kappa", &pricing::HestonParams::kappa)
        .def_readwrite("theta", &pricing::HestonParams::theta)
        .def_readwrite("xi", &pricing::HestonParams::xi)
        .def_readwrite("rho", &pricing::HestonParams::rho)
        .def("__repr__", [](const pricing::HestonParams& p) {
            return "HestonParams(v0=" + std::to_string(p.v0) + ", kappa=" + std::to_string(p.kappa) +
                   ", theta=" + std::to_string(p.theta) + ", xi=" + std::to_string(p.xi) +
                   ", rho=" + std::to_string(p.rho) + ")";
        });
    m.def("heston_price", &pricing::heston_price, py::arg("spot"), py::arg("strike"), py::arg("expiry"),
          py::arg("rate"), py::arg("dividend"), py::arg("params"), py::arg("type"));

    // ---------------- vol surfaces ----------------
    py::class_<vol::SSVIParams>(m, "SSVIParams")
        .def(py::init([](double rho, double eta, double gamma) { return vol::SSVIParams{rho, eta, gamma}; }),
             py::arg("rho") = -0.3, py::arg("eta") = 1.0, py::arg("gamma") = 0.5)
        .def_readwrite("rho", &vol::SSVIParams::rho)
        .def_readwrite("eta", &vol::SSVIParams::eta)
        .def_readwrite("gamma", &vol::SSVIParams::gamma);

    py::class_<vol::SSVISurface>(m, "SSVISurface")
        .def(py::init<std::vector<double>, std::vector<double>, vol::SSVIParams>(), py::arg("expiries"),
             py::arg("atm_total_vars"), py::arg("params"))
        .def("total_variance", &vol::SSVISurface::total_variance, py::arg("k"), py::arg("T"))
        .def("implied_vol", &vol::SSVISurface::implied_vol, py::arg("k"), py::arg("T"))
        .def("butterfly_g", &vol::SSVISurface::butterfly_g, py::arg("k"), py::arg("T"))
        .def("is_static_arbitrage_free", &vol::SSVISurface::is_static_arbitrage_free)
        .def_property_readonly("params", &vol::SSVISurface::params);

    py::class_<vol::MarketQuote>(m, "MarketQuote")
        .def(py::init([](double T, double K, double F, double iv, double w) { return vol::MarketQuote{T, K, F, iv, w}; }),
             py::arg("expiry"), py::arg("strike"), py::arg("forward"), py::arg("implied_vol"), py::arg("weight") = 1.0)
        .def_readonly("expiry", &vol::MarketQuote::expiry)
        .def_readonly("strike", &vol::MarketQuote::strike)
        .def_readonly("forward", &vol::MarketQuote::forward)
        .def_readonly("implied_vol", &vol::MarketQuote::implied_vol)
        .def_readonly("weight", &vol::MarketQuote::weight);
    py::class_<vol::SSVICalibration>(m, "SSVICalibration")
        .def_readonly("surface", &vol::SSVICalibration::surface)
        .def_readonly("rmse_vol", &vol::SSVICalibration::rmse_vol)
        .def_readonly("iterations", &vol::SSVICalibration::iterations)
        .def_readonly("converged", &vol::SSVICalibration::converged);
    m.def("calibrate_ssvi", &vol::calibrate_ssvi, py::arg("expiries"), py::arg("atm_vols"), py::arg("quotes"),
          py::arg("max_iter") = 2000, py::arg("tol") = 1e-14);

    py::class_<vol::LocalVolSurface, std::shared_ptr<vol::LocalVolSurface>>(m, "LocalVolSurface")
        .def("local_vol", &vol::LocalVolSurface::local_vol, py::arg("spot"), py::arg("t"));
    py::class_<vol::FlatVol, vol::LocalVolSurface, std::shared_ptr<vol::FlatVol>>(m, "FlatVol")
        .def(py::init<double>(), py::arg("sigma"));
    py::class_<vol::DupireLocalVol, vol::LocalVolSurface, std::shared_ptr<vol::DupireLocalVol>>(m, "DupireLocalVol")
        .def(py::init<vol::SSVISurface, double, double, double>(), py::arg("surface"), py::arg("spot"),
             py::arg("rate"), py::arg("dividend"))
        .def_property_readonly("surface", &vol::DupireLocalVol::surface);

    // ---------------- calibration ----------------
    py::class_<calib::VolQuote>(m, "VolQuote")
        .def(py::init([](double T, double K, double iv, double w) { return calib::VolQuote{T, K, iv, w}; }),
             py::arg("expiry"), py::arg("strike"), py::arg("implied_vol"), py::arg("weight") = 1.0)
        .def_readonly("expiry", &calib::VolQuote::expiry)
        .def_readonly("strike", &calib::VolQuote::strike)
        .def_readonly("implied_vol", &calib::VolQuote::implied_vol);
    py::class_<calib::HestonCalibration>(m, "HestonCalibration")
        .def_readonly("params", &calib::HestonCalibration::params)
        .def_readonly("rmse_vol", &calib::HestonCalibration::rmse_vol)
        .def_readonly("iterations", &calib::HestonCalibration::iterations)
        .def_readonly("converged", &calib::HestonCalibration::converged);
    m.def("calibrate_heston", &calib::calibrate_heston, py::arg("spot"), py::arg("rate"), py::arg("dividend"),
          py::arg("quotes"), py::arg("initial_guess"), py::arg("max_iter") = 100);

    // ---------------- PDE ----------------
    py::class_<pde::BarrierSpec>(m, "BarrierSpec")
        .def(py::init<>())
        .def_readwrite("type", &pde::BarrierSpec::type)
        .def_readwrite("kind", &pde::BarrierSpec::kind)
        .def_readwrite("strike", &pde::BarrierSpec::strike)
        .def_readwrite("barrier", &pde::BarrierSpec::barrier)
        .def_readwrite("rebate", &pde::BarrierSpec::rebate)
        .def_readwrite("expiry", &pde::BarrierSpec::expiry);
    py::class_<pde::PDEGridConfig>(m, "PDEGridConfig")
        .def(py::init<>())
        .def_readwrite("space_steps", &pde::PDEGridConfig::space_steps)
        .def_readwrite("time_steps", &pde::PDEGridConfig::time_steps)
        .def_readwrite("std_dev_width", &pde::PDEGridConfig::std_dev_width)
        .def_readwrite("rannacher_steps", &pde::PDEGridConfig::rannacher_steps);
    m.def("price_barrier_pde", &pde::price_barrier_pde, py::arg("spot"), py::arg("rate"), py::arg("dividend"),
          py::arg("spec"), py::arg("local_vol"), py::arg("cfg") = pde::PDEGridConfig{});

    // ---------------- Monte Carlo ----------------
    py::class_<mc::PathPayoff, std::shared_ptr<mc::PathPayoff>>(m, "PathPayoff")
        .def_property_readonly("maturity", &mc::PathPayoff::maturity);
    py::class_<mc::EuropeanPayoff, mc::PathPayoff, std::shared_ptr<mc::EuropeanPayoff>>(m, "EuropeanPayoff")
        .def(py::init<double, double, pricing::OptionType>(), py::arg("strike"), py::arg("expiry"), py::arg("type"));
    py::class_<mc::BarrierOutPayoff, mc::PathPayoff, std::shared_ptr<mc::BarrierOutPayoff>>(m, "BarrierOutPayoff")
        .def(py::init<double, double, double, pricing::OptionType, pricing::BarrierKind>(), py::arg("strike"),
             py::arg("barrier"), py::arg("expiry"), py::arg("type"), py::arg("kind"));

    py::class_<mc::AutocallableSpec>(m, "AutocallableSpec")
        .def(py::init<>())
        .def_readwrite("notional", &mc::AutocallableSpec::notional)
        .def_readwrite("initial_spot", &mc::AutocallableSpec::initial_spot)
        .def_readwrite("obs_times", &mc::AutocallableSpec::obs_times)
        .def_readwrite("autocall_barrier_pct", &mc::AutocallableSpec::autocall_barrier_pct)
        .def_readwrite("coupon_barrier_pct", &mc::AutocallableSpec::coupon_barrier_pct)
        .def_readwrite("ki_barrier_pct", &mc::AutocallableSpec::ki_barrier_pct)
        .def_readwrite("coupon_rate", &mc::AutocallableSpec::coupon_rate)
        .def_readwrite("memory_coupon", &mc::AutocallableSpec::memory_coupon)
        .def_readwrite("ki_daily_monitoring", &mc::AutocallableSpec::ki_daily_monitoring);
    py::class_<mc::AutocallablePayoff, mc::PathPayoff, std::shared_ptr<mc::AutocallablePayoff>>(m, "AutocallablePayoff")
        .def(py::init<mc::AutocallableSpec>(), py::arg("spec"));

    py::enum_<mc::Model>(m, "Model")
        .value("LocalVol", mc::Model::LocalVol)
        .value("Heston", mc::Model::Heston)
        .value("LSV", mc::Model::LSV);
    py::enum_<mc::RngKind>(m, "RngKind")
        .value("SobolBrownianBridge", mc::RngKind::SobolBrownianBridge)
        .value("PseudoRandomAntithetic", mc::RngKind::PseudoRandomAntithetic);

    py::class_<mc::MCConfig>(m, "MCConfig")
        .def(py::init<>())
        .def_readwrite("num_paths", &mc::MCConfig::num_paths)
        .def_readwrite("steps_per_year", &mc::MCConfig::steps_per_year)
        .def_readwrite("seed", &mc::MCConfig::seed)
        .def_readwrite("rng", &mc::MCConfig::rng)
        .def_readwrite("batches", &mc::MCConfig::batches);

    py::class_<mc::LeverageFunction, std::shared_ptr<mc::LeverageFunction>>(m, "LeverageFunction")
        .def("__call__", &mc::LeverageFunction::operator(), py::arg("spot"), py::arg("t"))
        .def_property_readonly("times", &mc::LeverageFunction::times)
        .def_property_readonly("log_spot_nodes", &mc::LeverageFunction::log_spot_nodes)
        .def_property_readonly("values", &mc::LeverageFunction::values);
    py::class_<mc::LSVCalibrationConfig>(m, "LSVCalibrationConfig")
        .def(py::init<>())
        .def_readwrite("particles", &mc::LSVCalibrationConfig::particles)
        .def_readwrite("bins", &mc::LSVCalibrationConfig::bins)
        .def_readwrite("steps_per_year", &mc::LSVCalibrationConfig::steps_per_year)
        .def_readwrite("seed", &mc::LSVCalibrationConfig::seed);
    m.def("calibrate_leverage",
          [](double spot, double rate, double div, double horizon, const vol::LocalVolSurface& lv,
             const pricing::HestonParams& h, const mc::LSVCalibrationConfig& cfg) {
              return std::make_shared<mc::LeverageFunction>(mc::calibrate_leverage(spot, rate, div, horizon, lv, h, cfg));
          },
          py::arg("spot"), py::arg("rate"), py::arg("dividend"), py::arg("horizon"), py::arg("local_vol"),
          py::arg("heston"), py::arg("cfg") = mc::LSVCalibrationConfig{});

    py::class_<mc::ModelSpec>(m, "ModelSpec")
        .def(py::init<>())
        .def_readwrite("model", &mc::ModelSpec::model)
        .def_readwrite("local_vol", &mc::ModelSpec::local_vol)
        .def_readwrite("heston", &mc::ModelSpec::heston)
        .def_readwrite("leverage", &mc::ModelSpec::leverage);

    py::class_<mc::MCResult>(m, "MCResult")
        .def_readonly("price", &mc::MCResult::price)
        .def_readonly("std_error", &mc::MCResult::std_error)
        .def_readonly("avg_life", &mc::MCResult::avg_life)
        .def_readonly("early_redemption_prob", &mc::MCResult::early_redemption_prob)
        .def_readonly("knock_in_prob", &mc::MCResult::knock_in_prob)
        .def_readonly("num_paths", &mc::MCResult::num_paths);

    m.def("price_mc", &mc::price_mc, py::arg("spot"), py::arg("rate"), py::arg("dividend"), py::arg("payoff"),
          py::arg("model"), py::arg("cfg") = mc::MCConfig{}, py::call_guard<py::gil_scoped_release>());

    // ---------------- risk ----------------
    py::class_<risk::MarketState>(m, "MarketState")
        .def(py::init<>())
        .def_readwrite("spot", &risk::MarketState::spot)
        .def_readwrite("rate", &risk::MarketState::rate)
        .def_readwrite("dividend", &risk::MarketState::dividend)
        .def_readwrite("expiries", &risk::MarketState::expiries)
        .def_readwrite("atm_vols", &risk::MarketState::atm_vols)
        .def_readwrite("ssvi", &risk::MarketState::ssvi)
        .def("surface", &risk::MarketState::surface)
        .def("local_vol", &risk::MarketState::local_vol);
    py::class_<risk::ModelSettings>(m, "ModelSettings")
        .def(py::init<>())
        .def_readwrite("heston", &risk::ModelSettings::heston)
        .def_readwrite("lsv_mixing", &risk::ModelSettings::lsv_mixing)
        .def_readwrite("lsv", &risk::ModelSettings::lsv);

    m.def("market_quotes", &risk::market_quotes, py::arg("market"));
    m.def("calibrate_heston_to_market", &risk::calibrate_heston_to_market, py::arg("market"), py::arg("guess"));
    m.def("build_model", &risk::build_model, py::arg("market"), py::arg("settings"), py::arg("model"), py::arg("horizon"));
    m.def("price_autocallable", &risk::price_autocallable, py::arg("market"), py::arg("settings"), py::arg("note"),
          py::arg("model"), py::arg("cfg") = mc::MCConfig{}, py::call_guard<py::gil_scoped_release>());

    py::class_<risk::ExoticGreeks>(m, "ExoticGreeks")
        .def(py::init([](double p, double d, double g, double v, double t, double r, double va, double vo) {
                 return risk::ExoticGreeks{p, d, g, v, t, r, va, vo};
             }),
             py::arg("price") = 0.0, py::arg("delta") = 0.0, py::arg("gamma") = 0.0, py::arg("vega") = 0.0,
             py::arg("theta") = 0.0, py::arg("rho") = 0.0, py::arg("vanna") = 0.0, py::arg("volga") = 0.0)
        .def_readonly("price", &risk::ExoticGreeks::price)
        .def_readonly("delta", &risk::ExoticGreeks::delta)
        .def_readonly("gamma", &risk::ExoticGreeks::gamma)
        .def_readonly("vega", &risk::ExoticGreeks::vega)
        .def_readonly("theta", &risk::ExoticGreeks::theta)
        .def_readonly("rho", &risk::ExoticGreeks::rho)
        .def_readonly("vanna", &risk::ExoticGreeks::vanna)
        .def_readonly("volga", &risk::ExoticGreeks::volga);
    m.def("compute_autocallable_greeks", &risk::compute_autocallable_greeks, py::arg("market"), py::arg("settings"),
          py::arg("note"), py::arg("model"), py::arg("cfg") = mc::MCConfig{}, py::call_guard<py::gil_scoped_release>());

    py::class_<risk::PnLExplainResult>(m, "PnLExplainResult")
        .def_readonly("actual_pnl", &risk::PnLExplainResult::actual_pnl)
        .def_readonly("delta_pnl", &risk::PnLExplainResult::delta_pnl)
        .def_readonly("gamma_pnl", &risk::PnLExplainResult::gamma_pnl)
        .def_readonly("vega_pnl", &risk::PnLExplainResult::vega_pnl)
        .def_readonly("vanna_pnl", &risk::PnLExplainResult::vanna_pnl)
        .def_readonly("volga_pnl", &risk::PnLExplainResult::volga_pnl)
        .def_readonly("theta_pnl", &risk::PnLExplainResult::theta_pnl)
        .def_readonly("rho_pnl", &risk::PnLExplainResult::rho_pnl)
        .def_readonly("explained_pnl", &risk::PnLExplainResult::explained_pnl)
        .def_readonly("unexplained_pnl", &risk::PnLExplainResult::unexplained_pnl);
    m.def("explain_daily_pnl", &risk::explain_daily_pnl, py::arg("greeks_t0"), py::arg("price_t1"), py::arg("d_spot"),
          py::arg("d_atm_vol"), py::arg("d_rate"), py::arg("dt_years") = 1.0 / 365.0);

    py::class_<risk::ModelPrice>(m, "ModelPrice")
        .def_readonly("model", &risk::ModelPrice::model)
        .def_readonly("price", &risk::ModelPrice::price)
        .def_readonly("std_error", &risk::ModelPrice::std_error);
    py::class_<risk::ModelReserveReport>(m, "ModelReserveReport")
        .def_readonly("prices", &risk::ModelReserveReport::prices)
        .def_readonly("mark_model", &risk::ModelReserveReport::mark_model)
        .def_readonly("mark_price", &risk::ModelReserveReport::mark_price)
        .def_readonly("spread", &risk::ModelReserveReport::spread)
        .def_readonly("reserve_short", &risk::ModelReserveReport::reserve_short)
        .def_readonly("reserve_long", &risk::ModelReserveReport::reserve_long)
        .def_readonly("max_std_error", &risk::ModelReserveReport::max_std_error);
    m.def("compute_model_reserve", &risk::compute_model_reserve, py::arg("market"), py::arg("settings"),
          py::arg("note"), py::arg("cfg") = mc::MCConfig{},
          py::arg("lsv_mixings") = std::vector<double>{0.25, 0.5, 0.75, 1.0},
          py::call_guard<py::gil_scoped_release>());
}
