"""End-to-end desk report driven from Python through the C++ engine.

Run from the repo root after building with QLIB_BUILD_PYTHON=ON:
    python3 python/run_desk_report.py
"""
import math
import pathlib
import random
import sys
import time


sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from qlib_import import import_qlib  # noqa: E402

ql = import_qlib()

t0 = time.perf_counter()
spot, rate, div = 65000.0, 0.03, 0.0
expiries = [0.08, 0.25, 0.50, 1.00]
atm_vols = [0.55, 0.58, 0.61, 0.64]

# 1. Synthetic noisy BTC smile from a known SSVI surface, then calibrate.
truth = ql.SSVISurface(expiries, [v * v * t for v, t in zip(atm_vols, expiries)],
                       ql.SSVIParams(rho=-0.30, eta=1.20, gamma=0.45))
rng = random.Random(1)
quotes = []
for T in expiries:
    F = spot * math.exp(rate * T)
    for i in range(13):
        k = (-0.6 + 0.1 * i) * math.sqrt(T)
        quotes.append(ql.MarketQuote(T, F * math.exp(k), F, truth.implied_vol(k, T) + rng.gauss(0, 0.004)))
fit = ql.calibrate_ssvi(expiries, atm_vols, quotes)
p = fit.surface.params
print(f"SSVI  rho={p.rho:.3f} eta={p.eta:.3f} gamma={p.gamma:.3f}  rmse={100 * fit.rmse_vol:.2f} vol pts  "
      f"arb-free={fit.surface.is_static_arbitrage_free()}")

mkt = ql.MarketState()
mkt.spot, mkt.rate, mkt.dividend = spot, rate, div
mkt.expiries, mkt.atm_vols, mkt.ssvi = expiries, atm_vols, p

# 2. Heston on the same surface.
hc = ql.calibrate_heston_to_market(mkt, ql.HestonParams(0.36, 2.0, 0.40, 0.8, -0.4))
print(f"Heston {hc.params}  rmse={100 * hc.rmse_vol:.2f} vol pts")

# 3. Phoenix autocallable and its model reserve.
note = ql.AutocallableSpec()
note.initial_spot = spot
note.obs_times = [0.25, 0.50, 0.75, 1.00]
note.coupon_rate = 0.045

settings = ql.ModelSettings()
settings.heston = hc.params
settings.lsv_mixing = 0.5

cfg = ql.MCConfig()
cfg.num_paths = 1 << 15
rep = ql.compute_model_reserve(mkt, settings, note, cfg)
print("\nModel reserve (notional 100)")
for mp in rep.prices:
    print(f"  {mp.model:<15} {mp.price:8.4f} +- {mp.std_error:.4f}")
print(f"  mark {rep.mark_model} = {rep.mark_price:.4f}; reserve short {rep.reserve_short:.4f}, long {rep.reserve_long:.4f}")

# 4. Greeks and one-day explain under the marking model.
g = ql.compute_autocallable_greeks(mkt, settings, note, ql.Model.LSV, cfg)
print(f"\nGreeks: delta {g.delta:.6f}/USD gamma {g.gamma:.3e} vega {g.vega:.3f} theta {g.theta:.3f}/yr rho {g.rho:.3f}"
      f" vanna {g.vanna:.3e} volga {g.volga:.3f}")

d_spot, d_vol, dt = -0.04 * spot, 0.03, 1 / 365
mkt1 = ql.MarketState()
mkt1.spot, mkt1.rate, mkt1.dividend = spot + d_spot, rate, div
mkt1.expiries, mkt1.atm_vols, mkt1.ssvi = expiries, [v + d_vol for v in atm_vols], p
s1 = ql.ModelSettings()
s1.heston = ql.calibrate_heston_to_market(mkt1, hc.params).params
s1.lsv_mixing = settings.lsv_mixing
note1 = ql.AutocallableSpec()
for attr in ("notional", "initial_spot", "autocall_barrier_pct", "coupon_barrier_pct", "ki_barrier_pct",
             "coupon_rate", "memory_coupon", "ki_daily_monitoring"):
    setattr(note1, attr, getattr(note, attr))
note1.obs_times = [t - dt for t in note.obs_times]
v1 = ql.price_autocallable(mkt1, s1, note1, ql.Model.LSV, cfg).price
e = ql.explain_daily_pnl(g, v1, d_spot, d_vol, 0.0, dt)
print(f"\nSpot -4%, vols +3: actual {e.actual_pnl:+.4f} = delta {e.delta_pnl:+.4f} + gamma {e.gamma_pnl:+.4f} "
      f"+ vega {e.vega_pnl:+.4f} + vanna {e.vanna_pnl:+.4f} + volga {e.volga_pnl:+.4f} + theta {e.theta_pnl:+.4f}"
      f" + unexplained {e.unexplained_pnl:+.4f}")
print(f"\nDone in {time.perf_counter() - t0:.1f} s")
