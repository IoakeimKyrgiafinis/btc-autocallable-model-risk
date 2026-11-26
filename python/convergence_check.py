"""MC convergence of the marking model on one real snapshot (validation evidence).

    python3 python/convergence_check.py 2026-11-18
"""
import pathlib
import sys
import time

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import reserve_study as rs  # noqa: E402
import _qlib as ql  # noqa: E402

date = sys.argv[1]
d = rs.build_market(rs.DATA_DIR / f"BTC_{date}.csv")
fit = ql.calibrate_ssvi(d["expiries"], d["atm_vols"], d["quotes"])
mkt = ql.MarketState()
mkt.spot, mkt.rate, mkt.dividend = d["spot"], d["rate"], d["div"]
mkt.expiries, mkt.atm_vols, mkt.ssvi = d["expiries"], d["atm_vols"], fit.surface.params
s = ql.ModelSettings()
s.heston = ql.calibrate_heston_to_market(mkt, ql.HestonParams(0.5, 2.0, 0.5, 1.5, -0.2)).params
s.lsv_mixing = 0.5
note = ql.AutocallableSpec()
note.initial_spot = d["spot"]
note.obs_times = [0.25, 0.5, 0.75, 1.0]
note.coupon_rate = 0.045

print("paths (steps/yr 252) | LV price  se      | LSV(0.5) price  se     | Heston price  se")
for n in (1 << 12, 1 << 14, 1 << 16, 1 << 18):
    cfg = ql.MCConfig()
    cfg.num_paths = n
    t = time.perf_counter()
    r = [ql.price_autocallable(mkt, s, note, m, cfg) for m in (ql.Model.LocalVol, ql.Model.LSV, ql.Model.Heston)]
    print(f"{n:>7} | {r[0].price:8.4f} {r[0].std_error:.4f} | {r[1].price:8.4f} {r[1].std_error:.4f} | "
          f"{r[2].price:8.4f} {r[2].std_error:.4f}  ({time.perf_counter() - t:.1f}s)", flush=True)

print("\nsteps/yr (paths 2^16) | LV | LSV(0.5) | Heston")
for spy in (26, 52, 126, 252, 504):
    cfg = ql.MCConfig()
    cfg.num_paths = 1 << 16
    cfg.steps_per_year = spy
    r = [ql.price_autocallable(mkt, s, note, m, cfg).price for m in (ql.Model.LocalVol, ql.Model.LSV, ql.Model.Heston)]
    print(f"{spy:>4} | {r[0]:8.4f} | {r[1]:8.4f} | {r[2]:8.4f}", flush=True)

print("\nSobol+bridge vs pseudo-random antithetic, 2^16 paths")
for rng in (ql.RngKind.SobolBrownianBridge, ql.RngKind.PseudoRandomAntithetic):
    cfg = ql.MCConfig()
    cfg.num_paths = 1 << 16
    cfg.rng = rng
    r = ql.price_autocallable(mkt, s, note, ql.Model.LSV, cfg)
    print(f"{str(rng):<40} {r.price:8.4f} se {r.std_error:.4f}")
