"""Seed-repeat test of second-order bump Greeks (vanna, volga, gamma) on the Phoenix autocallable.

Repeats the bump-and-reprice Greeks and a one-day P&L explain over independent Monte Carlo seeds
and LSV particle seeds, to measure how noisy the Greeks are. Synthetic market: spot 65000, flat-ish
ATM term structure with an SSVI skew; the "day" is a -4% spot / +3 vol point move.

Prints one line per seed and then the mean and standard deviation of each quantity.
Run after building the Python module (see README):
    python3 python/greek_noise.py [LocalVol|LSV|Heston] [log2 paths] [seeds]
    python3 python/greek_noise.py LSV 15 8      # the defaults
"""
import pathlib
import statistics as st
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from qlib_import import import_qlib  # noqa: E402

ql = import_qlib()

model_name = sys.argv[1] if len(sys.argv) > 1 else "LSV"
log2_paths = int(sys.argv[2]) if len(sys.argv) > 2 else 15
num_seeds = int(sys.argv[3]) if len(sys.argv) > 3 else 8
if not hasattr(ql.Model, model_name):
    sys.exit("model must be one of LocalVol, LSV, Heston (got %r)" % model_name)
MODEL = getattr(ql.Model, model_name)

spot, rate = 65000.0, 0.03
DAY = 1 / 365
D_SPOT, D_VOL = -0.04, 0.03        # the stress day: spot -4%, ATM vols +3 vol points
exp = [0.08, 0.25, 0.5, 1.0]
atm = [0.55, 0.58, 0.61, 0.64]


def mk(ds=0.0, dv=0.0):
    m = ql.MarketState()
    m.spot, m.rate, m.dividend = spot + ds, rate, 0.0
    m.expiries, m.atm_vols = exp, [v + dv for v in atm]
    m.ssvi = ql.SSVIParams(-0.299, 1.256, 0.427)
    return m


m0 = mk()
h0 = ql.calibrate_heston_to_market(m0, ql.HestonParams(0.36, 2.0, 0.40, 0.8, -0.4)).params
m1 = mk(D_SPOT * spot, D_VOL)
h1 = ql.calibrate_heston_to_market(m1, h0).params

note = ql.AutocallableSpec()
note.initial_spot = spot
note.obs_times = [0.25, 0.5, 0.75, 1.0]
note.coupon_rate = 0.04
note1 = ql.AutocallableSpec()     # the same note one day later
note1.initial_spot = spot
note1.obs_times = [t - DAY for t in note.obs_times]
note1.coupon_rate = 0.04

rows = []
for seed in range(1, num_seeds + 1):
    cfg = ql.MCConfig()
    cfg.num_paths = 1 << log2_paths
    cfg.seed = 100 + seed
    s0 = ql.ModelSettings()
    s0.heston, s0.lsv_mixing, s0.lsv.seed = h0, 0.5, 200 + seed
    s1 = ql.ModelSettings()
    s1.heston, s1.lsv_mixing, s1.lsv.seed = h1, 0.5, 200 + seed
    g = ql.compute_autocallable_greeks(m0, s0, note, MODEL, cfg)
    v1 = ql.price_autocallable(m1, s1, note1, MODEL, cfg).price
    e = ql.explain_daily_pnl(g, v1, D_SPOT * spot, D_VOL, 0.0, DAY)
    no2 = e.unexplained_pnl + e.vanna_pnl + e.volga_pnl     # residual without the second-order terms
    rows.append((g.gamma, g.vanna, g.volga, e.actual_pnl, e.vanna_pnl, e.volga_pnl, no2, e.unexplained_pnl))
    print(f"seed {seed}: gamma {g.gamma:.2e} vanna {g.vanna:+.2e} volga {g.volga:+7.1f} | actual {e.actual_pnl:+.3f} "
          f"vanna_pnl {e.vanna_pnl:+.3f} volga_pnl {e.volga_pnl:+.3f} | unexpl w/o {no2:+.3f} with {e.unexplained_pnl:+.3f}",
          flush=True)

names = ["gamma", "vanna", "volga", "actual", "vanna_pnl", "volga_pnl", "unexpl_without", "unexpl_with"]
for i, n in enumerate(names):
    col = [r[i] for r in rows]
    sd = st.stdev(col) if len(col) > 1 else float("nan")
    print(f"{n:>15}: mean {st.fmean(col):+.4g}  sd {sd:.3g}")
print("mean |unexpl| without", st.fmean(abs(r[6]) for r in rows), "with", st.fmean(abs(r[7]) for r in rows))
