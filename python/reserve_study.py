"""Model-reserve study on real Deribit BTC option surfaces (one snapshot per month).

For each snapshot in data/deribit (quotes, deribit_snapshots.py) and data/deribit_trades
(a day of trades, deribit_history.py):
  1. Forwards per expiry come from the option chain's own underlying prices; a
     regression of ln F on T gives the spot and the carry (basis) for the day.
  2. Out-of-the-money options with a two-sided market give mid implied vols;
     ATM total variance per expiry is interpolated at k = 0 and forced to be
     increasing in T (no calendar arbitrage), then SSVI is fitted.
  3. Heston is calibrated to the fitted SSVI surface; LSV leverage on top of it.
  4. A 1Y quarterly Phoenix struck at that day's spot gets the coupon that makes
     it worth 98 (2% issuer margin) under the marking model LSV(0.5), then is
     priced under local vol, Heston and LSV(0.25 ... 1.0) for the reserve.

Writes results/reserve_study.csv. Run after building the Python module (see README):
    python3 python/reserve_study.py [YYYY-MM ...]
"""
import bisect
import csv
import math
import pathlib
import statistics
import sys
import time

ROOT = pathlib.Path(__file__).resolve().parents[1]


sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from qlib_import import import_qlib  # noqa: E402

ql = import_qlib()

DATA_DIR = ROOT / "data" / "deribit"            # quote snapshots (live API / Tardis)
TRADES_DIR = ROOT / "data" / "deribit_trades"   # trade-based monthly snapshots (deribit_history.py)
OUT = ROOT / "results" / "reserve_study.csv"

MIN_T, MAX_T = 7 / 365, 1.6     # expiries used for the surface
MAX_SPREAD_VOL = 0.08           # drop quotes whose bid/ask IV spread is wider than 8 vol points
K_STD_LIMIT = 2.5               # keep |ln(K/F)| <= 2.5 ATM standard deviations
TARGET_PRICE = 98.0             # note issued at 98% of notional under the mark model
MIXINGS = [0.25, 0.5, 0.75, 1.0]
MARK_MIXING = 0.5
YEAR_US = 365.0 * 24 * 3600 * 1e6

# Approximate USD overnight rate (effective fed funds) on the first of each month.
# Only used for discounting the USD notional; BTC carry comes from the futures basis.
# Coarse by design; the reserve (a price difference between models) barely moves with it.
USD_RATE_STEPS = [
    ("2020-01", 0.0155), ("2020-04", 0.0005), ("2022-04", 0.0033), ("2022-05", 0.0077), ("2022-06", 0.0121),
    ("2022-07", 0.0158), ("2022-08", 0.0233), ("2022-10", 0.0308), ("2022-11", 0.0308), ("2022-12", 0.0383),
    ("2023-01", 0.0433), ("2023-03", 0.0458), ("2023-04", 0.0483), ("2023-06", 0.0508), ("2023-08", 0.0533),
    ("2024-10", 0.0483), ("2024-12", 0.0458), ("2025-01", 0.0433), ("2025-10", 0.0408), ("2025-11", 0.0388),
    ("2026-01", 0.0364),
]


def usd_rate(month: str) -> float:
    keys = [k for k, _ in USD_RATE_STEPS]
    return USD_RATE_STEPS[max(0, bisect.bisect_right(keys, month) - 1)][1]


def fnum(x: str) -> float | None:
    try:
        v = float(x)
        return v if math.isfinite(v) else None
    except ValueError:
        return None


def drop_outliers(points, window=2, abs_tol=0.10, rel_tol=0.20):
    """Remove (k, K, vol) points far from the median of their neighbours in k.

    Trade IVs include block/combo legs and stale-quote fills; a smile is smooth, so a
    print more than max(10 vol pts, 20%) away from its neighbours is discarded."""
    pts = sorted(points)
    keep = []
    for i, (k, K, v) in enumerate(pts):
        nb = [p[2] for p in pts[max(0, i - window):i] + pts[i + 1:i + 1 + window]]
        if len(nb) < 2 or abs(v - statistics.median(nb)) <= max(abs_tol, rel_tol * statistics.median(nb)):
            keep.append((k, K, v))
    return keep


def load_trades(path: pathlib.Path):
    """Snapshot built from a day of trades (deribit_history.py): median IV per instrument."""
    rows = list(csv.DictReader(path.open(encoding="utf-8")))
    t0 = int(rows[0]["ref_timestamp"]) * 1000
    by_expiry: dict[int, list[dict]] = {}
    for r in rows:
        by_expiry.setdefault(int(r["expiration"]), []).append(r)
    expiries = []
    for _, opts in sorted(by_expiry.items()):
        T, F = float(opts[0]["T"]), float(opts[0]["forward"])
        if not (MIN_T <= T <= MAX_T):
            continue
        quotes, marks = [], []
        for o in opts:
            k, v = float(o["log_moneyness"]), float(o["iv"])
            marks.append((k, v))
            if (o["type"] == "put") == (k < 0):  # out of the money
                quotes.append((k, F * math.exp(k), v))
        expiries.append({"T": T, "F": F, "quotes": drop_outliers(quotes), "marks": sorted(marks)})
    return t0, expiries


def load_chain(path: pathlib.Path):
    with path.open(encoding="utf-8") as fh:
        header = fh.readline()
    if "log_moneyness" in header:
        return load_trades(path)
    rows = list(csv.DictReader(path.open(encoding="utf-8")))
    t0 = max(int(r["timestamp"]) for r in rows)
    by_expiry: dict[int, list[dict]] = {}
    for r in rows:
        by_expiry.setdefault(int(r["expiration"]), []).append(r)

    expiries = []
    for exp_us, opts in sorted(by_expiry.items()):
        T = (exp_us - t0) / YEAR_US
        if not (MIN_T <= T <= MAX_T):
            continue
        fwd = statistics.median(v for v in (fnum(o["underlying_price"]) for o in opts) if v)
        quotes, marks = [], []
        for o in opts:
            K = fnum(o["strike_price"])
            if not K:
                continue
            k = math.log(K / fwd)
            mark = fnum(o["mark_iv"])
            if mark and mark > 0:
                marks.append((k, mark / 100))
            otm = (o["type"] == "put" and K < fwd) or (o["type"] == "call" and K >= fwd)
            bid, ask = fnum(o["bid_iv"]), fnum(o["ask_iv"])
            if not (otm and bid and ask and bid > 0 and ask > bid and ask - bid <= 100 * MAX_SPREAD_VOL):
                continue
            quotes.append((k, K, 0.5 * (bid + ask) / 100))
        expiries.append({"T": T, "F": fwd, "quotes": sorted(quotes), "marks": sorted(marks)})
    return t0, expiries


def interp_at_zero(points):
    """Linear interpolation of (k, vol) at k = 0; None if 0 is not bracketed."""
    lo = [p for p in points if p[0] <= 0]
    hi = [p for p in points if p[0] >= 0]
    if not lo or not hi:
        return None
    (k1, v1), (k2, v2) = max(lo), min(hi)
    return v1 if k2 == k1 else v1 + (v2 - v1) * (0 - k1) / (k2 - k1)


def build_market(path: pathlib.Path):
    t0, chain = load_chain(path)
    # Carry and spot: ln F = ln S + b T across expiries.
    xs = [e["T"] for e in chain]
    ys = [math.log(e["F"]) for e in chain]
    xm, ym = statistics.fmean(xs), statistics.fmean(ys)
    b = sum((x - xm) * (y - ym) for x, y in zip(xs, ys)) / sum((x - xm) ** 2 for x in xs)
    spot = math.exp(ym - b * xm)

    month = path.stem.split("_")[1][:7]
    r = usd_rate(month)
    q = r - b  # BTC "dividend" = USD rate minus basis, so S e^{(r-q)T} reproduces the futures curve

    pillars, theta, quotes = [], [], []
    for e in chain:
        atm = interp_at_zero([(k, v) for k, _, v in e["quotes"]]) or interp_at_zero(e["marks"])
        good = [(k, K, v) for k, K, v in e["quotes"] if abs(k) <= K_STD_LIMIT * (atm or 1) * math.sqrt(e["T"])]
        if atm is None or len(good) < 5:
            continue
        T = e["T"]
        th = atm * atm * T
        if theta and th <= theta[-1] * (1 + 1e-4):  # no calendar arbitrage in ATM variance
            th = theta[-1] * (1 + 1e-4)
        pillars.append(T)
        theta.append(th)
        F_model = spot * math.exp(b * T)  # consistent with the engine's flat-carry forward
        for k, K, v in good:
            quotes.append(ql.MarketQuote(T, F_model * math.exp(k), F_model, v, 1.0))
    if len(pillars) < 3:
        raise ValueError(f"only {len(pillars)} usable expiries")
    atm_vols = [math.sqrt(th / T) for th, T in zip(theta, pillars)]
    return {"t0": t0, "spot": spot, "carry": b, "rate": r, "div": q, "expiries": pillars, "atm_vols": atm_vols,
            "quotes": quotes}


def fair_coupon_note(mkt, settings, cfg, spot):
    note = ql.AutocallableSpec()
    note.initial_spot = spot
    note.obs_times = [0.25, 0.50, 0.75, 1.00]
    # Under common random numbers the price is exactly linear in the coupon (coupon
    # payments never change the autocall/KI decisions), so two prices pin it down.
    note.coupon_rate = 0.0
    p0 = ql.price_autocallable(mkt, settings, note, ql.Model.LSV, cfg).price
    note.coupon_rate = 0.05
    p1 = ql.price_autocallable(mkt, settings, note, ql.Model.LSV, cfg).price
    note.coupon_rate = max(0.0, 0.05 * (TARGET_PRICE - p0) / (p1 - p0))
    return note


def run_date(path, heston_guess, cfg):
    d = build_market(path)
    fit = ql.calibrate_ssvi(d["expiries"], d["atm_vols"], d["quotes"])
    mkt = ql.MarketState()
    mkt.spot, mkt.rate, mkt.dividend = d["spot"], d["rate"], d["div"]
    mkt.expiries, mkt.atm_vols, mkt.ssvi = d["expiries"], d["atm_vols"], fit.surface.params

    hc = ql.calibrate_heston_to_market(mkt, heston_guess)
    settings = ql.ModelSettings()
    settings.heston = hc.params
    settings.lsv_mixing = MARK_MIXING

    note = fair_coupon_note(mkt, settings, cfg, d["spot"])
    rep = ql.compute_model_reserve(mkt, settings, note, cfg, MIXINGS)

    surf = fit.surface
    k25 = 0.25 * math.sqrt(0.25)  # +-0.25 sd at 3M as a skew proxy
    row = {
        "date": path.stem.split("_")[1], "spot": round(d["spot"], 2), "carry": round(d["carry"], 5),
        "usd_rate": d["rate"], "n_expiries": len(d["expiries"]), "n_quotes": len(d["quotes"]),
        "max_expiry": round(max(d["expiries"]), 3),
        "atm_3m": round(surf.implied_vol(0.0, 0.25), 4), "atm_1y": round(surf.implied_vol(0.0, 1.0), 4),
        "skew_3m": round(surf.implied_vol(-k25, 0.25) - surf.implied_vol(k25, 0.25), 4),
        "ssvi_rho": round(surf.params.rho, 4), "ssvi_eta": round(surf.params.eta, 4),
        "ssvi_gamma": round(surf.params.gamma, 4), "ssvi_rmse": round(fit.rmse_vol, 5),
        "ssvi_arb_free": surf.is_static_arbitrage_free(),
        "h_v0": round(hc.params.v0, 4), "h_kappa": round(hc.params.kappa, 4), "h_theta": round(hc.params.theta, 4),
        "h_xi": round(hc.params.xi, 4), "h_rho": round(hc.params.rho, 4), "heston_rmse": round(hc.rmse_vol, 5),
        "coupon": round(note.coupon_rate, 5),
    }
    for mp in rep.prices:
        row["p_" + mp.model.replace("(mix=", "_").replace(")", "")] = round(mp.price, 4)
    row.update({"mark": round(rep.mark_price, 4), "spread": round(rep.spread, 4),
                "reserve_short": round(rep.reserve_short, 4), "reserve_long": round(rep.reserve_long, 4),
                "max_se": round(rep.max_std_error, 4)})
    return row, hc.params


def main(argv):
    files = sorted(list(DATA_DIR.glob("BTC_*.csv")) + list(TRADES_DIR.glob("BTC_*.csv")), key=lambda f: f.stem)
    if len(argv) > 1:
        files = [f for f in files if any(f.stem[4:].startswith(a) for a in argv[1:])]
    cfg = ql.MCConfig()
    cfg.num_paths = 1 << 17  # LSV/Heston std error ~0.03 at 2^17 vs ~0.08 at 2^15 (convergence_check.py)
    default_guess = ql.HestonParams(0.5, 2.0, 0.5, 1.5, -0.2)
    guess = default_guess
    rows = []
    for f in files:
        t = time.perf_counter()
        try:
            row, params = run_date(f, guess, cfg)
        except Exception as exc:
            print(f"{f.stem}: failed ({exc})", flush=True)
            continue
        # Warm-start the next month from this fit unless it ran into the bounds.
        guess = params if 0.1 < params.kappa < 30 and params.xi < 8 else default_guess
        row = {"date": row.pop("date"), "source": "trades" if f.parent == TRADES_DIR else "quotes", **row}
        rows.append(row)
        print(f"{row['date']} S={row['spot']:>9.0f} atm3m={100 * row['atm_3m']:5.1f} ssvi={100 * row['ssvi_rmse']:4.2f} "
              f"hes={100 * row['heston_rmse']:4.2f} cpn={100 * row['coupon']:5.2f}% LV={row['p_LocalVol']:6.2f} "
              f"H={row['p_Heston']:6.2f} mark={row['mark']:6.2f} res_short={row['reserve_short']:5.2f} "
              f"res_long={row['reserve_long']:5.2f}  ({time.perf_counter() - t:.0f}s)", flush=True)

    OUT.parent.mkdir(exist_ok=True)
    if rows:
        fields = list(dict.fromkeys(k for r in rows for k in r))
        with OUT.open("w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=fields)
            w.writeheader()
            w.writerows(rows)
        print(f"wrote {OUT} ({len(rows)} dates)")


if __name__ == "__main__":
    main(sys.argv)
