"""Scenario test: does the sign of the skew flip the model ordering, and through which leg?

Takes one real surface, keeps its ATM term structure and SSVI curvature (eta, gamma),
and sets only the skew parameter rho to a range of values. For each rho, Heston and
LSV are recalibrated and the same note (fixed coupon) is priced under every model.

Each price is split into two legs using common random numbers:
    coupon leg    = P(coupon c) - P(coupon 0)
    principal leg = P(coupon 0)    (par paid at autocall or maturity, minus the knock-in put)

    python3 python/skew_scenario.py 2026-11-18
"""
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import reserve_study as rs  # noqa: E402
import _qlib as ql  # noqa: E402

RHOS = [-0.4, -0.2, 0.0, 0.2, 0.4]
MODELS = [("LV", ql.Model.LocalVol, None), ("LSV0.5", ql.Model.LSV, 0.5), ("LSV1.0", ql.Model.LSV, 1.0),
          ("Heston", ql.Model.Heston, None)]


def main(date: str, coupon: float = 0.0454):
    path = next(p for p in (rs.DATA_DIR / f"BTC_{date}.csv", rs.TRADES_DIR / f"BTC_{date}.csv") if p.exists())
    d = rs.build_market(path)
    base = ql.calibrate_ssvi(d["expiries"], d["atm_vols"], d["quotes"]).surface.params
    print(f"{date}: market rho={base.rho:+.3f} eta={base.eta:.3f} gamma={base.gamma:.3f}; coupon {100 * coupon:.2f}%/qtr")

    cfg = ql.MCConfig()
    cfg.num_paths = 1 << 17
    note = ql.AutocallableSpec()
    note.initial_spot = d["spot"]
    note.obs_times = [0.25, 0.5, 0.75, 1.0]
    zero = ql.AutocallableSpec()
    zero.initial_spot = d["spot"]
    zero.obs_times = note.obs_times
    zero.coupon_rate = 0.0
    note.coupon_rate = coupon

    print(f"{'rho':>5} {'model':>7} {'price':>7} {'coupons':>8} {'principal':>9} {'P(call)':>8} {'P(KI)':>7} "
          f"{'life':>5}   heston fit")
    for rho in RHOS:
        mkt = ql.MarketState()
        mkt.spot, mkt.rate, mkt.dividend = d["spot"], d["rate"], d["div"]
        mkt.expiries, mkt.atm_vols = d["expiries"], d["atm_vols"]
        mkt.ssvi = ql.SSVIParams(rho, base.eta, base.gamma)
        hc = ql.calibrate_heston_to_market(mkt, ql.HestonParams(0.2, 5.0, 0.2, 2.0, rho))
        lv_price = None
        for name, model, mix in MODELS:
            s = ql.ModelSettings()
            s.heston = hc.params
            s.lsv_mixing = mix if mix is not None else 0.5
            full = ql.price_autocallable(mkt, s, note, model, cfg)
            prin = ql.price_autocallable(mkt, s, zero, model, cfg).price
            lv_price = full.price if name == "LV" else lv_price
            fit = (f"rho={hc.params.rho:+.2f} xi={hc.params.xi:.2f} rmse={100 * hc.rmse_vol:.2f}"
                   if name == "Heston" else "")
            gap = "" if name == "LV" else f"  ({full.price - lv_price:+.2f} vs LV)"
            print(f"{rho:+5.1f} {name:>7} {full.price:7.2f} {full.price - prin:8.2f} {prin:9.2f} "
                  f"{full.early_redemption_prob:8.3f} {full.knock_in_prob:7.3f} {full.avg_life:5.2f}   {fit}{gap}",
                  flush=True)
        print()


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "2026-11-18")
