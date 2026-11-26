"""Monthly BTC implied-vol snapshots from Deribit's public trade history (free, no quota).

Deribit's history API returns every option trade with its implied vol and the BTC
index at the time of the trade, back to 2016. There are no historical quotes, so a
snapshot is built from the trades on the first day of each month (00:00-24:00 UTC):

  * Carry: futures trades in the same window give ln(F / index) per future; a
    least-squares line through the origin in T gives a flat carry b for the day.
  * Moneyness: each option trade is normalised by the index *at its own time*,
    k = ln(K / (index_t e^{bT})), so the day's spot drift does not smear the smile
    (sticky-moneyness assumption).
  * Per instrument: median k and median trade IV (robust to block/combo prints),
    plus the trade count.

Output: data/deribit_trades/BTC_YYYY-MM-01.csv. The reference spot is the day's
median index; T is measured from 12:00 UTC.

    python3 -I python/deribit_history.py 2020-01 2026-11
"""
import csv
import datetime as dt
import json
import math
import pathlib
import statistics
import sys
import time
import urllib.error
import urllib.parse
import urllib.request

API = "https://history.deribit.com/api/v2/public/get_last_trades_by_currency_and_time"
OUT_DIR = pathlib.Path(__file__).resolve().parents[1] / "data" / "deribit_trades"
MONTHS = {m: i + 1 for i, m in enumerate("JAN FEB MAR APR MAY JUN JUL AUG SEP OCT NOV DEC".split())}
YEAR_MS = 365.0 * 24 * 3600 * 1000
FIELDS = ["symbol", "type", "strike_price", "expiration", "T", "log_moneyness", "iv", "n_trades", "amount",
          "forward", "spot_ref", "carry", "ref_timestamp"]


def get(params: dict) -> dict:
    url = API + "?" + urllib.parse.urlencode(params)
    req = urllib.request.Request(url, headers={"User-Agent": "qlib-research/0.1"})
    for attempt in range(6):
        try:
            with urllib.request.urlopen(req, timeout=60) as resp:
                return json.load(resp)["result"]
        except (urllib.error.URLError, TimeoutError) as exc:
            if attempt == 5:
                raise
            time.sleep(2 ** attempt)
            print(f"  retry after {exc}", flush=True)
    return {}


def trades(kind: str, start_ms: int, end_ms: int) -> list[dict]:
    """All BTC trades of one kind in [start, end), paging forward in time."""
    out, seen, cursor = [], set(), start_ms
    while True:
        res = get({"currency": "BTC", "kind": kind, "start_timestamp": cursor, "end_timestamp": end_ms,
                   "count": 1000, "sorting": "asc"})
        batch = [t for t in res.get("trades", []) if t["trade_id"] not in seen]
        for t in batch:
            seen.add(t["trade_id"])
        out += batch
        if not res.get("has_more") or not batch:
            return out
        cursor = batch[-1]["timestamp"]  # same-ms trades are deduplicated by id
        time.sleep(0.05)


def expiry_ms(code: str) -> int:
    day, mon, yy = int(code[:-5]), MONTHS[code[-5:-2]], 2000 + int(code[-2:])
    return int(dt.datetime(yy, mon, day, 8, tzinfo=dt.timezone.utc).timestamp() * 1000)


def snapshot(y: int, m: int) -> list[dict]:
    start = int(dt.datetime(y, m, 1, tzinfo=dt.timezone.utc).timestamp() * 1000)
    end, ref = start + 86_400_000, start + 43_200_000

    # Carry from futures: y_i = median ln(F/index) per future, b = sum(T y) / sum(T^2).
    fut: dict[str, list[float]] = {}
    # Futures print constantly; two hours around the reference time are plenty.
    fut_trades = trades("future", ref - 3_600_000, ref + 3_600_000) or trades("future", start, end)
    for t in fut_trades:
        parts = t["instrument_name"].split("-")
        if len(parts) == 2 and parts[1] != "PERPETUAL" and t.get("index_price"):
            fut.setdefault(parts[1], []).append(math.log(t["price"] / t["index_price"]))
    pts = [((expiry_ms(code) - ref) / YEAR_MS, statistics.median(v)) for code, v in fut.items()]
    pts = [(T, yv) for T, yv in pts if T > 7 / 365]
    if not pts:
        raise ValueError("no dated futures traded")
    carry = sum(T * yv for T, yv in pts) / sum(T * T for T, _ in pts)

    opts = trades("option", start, end)
    if not opts:
        raise ValueError("no option trades")
    spot_ref = statistics.median(t["index_price"] for t in opts)
    by_inst: dict[str, list[dict]] = {}
    for t in opts:
        if t.get("iv") and t["iv"] > 0 and t.get("index_price"):
            by_inst.setdefault(t["instrument_name"], []).append(t)

    rows = []
    for name, ts in by_inst.items():
        _, code, strike, cp = name.split("-")
        exp = expiry_ms(code)
        T = (exp - ref) / YEAR_MS
        if T <= 0:
            continue
        K = float(strike)
        ks = [math.log(K / (t["index_price"] * math.exp(carry * (exp - t["timestamp"]) / YEAR_MS))) for t in ts]
        rows.append({"symbol": name, "type": "call" if cp == "C" else "put", "strike_price": strike,
                     "expiration": exp, "T": round(T, 6), "log_moneyness": round(statistics.median(ks), 6),
                     "iv": round(statistics.median(t["iv"] for t in ts) / 100, 6), "n_trades": len(ts),
                     "amount": round(sum(t["amount"] for t in ts), 4),
                     "forward": round(spot_ref * math.exp(carry * T), 2), "spot_ref": round(spot_ref, 2),
                     "carry": round(carry, 6), "ref_timestamp": ref})
    return sorted(rows, key=lambda r: (r["expiration"], float(r["strike_price"]), r["type"]))


def months(start: str, end: str):
    y, m = map(int, start.split("-"))
    ye, me = map(int, end.split("-"))
    while (y, m) <= (ye, me):
        yield y, m
        y, m = (y + 1, 1) if m == 12 else (y, m + 1)


def main(argv):
    start, end = (argv[1], argv[2]) if len(argv) == 3 else ("2020-01", "2026-11")
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for y, m in months(start, end):
        out = OUT_DIR / f"BTC_{y:04d}-{m:02d}-01.csv"
        if out.exists():
            print(f"{out.name}: cached", flush=True)
            continue
        t0 = time.perf_counter()
        try:
            rows = snapshot(y, m)
        except Exception as exc:
            print(f"{y:04d}-{m:02d}: skipped ({exc})", flush=True)
            continue
        tmp = out.with_suffix(".tmp")
        with tmp.open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=FIELDS)
            w.writeheader()
            w.writerows(rows)
        tmp.replace(out)
        n = sum(r["n_trades"] for r in rows)
        print(f"{out.name}: {len(rows)} instruments, {n} trades, spot {rows[0]['spot_ref']}, "
              f"carry {100 * rows[0]['carry']:.1f}% ({time.perf_counter() - t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main(sys.argv)
