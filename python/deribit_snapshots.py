"""Extract one BTC option-chain snapshot per month from Tardis' free Deribit data.

Tardis publishes the first day of every month without an API key. A day of
Deribit `options_chain` is ~3 GB gzipped, so we stream it and stop after the
first few minutes: the file opens with the state of every instrument at
00:00 UTC, which is all a daily snapshot needs (~10-30 MB read per date).

Output: data/deribit/BTC_YYYY-MM-DD.csv, one row per option (latest quote in
the window), columns as in Tardis plus nothing derived. Fitting happens in
reserve_study.py.

    python3 -I python/deribit_snapshots.py 2021-01 2026-11
    python3 -I python/deribit_snapshots.py --live   # today's chain, Deribit API

The anonymous Tardis tier has a daily data-transfer cap (HTTP 429, code 277). Finished
dates are cached, so rerunning the same command the next day resumes where it stopped.
"""
import csv
import gzip
import io
import pathlib
import sys
import time
import urllib.error
import urllib.request

URL = "https://datasets.tardis.dev/v1/deribit/options_chain/{y:04d}/{m:02d}/01/OPTIONS.csv.gz"
OUT_DIR = pathlib.Path(__file__).resolve().parents[1] / "data" / "deribit"
WINDOW_US = 5 * 60 * 1_000_000  # keep quotes from the first 5 minutes of the day
KEEP = ["symbol", "timestamp", "type", "strike_price", "expiration", "open_interest", "bid_price", "bid_iv",
        "ask_price", "ask_iv", "mark_price", "mark_iv", "underlying_index", "underlying_price", "delta"]


def months(start: str, end: str):
    y, m = map(int, start.split("-"))
    ye, me = map(int, end.split("-"))
    while (y, m) <= (ye, me):
        yield y, m
        y, m = (y + 1, 1) if m == 12 else (y, m + 1)


def snapshot(y: int, m: int) -> list[dict]:
    req = urllib.request.Request(URL.format(y=y, m=m), headers={"User-Agent": "qlib-research/0.1"})
    latest: dict[str, dict] = {}
    with urllib.request.urlopen(req, timeout=120) as resp:
        stream = io.TextIOWrapper(gzip.GzipFile(fileobj=resp), encoding="utf-8", newline="")
        reader = csv.DictReader(stream)
        start = None
        for row in reader:
            ts = int(row["local_timestamp"])
            start = ts if start is None else start
            if ts - start > WINDOW_US:
                break
            if row["symbol"].startswith("BTC-"):
                latest[row["symbol"]] = {k: row[k] for k in KEEP}

    return list(latest.values())


def snapshot_with_retry(y: int, m: int, attempts: int = 6) -> list[dict]:
    """The free endpoint rate-limits (HTTP 429); back off politely and retry."""
    delay = 30.0
    for i in range(attempts):
        try:
            return snapshot(y, m)
        except urllib.error.HTTPError as exc:
            if exc.code != 429 or i == attempts - 1:
                raise
            wait = float(exc.headers.get("Retry-After") or delay)
            if wait > 900:  # per-file daily quota: rerun tomorrow, cached dates are skipped
                raise
            print(f"  rate limited, waiting {wait:.0f} s")
            time.sleep(wait)
            delay = min(delay * 2, 600.0)
    return []


MONTHS = {m: i + 1 for i, m in enumerate("JAN FEB MAR APR MAY JUN JUL AUG SEP OCT NOV DEC".split())}
LIVE_URL = "https://www.deribit.com/api/v2/public/get_book_summary_by_currency?currency=BTC&kind=option"


def black76_iv(price: float, F: float, K: float, T: float, is_call: bool) -> float | None:
    """Undiscounted Black-76 implied vol by bisection (Deribit quotes IV this way, r = 0)."""
    intrinsic = max(F - K, 0.0) if is_call else max(K - F, 0.0)
    if not (price > intrinsic and price < (F if is_call else K)):
        return None
    from math import erf, log, sqrt

    def black(s):
        d1 = (log(F / K) + 0.5 * s * s * T) / (s * sqrt(T))
        n = lambda x: 0.5 * (1 + erf(x / sqrt(2)))  # noqa: E731
        c = F * n(d1) - K * n(d1 - s * sqrt(T))
        return c if is_call else c - F + K

    lo, hi = 1e-4, 10.0
    for _ in range(100):
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if black(mid) < price else (lo, mid)
    return 0.5 * (lo + hi)


def live_snapshot() -> tuple[str, list[dict]]:
    """Current BTC chain from Deribit's public API, in the same columns as the Tardis files.

    Deribit option prices are in BTC; USD premium = BTC price x underlying (future) price.
    Bid/ask IVs are backed out with undiscounted Black-76 on that underlying, Deribit's convention.
    """
    import datetime
    import json

    req = urllib.request.Request(LIVE_URL, headers={"User-Agent": "qlib-research/0.1"})
    with urllib.request.urlopen(req, timeout=60) as resp:
        data = json.load(resp)["result"]
    now_ms = max(d["creation_timestamp"] for d in data)
    rows = []
    for d in data:
        _, exp, strike, cp = d["instrument_name"].split("-")
        day, mon, yy = int(exp[:-5]), MONTHS[exp[-5:-2]], 2000 + int(exp[-2:])
        exp_dt = datetime.datetime(yy, mon, day, 8, tzinfo=datetime.timezone.utc)  # Deribit expiry 08:00 UTC
        exp_us = int(exp_dt.timestamp() * 1e6)
        T = (exp_us - now_ms * 1000) / (365.0 * 24 * 3600 * 1e6)
        F, K, is_call = d["underlying_price"], float(strike), cp == "C"
        ivs = {}
        for side in ("bid", "ask"):
            px = d.get(f"{side}_price")
            iv = black76_iv(px * F, F, K, T, is_call) if px and T > 0 else None
            ivs[side] = "" if iv is None else f"{100 * iv:.2f}"
        rows.append({"symbol": d["instrument_name"], "timestamp": now_ms * 1000, "type": "call" if is_call else "put",
                     "strike_price": strike, "expiration": exp_us, "open_interest": d.get("open_interest", ""),
                     "bid_price": d.get("bid_price") or "", "bid_iv": ivs["bid"], "ask_price": d.get("ask_price") or "",
                     "ask_iv": ivs["ask"], "mark_price": d.get("mark_price", ""), "mark_iv": d.get("mark_iv", ""),
                     "underlying_index": d.get("underlying_index", ""), "underlying_price": F, "delta": ""})
    date = datetime.datetime.fromtimestamp(now_ms / 1000, datetime.timezone.utc).strftime("%Y-%m-%d")
    return date, rows


def write_rows(out: pathlib.Path, rows: list[dict]) -> None:
    tmp = out.with_suffix(".tmp")
    with tmp.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=KEEP)
        w.writeheader()
        w.writerows(sorted(rows, key=lambda r: (int(r["expiration"]), float(r["strike_price"]), r["type"])))
    tmp.replace(out)


def main(argv):
    if len(argv) == 2 and argv[1] == "--live":
        OUT_DIR.mkdir(parents=True, exist_ok=True)
        date, rows = live_snapshot()
        out = OUT_DIR / f"BTC_{date}.csv"
        write_rows(out, rows)
        print(f"{out.name}: {len(rows)} options (live Deribit API)")
        return
    start, end = (argv[1], argv[2]) if len(argv) == 3 else ("2021-01", "2026-11")
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for y, m in months(start, end):
        out = OUT_DIR / f"BTC_{y:04d}-{m:02d}-01.csv"
        if out.exists():
            print(f"{out.name}: cached")
            continue
        t0 = time.perf_counter()
        try:
            rows = snapshot_with_retry(y, m)
        except Exception as exc:  # 404 for dates Tardis doesn't have, network errors
            print(f"{y:04d}-{m:02d}: skipped ({exc})")
            continue
        if not rows:
            print(f"{y:04d}-{m:02d}: no BTC rows")
            continue
        write_rows(out, rows)
        print(f"{out.name}: {len(rows)} options in {time.perf_counter() - t0:.1f} s", flush=True)
        time.sleep(5)  # be polite to the free endpoint


if __name__ == "__main__":
    main(sys.argv)
