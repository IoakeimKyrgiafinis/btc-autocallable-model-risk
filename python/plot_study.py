"""Static SVG charts for the model-validation write-up (no matplotlib needed).

    python3 python/plot_study.py [smile-date]

results/reserve_history.svg : reserve (short / long) and ATM 3M vol per snapshot, stacked panels
results/smile_fit_<date>.svg: market mid IVs vs the SSVI fit, one panel per expiry
"""
import csv
import datetime
import math
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import reserve_study as rs  # noqa: E402
import _qlib as ql  # noqa: E402  (path set up by reserve_study)

RES = rs.ROOT / "results"
SURFACE, INK, INK2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"
BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"
FONT = "font-family='Inter, Segoe UI, Helvetica, Arial, sans-serif'"


def nice_ticks(lo, hi, n=4):
    if hi <= lo:
        hi = lo + 1
    raw = (hi - lo) / n
    mag = 10 ** math.floor(math.log10(raw))
    step = min((s * mag for s in (1, 2, 2.5, 5, 10) if s * mag >= raw), default=10 * mag)
    start = math.floor(lo / step) * step
    ticks = []
    t = start
    while t <= hi + 1e-9 * step:
        ticks.append(round(t, 10))
        t += step
    return ticks


class Panel:
    def __init__(self, x0, y0, w, h, xlim, ylim, title, yfmt="{:g}"):
        self.x0, self.y0, self.w, self.h = x0, y0, w, h
        self.xlim, self.title, self.yfmt = xlim, title, yfmt
        self.yt = nice_ticks(*ylim)
        self.ylim = (min(self.yt[0], ylim[0]), max(self.yt[-1], ylim[1]))
        self.parts = []

    def sx(self, x):
        a, b = self.xlim
        return self.x0 + (x - a) / (b - a) * self.w

    def sy(self, y):
        a, b = self.ylim
        return self.y0 + self.h - (y - a) / (b - a) * self.h

    def frame(self, xticks):
        p = self.parts
        p.append(f"<text x='{self.x0}' y='{self.y0 - 10}' fill='{INK}' font-size='13' font-weight='600' {FONT}>"
                 f"{self.title}</text>")
        for t in self.yt:
            y = self.sy(t)
            p.append(f"<line x1='{self.x0}' x2='{self.x0 + self.w}' y1='{y:.1f}' y2='{y:.1f}' stroke='{GRID}'/>")
            p.append(f"<text x='{self.x0 - 6}' y='{y + 4:.1f}' text-anchor='end' fill='{INK2}' font-size='11' {FONT}>"
                     f"{self.yfmt.format(t)}</text>")
        for x, label in xticks:
            p.append(f"<text x='{self.sx(x):.1f}' y='{self.y0 + self.h + 16}' text-anchor='middle' fill='{INK2}' "
                     f"font-size='11' {FONT}>{label}</text>")

    def line(self, pts, color, width=2):
        d = " ".join(f"{'M' if i == 0 else 'L'}{self.sx(x):.1f},{self.sy(y):.1f}" for i, (x, y) in enumerate(pts))
        self.parts.append(f"<path d='{d}' fill='none' stroke='{color}' stroke-width='{width}' "
                          f"stroke-linejoin='round' stroke-linecap='round'/>")

    def dots(self, pts, color, r=3):
        for x, y in pts:
            self.parts.append(f"<circle cx='{self.sx(x):.1f}' cy='{self.sy(y):.1f}' r='{r}' fill='{color}' "
                              f"stroke='{SURFACE}' stroke-width='1.5'/>")

    def label(self, x, y, text, color=INK2, anchor="start", dx=6):
        self.parts.append(f"<text x='{self.sx(x) + dx:.1f}' y='{self.sy(y) + 4:.1f}' text-anchor='{anchor}' "
                          f"fill='{color}' font-size='11' {FONT}>{text}</text>")


def svg(width, height, title, desc, body):
    return (f"<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 {width} {height}' width='{width}' "
            f"height='{height}' role='img'><title>{title}</title><desc>{desc}</desc>"
            f"<rect width='100%' height='100%' fill='{SURFACE}'/>{body}</svg>")


def legend(items, x, y):
    out, cx = [], x
    for name, color, kind in items:
        mark = (f"<circle cx='{cx + 6}' cy='{y - 4}' r='4' fill='{color}'/>" if kind == "dot" else
                f"<line x1='{cx}' x2='{cx + 14}' y1='{y - 4}' y2='{y - 4}' stroke='{color}' stroke-width='2'/>")
        out.append(mark + f"<text x='{cx + 20}' y='{y}' fill='{INK}' font-size='12' {FONT}>{name}</text>")
        cx += 30 + 7 * len(name)
    return "".join(out)


def reserve_history():
    rows = list(csv.DictReader((RES / "reserve_study.csv").open(encoding="utf-8")))
    if not rows:
        return
    to_x = lambda d: datetime.date.fromisoformat(d).toordinal()  # noqa: E731
    xs = [to_x(r["date"]) for r in rows]
    xlim = (min(xs) - 15, max(xs) + 15)
    years = sorted({int(r["date"][:4]) for r in rows})
    xticks = [(datetime.date(y, 1, 1).toordinal(), str(y)) for y in years
              if xlim[0] <= datetime.date(y, 1, 1).toordinal() <= xlim[1]] or [(xs[0], rows[0]["date"])]

    rows_t = [(x, r) for x, r in zip(xs, rows) if r.get("source", "trades") == "trades"]  # one point per month
    short = [(x, float(r["reserve_short"])) for x, r in rows_t]
    long_ = [(x, float(r["reserve_long"])) for x, r in rows_t]
    prem = [(x, float(r["p_LSV_1.00"]) - float(r["p_LocalVol"])) for x, r in rows_t]
    rho = [(x, float(r["ssvi_rho"])) for x, r in rows_t]
    W, L = 760, 60
    pw = W - L - 90
    p1 = Panel(L, 60, pw, 170, xlim, (0, max(v for _, v in short + long_) * 1.05),
               "Model reserve, % of notional (1Y quarterly Phoenix issued at 98, mark LSV 0.5)", "{:.1f}")
    p2 = Panel(L, 290, pw, 120, xlim, (min(v for _, v in prem), max(v for _, v in prem)),
               "Forward-skew premium: LSV(1.0) minus local vol price", "{:+.1f}")
    p3 = Panel(L, 470, pw, 120, xlim, (min(v for _, v in rho), max(v for _, v in rho)),
               "SSVI skew parameter rho (negative = put skew)", "{:+.1f}")
    for p in (p1, p2, p3):
        p.frame(xticks)
    for p in (p2, p3):  # zero reference line
        p.parts.append(f"<line x1='{p.x0}' x2='{p.x0 + p.w}' y1='{p.sy(0):.1f}' y2='{p.sy(0):.1f}' "
                       f"stroke='{INK2}' stroke-width='1'/>")
    for p, s, c in ((p1, long_, ORANGE), (p1, short, BLUE), (p2, prem, AQUA), (p3, rho, AQUA)):
        p.line(s, c)
        p.dots(s, c, r=2.5)
    body = "".join(p1.parts + p2.parts + p3.parts) + legend(
        [("Reserve if desk is short the note", BLUE, "line"), ("Reserve if desk is long", ORANGE, "line")], L, 24)
    (RES / "reserve_history.svg").write_text(svg(W, 620, "Model reserve history",
                                                  "Monthly BTC reserve, forward-skew premium and SSVI rho, 2020-2026",
                                                  body), encoding="utf-8")


def smile_fit(date):
    path = next(p for p in (rs.TRADES_DIR / f"BTC_{date}.csv", rs.DATA_DIR / f"BTC_{date}.csv") if p.exists())
    d = rs.build_market(path)
    fit = ql.calibrate_ssvi(d["expiries"], d["atm_vols"], d["quotes"])
    surf = fit.surface
    by_T = {}
    for q in d["quotes"]:
        by_T.setdefault(q.expiry, []).append((math.log(q.strike / q.forward), 100 * q.implied_vol))
    Ts = sorted(by_T)
    if len(Ts) > 6:  # spread six panels across the term structure
        Ts = [Ts[round(i * (len(Ts) - 1) / 5)] for i in range(6)]
    cols, pw, ph = 3, 220, 150
    rows_n = math.ceil(len(Ts) / cols)
    parts = []
    for i, T in enumerate(Ts):
        pts = sorted(by_T[T])
        ks = [k for k, _ in pts]
        model = [(k, 100 * surf.implied_vol(k, T)) for k in
                 (ks[0] + j * (ks[-1] - ks[0]) / 60 for j in range(61))]
        lo = min(v for _, v in pts + model)
        hi = max(v for _, v in pts + model)
        p = Panel(55 + (i % cols) * (pw + 45), 90 + (i // cols) * (ph + 60), pw, ph, (ks[0], ks[-1]),
                  (lo - 2, hi + 2), f"T = {T * 365:.0f} days", "{:.0f}")
        p.frame([(t, f"{t:+.1f}" if t else "0") for t in nice_ticks(ks[0], ks[-1], 4) if ks[0] <= t <= ks[-1]])
        p.dots(pts, BLUE, r=2.5)
        p.line(model, ORANGE)
        parts += p.parts
    W = 55 + cols * (pw + 45)
    H = 90 + rows_n * (ph + 60)
    head = (f"<text x='55' y='22' fill='{INK}' font-size='14' font-weight='600' {FONT}>BTC smile {date}: "
            f"SSVI fit rmse {100 * fit.rmse_vol:.2f} vol pts on {len(d['quotes'])} quotes "
            f"(x: ln K/F, y: implied vol %)</text>")
    obs = "Deribit trade IV (daily median)" if path.parent == rs.TRADES_DIR else "Deribit mid IV"
    body = head + legend([(obs, BLUE, "dot"), ("SSVI", ORANGE, "line")], 55, 46) + "".join(parts)
    (RES / f"smile_fit_{date}.svg").write_text(svg(W, H, f"SSVI fit {date}", "Market vs SSVI smile per expiry", body),
                                               encoding="utf-8")


if __name__ == "__main__":
    RES.mkdir(exist_ok=True)
    reserve_history()
    for date in sys.argv[1:]:
        smile_fit(date)
