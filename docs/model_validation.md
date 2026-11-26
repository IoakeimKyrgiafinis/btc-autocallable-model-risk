# Model Validation Report: BTC Phoenix Autocallable — Pricing Models and Model Reserve

| | |
|---|---|
| **Product** | 1Y Phoenix autocallable on BTC/USD, quarterly observations, memory coupon, European knock-in put |
| **Use** | Daily mark, risk (Greeks, P&L explain), model reserve |
| **Models reviewed** | Dupire local vol (LV), Heston stochastic vol, local-stochastic vol (LSV) with mixing factor |
| **Marking model** | LSV, mixing 0.50 |
| **Engine** | `qlib` (C++20), this repository |
| **Market data** | Deribit BTC options: live quotes (public API) and monthly snapshots built from Deribit's trade history, Jan 2020 – Nov 2026 |
| **Status** | Approved for marking *with a model reserve* and the restrictions in §9 |

---

## 1. Product and why model choice matters

The note pays a coupon `c` each quarter when BTC fixes at or above 80% of the initial level. Unpaid coupons are
remembered (memory). It redeems early at par plus coupon if BTC fixes at or above 100% on a quarterly date.
At maturity, if it has not been called and BTC is below 70%, the holder receives `100 × S_T / S_0` (knock-in
put); otherwise 100 plus any coupon due.

The price depends on the **joint distribution of BTC at the four fixing dates**, not just the terminal
distribution. Vanilla options pin down each marginal (the smile at each expiry), but not the transition from
one date to the next. That transition is governed by **forward skew**, the smile the model predicts *for the future*:

- **Local vol** flattens forward smiles. The skew seen today fades as the model rolls forward.
- **Stochastic vol** (Heston) regenerates the smile, so forward skew persists.
- **LSV** sits in between. It reprices vanillas exactly, like LV, and the mixing factor sets how much of the
  dynamics is stochastic.

Every model in the set fits the same vanillas. The spread of exotic prices between them is therefore
**model risk that the vanilla market cannot hedge or observe**. The reserve exists to hold capital against it.
The *direction* of the effect follows the sign of the skew. With put skew, more stochastic vol makes the note
more valuable to its holder; with call skew, as in BTC's 2020–21 bull market, it makes the note less valuable
(§7.3). Neither end of the model set is always the conservative one.

## 2. Market data and surface construction

**Source.**
- Deribit BTC options, which are inverse: premia are quoted in BTC.
- The USD premium is the BTC premium × the underlying future price.
- Implied vols are undiscounted Black-76 on that future, which is Deribit's own convention
  (`python/deribit_snapshots.py`).
- Today: live quotes from the Deribit public API.
- History: one snapshot per month, from Deribit's free trade-history API (`python/deribit_history.py`).
  Historical quotes are not freely available: the Tardis.dev free tier counts each 1–3 GB daily file
  against an undocumented daily transfer cap.

**History from trades.** Each monthly snapshot uses every BTC option trade on the first of the month
(00:00–24:00 UTC):
- Carry `b` is fitted through the origin to `ln(F / index)` from dated-futures trades in the two hours
  around noon.
- Each trade's moneyness is taken against the index *at the trade's own time*,
  `k = ln(K / (index_t e^{bT}))`, so the day's spot moves don't smear the smile (a sticky-moneyness
  assumption).
- Per instrument, the observation is the median trade IV. The median is robust to block and combo legs.
- A neighbour filter then drops prints more than max(10 vol pts, 20%) away from the adjacent strikes.

Trade IVs are noisier than quote mids. SSVI errors are 1.8 vol points at the median across months
(2.0–6.9 in thin 2020–21, 0.6–1.4 in 2025–26), against 0.78 on the live quote surface. The two sources
agree loosely: 1 Nov 2026 from trades gives a reserve of 0.37 / 0.40 (short/long), and 18 Nov 2026 from
quotes gives 0.35 / 0.46. They are different days, so this is a consistency check, not a test.

**Forwards and carry.**
- Each expiry's forward is its own underlying future price. The median across the chain is used, which is
  robust to stale quotes.
- Regressing `ln F` on `T` gives spot and a flat carry `b`. The regression's spot was 64,393 against Deribit's
  index at 64,387 on 2026-11-18.
- Discounting uses an approximate USD overnight rate `r` (a monthly table in `reserve_study.py`), with
  `q = r − b`, so `S e^{(r−q)T}` reproduces the futures curve.

**Quote filter.**
- Out-of-the-money options only.
- Two-sided markets only, with a bid/ask IV spread of at most 8 vol points.
- `|ln K/F| ≤ 2.5 σ_ATM √T`.
- Expiries from 7 days to 1.6 years.
- The mid IV is the observation.

**SSVI** (Gatheral–Jacquier):
`w(k, θ) = θ/2 · (1 + ρ φ(θ) k + √((φ k + ρ)² + 1 − ρ²))`, with `φ(θ) = η θ^{−γ}`.

- ATM total variance θ per expiry is interpolated from quotes at `k = 0` and forced to increase with T.
  This rules out calendar arbitrage.
- `(ρ, η, γ)` are fitted by Nelder–Mead in a reparameterisation that keeps
  `η (1 + |ρ|) ≤ 2` and `γ ∈ (0, 0.5]`, a sufficient condition for no butterfly arbitrage.
- Result: **the surface cannot carry static arbitrage by construction**, and the code checks this
  (`is_static_arbitrage_free`).

**Fit on 2026-11-18** (`results/smile_fit_2026-11-18.svg`): RMSE **0.78 vol points** on 254 quotes across
7 expiries.

![SSVI fit](../results/smile_fit_2026-11-18.svg)

**Finding — short-dated wings.** SSVI has one ρ for all expiries. At 9 and 16 days it fits the put wing but
underprices the call wing by 2–4 vol points, because the market's short-dated smile is more symmetric than its
long-dated one. From 3 months out, where the note's fixings sit, the fit is within about 0.5 vol points.
γ sits at its upper bound of 0.5. Impact and remediation are discussed in §8.

## 3. Models

### 3.1 Dupire local vol

`dS/S = (r − q) dt + σ_LV(S, t) dW`, where `σ_LV² = ∂_T w / g(k)`.

The numerator and the butterfly density `g(k)` come **analytically** from SSVI, not from finite differences of
noisy prices, which is the usual failure point of Dupire. Safeguards:
- if `g ≤ 0`, fall back to implied vol;
- variance is clamped to [1e-6, 25];
- `T` is floored at 1e-4.

| | |
|---|---|
| **Assumes** | Vol is a deterministic function of (S, t) |
| **Strength** | Reprices every vanilla on the surface exactly, up to discretisation |
| **Weakness** | Forward smiles flatten, so it misprices path-dependent skew exposure. It is the cheapest model for this note under put skew and the most expensive under call skew (§7.3). |

### 3.2 Heston

`dv = κ(θ − v) dt + ξ √v dW₂`, with `d⟨W₁, W₂⟩ = ρ dt`.

- **Pricing:** the "little-trap" characteristic function with the Lewis single-integral formula
  (Gauss–Legendre, 16 × 32 nodes).
- **Calibration:** Levenberg–Marquardt on vega-scaled errors against the SSVI surface on a 9-point
  moneyness grid per expiry.
  - Parameters are confined to a box (v0, θ ∈ [1e-4, 4]; κ ∈ [0.05, 50]; ξ ∈ [0.01, 10]; |ρ| < 0.99)
    through smooth log-logistic maps.
  - Two starts run: the caller's guess (last month's fit) and a neutral one from the average quoted variance.
    The better fit is kept.
  - **Finding:** before the box existed, the historical run broke on three dates. In Apr–May 2020 the warm
    start ran away to κ ≈ 10^6 and ξ ≈ 3·10^5, which made LSV price the note at 99.97 with a zero coupon.
    In Jan–Mar 2021 the fit drifted to the degenerate corner κ → 0, θ → ∞, where only κθ is identified.
    The regression test `HestonCalibration.AbsurdWarmStartStaysInBoxAndRecovers` reproduces the runaway.

Fit on 2026-11-18:

| v0 | κ | θ | ξ | ρ | RMSE |
|---|---|---|---|---|---|
| 0.210 | 13.9 | 0.204 | 4.29 | −0.30 | 0.53 vol pts |

- **Assumes:** five parameters describe the whole surface; variance is mean-reverting with square-root
  diffusion.
- **Finding:** fitting crypto's steep short-dated smile needs very high vol-of-vol and fast mean reversion.
  The Feller condition is badly violated (2κθ = 5.7 versus ξ² = 18.4), so variance spends a lot of time near
  zero. Full-truncation Euler is biased there. With 2^16 paths the Heston price drifts with the time step
  (§5.2): it is still moving at 126 steps/yr and stable from 252.
- **Stability over history:** a fit ends at a box edge (κ = 50, κ near 0.05, ξ = 10 or |ρ| = 0.99) on
  8 of 84 dates, all in 2020–21. The Heston fit error has a median of 0.85 vol points and reaches 3.3.
- **Role:** a challenger model in the reserve set. **Not suitable as a marking model**, because it leaves a
  vanilla mispricing (the RMSE above) that would itself become P&L. It enters the reserve only when its fit
  is good (§7.3).

### 3.3 LSV (marking model)

`dS/S = (r − q) dt + L(S, t) √v dW₁`, with Heston variance and vol-of-vol scaled to `mix × ξ`.

- **Leverage:** `L(S, t) = σ_LV(S, t) / √E[v | S_t = S]`, the Gyöngy matching condition. This guarantees the
  model reprices the same vanillas as LV.
- **Calibration:** the conditional expectation is estimated by the particle method
  (Guyon & Henry-Labordère): 20,000 particles, 50 equal-count bins per date.
- **Mixing parameter:** interpolates between LV (mix = 0) and full stochastic vol (mix = 1). It is not
  observable from vanillas. The market for forward-skew products (cliquets, forward-starts) would pin it down,
  but no liquid BTC market for those exists. The marking choice of 0.5 is a judgement, and **the reserve covers
  that judgement**.

## 4. Numerical methods

| Component | Method | Note |
|---|---|---|
| Monte Carlo RNG | Sobol (Joe–Kuo directions), digital shift, Brownian bridge | 16 randomised batches give an honest error |
| Time stepping | Log-Euler on spot; full-truncation Euler on variance; 252 steps/yr | Fixings sit on the grid |
| Knock-in | European (maturity only) for this note | Daily monitoring supported, with a bridge crossing correction |
| Barrier check (validation) | Crank–Nicolson in ln S, Rannacher start, barrier on the grid boundary | Reference for MC |
| Greeks | Bump and reprice with common random numbers | Spot sticky-moneyness; vega bumps every ATM vol by +1 point and recalibrates Heston |
| P&L explain | Second-order Taylor including **vanna** and **volga** | §6 |

## 5. Validation evidence

### 5.1 Unit and benchmark tests (`tests/`, 43 tests, all passing)

| Test | Benchmark | Tolerance |
|---|---|---|
| PDE knock-outs (DOC/DOP/UOC/UOP, ± rebate) | Reiner–Rubinstein closed form | 2e-3 on spot 100 |
| MC barrier on **monthly** steps with bridge correction | Closed form | Within MC error |
| Heston Fourier, ξ → 0, ρ = 0 | Black–Scholes with integrated variance | 2e-4 |
| Heston MC | Heston Fourier | 0.4 vol points |
| Heston calibration from an absurd warm start (κ = 10^6, ξ = 3·10^5) | Stays in the box, recovers ρ | 0.05 |
| LV MC reprices the SSVI smile | SSVI | 0.4 vol points |
| LSV MC reprices the SSVI smile | SSVI | 0.8 vol points |
| LSV with mix = 0 | LV price | Within MC error |
| Sobol | Primitivity; (0,m,1)-net in 600 dims; (0,m,2)-net | Exact |
| Brownian bridge | Orthogonality, A Aᵀ = I | 1e-12 |
| SSVI derivatives | Finite differences | 1e-8 (dw/dk), 1e-6 (dw/dT) |
| SSVI calibration | Recovers known parameters; g(k) > 0 at the arbitrage bound | — |
| Implied vol | Round trip at 5%–300% vols, deep OTM | 1e-8 |

### 5.2 Convergence on the real surface (2026-11-18, `python/convergence_check.py`)

Test note with a coupon of 4.5% per quarter.

**Paths** (252 steps/yr):

| Paths | LV | LSV(0.5) | Heston |
|---|---|---|---|
| 2^12 | 97.500 ± 0.073 | 98.161 ± 0.160 | 98.489 ± 0.234 |
| 2^14 | 97.507 ± 0.031 | 97.997 ± 0.086 | 98.191 ± 0.139 |
| 2^16 | 97.504 ± 0.018 | 97.934 ± 0.026 | 98.071 ± 0.034 |
| 2^18 | 97.485 ± 0.009 | 97.924 ± 0.016 | 98.104 ± 0.024 |

**Time steps** (2^16 paths):

| Steps/yr | 26 | 52 | 126 | 252 | 504 |
|---|---|---|---|---|---|
| LV | 97.513 | 97.514 | 97.497 | 97.504 | 97.492 |
| LSV(0.5) | 97.889 | 97.928 | 97.928 | 97.934 | 97.912 |
| Heston | **97.527** | **97.859** | 98.007 | 98.071 | 98.079 |

**Random numbers** (LSV, 2^16 paths): Sobol + bridge gives 97.934 ± 0.026; pseudo-random antithetic gives
97.822 ± 0.078. That is a 3× smaller error for the same cost, and the two agree within 1.4 σ.

**Conclusions:**
- Errors shrink at about the QMC rate.
- 252 steps/yr is converged for LV and LSV.
- Heston carries a time-step bias of about 0.55 at 26 steps/yr, falling below 0.01 at 252, which is the
  Feller-violation effect from §3.2.
- **Production setting for the reserve: 2^17 paths, 252 steps/yr.** LSV and Heston errors are about 0.02–0.03,
  an order of magnitude below the reserve.
- The earlier 2^15 setting gave errors of about 0.08, too close to the quantity being measured, and was raised.

## 6. Greeks and P&L explain

The engine computes bump Greeks under LSV(0.5), including vanna and volga, and a second-order Taylor
explain. The arithmetic is unit-tested. The question here is whether the second-order Greeks are
**statistically reliable**. Test setup:
- synthetic test market, one-day stress of spot −4% and ATM vols +3 points;
- repeated over 5–8 independent seeds (Monte Carlo seed and LSV particle seed);
- bumps of ±1% spot and ±1 vol point, with common random numbers.

| Model, paths | Volga, mean ± sd | Vanna + volga P&L, mean ± sd | Unexplained without them | Unexplained with them | Actual P&L |
|---|---|---|---|---|---|
| LSV(0.5), 2^15 | −30 ± 161 | −0.09 ± 0.11 | +0.01 ± 0.35 | +0.10 ± 0.41 | −2.41 |
| Local vol, 2^15 | +25 ± 191 | +0.01 ± 0.11 | +0.06 ± 0.10 | +0.05 ± 0.21 | −2.38 |
| LSV(0.5), 2^18 | −64 ± 63 | −0.07 ± 0.04 | −0.03 ± 0.07 | +0.04 ± 0.09 | −2.40 |

At 2^15 paths (LSV) gamma and vanna were no better: gamma −4.3e-8 ± 1.1e-7 and vanna +9.5e-4 ± 1.0e-3 per USD per vol.
`python/greek_noise.py` reproduces the table.

**Finding — second-order bump Greeks are noise-dominated on this payoff.**
- At 2^15 paths, gamma, vanna and volga have standard deviations larger than their means. Adding them makes
  the explain *noisier*, not better.
- The cause is the payoff, not LSV. Local vol, with no particle calibration, is just as noisy. Second
  differences with small bumps on a payoff with digital features (the autocall and knock-in barriers)
  cancel much less noise under common random numbers than they do for smooth payoffs.
- At 2^18 paths, the vanna and volga terms are small (about −0.07 against an actual of −2.40). The
  first-order explain already leaves a residual indistinguishable from zero.
- A single-seed run of an earlier version showed the residual falling from 0.33 to 0.19 with vanna and
  volga. Repeating over seeds showed that improvement was within the noise. It is withdrawn.

**Consequences:**
- For this product, delta, vega and theta drive the explain.
- Second-order terms should be reported only with an error bar from seed repeats.
- Reliable second-order Greeks need larger, scenario-sized bumps, more paths, or pathwise/likelihood-ratio
  estimators (L7, §9).
- A real-data explain needs consecutive daily history (L11).

## 7. Model reserve

### 7.1 Method

For each valuation date:
1. Calibrate every model to the same surface.
2. Set the coupon so the note is worth **98** under the mark, LSV(0.5): a 2% issuance margin, so notes are
   comparable across regimes. The price is exactly linear in the coupon under common random numbers, so two
   prices solve it.
3. Price under LV, Heston and LSV with mix 0.25, 0.5, 0.75 and 1.0.

Reserve definitions:
- reserve (desk **short** the note, i.e. issuer) = max(0, max over models − mark)
- reserve (desk **long**) = max(0, mark − min over models)

### 7.2 Result on the live surface, 2026-11-18

Spot 64,393; ATM 3M vol 40.7%; fair coupon 4.54% per quarter; 2^17 paths.

| LV | LSV 0.25 | **LSV 0.50 (mark)** | LSV 0.75 | LSV 1.00 | Heston |
|---|---|---|---|---|---|
| 97.54 | 97.76 | **98.00** | 98.19 | 98.35 | 98.15 |

| Spread across models | Reserve, desk short | Reserve, desk long | Largest MC error |
|---|---|---|---|
| 0.81 | **0.35** | **0.46** | 0.024 |

The ordering (LV lowest, price rising with vol-of-vol) is the forward-skew effect from §1. It matches the
synthetic study, which is evidence that the engine behaves as theory predicts on real data.

### 7.3 History: 83 monthly snapshots, Jan 2020 – Nov 2026

The same procedure ran on the first of every month (built from trades, §2), plus the live date
(`results/reserve_study.csv`).

![Reserve history](../results/reserve_history.svg)

**Finding 1 — the skew sign sets the direction of model risk.** The forward-skew premium, LSV(1.0) minus LV,
has a correlation of **−0.92** with SSVI ρ (+0.92 with the 3M put–call skew). Its correlation with the
ATM vol level is only −0.44.

| Regime | Months | Median ρ | Median LSV(1.0) − LV | Median reserve, short | Median reserve, long |
|---|---|---|---|---|---|
| 2020–21 bull market, call skew | 24 | +0.03 | −0.15 | 0.20 | 0.78 |
| 2022 crashes (Luna, 3AC, FTX), put skew | 12 | −0.21 | +0.61 | 0.27 | 0.34 |
| 2023–24 | 24 | +0.04 | +0.02 | 0.14 | 0.24 |
| 2025–26, put skew | 24 | −0.16 | +0.64 | 0.31 | 0.39 |

The 2025–26 row includes the 2026-11-18 live-quote date (24 = 23 monthly snapshots + 1 live).

- Under put skew, LSV(1.0) is the most expensive model and sets the issuer's reserve.
- Under call skew, the order flips: **local vol is the most expensive** (it set the max on 26 of 84 dates),
  and more stochastic vol makes the note cheaper.
- A reserve built as "mark versus LV" alone, the textbook intuition, would have been on the wrong side for
  a third of the history. The model set must include both ends.
- **Causal check** (`python/skew_scenario.py`): on the 2026-11-18 surface, only SSVI ρ was changed, with all
  models recalibrated and the coupon fixed.

  | ρ | LSV(1.0) − LV | Heston − LV | Principal leg of the LSV gap | P(KI), LV → LSV(1.0) |
  |---|---|---|---|---|
  | −0.4 | +1.05 | +0.91 | +0.89 | 14.6% → 13.3% |
  | 0.0 | +0.27 | +0.05 | +0.25 | 14.7% → 14.5% |
  | +0.4 | −0.46 | −1.03 | −0.34 | 14.2% → 15.0% |

  - About 85% of the gap sits in the principal leg, the zero-coupon note, and tracks the knock-in
    probability.
  - The vanillas fix P(S_T < 70%) in every model. Knock-in also requires *no* earlier autocall, so models
    differ in how many low-ending paths had first fixed above 100%. That path dependence is what the skew
    sign controls.
  - Autocall probability is slightly lower under stochastic vol at every ρ, so it does not drive the flip.
  - The crossover sits near ρ ≈ +0.15, not 0: with a symmetric smile, vol-of-vol alone puts LSV(1.0) 0.27
    above LV.

**Finding 2 — the vol level matters less than the skew.** BTC's ATM 3M vol ranged from 37% to 109%. The
issuer reserve does not follow it. Once Heston fit failures are excluded, the largest put-skew reserves came in calm-vol 2025–26 (0.42–0.44 at
37–42% vol), when the skew was steepest (ρ ≈ −0.35).

**Finding 3 — Heston drives the tail of the long-side reserve, and that tail is mostly fit error.** Heston
set the model minimum on 43 of 84 dates.

| Model set | Reserve short: median / p90 / max | Reserve long: median / p90 / max |
|---|---|---|
| All models | 0.23 / 0.37 / 0.72 | 0.39 / 0.98 / 1.74 |
| Excluding Heston | 0.21 / 0.37 / 0.44 | 0.13 / 0.41 / 0.63 |
| Heston only when its fit error ≤ 1 vol point and it is off the box edges (dropped on 35 dates) | 0.21 / 0.37 / 0.44 | 0.27 / 0.57 / 1.06 |

- The two maxima (0.72 short in Feb 2021, 1.74 long in Jan 2021) both come from Heston fits at the box
  edges with 2.7–3.3 vol points of vanilla error. That is calibration failure, not forward-skew risk.
- Gating Heston on fit quality leaves the issuer-side reserve essentially unchanged: p90 0.37, max 0.44.

**Numerical noise.** MC errors are 0.045 at the median and 0.098 at worst (the highest-vol months), at
2^17 paths. They are small against the median reserve but not negligible against its month-to-month
changes. That is the reason for the noise buffer in §9.

## 8. Limitations

| # | Limitation | Impact | Mitigation |
|---|---|---|---|
| L1 | SSVI has one ρ for all expiries, so it underfits the short-dated call wing (§2) | Small. Fixings are at 3M or later, where the fit is about 0.5 vol points. Larger for any product with short-dated exposure. | Move to eSSVI (ρ by maturity) or per-slice SVI with calendar constraints |
| L2 | The LSV mixing factor is not observable | Directly the reserve | The reserve covers mix ∈ [0.25, 1] and Heston |
| L3 | Heston violates Feller and needs ≥ 252 steps/yr | 0.55 bias at 26 steps/yr | Production uses 252 steps/yr. Andersen QE scheme is on the roadmap. |
| L4 | Heston's vanilla misfit (median 0.85, up to 3.3 vol points) enters the reserve | Sets both reserve maxima in the history (§7.3) | Heston enters the reserve only when its fit error is ≤ 1 vol point and it is off the box edges |
| L5 | Flat rate and carry; deterministic rates | Negligible against vol risk over 1Y | — |
| L6 | No jumps. BTC gaps (exchange events, liquidations) are not modelled explicitly. | Matters most for knock-in risk on daily monitoring | Bates/SVJ as an extra challenger model |
| L7 | Bump Greeks on a discontinuous payoff are noisy | Gamma, vanna and volga are noise-dominated at 2^15 paths; sd ≈ mean even at 2^18 (§6) | Report second-order Greeks with seed-repeat error bars; scenario-sized bumps; pathwise/LR Greeks on the roadmap |
| L8 | USD rate is an approximate monthly table | Only discounts the USD notional, under 0.1 on the price | Replace with SOFR/OIS when available |
| L9 | Mid IVs with no bid/ask weighting; a single snapshot time | Fit noise in thin markets | Weight by inverse spread; average several minutes |
| L10 | History comes from trades, not quotes: a day of prints, normalised by the index at each trade | Fit error of 1.8 vol points at the median, up to 6.9 in 2020–21 | Licensed quote history (Tardis paid tier) for production backtests |
| L11 | One snapshot per month: no consecutive-day P&L explain on real data | The explain in §6 is validated only on synthetic moves | Daily history for a P&L-explain backtest |

## 9. Recommendation

1. **Approve LSV(0.5) as the marking model** for BTC Phoenix autocallables up to 1Y with quarterly
   observations and European knock-in.
2. **Hold a model reserve** equal to the distance from the mark to the most adverse model, signed for the
   book's direction.
   - The model set is {LV, LSV 0.25 / 0.75 / 1.0}, plus Heston only when its fit error is ≤ 1 vol point and
     it is off its box edges.
   - The set must contain **both** LV and high-mixing LSV, because the adverse end flips with the skew sign
     (§7.3).
   - On 2026-11-18 the issuer desk (short the note) needs **0.35% of notional**. Adding 2 × the largest MC
     error (about 0.05) as a numerical buffer gives **0.40%**.
   - Over 2020–2026 the issuer reserve on this basis had a median of 0.21% and a 90th percentile of 0.37%,
     and never exceeded 0.44%. A floor of **0.25%** keeps the reserve from being released in
     flat-skew months, when the model set happens to agree.
   - Recompute daily with 2^17 paths and 252 steps/yr.
3. **Restrictions:**
   - Daily-monitored knock-ins, maturities beyond the longest liquid expiry, and step-down autocall schedules
     require their own reserve run before trading.
   - Trading is not approved when the SSVI fit RMSE exceeds 1.5 vol points at the note's fixing dates.
4. **Monitoring triggers**, each prompting a review:
   - SSVI γ or ρ at their bounds for five consecutive days;
   - a change in the sign of ρ, which flips which model is adverse;
   - Heston RMSE above 1 vol point, or Heston at a box edge;
   - LSV vanilla repricing error above 1 vol point;
   - daily P&L-explain residual above 25% of actual P&L.
5. **Remediation** (in priority order):
   - eSSVI for L1;
   - Andersen QE scheme for L3;
   - a Bates challenger model for L6;
   - pathwise Greeks for L7.

## Appendix: reproduce

```bash
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build && ctest --test-dir build --output-on-failure
python3 python/deribit_snapshots.py --live          # today's chain
python3 python/deribit_history.py 2020-01 2026-11   # monthly history from trades
python3 python/reserve_study.py                     # all snapshots (~15 min)
python3 python/convergence_check.py 2026-11-18
python3 python/skew_scenario.py 2026-11-18          # rho-flip causal test
python3 python/plot_study.py 2026-11-18 2022-06-01
```

Windows users should follow the MSYS2 section of the [README](../README.md#windows-msys2-ucrt64) for the toolchain
and Python module setup.
