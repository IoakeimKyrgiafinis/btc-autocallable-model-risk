# How qlib works: a complete walkthrough

This document explains everything in the project: what each piece does, why it is built that way, how the
pieces connect, and what was found. Read it alongside the code; file paths are given for every component.

---

## Part 1. The question the project answers

> A bank sells a BTC autocallable note to clients. Which model should it use to price and hedge the note,
> and how much money should it hold back in case that model is wrong?

The money held back is the **model reserve**. Banks book one when the price of a product depends on something
the market does not tell you. Here that "something" is the **forward skew**: how the smile will look in the
future. Every model in the project is calibrated to the same option prices today, so they agree on every
vanilla option. They disagree on the autocallable, and the size of that disagreement is the reserve.

The full pipeline:

```
Deribit option prices
   -> implied vols, forwards, carry                         (python/deribit_*.py)
   -> SSVI volatility surface (arbitrage-free)              (vol/ssvi_*)
   -> three models calibrated to that surface:
        Dupire local vol                                    (vol/local_vol)
        Heston stochastic vol                               (pricing/heston, calib/heston_calibrator)
        LSV = local vol x stochastic vol, mixing 0.25-1.0   (mc/lsv)
   -> Monte Carlo pricing of the autocallable in each model (mc/mc_engine, mc/payoffs)
   -> reserve = distance from the mark (LSV 0.5) to the most adverse model   (risk/exotic_risk)
   -> Greeks and P&L explain under the marking model        (risk/exotic_risk)
   -> 83 months of history + a validation report            (python/reserve_study.py, docs/)
```

---

## Part 2. The product: a Phoenix autocallable

Settings used throughout (`mc/payoffs.hpp`, `AutocallableSpec`):

- Notional 100, struck at today's spot `S0`, maturity 1 year, observations every quarter.
- **Autocall**: on a quarterly date, if `S >= 100% S0` the note redeems at 100 plus the coupon. It is over.
- **Coupon**: on a quarterly date, if `S >= 80% S0` the holder gets the coupon `c` (for example 4.5%).
- **Memory**: coupons missed earlier are paid too when the condition is next met.
- **Knock-in put**: at maturity, if the note was never called and `S_T < 70% S0`, the holder gets
  `100 x S_T/S0` instead of 100. They take the loss. Above 70% they get 100 back.

Example path: quarter 1 BTC at 90% (coupon paid: 4.5), quarter 2 at 75% (no coupon, remembered),
quarter 3 at 102% (autocall: 100 + 4.5 + the remembered 4.5). The holder gets 4.5 + 109 in total.

**Why it is hard to price.** The value depends on the **joint** behaviour of BTC across four dates. For
example, whether BTC crashes, then recovers above 100% before the KI is checked. Vanilla options tell you
the distribution of BTC at each date separately. They say nothing about how one date connects to the next.
Different models fill that gap differently. That is the whole story of the project.

**Who is short what.** The client buys the note. The bank is short the note: it pays coupons and is long
the knock-in put the client wrote. The bank's risk is that the note is worth more than it marked it.

---

## Part 3. The building blocks, bottom up

### 3.1 Normal distribution (`math/normal`)

`norm_cdf` uses `erfc`, which is accurate in the tails. `inv_norm_cdf` uses Acklam's rational
approximation followed by one Halley step, which brings it to machine precision. Monte Carlo turns uniform
numbers into normals through this inverse, so its accuracy in the tails matters.

### 3.2 Black-Scholes and implied vol (`pricing/black_scholes`)

- Price and all Greeks in closed form.
- **Implied vol solver**: Newton's method, guarded by a bracket.
  - Newton is fast but can jump outside the valid range when vega is tiny (deep out of the money).
    So the solver keeps a bracket [low, high] that always contains the answer, and falls back to bisection
    when Newton would leave it.
  - Starting guess from Brenner-Subrahmanyam (a closed-form approximation near the money).
  - **Relative price tolerance.** The original version stopped when the price error was below 1e-10 in
    absolute terms. For a deep out-of-the-money option worth 1e-60, *any* vol gives an error below that,
    so it stopped at the wrong vol. A test caught it. Now the tolerance is relative to the price.
- Why deep OTM implied vol is hard to solve for: vega vanishes, so the price is
  almost flat in vol and Newton steps explode.

### 3.3 Closed-form barrier options (`pricing/barrier_analytic`)

Reiner-Rubinstein formulas for knock-out calls and puts, up and down, with a rebate paid at the hit. These
are not used for pricing the note. They are the **oracle**: the PDE and Monte Carlo barrier prices are
tested against them. Testing numerical methods against exact answers is the core of validation.

### 3.4 The volatility surface: SSVI (`vol/ssvi_surface`, `vol/ssvi_calibrator`)

**The problem.** Market implied vols are noisy dots: one per strike and expiry. Models need a smooth
function `sigma(K, T)` defined everywhere, with derivatives, and free of arbitrage. A surface with
arbitrage implies negative probabilities, and local vol would blow up.

**Total variance.** Work with `w(k, T) = sigma^2 T` and log-moneyness `k = ln(K/F)`. Two arbitrage rules:
- **Calendar**: `w` must increase with `T` at every `k`. Otherwise a short-dated option would be worth more
  than a long-dated one.
- **Butterfly**: the density implied by the smile must be non-negative. In formulas this is a function
  `g(k) >= 0`, built from `w`, `dw/dk` and `d2w/dk2`.

**SSVI** (Gatheral-Jacquier 2014) is a 3-parameter formula for the whole surface:

```
w(k, theta) = theta/2 * (1 + rho*phi*k + sqrt((phi*k + rho)^2 + 1 - rho^2)),   phi = eta * theta^(-gamma)
```

- `theta(T)` = ATM total variance per expiry, read off the market.
- `rho` = skew (negative means puts are more expensive than calls), `eta` = overall curvature, `gamma`
  controls how the curvature changes with maturity.
- Gatheral-Jacquier proved that if `eta(1+|rho|) <= 2` and `0 < gamma <= 0.5`, and theta increases in T, the
  surface has **no static arbitrage**.

**Calibration.** Nelder-Mead (a derivative-free optimiser) over `(rho, eta, gamma)`. It does not search those
directly. It searches unconstrained numbers mapped into the safe region (`rho = 0.98 tanh(x)`, `eta` scaled
by the bound, `gamma` through a sigmoid). So **the optimiser cannot produce an arbitrageable surface**,
whatever it tries. We fix `theta` from the market's ATM vols and force it to be increasing.

**Why analytic derivatives matter.** `dw/dk`, `d2w/dk2` and `dw/dT` are coded in closed form and tested
against finite differences. Local vol needs them, and taking finite differences of noisy market data
is the classic way Dupire goes wrong.

### 3.5 Dupire local vol (`vol/local_vol`)

**Idea.** Find the one diffusion `dS/S = (r-q)dt + sigma_LV(S,t) dW` whose option prices match the
whole surface exactly. Dupire (1994) showed it exists and gave a formula. In total-variance form:

```
sigma_LV^2(k, T) = (dw/dT) / g(k)
```

The numerator is the calendar slope and the denominator is the butterfly density term. So both no-arbitrage
conditions appear directly: arbitrage makes the numerator or denominator negative, and local variance would
be negative. Because SSVI is arbitrage-free and its derivatives are analytic, this is clean. Safety clamps
handle edge cases: fall back if `g <= 0`, clamp variance to [1e-6, 25], keep T >= 1e-4.

**What local vol assumes.** Vol is a deterministic function of spot and time. Consequence: the **forward
smile flattens**. In a year's time, the model's smile is much flatter than today's. Real markets keep their
skew. This is the key weakness for path-dependent products.

`LocalVolSurface` is an abstract interface (`FlatVol` and `DupireLocalVol` implement it), so the PDE and the
Monte Carlo engine work with any local vol. That is the C++ point: **runtime polymorphism through a virtual
function and `shared_ptr`**.

### 3.6 Heston stochastic vol (`pricing/heston`, `calib/heston_calibrator`)

**Model.**
```
dS/S = (r-q) dt + sqrt(v) dW1
dv   = kappa (theta - v) dt + xi sqrt(v) dW2,   corr(dW1, dW2) = rho
```
Variance is random and mean-reverting. `kappa` is the speed back to the long-run level `theta`, `xi` is the
vol of vol, and `rho` is the correlation that creates skew. Because vol is random, **the smile regenerates
in the future**: forward skew persists. This is the opposite of local vol.

**Pricing vanillas fast.** Heston has a closed-form characteristic function (the Fourier transform of
log-spot). We use:
- the **"little trap"** form (Albrecher et al.), which avoids a branch-cut discontinuity in the complex
  logarithm that breaks the original formula at long maturities;
- the **Lewis (2001) single-integral formula** to turn the characteristic function into a call price;
- Gauss-Legendre quadrature (16 panels x 32 nodes) on a mapped domain. Characteristic-function values are
  shared across all strikes of one expiry, which is why calibration is fast.

**Calibration.** Levenberg-Marquardt (Gauss-Newton with damping, using Eigen's linear algebra). Residuals are
price errors divided by vega, which approximates implied-vol errors without inverting Black-Scholes inside
the loop. Vega is floored so far-OTM quotes can't dominate.

**What the real data taught us.**
- Crypto smiles force extreme parameters: kappa about 14, xi about 4. The **Feller condition**
  `2 kappa theta >= xi^2` (which keeps variance away from 0) is badly violated. Variance often hits 0 in
  simulation, which costs accuracy (see 3.9).
- Without limits, the calibration **ran away** on real 2020-21 surfaces: kappa reached 10^6. In another case
  it drifted to kappa near 0 with theta near infinity, where only their product is identifiable. We now keep
  the parameters inside a box through smooth maps. We also run two starts (last month's fit and a neutral
  guess) and keep the better one. A regression test reproduces the runaway.
- Heston has 5 parameters for a whole surface, so it never fits exactly. Typical error is 0.5-1 vol point,
  up to 3. So **Heston is a challenger, not a marking model**: marking with it would book its vanilla error
  as P&L.

### 3.7 The PDE pricer (`pde/barrier_pde`, `pde/tridiagonal`)

Used to price barrier options under local vol, as a second, independent method against Monte Carlo.

- **Equation**: the Black-Scholes PDE with local vol, in `x = ln S` so the grid is uniform in
  percentage moves.
- **Time stepping: Crank-Nicolson** (theta = 0.5). This averages explicit and implicit steps: second-order
  accurate and unconditionally stable.
- **Rannacher start-up.** CN does not damp high-frequency errors. The payoff has a kink at the strike and
  a jump at the barrier, so plain CN produces oscillations ("ringing") that ruin gamma. The first few
  steps are fully implicit (heavily damped), then CN takes over.
- **Barrier on the grid boundary.** The grid ends exactly at the barrier, where the value equals the
  rebate. Placing the barrier between grid points would add first-order error.
- **Thomas algorithm.** Each implicit step solves a tridiagonal linear system in O(n). The solver
  pre-allocates its workspace, so there is no memory allocation inside the time loop (a C++ performance
  habit).
- Spot is interpolated between nodes with 3-point Lagrange interpolation.
- Validation: matches the closed-form knock-outs to 2e-3 on spot 100.

### 3.8 Random numbers: Sobol and the Brownian bridge (`math/sobol`, `math/brownian_bridge`)

**Monte Carlo error.** With pseudo-random numbers the error falls like `1/sqrt(N)`: 100x more paths for 10x
more accuracy.

**Quasi-random (Sobol) sequences** fill the space more evenly than random numbers, so the error falls
closer to `1/N`. How Sobol works:
- Each dimension is generated from a **primitive polynomial** over GF(2) and its "direction numbers".
- The next point is the previous point XOR one direction number (Gray-code ordering), which makes each
  point very cheap.
- Dims 1-15 use the published Joe-Kuo direction numbers. Beyond that, we search for primitive
  polynomials ourselves and use random odd initial values.
- **Random digital shift**: XOR every point with a random number. The points stay evenly spread, but now
  different shifts give independent estimates, so we can compute an **honest standard error**
  (randomised QMC).
- Tests check that dimensions really are evenly spread: the (0,m,1)-net property in 600 dimensions, and a
  2-D (0,m,2)-net.

**The Brownian bridge.** A path with 252 steps uses 252 dimensions. Sobol is excellent in its first
dimensions and weaker in later ones. The bridge builds the path in order of importance:
- the first number sets the **end point** `W(T)`;
- the next sets the midpoint given the two ends;
- then the quarter points, and so on.

So the most important features of the path come from Sobol's best dimensions. It works on any time grid,
so observation dates sit exactly on the grid. A test checks the bridge matrix is orthogonal (`A A' = I`),
which proves the increments have the right covariance.

**A common mistake.** A first implementation used a "Sobol" that was really a Halton sequence. Some
"prime" bases were 9 and 15 (not prime), and neighbouring time steps reused a base, so **dimensions were
perfectly correlated**. It ran and printed plausible numbers. Only understanding what the sequence must
do reveals the bug.

### 3.9 The Monte Carlo engine (`mc/mc_engine`)

- **Time grid**: 252 steps a year, with every event date (observation) inserted exactly.
- **Schemes**:
  - Local vol: log-Euler on spot.
  - Heston/LSV: **full-truncation Euler** for variance. Use `max(v, 0)` in the drift and diffusion, so
    negative variance never enters a square root.
  - Full truncation is biased when Feller is violated. Our convergence test shows the Heston price still
    moving at 126 steps/yr and stable from 252.
- **Two random-number modes**:
  - Sobol + bridge, split into 16 randomised batches. The std error comes from the spread of the 16
    batch means.
  - Pseudo-random with **antithetic pairs**: each path `Z` is paired with `-Z` using the *same* draws. A
    first implementation drew new numbers for the "antithetic" path, which is not antithetic. The std error comes from pair
    means, because the two halves of a pair are not independent.
- **Parallelism**: OpenMP over batches. Each batch has its own seed and generator, so **the result is
  identical for any number of threads**. Exceptions thrown inside a thread are captured with
  `std::exception_ptr` and rethrown afterwards.
- Result: price, std error, average life, early-redemption probability and knock-in probability.

On the real surface, Sobol + bridge gave a std error **3x smaller** than pseudo-random at the same cost.

### 3.10 Payoffs (`mc/payoffs`)

`PathPayoff` is an abstract class: the engine hands it the simulated spots and it returns the discounted
value. Three implementations:
- `EuropeanPayoff`.
- `BarrierOutPayoff`, with the **Brownian-bridge crossing correction**. Between two grid points the path
  could cross the barrier and come back unseen. The probability of that, given both end points, is
  `exp(-2 ln(S1/H) ln(S2/H) / (sigma^2 dt))`. Multiplying survival probabilities removes the bias from
  checking only at grid points. Tested on *monthly* steps against the closed form.
- `AutocallablePayoff`: the Phoenix logic from Part 2.

### 3.11 LSV: local-stochastic vol (`mc/lsv`)

**The idea.** Combine both models:
```
dS/S = (r-q) dt + L(S,t) sqrt(v) dW1,   v follows Heston with vol-of-vol = mixing x xi
```
- `L(S,t)` is the **leverage function**. It is chosen so that the model **still matches every vanilla
  exactly**, like local vol.
- The **mixing factor** (0 to 1) sets how much stochastic vol there is. At 0, variance is deterministic and
  LSV equals local vol (a test checks this). At 1, it has full Heston dynamics.

**The leverage formula.** Gyongy's theorem says a stochastic-vol model matches local vol's vanillas if, at
every `(S,t)`, the expected instantaneous variance given `S` equals the local variance:

```
L(S,t)^2 * E[v | S_t = S] = sigma_LV(S,t)^2    =>    L = sigma_LV / sqrt(E[v | S])
```

**Particle method** (Guyon & Henry-Labordere). `E[v | S]` depends on L itself, which is circular. So:
1. simulate 20,000 particles step by step;
2. at each step, sort the particles by spot into 50 equal-count bins;
3. average v in each bin to estimate `E[v | S]`;
4. set L for that step, then move the particles on with it.

A first implementation used `L = sigma_LV / sqrt(theta)`, a constant guess that does not reprice vanillas. Our test
reprices the SSVI smile within 0.8 vol points.

**Why mixing matters.** It is **not observable** from vanillas: every mixing value matches them. It is set
by forward-skew products such as cliquets and forward-starts, and BTC has no liquid market in those. The
desk marks at 0.5, which is a judgement call, and **the reserve exists to cover that judgement**.

---

## Part 4. The risk layer (`risk/exotic_risk`)

### 4.1 MarketState and the model factory

`MarketState` holds one day's market: spot, rate, dividend (BTC's carry), expiries, ATM vols and SSVI
parameters. From it the code builds the surface, local vol, Heston quotes and LSV leverage. One function,
`build_model`, gives any of the three models ready to price. That keeps every model calibrated to the
same market by construction.

### 4.2 Greeks by bump-and-reprice with common random numbers

The payoff is discontinuous (autocall and KI barriers), so we can't differentiate inside the simulation
easily. Instead: change an input, reprice, take the difference.

The key trick is **common random numbers**: the bumped and base prices use exactly the same random paths.
Then Monte Carlo noise mostly cancels in the difference. Without it, two prices each with 0.05 error give
a Greek drowned in noise.

| Greek | Bump | Detail |
|---|---|---|
| Delta, gamma | spot +-1%, central difference | **Sticky moneyness**: the smile moves with spot |
| Vega | +1 vol point on every ATM pillar | Heston **recalibrated** to the bumped surface, so LSV stays consistent |
| Rho | rate +10bp | |
| Theta | one day passes | Observation dates move one day closer; the surface stays fixed in time-to-expiry |
| **Vanna** | spot ladder repeated on the vol-bumped market | `vanna = (delta at vol+1 - delta) / dvol` |
| **Volga** | -1 vol point bump too | `(V(vol+) - 2V + V(vol-)) / dvol^2` |

### 4.3 P&L explain

Every morning a desk must explain yesterday's P&L with its Greeks. Second-order Taylor expansion:

```
dV ~ delta*dS + 1/2 gamma*dS^2 + vega*dsigma + vanna*dS*dsigma + 1/2 volga*dsigma^2 + theta*dt + rho*dr
```

What is left is the **unexplained P&L**. A large residual means the risk measures miss something.

**What we added, and what we learned.** BTC's spot and vol move together (vol jumps when BTC crashes), so
the cross term `vanna x dS x dsigma` looks like it should matter. We added vanna and volga. A single run
showed the residual on a test day (spot -4%, vol +3 points) falling from 0.33 to 0.19.

**Repeating the test over several seeds showed that was luck.** On this payoff, second-order bump Greeks are
dominated by Monte Carlo noise:
- over 5–8 seeds per setting, volga's standard deviation (161–191 at 2^15 paths) exceeded its mean
  (`python/greek_noise.py` repeats the test);
- even at 2^18 paths, vanna and volga together are only about -0.07 ± 0.04 against an actual P&L of -2.40.

The reason is the payoff's digital features. Near the autocall and knock-in barriers, a 1% spot bump or a
1-vol-point bump flips a few paths across a barrier. Common random numbers cannot cancel that, and second
differences amplify it.

Lesson: never trust a Greek from a single Monte Carlo run of a discontinuous payoff. Repeat over seeds and
report an error bar. Better estimators (larger bumps, pathwise or likelihood-ratio Greeks) are the real fix.
Details in `docs/model_validation.md` §6.

### 4.4 The model reserve

For one market:
1. Calibrate everything to the same surface.
2. Price the note under local vol, Heston and LSV at mixing 0.25, 0.5, 0.75 and 1.0.
3. The **mark** is LSV(0.5).
4. Reserve if the desk is **short** the note = max(0, highest price - mark). The note could really be worth
   more than booked, which is a loss for the short side.
5. Reserve if **long** = max(0, mark - lowest price).

A common mistake is to report a single number with no direction. A reserve without a position direction is
meaningless.

---

## Part 5. Real data (`python/`)

### 5.1 Deribit specifics

- **Inverse options.** Premia are quoted in BTC, not USD. USD premium = BTC premium x the underlying future
  price.
- **Implied vol convention**: undiscounted Black-76 on the future. We back out bid and ask IVs ourselves
  with a small bisection for the live data.
- **Expiries** settle at 08:00 UTC.

### 5.2 Forwards and carry

Each expiry has its own future, so we have a forward curve. A regression of `ln F` on `T` gives spot and a
flat **carry** `b` (BTC futures trade above spot, often 5-25% a year in bull markets). The engine needs `r`
and `q`. We set `r` = an approximate USD rate (used only for discounting) and `q = r - b`, so that
`S e^{(r-q)T}` reproduces the futures. Check: the regression put spot at 64,393 against Deribit's index at
64,387.

### 5.3 Two data sources

1. **Live quotes** (`deribit_snapshots.py --live`): the whole chain from Deribit's public API. Out-of-the-money
   options with a two-sided market, bid/ask spread at most 8 vol points, mid IV.
2. **History from trades** (`deribit_history.py`). Historical quotes cost money: Tardis's free tier counts
   each full 1-3 GB daily file against a small daily cap, which we hit. Deribit's own trade history is
   free and includes each trade's IV and the index at that moment. For each month:
   - take all option trades on the first of the month;
   - fit carry from futures trades;
   - compute each trade's moneyness against the index **at that trade's time**, so the day's spot moves
     don't smear the smile;
   - take the median IV per option, robust to odd block trades;
   - drop prints far from their neighbours.

### 5.4 Making notes comparable across time

A fixed 4.5% coupon is generous at 40% vol and stingy at 100%. So each month the coupon is set so the
note is worth exactly **98** under the mark: a realistic 2% issuer margin. Trick: with common random
numbers the price is **exactly linear in the coupon**, because coupons never change whether the note
autocalls or knocks in. Two prices (coupon 0 and 5%) therefore give the exact coupon.

---

## Part 6. Validation: how we know it is right

### 6.1 The test suite (43 GoogleTest tests, about 3 s)

Each method is checked against something independent:
- PDE vs closed-form barriers (all 4 types, with rebate);
- MC barrier with the bridge correction vs closed form on monthly steps;
- Heston Fourier vs Black-Scholes when vol-of-vol tends to 0;
- Heston MC vs Heston Fourier;
- local vol MC reprices the SSVI smile, and LSV MC reprices it too;
- LSV at mixing 0 equals local vol;
- Sobol net properties and bridge orthogonality;
- SSVI derivatives vs finite differences;
- calibrations recover known parameters;
- implied vol round trips from 5% to 300% vol;
- the Heston runaway regression.

### 6.2 Convergence on the real surface (`python/convergence_check.py`)

- **Paths**: the error falls at about the QMC rate. At 2^15 paths the LSV/Heston error (about 0.08) was
  nearly as big as the reserve, so the study was raised to 2^17 (about 0.02-0.03).
- **Time steps**: local vol and LSV are converged by 52 steps/yr. Heston moves by 0.55 between 26 and 252
  steps/yr, because of the Feller violation.
- **Random numbers**: Sobol gives 3x less error than pseudo-random, and the two agree within error.

### 6.3 Bugs found, and how

The pattern is the lesson: **most bugs produced plausible numbers**.

| Bug | How it showed up |
|---|---|
| Fake Sobol (Halton, non-prime bases, correlated dimensions) | Knowing what a low-discrepancy sequence must satisfy |
| Antithetic paths drawing fresh numbers | Reading the code against the definition |
| LSV leverage `sigma_LV/sqrt(theta)` | The vanilla repricing test would fail |
| Heston never calibrated before the comparison | The reserve would mix fitting error with model risk |
| Reserve with no direction | Asking "who loses if this is wrong?" |
| PDE rebate discounted to expiry but documented as paid at the hit | Comparing with the closed form |
| Std error treating QMC points as independent | Knowing RQMC needs batch means |
| IV solver with absolute tolerance | A deep-OTM test case |
| A test expecting the wrong autocallable payout | Working the path by hand: the test was wrong, not the code |
| MC test failing by 0.7 vol points at 100 steps/yr | Diagnosed as time-step bias, confirmed by 400 steps passing |
| Heston calibration runaway (kappa ~ 10^6) | Running 83 real months: nonsense prices in April 2020 |
| MC error too close to the reserve | Convergence study on real data |

---

## Part 7. What we found

**On today's live surface (2026-11-18):** spot 64,393, ATM vol 41%, fair coupon 4.54% a quarter.

| LV | LSV 0.25 | LSV 0.5 (mark) | LSV 0.75 | LSV 1.0 | Heston |
|---|---|---|---|---|---|
| 97.54 | 97.76 | 98.00 | 98.19 | 98.35 | 98.15 |

Reserve: 0.35% of notional if short, 0.46% if long.

**Across 83 months (2020-2026):**

1. **The skew sign decides which model is adverse.** The gap "LSV(1.0) minus local vol" has a correlation of
   -0.92 with the skew parameter rho. So a reserve built from "mark vs local vol" alone would have been on
   the wrong side for a third of the history.

   **Confirmed by a controlled test** (`python/skew_scenario.py`). Take today's real surface, keep the ATM
   vols and the smile curvature, and change *only* rho, recalibrating every model each time. The coupon is
   fixed at 4.54%.

   | rho | LSV(1.0) - LV | Heston - LV | Coupon leg of the LSV gap | Principal leg | P(knock-in), LV -> LSV(1.0) | P(autocall), LV -> LSV(1.0) |
   |---|---|---|---|---|---|---|
   | -0.4 | **+1.05** | +0.91 | +0.15 | **+0.89** | 14.6% -> 13.3% | 73.6% -> 72.2% |
   | 0.0 | +0.27 | +0.05 | +0.03 | +0.25 | 14.7% -> 14.5% | 68.8% -> 67.1% |
   | +0.4 | **-0.46** | -1.03 | -0.12 | **-0.34** | 14.2% -> 15.0% | 62.6% -> 60.5% |

   (Coupon leg = price minus the price of the same note with zero coupon; principal leg = that zero-coupon
   price. Same random paths, so the split is exact. MC error about 0.03.)

   What it shows:
   - **The flip is caused by the skew.** Nothing else changed, and the order reversed.
   - **It runs mainly through the knock-in put, not the coupons.** About 85% of the gap is in the principal
     leg, and it tracks the knock-in probability. Under put skew, stochastic vol knocks in *less* often
     than local vol (13.3% vs 14.6%), so the holder's short put is worth less and the note more. Under call
     skew it knocks in *more* often (15.0% vs 14.2%).
   - **Autocall probability does not flip.** Stochastic vol autocalls slightly less often at every rho.
     An earlier draft of this document guessed the opposite mechanism ("fewer paths recover to the autocall
     level under call skew"). The test proved that guess wrong.
   - **Why knock-in can differ at all.** All models give the same distribution of BTC at maturity, because
     they fit the same vanillas. But the note only knocks in if it was *never autocalled*. So P(knock-in)
     = P(ends below 70%) minus P(ends below 70% *after* fixing above 100% on some quarter). The first term is
     the same in every model; the second, the "rally then crash" paths, is pure path dependence. The skew
     sign decides which model produces more of them.
   - **The crossover is not at rho = 0.** With a symmetric smile, LSV(1.0) is still 0.27 above LV. That is
     the effect of vol-of-vol by itself. The order flips at about rho = +0.15.
2. **Skew matters more than the vol level.** Once Heston fit failures are excluded, the largest issuer
   reserves (0.42-0.44%) came in calm 2026 at 37-42% vol, when the skew was steepest. They did not come at 100% vol in 2021.
3. **The extreme reserves were calibration failures.** The 0.72% and 1.74% maxima came from Heston fits stuck
   at their parameter limits with about 3 vol points of error. With Heston included only when it fits
   within 1 vol point, the issuer reserve was median 0.21%, 90th percentile 0.37%, max 0.44%.

**Recommendation** (from `docs/model_validation.md`):
- mark with LSV(0.5);
- the reserve set must include both local vol and LSV(1.0);
- include Heston only when it fits well;
- reserve today 0.35% + 0.05% Monte Carlo buffer = 0.40%, with a 0.25% floor;
- review triggers include a change in the sign of the skew.

---

## Part 8. Limitations (honest list)

1. SSVI has one skew parameter for all maturities, so it underfits the very short-dated call wing.
   Remedy: eSSVI.
2. The mixing factor is unobservable. This is the reserve's whole reason to exist.
3. Heston with a violated Feller condition needs fine time steps. Remedy: the Andersen QE scheme.
4. Heston's vanilla misfit can pollute the reserve, hence the gate.
5. Flat rates and carry, no stochastic rates. Minor for a 1Y crypto note.
6. No jumps. BTC gaps; a Bates model would be a challenger.
7. Bump Greeks are noisy near the barriers. Remedy: pathwise or likelihood-ratio Greeks.
8. The USD rate is an approximate table.
9. History is built from trades, not quotes, so it is noisier.
10. Monthly snapshots mean no daily P&L-explain backtest on real data.

---

## Part 9. C++ techniques used

- **Project structure**: public headers in `include/qlib/...`, implementation in `src/`, a static library
  (`qlib`) linked by the demo, the tests and the Python module. CMake builds all of it.
- **Interfaces and polymorphism**: `LocalVolSurface` and `PathPayoff` are abstract classes with virtual
  functions, held by `std::shared_ptr`, so the engine doesn't care which implementation it gets.
- **Value types**: `HestonParams`, `MCConfig` and `MarketState` are plain structs with default member
  values. They are cheap to copy, which makes "bump and reprice" just "copy, change one field, call again".
- **`std::span`** for passing arrays without copying; **`[[nodiscard]]`** so ignored results become
  warnings.
- **Templates**: the optimisers (`nelder_mead`, `levenberg_marquardt`) take any callable, so the same code
  calibrates SSVI and Heston.
- **Eigen** for linear algebra (the LDLT solve inside Levenberg-Marquardt).
- **OpenMP** parallel loops, and **`std::exception_ptr`** to carry an exception out of a worker thread.
- **Performance habits**: pre-allocated workspaces (Thomas solver), shared characteristic-function
  evaluations across strikes, no allocation inside hot loops.
- **pybind11**: exposing C++ classes to Python, `shared_ptr` holders, and releasing the GIL during long
  calls.
- **GoogleTest**: parameterised tests, tolerances chosen from the numerical method's known accuracy.
- **Toolchain**: MSYS2/GCC on Windows, and why a MinGW-built Python module needs MinGW's Python.

---

## File map

| Area | Files |
|---|---|
| Normal, Sobol, bridge, optimisers | `include/qlib/math/*`, `src/math/*` |
| Black-Scholes, barriers, Heston | `pricing/*` |
| SSVI, local vol | `vol/*` |
| Heston calibration | `calib/*` |
| PDE | `pde/*` |
| Monte Carlo, payoffs, LSV | `mc/*` |
| Greeks, explain, reserve | `risk/*` |
| Python bindings | `bindings/py_bindings.cpp` |
| Demo | `examples/desk_demo.cpp`, `python/run_desk_report.py` |
| Real data and study | `python/deribit_snapshots.py`, `python/deribit_history.py`, `python/reserve_study.py`, `python/convergence_check.py`, `python/plot_study.py` |
| Study helpers | `python/skew_scenario.py`, `python/greek_noise.py`, `python/qlib_import.py` (shared module loader) |
| Results | `results/` |
| Validation report | `docs/model_validation.md` |
| Tests | `tests/` |
| CI | `.github/workflows/ci.yml` |
| License | `LICENSE` |
