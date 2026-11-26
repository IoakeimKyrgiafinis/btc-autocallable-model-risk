# qlib

[![CI](https://github.com/IoakeimKyrgiafinis/btc-autocallable-model-risk/actions/workflows/ci.yml/badge.svg)](https://github.com/IoakeimKyrgiafinis/btc-autocallable-model-risk/actions/workflows/ci.yml)

A C++20 engine for pricing, hedging and model-reserving a BTC autocallable, validated on 83 months of Deribit data.

## The question

A bank sells a BTC Phoenix autocallable note (1 year, quarterly observations, memory coupon, knock-in put).
Which model should it use to price and hedge the note, and how much money should it hold back in case that
model is wrong? That money is the **model reserve**.

Every model in the project (Dupire local vol, Heston, and local-stochastic vol at several mixing levels) is
calibrated to the same arbitrage-free SSVI surface, so they all agree on every vanilla option. They disagree
on the autocallable, because the note depends on the *forward skew*, which vanillas do not reveal. The size of
that disagreement is the reserve.

Headline findings (full write-up in [docs/model_validation.md](docs/model_validation.md)):

- **The skew sign decides which model is adverse.** The forward-skew premium, LSV(1.0) minus local vol, has a
  correlation of -0.92 with SSVI rho. Under put skew (2022, 2025-26) stochastic vol makes the note dearer;
  under call skew (2020-21) **local vol is the most expensive model**. A controlled rho-flip test confirms it
  and shows the effect runs through the knock-in put, not the coupons.
- **The vol level matters less than the skew.** Once Heston fit failures are excluded, the biggest issuer
  reserves came at 37-42% vol, when the skew was steepest.
- **Heston's reserve outliers were calibration failures.** The two maxima (0.72 and 1.74) came from fits at
  their bounds with about 3 vol points of vanilla error. Gating Heston on fit quality gives an issuer reserve
  with median 0.21%, p90 0.37%, max 0.44%.
- **Today's reserve** (2026-11-18, live Deribit chain) is 0.35% of notional if the desk is short the note.

![Reserve history, 83 monthly BTC surfaces, 2020-2026](results/reserve_history.svg)

## Results

Live Deribit BTC chain, 2026-11-18 (254 quotes, 7 expiries; spot 64,393; ATM 3M vol 40.7%). SSVI fits with
RMSE 0.78 vol points; Heston with 0.53 (kappa 13.9, xi 4.3, so the Feller condition is badly violated).
A Phoenix issued at 98 under LSV(0.5) has a fair coupon of 4.54% per quarter.

| LV | LSV 0.25 | LSV 0.50 (mark) | LSV 0.75 | LSV 1.00 | Heston |
|---|---|---|---|---|---|
| 97.54 | 97.76 | **98.00** | 98.19 | 98.35 | 98.15 |

Largest MC error 0.024. Reserve: **0.35%** of notional if the desk is short the note, **0.46%** if long.

Rho-flip test (`python/skew_scenario.py`): on the same surface only SSVI rho is changed, every model is
recalibrated, and the coupon is fixed at 4.54%.

| rho | LSV(1.0) - LV | Heston - LV | Principal leg of the LSV gap | P(knock-in), LV -> LSV(1.0) |
|---|---|---|---|---|
| -0.4 | +1.05 | +0.91 | +0.89 | 14.6% -> 13.3% |
| 0.0 | +0.27 | +0.05 | +0.25 | 14.7% -> 14.5% |
| +0.4 | -0.46 | -1.03 | -0.34 | 14.2% -> 15.0% |

The order of the models reverses when only the skew changes, and about 85% of the gap sits in the principal
(knock-in) leg. Details, including the mechanism, are in [section 7 of the validation report](docs/model_validation.md#7-model-reserve).

## How it works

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

| Area | Files | Notes |
|---|---|---|
| Black-Scholes, Greeks, implied vol | `pricing/black_scholes` | Safeguarded Newton, widening bracket, relative tolerance (works for 5% to 300%+ vols) |
| Closed-form knock-outs | `pricing/barrier_analytic` | Reiner-Rubinstein/Haug, used as test oracle |
| Heston | `pricing/heston`, `calib/heston_calibrator` | Little-trap CF, Lewis single integral, CF values shared across strikes; Levenberg-Marquardt (Eigen) on vega-scaled errors |
| SSVI surface | `vol/ssvi_surface`, `vol/ssvi_calibrator` | Analytic dw/dk, d2w/dk2, dw/dT; Nelder-Mead in a parameterisation that can't leave the arbitrage-free region |
| Dupire local vol | `vol/local_vol` | sigma^2 = (dw/dT)/g(k) analytically from SSVI; `LocalVolSurface` interface shared by PDE and MC |
| Crank-Nicolson PDE | `pde/barrier_pde`, `pde/tridiagonal` | ln S grid, barrier on the boundary, Rannacher start-up, O(n) Thomas solver |
| Sobol QMC | `math/sobol` | Gray code, Joe-Kuo directions for dims 1-15, primitive polynomials found by search beyond that, random digital shift |
| Brownian bridge | `math/brownian_bridge` | Arbitrary grids, so observation dates sit exactly on the grid |
| MC engine | `mc/mc_engine`, `mc/payoffs` | Local vol / Heston / LSV; RQMC batches give an honest std error; OpenMP over batches (deterministic for any thread count) |
| LSV | `mc/lsv` | Particle-method leverage L = sigma_LV / sqrt(E[v given S]) (Guyon & Henry-Labordere), mixing factor on vol-of-vol |
| Risk | `risk/exotic_risk` | CRN bump Greeks incl. vanna/volga, second-order P&L explain (second-order terms noise-dominated on this payoff; see report §6), cross-model reserve |
| Real data | `python/deribit_snapshots.py`, `python/deribit_history.py`, `python/reserve_study.py` | Deribit BTC chains (live quotes, or monthly snapshots from trade history) -> forwards/carry -> SSVI -> Heston -> LSV -> reserve |

A complete walkthrough of every component, the data handling, the validation and the findings is in
[docs/how_it_works.md](docs/how_it_works.md).

## Build and run

Requirements: a C++20 compiler, CMake 3.20 or newer, Eigen 3.4+ and GoogleTest. Optional: pybind11 and
Python 3 for the Python module, and OpenMP. The Python scripts need no third-party packages.

Linux (Debian/Ubuntu):

```bash
sudo apt install cmake ninja-build libeigen3-dev libgtest-dev pybind11-dev python3-dev
```

macOS:

```bash
brew install cmake ninja eigen googletest pybind11
```

Then, on either:

```bash
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DPython_EXECUTABLE=$(which python3)
cmake --build build
ctest --test-dir build --output-on-failure
./build/desk_demo
python3 python/run_desk_report.py
```

The Python module must be built for the same `python3` that runs the scripts, which is why the configure command
passes `-DPython_EXECUTABLE=$(which python3)`. `QLIB_NATIVE` defaults to OFF on macOS (see the options below).

### Windows (MSYS2 UCRT64)

```bash
pacman -S mingw-w64-ucrt-x86_64-{gcc,cmake,ninja,eigen3,gtest,pybind11,python}
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DPython_EXECUTABLE=C:/msys64/ucrt64/bin/python.exe
cmake --build build
ctest --test-dir build --output-on-failure
```

The Python module built here only loads in MSYS2's Python, not python.org's: a MinGW-built extension can't be
loaded by the MSVC-built Windows Python. Pass `-DQLIB_BUILD_PYTHON=OFF` to skip it.

### CMake options

| Option | Default | Meaning |
|---|---|---|
| `QLIB_BUILD_TESTS` | ON | Build the GoogleTest suite |
| `QLIB_BUILD_PYTHON` | ON | Build the pybind11 module |
| `QLIB_NATIVE` | ON (OFF on macOS) | Optimise for the host CPU (`-march=native`) |

The Python scripts look for the module in `build/`. Set the environment variable `QLIB_BUILD_DIR` to point
them at a different build directory.

### Real-data workflow

```bash
python3 python/deribit_snapshots.py --live            # today's BTC chain
python3 python/deribit_history.py 2020-01 2026-11     # monthly history from trades
python3 python/reserve_study.py                       # all snapshots (~15 min) -> results/reserve_study.csv
python3 python/convergence_check.py 2026-11-18
python3 python/skew_scenario.py 2026-11-18            # rho-flip causal test
python3 python/plot_study.py 2026-11-18 2022-06-01    # -> results/*.svg
```

Data comes from Deribit's public APIs, which are free. History is built from the trade-history API, about 5 s
per month. Raw chains are downloaded to `data/` and are not committed. Historical *quotes* are not freely
available: the Tardis free tier counts each 1-3 GB daily file against an undocumented daily cap, so it is
unsuitable. `deribit_snapshots.py` can still read Tardis files if you have access.

## Validation

All in `tests/`: 43 GoogleTest tests, about 3 s. Each numerical method is checked against something independent.

- PDE vs closed-form knock-outs (DOC, DOP, UOC, UOP, with and without rebate): within 2e-3 on a spot of 100.
- MC barrier with Brownian-bridge crossing correction on **monthly** steps vs closed form.
- Heston Fourier vs Black-Scholes in the xi -> 0 limit; Heston MC vs Fourier within 0.4 vol points.
- Heston calibration from an absurd warm start (kappa = 10^6) stays inside its bounds and recovers rho (regression test).
- Dupire local-vol MC reprices the SSVI smile within 0.4 vol points; LSV reprices it within 0.8.
- LSV with zero mixing reproduces local vol (sanity check on the leverage calibration).
- Sobol: polynomial primitivity, (0,m,1)-net property in 600 dimensions, (0,m,2)-net with and without the shift.
- Brownian bridge: transform matrix is orthogonal (A A' = I) on uniform and non-uniform grids.
- SSVI analytic derivatives vs finite differences; calibration recovers known parameters; g(k) > 0 at the arbitrage bound.

Convergence on the real 2026-11-18 surface: the Monte Carlo error falls at about the QMC rate; the reserve study
runs at 2^17 paths and 252 steps/yr, where LSV and Heston errors are about 0.02-0.03. Sobol with the bridge
gives 3x less error than pseudo-random numbers for the same cost, and the two agree within error. Local vol
and LSV are converged by 52 steps/yr; Heston, with its Feller violation, moves by 0.55 between 26 and 252
steps/yr. See [section 5 of the validation report](docs/model_validation.md#5-validation-evidence).

## Issues found in review

Validation work turned up several bugs that would have made the reserve numbers meaningless. Most of them
produced plausible-looking output, which is why each numerical method is tested against an independent check.

| # | What was wrong | Why it mattered | How it was caught |
|---|---|---|---|
| 1 | "Sobol" was Halton with bases `2*step+1`/`2*step+3`; some bases were not prime (9, 15) and neighbouring steps reused a base | Perfectly correlated dimensions. Replaced with a real Sobol generator plus a Brownian bridge | Checking the sequence against what a low-discrepancy sequence must satisfy |
| 2 | Antithetic paths weren't antithetic: the `-1` path drew new normals | No variance reduction, and a wrong std error. They now reuse the same draws | Reading the code against the definition |
| 3 | LSV leverage was sigma_LV / sqrt(theta) | Does not reprice vanillas. Replaced with particle calibration of E[v given S] | The vanilla repricing test |
| 4 | Pure Heston was never calibrated | The model comparison mixed calibration error with model risk. Heston is now calibrated to the same SSVI surface first | Asking what the reserve actually measures |
| 5 | The reserve formula ignored the position direction | A reserve with no direction is meaningless. It now reports both sides (short note = issuer desk) | Asking "who loses if this is wrong?" |
| 6 | PDE rebate was discounted to expiry but documented as paid at the hit | PDE disagreed with the closed form. Now consistent | Comparison with the closed form |
| 7 | MC standard error treated QMC points and antithetic pairs as iid | Understated error. It now uses batch means (RQMC) and pair means | Knowing RQMC needs batch means |
| 8 | Implied vol used an absolute price tolerance | Deep OTM prices stopped at the wrong vol. Now a relative tolerance | A deep-OTM test case |
| 9 | A test expected the wrong autocallable payout | Failing test, correct code | Working the path by hand |
| 10 | MC test failed by 0.7 vol points at 100 steps/yr | Diagnosed as time-step bias, not a bug | 400 steps passed |
| 11 | Heston calibration runaway (kappa ~ 10^6) | Nonsense prices in April 2020. Fixed with bounded parameters and two starts, plus a regression test | Running 83 real months |
| 12 | MC error too close to the reserve | At 2^15 paths the error (about 0.08) was nearly as big as the reserve. Raised to 2^17 (about 0.02-0.03) | Convergence study on real data |
| 13 | A single run suggested vanna/volga cut the P&L-explain residual from 0.33 to 0.19 | Second-order bump Greeks are noise-dominated on this payoff: over 5–8 seeds per setting, volga's standard deviation (161–191 at 2^15 paths) exceeded its mean; the claimed gain was luck and is withdrawn | Repeating the test over seeds with `python/greek_noise.py` ([report §6](docs/model_validation.md#6-greeks-and-pl-explain)) |

## Repository layout

```
include/qlib/{math,pricing,vol,calib,pde,mc,risk}/   public headers
src/{math,pricing,vol,calib,pde,mc,risk}/            implementation (static library `qlib`)
tests/                                               GoogleTest suite (43 tests)
bindings/                                            pybind11 module
examples/                                            desk_demo
python/                                              Deribit data, reserve study, plots (no third-party deps)
results/                                             reserve_study.csv and SVG charts
docs/                                                model_validation.md, how_it_works.md
.github/workflows/                                   CI (build + tests)
LICENSE                                              license
```

## Roadmap

- [ ] Daily explain loop over consecutive historical days.
- [ ] eSSVI (maturity-dependent rho): SSVI underfits the short-dated BTC call wing.
- [ ] Andersen QE scheme for Heston variance (lower time-step bias than full truncation).
- [ ] Continuous (daily) KI and step-down autocall schedules in the reserve study; reserve vs. mixing/smile scenarios.
- [ ] Pathwise / likelihood-ratio Greeks for discontinuous payoffs (smoother gamma than bump-and-reprice).

## License

MIT, see [LICENSE](LICENSE). This is research and educational code, not investment advice.
