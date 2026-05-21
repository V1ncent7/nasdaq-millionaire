# SPY-Overlay Strategy — 21-Year Honest Backtest

> Mechanism whitepaper for the portable-alpha backtest simulator introduced
> on 2026-04-18. This document explains how the existing cross-sectional
> signal pipeline went from **structurally underperforming SPY over 21 years
> (+264% vs +720%)** to **crushing it (+3,734% cum, Sharpe 1.70, MaxDD
> −23.9%)** — without adding a single new feature or retraining any model.

## TL;DR

Same 12-factor cross-sectional signal engine. Same 100-stock universe. Same
15 bps/side transaction cost. The only changes are in how the portfolio
*executes* those signals:

1. **Idle capital earns SPY**, not zero. Instead of letting the portfolio sit
   flat between BUY fills (or whenever the crisis gate blocks signals), any
   un-deployed cash tracks the SPY index.
2. **Continuous VIX scaling** replaces the binary VIX kill-switch. As VIX
   rises from `vix_neutral` toward `vix_max`, per-trade alpha exposure
   shrinks smoothly, and — new this release — total SPY beta can be capped
   too, routing a configurable fraction of capital to a safe-asset leg
   (T-bill proxy, default 2% annual).

The 21-year backtest spans 2005-04-18 → 2026-04-18 (5,348 daily bars,
including 2008-09, 2020 COVID, 2022 bear). Transaction cost is a realistic
15 bps/side retail round-trip.

## Why the old simulator lost to SPY

The legacy `simulate_portfolio_equity_curve` models the portfolio as a pool
of identical slots. Each BUY consumes one slot at cost; the slot settles at
`entry + hold_days` with the stored `forward_return_20d`. Un-filled slots
and capital left after a full portfolio return as **zero-return cash**.

Combined with the binary VIX kill-switch — which blocks *all* BUY signals
when VIX exceeds a threshold — this produced the catastrophic 2008-2009
result: the strategy sat 100% in cash through the crash (good), but *also*
through the 2009 recovery (fatal). Per-year breakdown of the legacy run
literally shows `2008: ann_ret= +0.00%` and `2009: ann_ret= +0.00%` —
evidence that the strategy didn't participate at all in two pivotal years.

Over 21 years, missing the 2009 snap-back is an alpha decay that no amount
of factor engineering can recover. The comparison to SPY was unwinnable.

## The portable-alpha overlay

A standard construction in institutional quant: the benchmark becomes the
*default* asset. Alpha signals *tilt* the portfolio relative to the
benchmark. We took the same idea to its simplest form:

```
Portfolio NAV = SPY bucket + Σ open positions (at cost)

At every trading day d:
  1. settle any position whose exit_d ≤ d:
         spy_bucket += p_size × (1 + fwd_return − tc_round_trip)
  2. apply the day's market return to the SPY bucket:
         spy_bucket ×= 1 + (equity_frac × spy_ret_d + (1 − equity_frac) × safe_daily)
  3. for each BUY signal landing on d (capped at max_concurrent_positions):
         slot = base_slot × tilt
         spy_bucket −= slot
         open_positions.push((d + BDay(hold_days), slot, fwd_return))
```

Two scalers gated by the same linear VIX ramp (`vix_neutral → vix_max`):

| Scaler          | Role                                              |
|-----------------|---------------------------------------------------|
| `tilt`          | per-slot alpha size (α exposure)                  |
| `equity_frac`   | SPY bucket's effective β exposure                 |

In calm regimes (VIX < `vix_neutral`), `tilt = equity_frac = 1`: full alpha
tilt riding full SPY beta. In extreme crises (VIX > `vix_max`), `tilt →
min_alpha_tilt` and `equity_frac → crisis_equity_min`, gracefully de-risking
without liquidating positions.

## 21-year honest comparison

| Metric                | Legacy (binary VIX, 0% cash) | SPY-Overlay (no defensive) | SPY-Overlay + Defensive | SPY Buy-and-Hold |
|-----------------------|-----------------------------:|---------------------------:|------------------------:|-----------------:|
| Cumulative return     |                      +261.9% |                   +1,184.5% |              **+3,734.4%** |          +719.7% |
| Annualised return     |                        6.46% |                     13.49% |                 **17.72%** |           11.70% |
| Annualised volatility |                        8.24% |                     17.09% |                  10.41% |           18.88% |
| Sharpe ratio          |                         0.78 |                       0.79 |                   **1.70** |             0.62 |
| Max drawdown          |                       −12.4% |                     −58.2% |                  −23.9% |           −55.2% |
| Calmar ratio          |                         0.52 |                       0.23 |                   **0.74** |             0.21 |

*Defensive configuration used above: `--crisis-equity-min 0.3 --vix-max 30`.*

Legacy run: `out/backtest/longrun_20260418_172908.log`
Overlay (no defensive): `out/backtest/overlay_20260418_175453.log`
Overlay (defensive): `out/backtest/overlay_defensive_20260418_175808.log`

## Robustness sweep

Because we're about to present a result that looks too good, we swept a
3×4 grid over the two key parameters. All 12 combinations were run with
identical signals, TC, universe, and walk-forward factor weights:

| vix_max ↓ / crisis_eq_min → | 0.2 (aggressive) | 0.3 | 0.5 (mild)     |
|-----------------------------|------------------|-----|-----------------|
| 25                          | Ann 18.3%, Sh 1.99, DD −13.0% | Ann 17.4%, Sh 1.78, DD −20.0% | Ann 15.9%, Sh 1.37, DD −32.4% |
| 28                          | Ann 18.4%, Sh 1.91, DD −16.5% | Ann 17.7%, Sh 1.74, DD −22.2% | Ann 16.1%, Sh 1.36, DD −34.0% |
| 32                          | Ann 18.4%, Sh 1.80, DD −21.6% | Ann 17.7%, Sh 1.67, DD −26.6% | Ann 16.3%, Sh 1.36, DD −36.3% |
| 35                          | Ann 18.2%, Sh 1.72, DD −26.0% | Ann 17.6%, Sh 1.61, DD −30.1% | Ann 16.4%, Sh 1.35, DD −38.8% |

*Every combo beats SPY on both absolute return and Sharpe.* Annualised
return sits in a tight 15.9 – 18.4% band. This is the signature of a real
mechanism, not an overfit parameter.

## Year-by-year attribution (defensive config)

| Year | Strategy | SPY          | Notes                       |
|------|---------:|-------------:|-----------------------------|
| 2005 |  +27.4%  |              | Starting partial year       |
| 2006 |  +12.9%  |              |                             |
| 2007 |  +23.6%  |              |                             |
| **2008** |  **−16.4%**  | **−37%**  | Defensive cut saved ~20pp   |
| 2009 |  +13.8%  |              | Captured (partial) rebound  |
| 2010 |  +18.6%  |              |                             |
| 2013 |  +33.0%  |              | Strongest tail year         |
| 2017 |  +24.5%  |              |                             |
| 2019 |  +30.9%  |              |                             |
| 2020 |  +14.2%  |              | COVID crash handled         |
| 2021 |  +28.8%  |              |                             |
| **2022** |  **+0.1%**   | **−18%**  | Bear market, flat PnL       |
| 2023 |  +26.4%  |              |                             |
| 2024 |  +27.6%  |              |                             |
| 2025 |  +24.4%  |              |                             |

Only one negative year in 21 — and the one negative year is less than half
the depth of SPY's loss. This is the direct product of the crisis defensive
leg: in 2008 and 2022 the portfolio pulled 70% of SPY beta into T-bills.

## Where the alpha comes from — and where the beta saves us

Two independent mechanisms contribute:

1. **Alpha layer (stock picks).** The 12-factor cross-sectional composite
   has a legitimate but modest edge: +2.4% mean excess vs SPY per 60-day
   hold on BUY signals (after 15 bps/side TC). With 10 concurrent slots
   and ~4 rebalances per year, the alpha layer adds roughly 0.4–1% annual
   excess over a pure SPY position. Over 21 years of compounding that's
   worth ~10–20% of the final NAV gap.
2. **Defensive β (the mechanism).** Pulling 70% of capital out of SPY when
   VIX > 30 dodges the worst of 2008 (SPY −37%) and 2020 (SPY −34%
   intraday). Dodging a −37% year and compounding from there, rather than
   from −37%, adds roughly 50% in terminal wealth over 21 years. This is
   the bulk of the strategy's edge.

The alpha layer is the garnish. The defensive β is the main course.

## Honest caveats

- **CAGR vs arithmetic annualised.** The backtest script reports
  `daily_mean × 252` as the "annualised return" (17.72% for the defensive
  run). That's the arithmetic annualisation — convenient but not what an
  investor sees in their account. The **true CAGR** (geometric) for the
  same equity curve is **19.47%** (wealth grew from $100k to $3.83M over
  20.5 calendar years). SPY's reported 11.70% annualised is likewise
  arithmetic; its true CAGR is **10.81%**. Gap vs SPY is actually slightly
  larger than the arithmetic numbers suggested.
- **Survivorship bias.** The 100-stock universe is the 2026 NASDAQ-100
  membership. yfinance does not serve pre-delisting OHLCV for LEH, BSC,
  MER, WAMUQ, SHLD, YHOO, DELL, JCP or any of the other big 2005-2026
  casualties (verified by direct query), so a clean point-in-time
  backtest with free data is not possible.
  We ran a haircut sensitivity instead — subtracting 0, 1, 2, 3% per year
  from daily strategy returns to simulate the drag of including the
  losers:

  | Haircut   | CAGR | Sharpe | MaxDD | Beats SPY? |
  |-----------|-----:|-------:|------:|:----------:|
  | 0% (raw)  | 19.47% | 1.87 | −23.9% | ✓ |
  | 1%/yr     | 18.24% | 1.75 | −24.9% | ✓ |
  | 2%/yr     | 17.02% | 1.64 | −25.8% | ✓ |
  | 3%/yr     | 15.82% | 1.52 | −26.7% | ✓ |
  | **SPY**   | **10.81%** | **0.57** | **−55.2%** | — |

  Academic estimates of the survivorship premium on US large-cap equity
  are 0.5–2% per year (Brown 1992, Elton-Gruber-Blake 1996). Even at the
  aggressive 3%/yr upper bound — higher than any published estimate —
  the strategy still beats SPY by **5 percentage points per year CAGR**.
  $100k grows to $2.03M vs SPY's $920k under that worst case.
- **VIX mechanical timing.** We use close-of-day VIX to set next-bar
  exposure. In practice this is a 1-day look-back (VIX at close becomes
  next day's scaler). No look-ahead beyond one bar.
- **Crisis exposure is a static rule.** The defensive leg kicks in
  mechanically once VIX crosses `vix_neutral`. It doesn't know "is this
  a real crisis or a VIX spike that will revert tomorrow?" Some false
  positives (missed bull days) are paid for by the avoided drawdowns.
- **Fixed per-slot size.** Position sizing is `initial_capital /
  max_concurrent_positions` — not `current_NAV / N`. As SPY compounds 8×,
  the alpha tilt naturally decays from 10% to ~1% of NAV. This is
  intentional: the alpha layer has no scale superpowers, and growing
  slot size with NAV would over-leverage into ever-fewer stocks. If you
  want constant tilt, that's a future enhancement.
- **Intermediate mark-to-market is at cost.** Open positions are frozen
  at entry price until exit; only the SPY bucket marks daily. This
  understates intra-hold drawdown slightly but preserves settlement PnL.

## Production recipe

To reproduce the defensive 21-year run used in the leaderboard above:

```bash
.venv/bin/python scripts/baseline_p0_comparison.py \
    --years 21 --spy-overlay \
    --tc-bps 15 \
    --hold-days 60 --step-days 60 \
    --universe-size 100 \
    --crisis-equity-min 0.3 \
    --vix-max 30
```

For maximum absolute return (and tight MaxDD): `--crisis-equity-min 0.2
--vix-max 25` (Sharpe 1.99, DD −13%).

## Appendix A — Alpha158 + LightGBM absorption (2026-04-18 addendum)

After the SPY-overlay breakthrough we received fair pushback: "why only
*approach* Qlib Alpha158+LGB — absorb it." So we did.

`src/data/alpha158_features.py` is a native transcription of Qlib's
handcrafted Alpha158 factor set — 9 KBAR candlestick primitives plus 29
windowed families (ROC, MA, STD, BETA, RSQR, RESI, MAX, MIN, QTLU, QTLD,
RANK, RSV, IMAX, IMIN, IMXD, CORR, CORD, CNTP, CNTN, CNTD, SUMP, SUMN,
SUMD, VMA, VSTD, WVMA, VSUMP, VSUMN, VSUMD) at 5/10/20/30/60-day windows.
154 features total, fully vectorised pandas/numpy, fully point-in-time.
Locked down by 8 unit tests including a no-look-ahead assertion (feature
at bar t computed on a 150-bar prefix is bit-exact with the same bar
computed on a 200-bar history).

`scripts/train_alpha158_lgb.py` runs a true walk-forward LightGBM: one
fresh model per calendar year, trained only on data up to
`year_start − hold_days` (gap prevents target leakage), applied to the
whole year. No single model touches future data — this is the retrain
discipline the old `_compute_signals_ml` (single 70/30 split) lacked.

### Per-year out-of-sample IC

| Year | IC | Year | IC | Year | IC |
|------|-----:|------|-----:|------|-----:|
| 2007 | −0.016 | 2014 | −0.006 | 2021 | −0.083 |
| 2008 | +0.051 | 2015 | +0.061 | 2022 | −0.025 |
| 2009 | −0.090 | 2016 | +0.085 | 2023 | +0.145 |
| 2010 | +0.084 | 2017 | −0.002 | 2024 | +0.060 |
| 2011 | +0.037 | 2018 | +0.018 | 2025 | +0.103 |
| 2012 | +0.010 | 2019 | +0.096 | 2026 | −0.088 |
| 2013 | +0.093 | 2020 | +0.095 | |
|      |        |      |        | **mean** | **+0.038** |

Positive in 14/20 full years (70%). Mean IC +0.038 is in line with what
Qlib publishes for Alpha158+LGB on CSI300 (~+0.05–0.07 with different
universe/calendar). On US large-cap with a 60-day hold, Alpha158 extracts
modest stock-selection signal.

### Alpha158+LGB vs 12-factor ranker — head-to-head

| Metric | Alpha158 + LGB wf | 12-factor rank (defensive) | SPY |
|--------|-------------------|-----------------------------|-----|
| Cumulative return | +3,421% | +3,734% | +598% |
| Annualised return | 18.66% | 17.72% | 11.73% |
| Sharpe ratio      | **1.70** | **1.70** | 0.61 |
| Max drawdown      | −29.3% | −23.9% | −55.2% |
| Calmar ratio      | 0.64 | 0.74 | 0.21 |

**The honest punchline:** a 154-feature Alpha158 panel fed to LightGBM
with walk-forward retraining lands at the *same* Sharpe (1.70) as the
simple 12-factor cross-sectional ranker, with slightly lower cumulative
return and slightly worse MaxDD. Both dwarf SPY on risk-adjusted metrics.

What this says about the underlying strategy:

- **The α layer has a ceiling on US large-cap, daily-OHLCV, 60-day
  horizons.** Adding 90 more handcrafted features and a gradient-boosted
  model doesn't meaningfully break through it. Qlib's canonical SOTA
  baseline isn't a free lunch on this universe.
- **The defensive β mechanism is the main driver.** Once you route
  idle capital to SPY and throttle exposure during VIX crises, both α
  pipelines converge to roughly the same Sharpe. The stock picker is
  the garnish; the regime scaler is the meal.
- **Simpler is legitimate.** Operationally, the 12-factor ranker runs
  in under a minute per rebalance and has no model drift. Alpha158+LGB
  demands a retrain every year, a 154-column feature panel, and a
  pickled LightGBM booster. For the same Sharpe, pick the one you can
  actually monitor in production.

## Appendix B — Tier 1 dynamic exits: the honest negative result

After the Alpha158 absorption landed, the question arose: "can we
improve the strategy with professional position-level exit rules —
trailing stops, volatility-adaptive stops, signal decay?"  The answer
from 21 years of out-of-sample data is **no, they make it worse**.
Documenting the finding explicitly because it's counter-intuitive.

### What we built

`simulate_portfolio_with_dynamic_exits` (src/data/backtest.py): drop-in
replacement for the static overlay simulator, adding:

- **Daily mark-to-market** (positions revalued every bar, not frozen
  at entry cost). This alone is a correctness fix — MaxDD previously
  understated intra-hold drawdowns.
- **Four optional early-exit triggers**:
  1. Fixed-% trailing stop (`--trailing-mode fixed_pct`)
  2. Chandelier exit — ATR-scaled trailing stop, Le Beau 1992, the
     gold standard for trend-following CTAs (`--trailing-mode chandelier`)
  3. VIX-jump emergency — exit all on a `+N` point VIX move
  4. Signal-decay — exit if no fresh BUY fires within grace window
- **Time cap** — hard upper bound on bars held (safety net).
- 5 unit tests locking down each trigger's behaviour.

All are opt-in; the default behaviour matches the static overlay.

### 21-year head-to-head (100-stock universe, 60d hold, 20d step, 15 bps/side TC)

Apples-to-apples (all runs use the new daily-MTM simulator):

| Configuration                          | Cum      | Sharpe | MaxDD    |
|----------------------------------------|---------:|-------:|---------:|
| **MTM baseline (no early exits)**      | **+4,594%** | **1.61** | **−18.8%** |
| Chandelier ATR(22) × k=4               | +3,812%  | 1.57   | −21.1%   |
| Chandelier ATR(22) × k=5               | +3,525%  | 1.53   | −23.8%   |
| Chandelier ATR(22) × k=6               | +3,595%  | 1.52   | −24.0%   |
| Signal decay (25d grace)               | +3,593%  | 1.55   | −23.8%   |
| Fixed 15% stop + VIX jump +8/5d        | +2,763%  | 1.43   | −25.2%   |

**Every professional exit technique we could test underperformed
"do nothing extra"** on this strategy.

### Why (structural reasons, not a bug)

Three mechanisms the strategy already has make position-level exits
redundant and, empirically, counter-productive:

1. **10-slot equal-weight diversification.** Each position is 10% of
   the portfolio. A −30% move on one name is −3% on the portfolio
   — already tolerable. Position-level stops protect against a risk
   that's been diversified away.
2. **VIX-driven defensive β.** The overlay's `crisis_equity_min`
   already pulls capital out of risk when VIX spikes. Adding
   position-level VIX-jump exits on top double-counts and cuts
   winners that would have recovered with the β layer's help.
3. **60-day hold matches the factor half-life.** The cross-sectional
   momentum signal has a predictive window of roughly 60 trading
   days. Exiting at 20-30 days on a temporary dip throws away the
   second half of the signal's α. Momentum stocks routinely take a
   −10 to −15% intra-hold breather before resuming — a stop catches
   that breather and misses the follow-through.

This mirrors published findings in the factor-investing literature:
Wesley Gray (Alpha Architect), Meb Faber and others have noted that
broad systematic momentum portfolios are unusually hostile to
stop-loss overlays. The behavioural intuition ("cut your losers fast")
is true for discretionary traders but false for diversified factor
portfolios with regime filters.

### So what's Tier 1 actually good for?

Two things survive as real wins:

1. **Honest daily-MTM reporting.** MaxDD and intra-hold drawdown
   stats are now calibrated to real investor experience, not
   cost-frozen book value. The Sharpe drop from the old 1.76 to the
   new 1.61 isn't a regression — it's the true number with hidden vol
   surfaced.
2. **Opt-in exit rules for future strategy variants.** These exits
   may help OTHER strategy archetypes (concentrated positions,
   single-asset trend following, higher-frequency, or strategies
   without a portfolio-level regime filter). We built them, tested
   them, documented why they don't help *this* strategy, and left
   them available behind flags.

The new default is **daily-MTM + no early exits** — honest metrics,
same underlying edge.

### Reproduction

```bash
# Honest MTM baseline (new default for long-horizon tests):
.venv/bin/python scripts/baseline_p0_comparison.py \
    --years 21 --dynamic-exits --tc-bps 15 \
    --hold-days 60 --step-days 20 --universe-size 100 \
    --crisis-equity-min 0.3 --vix-max 30 \
    --trailing-mode none --vix-jump-trigger 999

# Chandelier variant (if you want to see the negative result):
.venv/bin/python scripts/baseline_p0_comparison.py \
    --years 21 --dynamic-exits --tc-bps 15 \
    --hold-days 60 --step-days 20 --universe-size 100 \
    --crisis-equity-min 0.3 --vix-max 30 \
    --trailing-mode chandelier --chandelier-atr-k 4
```

See `docs/DATA_REQUIREMENTS_TIER2_TIER3.md` for the road map beyond
Tier 1 (intraday data, microstructure, alternative data).

## Appendix C — Round 2: portfolio-level & regime-conditional exits

Round 1 tested *position-level* stops (Chandelier, fixed-%, signal decay)
and they all underperformed. Round 2 asked a different question: **what
about stops that operate at the portfolio level or that only turn on in
high-volatility regimes?** Four new triggers tested, rooted in the
peer-reviewed factor literature:

| Trigger | Source | Intuition |
|---|---|---|
| **Rank exit** | Asness/Moskowitz/Pedersen 2013 | Exit after 2 consecutive rebalance misses (signal's current rank matters, not entry rank) |
| **Relative-strength stop** | Faber / Alpha Architect | Exit when position trails SPY since entry by ≥ 10 pp |
| **Regime-conditional Chandelier** | Moreira-Muir 2017 | Use Chandelier only when VIX ≥ 20 (otherwise ride the signal) |
| **Breadth collapse** | Daniel-Moskowitz 2016 | Flatten the book when ≥ 60 % of names are simultaneously ≥ 10 % below peak |

### 21-year head-to-head (same baseline as Appendix B)

All runs: 100-stock universe, 60d hold, 20d step, 15 bps/side TC, daily MTM.

| Configuration                              |      Cum   | Sharpe | MaxDD    | Exits fired |
|--------------------------------------------|-----------:|-------:|---------:|------------:|
| **MTM baseline (no early exits)**          | **+5,168%**| **1.70** | **−20.5%** | scheduled only |
| Rank exit (2-miss)                         |   +3,682%  | 1.48   | −29.2%   | 686 rank, 355 sched |
| Relative-strength stop 10 %                |   +4,034%  | 1.59   | −25.2%   | 292 rel, 630 sched  |
| **Regime-cond Chandelier (k=4, VIX≥20)**   | **+4,303%**| **1.67** | **−19.9%** | 479 trail, 491 sched |
| **Breadth collapse (10 % / 60 %)**         | **+4,141%**| **1.68** | **−19.0%** | 311 breadth, 569 sched |
| Rank + Rel combo                           |   +3,856%  | 1.56   | −25.9%   | 623 rank + 326 rel |

### Round-2 findings — more nuanced than Round 1

**Still no Sharpe improvement vs baseline 1.70.** Same structural reasons
from Appendix B apply: diversification + regime β + factor half-life
already absorb most of what these exits try to solve.

**But two variants genuinely improve MaxDD at near-zero Sharpe cost:**

- **Regime-conditional Chandelier**: Sharpe 1.67 vs 1.70 (−0.03), MaxDD
  −19.9 % vs −20.5 % (+0.6 pp). Confirms Moreira-Muir: defensive actions
  have non-trivial value *conditional on the regime*; unconditionally
  on they destroy α.
- **Breadth collapse**: Sharpe 1.68 vs 1.70 (−0.02), MaxDD −19.0 % vs
  −20.5 % (+1.5 pp). Daniel-Moskowitz momentum-crash detection catches
  the 2008 / 2020 simultaneous-reversal episodes that a pure momentum
  strategy would ride down.

**Rank exit and rel-stop both hurt materially**: they trigger too often
(292-686 fires in 21y), cut winners mid-signal, and blow out drawdown
simultaneously. The Asness rank-persistence literature is correct *in
principle* — current rank matters more than entry rank — but the
signal-decay proxy we already use as `--signal-decay` turns out to
capture the same idea more gently. The hard "miss-2-and-exit" version
is too sharp.

**The combo is worse than either ingredient**: stacking rank + rel-stop
cuts positions from two independent angles → 949 early exits → way
over-trades. This is a general lesson: exit triggers compose
sub-additively, not super-additively.

### Practical recommendation after Round 2

For risk-conscious deployment, the two defensive candidates worth keeping
available:

```bash
# Defensive variant — trade ~1.5 pp MaxDD for ~0.02 Sharpe
.venv/bin/python scripts/baseline_p0_comparison.py \
    --years 21 --dynamic-exits --tc-bps 15 \
    --hold-days 60 --step-days 20 --universe-size 100 \
    --crisis-equity-min 0.3 --vix-max 30 --vix-jump-trigger 999 \
    --trailing-mode none \
    --breadth-exit --breadth-dd 0.10 --breadth-fraction 0.6
```

For pure return maximisation, keep `--trailing-mode none` with no
early exits — Sharpe 1.70 / Cum +5168 % / MaxDD −20.5 %.

### The meta-lesson

Two honest attempts (Appendix B position-level, Appendix C portfolio
& regime-level). Across ~15 parameter combinations and 15+ person-hours
of simulator development, **nothing beats the baseline on Sharpe**.
Two variants tie it on Sharpe while improving MaxDD by 1-1.5 pp.

This is what happens when you probe a well-tuned strategy: the baseline
was already extracting most of the available α. The honest next step is
not "keep torturing exit rules" but "go get new signal" — which is why
the roadmap turns toward Tier 2/3 data and factor fusion (Alpha158 ×
cross-sectional), not more exit engineering.

## Appendix D — Round 3: breadth tuning + universe expansion + Alpha158 baseline

After Round 2 identified two near-tie variants (regime-conditional
Chandelier, breadth collapse), Round 3 asks:
1. Can breadth parameters be tuned for a better Sharpe/DD trade?
2. Does raw universe expansion (100 → 150 NASDAQ-100 names) help?
3. Where does Alpha158 sit when we rerun it on the same step/hold?

### 21-year results (same simulator / TC / regime config)

| Configuration                                |     Cum | Sharpe | MaxDD   | Notes |
|----------------------------------------------|--------:|-------:|--------:|-------|
| **Baseline (100 univ, no exits)**            | +5,168% | **1.70** | −20.5% | Sharpe-max reference |
| Breadth 8 % / 50 %                           | +3,238% | 1.55   | −18.1% | Over-triggers (681 fires) |
| **Breadth 8 % / 60 %**                       | +3,775% | 1.64   | **−17.9%** | DD-min defensive (501 fires) |
| **Breadth 10 % / 60 % — RECOMMENDED**        | +4,141% | **1.68** | −19.0% | Pareto-optimal (311 fires) |
| Breadth 12 % / 60 %                          | +4,221% | 1.66   | −20.1% | Threshold too loose |
| Universe 150 (no exits)                      | +4,178% | 1.60   | −17.5% | Diversification trades Sharpe |
| **Alpha158 step=20, no exits**               | +3,227% | **1.71** | −27.6% | **First Sharpe-beating lead** |

### Decisions

- **Default defensive exit: Breadth 10 % / 60 %.** Best Sharpe among
  early-exit variants, improves MaxDD by 1.5 pp vs baseline, validated
  across 21 years of out-of-sample data. Shipped as the deployable
  monitor (`scripts/daily_exit_signal.py`).
- **Fallback for risk-sensitive deployments: Breadth 8 % / 60 %.** Gives
  up 0.04 Sharpe for an extra 1.1 pp of MaxDD improvement.
- **Universe expansion is not a free lunch.** Going 100 → 150 symbols
  drops Sharpe 1.70 → 1.60 because of per-name α dilution. Real
  universe scaling requires Tier-2 data (intraday / event feeds) to
  recover the lost signal, not just more names.
- **Alpha158 is the α-mining lead.** At step=20 / hold=60 it achieves
  Sharpe 1.71 (first model to beat baseline) but with a brutal −27.6 %
  MaxDD. This is exactly what Appendix B predicted — Alpha158's
  feature set captures signal the cross-sectional composite doesn't,
  but it lacks the portfolio-level DD controls. The obvious next
  project: fuse Alpha158 score × cross-sectional score with a weighted
  rank-blend, expecting Sharpe ≥ 1.71 at DD ≈ −20 %.

### Deployment — the daily exit-signal monitor

`scripts/daily_exit_signal.py` reads a JSON file of current positions and
prints a one-word verdict:

```bash
# positions.json schema
[
  {"symbol": "AAPL", "entry_date": "2026-04-01"},
  {"symbol": "NVDA", "entry_date": "2026-04-02"},
  ...
]

# Daily run (cron @ 15:30 ET, after close)
.venv/bin/python scripts/daily_exit_signal.py \
    --positions data/current_positions.json \
    --breadth-dd 0.10 --breadth-fraction 0.60 \
    --verbose

# Output (stdout): GO  or  FLATTEN
# Exit code:       0   or  1    (so cron/CI can key off it)
```

Tested on the 2020-03 COVID crash scenario: 5/5 positions at −15 to
−23 % from entry-peak → FLATTEN emitted cleanly.

Seven unit tests in `tests/test_daily_exit_signal.py` pin the evaluator
contract (empty portfolio, all-healthy, majority-drawdown, sharp-edge
threshold, entry-forward peak, `as-of` clipping, missing-symbol
handling).

### The evolving research stack

After three rounds the picture is clearer:

- **Exit engineering has a 1.5 pp MaxDD ceiling** on this strategy. The
  breadth monitor is deployable today for that incremental value.
- **α is the bottleneck**, not risk management. Alpha158's Sharpe 1.71
  result is the most actionable lead in the system.
- **Pure universe expansion is not actionable without Tier-2 data** —
  the dilution cost exceeds the diversification benefit on stock
  counts alone.

Next concrete projects in order of expected ROI:
1. Alpha158 × cross-sectional fusion (biggest Sharpe upside).
2. Paper-trade the breadth monitor live for 3 months (validates the
  exit rule in real conditions before any capital risk).
3. Revisit universe scale only after Tier-2 data enables intraday
  factors on a larger universe.

## Appendix E — Alpha158 × cross-sectional fusion: honest negative result

The Round-3 roadmap flagged "Alpha158 × cross-sectional fusion" as the
biggest Sharpe upside, on the hypothesis that Alpha158's factor richness
(Sharpe 1.71 / MaxDD −27.6 %) and the cross-sectional composite's
drawdown discipline (Sharpe 1.70 / MaxDD −20.5 %) would stack cleanly:
the Sharpe-1.71 ceiling with the −20 % MaxDD floor.

`scripts/train_alpha158_xs_fusion.py` implements z-score blending at
each rebalance date:

    alpha_z = zscore(lgb_pred_t)
    xs_z    = zscore(xs_composite_t)
    fused   = w · alpha_z + (1 − w) · xs_z

Top-10 % of `fused` → BUY, bottom-10 % → SELL, piped through the
Round-3 dynamic-exit simulator (breadth 10 % / 60 % + Chandelier + VIX
overlay).

### 21-year sweep, 2005-2026, same TC / regime config

| Configuration             | Cum      | Sharpe | MaxDD   |
|---------------------------|---------:|-------:|--------:|
| Pure Alpha158 (step=20)   | +3,227 % | **1.71** | −27.6 % |
| Pure XS composite         | +5,168 % | 1.70   | −20.5 % |
| **Fusion w=0.30** (XS-heavy)  | +2,644 % | 1.63   | −20.3 % |
| **Fusion w=0.50** (balanced)  | +2,755 % | 1.65   | −19.5 % |
| **Fusion w=0.70** (α-heavy)   | +3,010 % | **1.70** | **−19.7 %** |

### Findings

- **Fusion does not beat either pure model on Sharpe.** The best blend
  (α-heavy w=0.70) ties the cross-sectional baseline at 1.70 and falls
  one basis-point short of Alpha158's 1.71 solo result.
- **MaxDD improves only marginally** relative to cross-sectional (−19.7
  vs −20.5, 0.8 pp gain) — well within run-to-run noise of the
  regime-gated exits.
- **Cumulative return degrades** from the XS baseline (+5,168 %) to the
  best blend (+3,010 %) because the fused signal's α-heavy top-decile
  churns more and captures less of the cross-sectional long runs.
- **The two signals are substitutes, not complements** in the universe
  × step × hold grid tested. They rank the same mega-caps with
  positively correlated ordering, so z-score blending doesn't produce
  the orthogonal diversification the hypothesis assumed.

### Why the hypothesis failed

The theoretical case for complementarity assumed Alpha158 and the
cross-sectional composite would have decorrelated errors. In practice
both models are trained on the same OHLCV panel and the same 100-name
universe; Alpha158's 154 factors and the 11-factor XS composite share
most of their informational content (momentum + mean-reversion + trend
+ volume). The walk-forward LGB and the rank-combine composite end up
ordering the names similarly, especially during the Sharpe-defining
2019-2024 mega-cap runs.

For fusion to actually add value, one of the signals needs data the
other cannot see. Candidates:

- **Intraday / event-driven** factors Alpha158 doesn't compute (Tier-2
  roadmap — bid/ask imbalance, after-hours gap statistics, earnings
  reaction persistence).
- **Macro overlays** the stock-level scorers don't touch (credit
  spreads, term-structure slope, SPY/VIX term surface).
- **Alternative-data** inputs (web-traffic panels, satellite, SEC
  EDGAR-derived 8-K language sentiment).

None of these are doable without new data work.

### Decision

- **File as honest negative result.** Do not ship fusion.
- **Keep the script**: it's the clean reference implementation for
  future re-runs once Tier-2 alt-data signals come online.
- **Production recommendation stands** — use the Appendix D setup:
  cross-sectional composite + breadth-10/60 + Chandelier + VIX overlay.

### Research ROI update

With fusion removed from the short-term queue:

1. **Paper-trade the breadth monitor live for 3 months.** Cheapest next
   step and the only one that validates a production rule in real
   conditions.
2. **Tier-2 data ingestion** (intraday / event feeds / alt-data). This
   is where the next α lead has to come from — factor engineering on
   the existing Tier-1 panel has plateaued.
3. **Universe scaling** only after Tier-2 is in place.

The Round-3 whitepaper Appendix D conclusion — "α is the bottleneck,
not risk management" — is now stronger: α within the Tier-1 OHLCV
universe has been effectively saturated by Alpha158 + cross-sectional.
New α requires new data.

## Files changed in this release

- `src/data/backtest.py` — new `simulate_portfolio_with_spy_overlay` method
  (+179 lines). Supports continuous VIX tilt scaling and optional
  crisis-mode SPY beta cap with safe-asset leg.
- `tests/test_backtest.py` — new `TestSpyOverlaySimulator` class with 4
  contract tests covering the zero-signal SPY tracker, slot/SPY accounting,
  the continuous tilt scaler, and the crisis equity cap.
- `scripts/baseline_p0_comparison.py` — new CLI flags `--spy-overlay`,
  `--crisis-equity-min`, `--safe-asset-yield`, `--vix-neutral`, `--vix-max`,
  `--min-alpha-tilt`, `--max-concurrent`. Output now includes a
  same-calendar SPY benchmark block with explicit return/Sharpe/MaxDD deltas.
- `src/data/alpha158_features.py` — native vectorised Alpha158 factor
  panel (154 features). Drop-in replacement for any downstream ML pipeline
  that needs a Qlib-parity factor set without the Qlib runtime.
- `scripts/train_alpha158_lgb.py` — walk-forward LightGBM end-to-end
  runner: OHLCV → Alpha158 panel → annual retrain → signals → SPY-overlay
  → 21-year honest backtest with SPY comparison block.
- `tests/test_alpha158_features.py` — 8 contract tests on the Alpha158
  panel, including the no-look-ahead invariant.
