# Tier 2 & Tier 3 Data Requirements

> Scope — what data sources would unlock meaningfully different strategy
> behaviour beyond what yfinance + daily OHLCV supports today. Tier 1 is
> **already implemented** on free data (daily MTM, Chandelier exits, VIX
> regime, signal-decay). This document scopes the next two tiers before
> any money is spent.

**Important context**: the 21-year backtest established that our current
strategy (daily cross-sectional momentum + VIX-defensive SPY-overlay,
with the Tier 1 simulator) already delivers Sharpe ~1.6 and beats SPY by
6–8 percentage points CAGR. Adding Tier 2/3 data is not about making
the current strategy better — it's about unlocking **different strategy
types** (intraday, event-driven, microstructure) that the current
feature library cannot express.

## Why Tier 1 has a hard ceiling on daily OHLCV

Every factor in our library (`ROC_60`, `MOM_12_1`, `STD_20`, `KMID`,
Chandelier ATR, VIX regime filter) is computed from **daily Open / High /
Low / Close / Volume**. Intraday re-scanning yields the *same*
cross-sectional ranks all day — nothing updates until the next daily
Close. So hourly or minute-level scans cannot create new signal
information without new inputs.

What Tier 2/3 data unlocks is **new feature families** that truly update
intraday:

- Order flow (buy vs sell pressure at the top of book)
- VWAP / opening-range / intraday-momentum
- Flash-crash and single-bar drawdown detection
- Limit-order-book (LOB) microstructure
- News / earnings-reaction speed
- Options flow (P/C ratios, IV term structure, max pain)

## Tier 2 — 15-minute OHLCV + basic event feeds

### Target: same-day execution quality + flash-crash protection

What Tier 2 buys that Tier 1 cannot do:

- **Intraday stop execution**: currently a trailing stop decided at close
  waits until next open to execute (12-16 hours of exposure). With 15-min
  bars we catch the stop intra-session and save 1-2% on severe down days.
- **Opening-range breakout filter**: skip entries that open gap-up but
  fail the first 30-min range (anti-FOMO filter).
- **Volume-confirmed exits**: detect capitulation (price drop + volume
  expansion) vs noise (price drop, volume flat). Classic Weinstein rule.
- **Earnings-day jump detection**: catch earnings moves even when we
  don't have an explicit earnings feed, via gap + volume signatures.

### Data sources

| Provider | Plan | Monthly | Coverage | Notes |
|----------|------|--------:|----------|-------|
| **Polygon.io** | Starter | **$29** | 5 years of 15-min US equity + options | Best value. REST + WebSocket. No rate-limit on historical. |
| Polygon.io | Developer | $79 | 10 years + intraday tick | Unlimited + tick data + L2 quotes |
| IEX Cloud | Grow | $59 | Real-time + 5y intraday | Deprecating per announcements — risky |
| Alpaca Data | Algo Trader | Free\* | 1-min + tick via broker account | \*Only if you open a brokerage |
| Tiingo | Power | $30 | 5y intraday | Simpler API, decent quality |
| **Recommended: Polygon Starter at $29/mo** | | | |

### Storage & engineering effort

- **Data volume**: 15-min × 6.5h × 252d × 100 sym × 5y ≈ 30M bars ≈ 2-4 GB parquet
- **Ingest pipeline**: 2-3 days (download API, schema normalise, cache to parquet partitioned by year/symbol)
- **Feature library extension**: 1-2 weeks (intraday momentum, VWAP deviation, intraday range/skew)
- **Simulator extension**: 3-5 days (bar-level MTM, same-day stop execution)
- **Paper-trading validation**: 3 months before any live capital

**Total one-time engineering cost**: ~4-6 person-weeks.
**Ongoing cost**: $29/mo + ~1 GB/mo storage.

### Prerequisite decision gate

Don't invest Tier 2 money unless the **Tier 1 paper-trading phase** shows:

- Real execution slippage < 30 bps/side on average (our backtest uses 15 bps)
- Live signal set matches the backtest set within ±2 names per rebalance
- 3-month live Sharpe within 0.3 of backtest Sharpe

If Tier 1 live trading shows bigger drift than that, Tier 2 data won't
fix the root cause (likely: universe / liquidity / execution path issues).

## Tier 3 — Tick / quote / L2 order book + alternative data

### Target: genuine intraday α signals, not just execution quality

What Tier 3 buys that Tier 2 cannot do:

- **Order flow imbalance (OFI)**: net volume at best-bid vs best-ask,
  predicts 1-5 minute price moves with genuine IC
- **Quote imbalance**: share of bid-size vs ask-size at BBO
- **Kyle's lambda**: price impact per unit volume (liquidity quantification)
- **Lee-Ready classification**: aggressor-side trade detection
- **LOB features**: depth at 5 levels, spread dynamics, quote update rates
- **Trade sign autocorrelation**: momentum vs mean-reversion regime detection

This is genuinely different signal than anything daily OHLCV can produce.
It's the domain of Renaissance, Two Sigma, Citadel market-making, DE
Shaw — not retail.

### Data sources

| Provider | Plan | Monthly | Coverage | Notes |
|----------|------|--------:|----------|-------|
| **Polygon.io** | Advanced | **$199** | Full tick/trades + L2 quotes, real-time | Best retail-accessible |
| Polygon.io | Enterprise | Custom ($1k+) | L3 (order-by-order), OPRA options | Overkill for most |
| Alpaca Market Data | L2 | $100 | L2 top of book + trades | Tied to brokerage |
| **Databento** | Standard | $100-400 | Historical tick/quote/L2 (CME, NYSE, Nasdaq) | Pay per dataset |
| IEX Cloud TOPS | Free | $0 | IEX-only quotes | Narrow venue — partial picture |
| Polygon delayed | Free (15-min) | $0 | Delayed quotes | Useless for real signals |
| **Recommended: Polygon Advanced at $199/mo** | | | |

### Storage & engineering effort

- **Data volume**: tick data for 100 US equities ≈ 20-50 GB/day
  compressed, ~5-15 TB/year. Serious S3 / object-storage bill.
- **Ingest pipeline**: WebSocket for live, batch historical. 2-3 person-weeks.
- **Feature library rewrite**: 2-3 months. OFI, quote imbalance,
  Kyle's lambda, LOB bucketing, Lee-Ready classifier.
- **Real-time inference path**: 2-4 weeks (model deployment, sub-second
  latency budget, feature computation on streaming data).
- **Execution layer**: direct market access via broker API or FIX. Need
  smart order routing, slippage modelling, micro-execution.
- **24/7 ops**: monitoring, alerting, failover. 1 dedicated engineer or
  managed-service cost (Alpaca + third-party tooling).

**Total one-time engineering cost**: ~4-9 person-months (serious project).
**Ongoing cost**: $199/mo data + $50-200/mo storage + execution infra.

### When Tier 3 makes sense

Only invest in Tier 3 if:

1. **Tier 2 live trading is profitable** for at least 12 months, enough
   to cover the ongoing $250-500/mo data + storage bill 2-3× over.
2. You're moving **$500k+ of capital** — at $50k the extra Sharpe
   improvement doesn't cover infrastructure cost.
3. You have (or can hire) an engineer who has worked with tick data
   before. The time-complexity of intraday systems is an order of
   magnitude above daily. Retail-DIY Tier 3 is where the graveyard is.

If any of those is missing, **stop at Tier 2** — its Sharpe ceiling is
likely 1.8-2.2 for this kind of strategy, which is genuinely competitive
with most quant funds for a $10k-$500k account.

## Alternative data tiers (orthogonal to L2)

Beyond raw market data, there are alt-data families that can complement
any tier:

| Category | Examples | Typical cost | Integration effort |
|----------|----------|------:|-------------------|
| **News sentiment** | RavenPack, Alexandria, NewsAPI | $50-500/mo | 2 weeks (NLP feature extraction) |
| Options flow | Cheddar Flow, Unusual Whales | $40-100/mo | 3-5 days |
| Earnings transcripts | FactSet, AlphaSense | $200+/mo | 2-4 weeks |
| Satellite imagery | RS Metrics, Orbital Insight | $500+/mo | Specialist |
| Credit-card aggregates | Second Measure, Earnest | $2k+/mo | Specialist |
| Social sentiment | StockTwits, Bloomberg TOB | $100-500/mo | 1-2 weeks |

Most retail-practical is **news sentiment** ($50-100/mo) — can be slotted
into the Tier 1 daily pipeline without Tier 2 infrastructure. Useful for
detecting event-driven moves before they surface in OHLCV features.

## Decision framework — which tier for what capital scale

| Capital | Recommended tier | Expected Sharpe ceiling | Why |
|---------|------------------|------------------------:|-----|
| **$10k – $50k** | **Tier 1 only** | 1.4-1.7 | Infra cost eats returns |
| $50k – $200k | Tier 1 + news sentiment | 1.5-1.8 | Small alt-data, no L2 |
| **$200k – $1M** | **Tier 2 (15-min + basic events)** | 1.6-2.0 | ROI on $29/mo clears easily |
| $1M – $10M | Tier 2 + alt-data suite | 1.8-2.2 | Scale justifies more data |
| $10M+ | Tier 3 (tick/L2) | 2.0-2.5 | Infra cost amortises |

Above $10M the returns-to-data curve flattens again — you're competing
with Renaissance, not beating them. That's a different game.

## Bottom line

- **Tier 1 (today, $0)** ≈ Sharpe 1.6, beats SPY by ~8pp CAGR over 21y.
- **Tier 2 ($29/mo)** most likely bumps Sharpe by 0.1-0.3, pays for
  itself above ~$100k capital. Deploy only after 6-month Tier 1 live
  validation.
- **Tier 3 ($200+/mo)** is a serious project — 4-9 person-months, only
  worth it at $500k+ capital with a seasoned tick-data engineer.

The quant-industry axiom applies: *data is the cheapest moat until it
isn't.* Spend on data only after squeezing every drop from what you
already have.
