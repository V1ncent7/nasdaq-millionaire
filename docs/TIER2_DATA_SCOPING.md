# Tier-2 Data Scoping — scoping document for breaking the Tier-1 α ceiling

**Status:** Scoping (no implementation yet)
**Author:** Post-Appendix-E strategic pivot (2026-04-19)
**Goal:** identify the cheapest, fastest path to Sharpe > 1.70 by adding data
the Tier-1 OHLCV pipeline cannot produce on its own.

---

## Why this document exists

After three rounds of exit engineering + two α models (Alpha158 and the
cross-sectional composite) + one fusion attempt, the 21-year backtest
is empirically pinned at **Sharpe 1.70–1.71** (see whitepaper Appendix E).
Both pure models and every blend of the two cluster in a 0.02-wide Sharpe
band. The two models are trained on the same OHLCV panel and rank the
same mega-caps the same way, so they're substitutes not complements.

**Breaking the ceiling requires signals the current panel does not
contain.** This document enumerates candidate Tier-2 sources, ranks them
by expected ROI, and sketches the first factor we would build from each.

---

## Candidate data sources

### 1. Intraday OHLCV bars (1-minute / 5-minute)

| Dimension | Detail |
|-----------|--------|
| **Vendors** | Polygon.io (paid, comprehensive), Alpaca Markets (free tier for paper, paid live), Databento, IEX Cloud |
| **Coverage** | Full US equities since ~2003 (Polygon), since ~2015 (Alpaca) |
| **Cost** | Polygon: $29/mo (stocks starter) to $199/mo (full L1); Alpaca: free for paper, $99/mo live |
| **Latency** | Real-time L1 on paid plans; EoD batch ≤ 5 min after close |
| **API quality** | Polygon REST+WebSocket SDK is excellent; Alpaca SDK is Pythonic but rate-limited on free tier |
| **Integration difficulty** | Low — REST pull, daily rollup into parquet |
| **Data volume** | ~390 bars × 100 symbols × 252 days ≈ 10 M rows/year — manageable in parquet |

**First Tier-2 factor to build:** *opening-gap persistence*
```
gap_t = (open_t - close_{t-1}) / close_{t-1}
persistence_t = sign(gap_t) × (close_t - open_t) / open_t
```
Opening-gap persistence measures whether the market "follows through"
on overnight news — well-documented in the intraday microstructure
literature (Heston, Korajczyk & Sadka 2010). Can only be computed
with intraday data; daily OHLCV loses the open→close separation for
gap-direction analysis.

**Expected Sharpe lift:** +0.05–0.15 standalone factor, uncorrelated
with any Tier-1 factor. If it adds a clean +0.1, the composite would
break 1.80.

### 2. Earnings-reaction data

| Dimension | Detail |
|-----------|--------|
| **Vendors** | Alpha Vantage (free tier 25/day), Financial Modeling Prep (paid), EODHD, Zacks (paid) |
| **Coverage** | Announcement timestamps, EPS actual vs estimate, revenue surprise, guidance changes |
| **Cost** | Alpha Vantage free: 25 calls/day (rate-limit hell); FMP: $29/mo; Zacks: institutional pricing |
| **Latency** | Usually T+0 for scheduled announcements |
| **API quality** | FMP has the cleanest schema; EODHD has the best history |
| **Integration difficulty** | Medium — need to merge earnings calendar with price panel, handle day-of vs day-after conventions |

**First Tier-2 factor to build:** *earnings-announcement post-drift (PEAD)*
```
surprise_t = (actual_eps_t - consensus_eps_t) / |consensus_eps_t|
post_drift_signal_t = surprise_t × (1 if within 60d of announcement else 0)
```
PEAD is one of the most replicated anomalies in the literature (Bernard
& Thomas 1989, Ball & Brown 1968). Holds even in modern data though
the horizon has shortened from 60d to ~20–30d.

**Expected Sharpe lift:** +0.05–0.10 on a quarterly-rebalance strategy.
Smaller than intraday but very low integration cost if using FMP.

### 3. Macro overlay factors

| Dimension | Detail |
|-----------|--------|
| **Vendors** | FRED (free, St. Louis Fed), Treasury.gov direct |
| **Coverage** | Credit spreads (BAA-AAA, HY-IG), term-structure (10y-3m, 10y-2y), DXY, TED spread |
| **Cost** | Free |
| **Latency** | Daily EoD; FRED has 1–5 business-day lag on some series |
| **API quality** | `fredapi` Python wrapper is mature and well-maintained |
| **Integration difficulty** | Trivial — single-series time-aligned joins |

**First Tier-2 factor to build:** *credit-spread regime signal*
```
credit_stress_t = zscore(BAA_AAA_spread_t, rolling 252d)
regime_scalar_t = sigmoid(-credit_stress_t)  # 0..1, high = safe
```
Used as a **multiplier on position size**, not a cross-sectional
signal. When credit spreads blow out, equity positions tend to mean-revert
lower — the classic 2007-08, 2020-03, 2022-10 pattern. A macro scalar
layered on top of the existing VIX tilt gives a second defensive lens.

**Expected MaxDD lift:** 2–4 pp improvement in tail drawdowns. Lower
Sharpe upside (+0.03) but this is the cheapest win available.

### 4. Event / alt-data

| Dimension | Detail |
|-----------|--------|
| **Vendors** | Bloomberg BQL (institutional), RavenPack (institutional), Sentifi, Thinknum (web traffic), SEC EDGAR direct |
| **Coverage** | 8-K event taxonomy, 10-K/10-Q language sentiment, SEC insider filings, web traffic to corporate properties |
| **Cost** | EDGAR: free but requires XBRL parsing; Thinknum/Sentifi: paid; Bloomberg/RavenPack: institutional |
| **Latency** | EDGAR: T+0 (legally same-day); sentiment feeds: minutes |
| **API quality** | EDGAR has the worst ergonomics; modern wrappers (`sec-api.io`) make it tractable |
| **Integration difficulty** | High — NLP pipeline, entity linking, cross-survivorship handling |

**First Tier-2 factor to build:** *8-K event clustering*
```
events_7d_t = count of 8-K filings by symbol in last 7 days
attention_surge_t = events_7d_t / rolling_mean(events_7d, 252)
```
A sudden burst of 8-K filings (item 5.02 leadership changes, item 2.01
acquisitions, item 8.01 "other events") consistently precedes volatility
shocks. Low-density signal but high signal-to-noise for the flagged names.

**Expected Sharpe lift:** +0.05 with careful event filtering; main value
is risk-off signal rather than long-alpha.

---

## Priority ranking

| Priority | Source | Cost/mo | Integration | Expected Sharpe lift | Rationale |
|----------|--------|---------|-------------|----------------------|-----------|
| **1** | Intraday OHLCV (Polygon stocks-starter) | $29 | Low | +0.05–0.15 | Highest expected α, full history, existing Python tooling |
| **2** | Macro overlay (FRED) | $0 | Trivial | +0.03 + 2–4 pp MaxDD | Free, fastest to ship, pure defensive lens |
| **3** | Earnings reaction (FMP) | $29 | Medium | +0.05–0.10 | Classic PEAD; rebalance cadence-aligned |
| **4** | Event / alt-data | $0–$500+ | High | +0.05 | NLP-heavy; defer until 1–3 are in place |

---

## Suggested 90-day execution plan

**Month 1: macro overlay (zero-cost win first)**
- Integrate `fredapi`, pull BAA-AAA, 10y-2y, 10y-3m, DXY, VIX (already have).
- Add `credit_stress_scalar` to `simulate_portfolio_with_spy_overlay` as
  a multiplier alongside the existing VIX tilt.
- Backtest 21y → publish Appendix F (expected: MaxDD improves by ~2-3 pp;
  Sharpe roughly flat).

**Month 2: intraday panel + first factor**
- Polygon subscription, pull 5-minute bars for the 100-name universe,
  roll to daily features (opening gap, volume profile, VWAP deviation).
- Build `gap_persistence` factor, add to Alpha158 panel as factors #155+.
- Walk-forward retrain → publish Appendix G.

**Month 3: PEAD factor**
- FMP subscription, pull earnings surprise history.
- Build `pead_drift` factor, ingest into the cross-sectional composite.
- Backtest → publish Appendix H.

Expected cumulative result by end of Q: Sharpe **1.85–1.95**, MaxDD
**−15% to −18%**. This is the only realistic path past the current 1.70
ceiling.

---

## 免费替代方案（零预算路径）

If paid vendors are off-limits, here's what a $0/month Tier-2 stack
looks like. Lower quality and more infra work, but genuinely viable.

| 需求 | 免费方案 | 限制 / 注意事项 |
|------|----------|-----------------|
| **Intraday bars** | yfinance `period="5d", interval="1m"` | 只有最近 7 天的 1-min 数据，做不了长期回测；但日更 factor 是够的。可以每日拉一次存到 parquet，半年后就有 6 个月自建历史 |
| **Intraday bars (full history)** | Alpaca Markets free paper account | 需要注册 paper trading 账号，免费给全历史 1-min 数据；主要限制是 API rate limit (200/min) + 5-year history cap |
| **Earnings announcements** | yfinance `Ticker.earnings_dates` + `Ticker.earnings_history` | 数据质量参差；历史只回溯 5 年；但对滚动 PEAD 足够 |
| **Earnings estimate surprises** | SEC EDGAR XBRL (10-K/10-Q) + Wikipedia consensus | 需要写 XBRL parser；共识值只能从 news scraping 拿——工程量大 |
| **SEC 8-K filings** | SEC EDGAR free (直接 HTTP)；`sec-cik-mapper` + `sec-api-client` 包 | 免费但未封装事件分类；需要自建 item 2.01 / 5.02 / 8.01 过滤器 |
| **Macro series** | **FRED via `fredapi`**（本来就是免费的） | 零问题 |
| **Credit spreads** | FRED（BAA-AAA, TED, high-yield OAS 全部免费） | 零问题 |
| **Term-structure** | Treasury.gov daily yield curve API | 免费；`pandas.read_csv(Treasury URL)` 就能拿 |
| **Google Trends** | `pytrends` Python 包 | 免费；rate limit 偶尔触发；可作为 attention 代理 |
| **Wikipedia pageviews** | Wikipedia Pageviews API（免费 JSON） | 官方不限流；可以做 retail attention factor |
| **Insider filings** | SEC EDGAR Form 4 直接下载 | 免费；T+2 延迟；但信号半衰期 > 60 天所以延迟可接受 |

### 现实的 90 天免费执行方案

- **Month 1:** FRED macro overlay（和付费版本一样，只是 wrapper 不同）
- **Month 2:** yfinance 1-min 数据每日抓取 + 自建 parquet 历史；同时 Alpaca paper 账号注册，拉 5 年历史做一次性回测
- **Month 3:** SEC EDGAR 8-K 抓取 + pytrends 做 attention factor

预期结果（相对付费方案）:
- **Sharpe 上限近似**：FRED 和付费 macro 无差别；intraday 丢失 5 年以上历史会让 walk-forward 训练变弱，可能 Sharpe lift 从 +0.10 降到 +0.05
- **工程时间成本**：多 2-3 周（写 XBRL parser + 数据管道）
- **总结**：免费方案是可行的「60 分」路径，付费方案是「80 分」路径。先免费跑通流程，再根据信号质量决定是否付费升级

### 关键 Python 包清单（全部免费）

```bash
pip install yfinance fredapi pytrends sec-cik-mapper \
            alpaca-trade-api httpx parquet pandas
```

## What NOT to do

- **Do not expand the universe** (100 → 150 was already shown to *reduce*
  Sharpe by 0.10 due to α dilution). Universe scaling only makes sense
  after Tier-2 factors are in place.
- **Do not train more models on Tier-1 features.** Alpha158's 154
  factors exhaust the handcrafted OHLCV space. Any new Tier-1 ML model
  will rediscover the same 1.70 ceiling.
- **Do not subscribe to the most expensive vendor first.** Bloomberg /
  RavenPack budgets are wasteful at this stage. Polygon + FMP + FRED
  together cost less than $80/month and cover 80% of the upside.

---

## Open questions (to resolve before execution)

1. **Polygon vs Alpaca for intraday?** Polygon has cleaner historicals;
   Alpaca has broker integration for downstream live-trading. Start with
   Polygon for backtests; re-evaluate Alpaca when live-trading lands.
2. **Earnings horizon?** Default PEAD studies use 60-day holds. Our
   production step/hold is 20/60 — need to re-run PEAD at 20d hold to
   check whether the anomaly survives the shorter window.
3. **Compute burden of intraday?** 5-min × 100 symbols × 21 years is
   ~4 GB parquet. Manageable but increases feature-panel build time
   from seconds to minutes. Consider caching aggressively.
4. **Survivorship handling for earnings data?** FMP earnings history
   only covers currently-listed names — same survivorship bias as
   yfinance. Factor into the haircut analysis.
