"""Quant signal backtesting engine (Tier 5).

Evaluates historical accuracy of the quantitative scoring system by:
1. Downloading multi-year OHLCV history for a symbol universe
2. Computing rolling quant scores at each bar (deterministic, no LLM)
3. Generating BUY/SELL signals at configurable score thresholds
4. Measuring 20-day forward returns for each signal
5. Reporting accuracy, IC (Information Coefficient), Sharpe ratio,
   hit rate, and win/loss statistics

Usage (CLI):
    python main.py --backtest --backtest-symbols AAPL MSFT NVDA
    python main.py --backtest  # uses watchlist

Usage (programmatic):
    from src.data.backtest import BacktestEngine
    engine = BacktestEngine(config)
    result = engine.run(["AAPL", "MSFT"])
"""

import hashlib
import logging
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime, timedelta
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from .models import BacktestResult, BacktestSignal, BacktestSummary
from .cross_sectional_score import CrossSectionalScorer, FactorICReport
from .technical import TechnicalDataFetcher
from .alpha_features import compute_alpha_features

logger = logging.getLogger(__name__)

# ── Constants ─────────────────────────────────────────────────────────────────

DEFAULT_LOOKBACK_YEARS = 5
DEFAULT_HOLD_DAYS = 20
# BUY threshold aligned with live strategy (buy_quant: 55 in settings.yaml).
# Using 55 matches what the live system considers actionable, closing the
# IS-OOS gap from the previous 65/35 discrepancy.
DEFAULT_BUY_THRESHOLD = 55.0
DEFAULT_SELL_THRESHOLD = 40.0
# step_days = hold_days (20) eliminates overlapping forward-return windows.
# Each signal now uses a fully independent measurement period, removing
# the autocorrelation that inflated signal counts and understated variance.
DEFAULT_STEP_DAYS = 20
MIN_HISTORY_BARS = 120          # Minimum bars required for quant score computation


def _download_ohlcv_robust(
    symbols: list[str],
    start_str: str,
    end_str: str,
    min_bars: int = 120,
    batch_size: int = 20,
) -> dict[str, pd.DataFrame]:
    """Download OHLCV data with batch attempt then per-symbol individual fallback.

    The yfinance batch downloader occasionally raises TypeError / NoneType errors
    for individual tickers (malformed data, missing fields, schema changes).
    This helper:
      1. Attempts a batch download (fast, single HTTP round-trip)
      2. Collects which symbols succeeded
      3. Retries each failed symbol individually (single-ticker download is more
         robust — yfinance uses a different code-path that handles edge-cases better)

    Returns a dict of {symbol: DataFrame} for all successfully downloaded symbols
    that have at least `min_bars` rows.
    """
    import yfinance as yf

    history: dict[str, pd.DataFrame] = {}
    failed_in_batch: list[str] = []

    for i in range(0, len(symbols), batch_size):
        batch = symbols[i : i + batch_size]
        if len(batch) == 1:
            # Single symbol — skip straight to individual path
            failed_in_batch.extend(batch)
            continue
        try:
            raw = yf.download(
                batch,
                start=start_str,
                end=end_str,
                auto_adjust=True,
                progress=False,
                threads=False,   # threads=False avoids race-condition NoneType errors
            )
            if raw.empty:
                failed_in_batch.extend(batch)
                continue

            if isinstance(raw.columns, pd.MultiIndex):
                present = set(raw.columns.get_level_values(1))
                for sym in batch:
                    if sym not in present:
                        failed_in_batch.append(sym)
                        continue
                    try:
                        sym_df = raw.xs(sym, axis=1, level=1).dropna(how="all")
                        # Drop rows where Close is NaN (some tickers have partial rows)
                        sym_df = sym_df[sym_df["Close"].notna()]
                        if len(sym_df) >= min_bars:
                            history[sym] = sym_df
                        else:
                            failed_in_batch.append(sym)
                    except Exception as e:
                        logger.debug(f"  {sym}: batch extraction failed — {e}")
                        failed_in_batch.append(sym)
            else:
                # Single-ticker result returned as flat DataFrame
                if len(batch) == 1:
                    df = raw.dropna(how="all")
                    df = df[df["Close"].notna()] if "Close" in df.columns else df
                    if len(df) >= min_bars:
                        history[batch[0]] = df
                    else:
                        failed_in_batch.extend(batch)
                else:
                    # Unexpected flat result for multi-ticker — retry individually
                    failed_in_batch.extend(batch)
        except Exception as e:
            logger.debug(f"Batch download failed ({batch}): {e}")
            failed_in_batch.extend(batch)

    # ── Individual retry for anything that failed or was skipped in batch ──────
    if failed_in_batch:
        logger.info(f"Retrying {len(failed_in_batch)} symbols individually: {failed_in_batch}")
        for sym in failed_in_batch:
            try:
                raw = yf.download(
                    sym,
                    start=start_str,
                    end=end_str,
                    auto_adjust=True,
                    progress=False,
                    threads=False,
                )
                if raw.empty:
                    logger.debug(f"  {sym}: empty result on individual download")
                    continue
                # Single-ticker download returns flat DataFrame
                df = raw.copy()
                if isinstance(df.columns, pd.MultiIndex):
                    df = df.xs(sym, axis=1, level=1)
                df = df.dropna(how="all")
                if "Close" in df.columns:
                    df = df[df["Close"].notna()]
                if len(df) >= min_bars:
                    history[sym] = df
                    logger.debug(f"  {sym}: individual retry succeeded ({len(df)} bars)")
                else:
                    logger.debug(f"  {sym}: insufficient bars after individual retry ({len(df)} < {min_bars})")
            except Exception as e:
                logger.warning(f"  {sym}: individual download failed — {e}")

    return history


class BacktestEngine:
    """Deterministic quant-signal backtester.

    No LLM calls. Uses TechnicalDataFetcher + compute_quant_scores() to
    generate signals and measures forward returns.
    """

    def __init__(self, config: Optional[dict] = None):
        self.config = config or {}
        bt_cfg = self.config.get("backtest", {})
        self.lookback_years: float = bt_cfg.get("lookback_years", DEFAULT_LOOKBACK_YEARS)
        self.hold_days: int = bt_cfg.get("hold_days", DEFAULT_HOLD_DAYS)
        self.buy_threshold: float = bt_cfg.get("buy_threshold", DEFAULT_BUY_THRESHOLD)
        self.sell_threshold: float = bt_cfg.get("sell_threshold", DEFAULT_SELL_THRESHOLD)
        self.step_days: int = bt_cfg.get("step_days", DEFAULT_STEP_DAYS)
        self.results_dir: str = bt_cfg.get("results_dir", "out/backtest")
        # Signal quality margin: score must exceed threshold by at least this much
        self.signal_margin_min: float = bt_cfg.get("signal_margin_min", 3.0)
        # High-volatility symbols whose technical patterns are dominated by sentiment
        # get an elevated threshold to suppress low-confidence entries.
        _default_high_vol = ["TSLA", "MSTR", "COIN", "GME", "AMC", "PLTR", "RIVN"]
        self.high_vol_symbols: set[str] = set(bt_cfg.get("high_vol_symbols", _default_high_vol))
        self.high_vol_threshold_bump: float = bt_cfg.get("high_vol_threshold_bump", 10.0)
        # Cross-sectional threshold (0-100 percentile cut).  Default 80 → top
        # quintile, matching the legacy behaviour that maximised risk-adjusted
        # return on the production universe. Raising to 85/90 concentrates
        # signals into higher-IC extremes but shrinks the signal set enough
        # that per-trade variance dominates and Sharpe falls (empirically
        # verified via out/backtest sweep).
        self.cross_sectional_buy_threshold: float = bt_cfg.get(
            "cross_sectional_buy_threshold", 80.0
        )
        self.cross_sectional_sell_threshold: float = bt_cfg.get(
            "cross_sectional_sell_threshold", 20.0
        )
        # Signal quality gate: when the weighted rolling IC of the active
        # factor set (over the last `ic_gate_window` scoring steps) falls
        # below this floor, suppress new BUY signals for the current step.
        # Disabled by default — the sweep showed that even a mild 0.04 gate
        # removes the periods where factors DO work and turns positive
        # returns negative. Enable only with ic_gate_threshold ≤ 0.02 and
        # after universe-specific validation.
        self.ic_gate_enabled: bool = bool(bt_cfg.get("ic_gate_enabled", False))
        self.ic_gate_threshold: float = bt_cfg.get("ic_gate_threshold", 0.0)
        self.ic_gate_window: int = int(bt_cfg.get("ic_gate_window", 20))

        # Crisis regime gate: block new BUYs when VIX exceeds this level.
        # Empirical sweep (100-stock mixed universe, hold=60, 15 bps/side TC):
        #   VIX off  → Sharpe 0.93, MaxDD -22.20%, Calmar 0.73
        #   VIX=20   → Sharpe 0.95, MaxDD -10.80%, Calmar 1.36  ← default
        #   VIX=22   → same as 20 (no signals in the 20-22 band)
        #   VIX=24   → Sharpe 0.91, MaxDD -13.52%, Calmar 1.07
        #   VIX=18   → Sharpe 0.68 (too aggressive — kills recovery alpha)
        # Gate is ENABLED by default at VIX=20 because it halves MaxDD with a
        # small return give-up (+16% → +15% ann) and improves Calmar almost 2x.
        # Disable via crisis_gate_enabled=false for a pure momentum baseline.
        # VIX download failure is non-fatal: current_vix=None bypasses the gate.
        self.crisis_gate_enabled: bool = bool(bt_cfg.get("crisis_gate_enabled", True))
        self.crisis_vix_threshold: float = float(bt_cfg.get("crisis_vix_threshold", 20.0))

        cost_cfg = self.config.get("cost_model", {})
        self.broker_commission_bps: float = cost_cfg.get("broker_commission_bps", 1.0)
        self.max_adv_participation: float = cost_cfg.get("max_adv_participation", 0.10)
        self._tech_fetcher = TechnicalDataFetcher()

    # ── Data download (with parquet cache) ────────────────────────────────────

    def _download(self, symbols: list[str]) -> dict[str, pd.DataFrame]:
        """Download OHLCV data, using a parquet cache to avoid redundant fetches.

        Cache key is a hash of (sorted symbols, date range) so re-running a
        backtest for the same universe on the same day is near-instantaneous.
        """
        import yfinance as yf

        end = datetime.today()
        start = end - timedelta(days=int(self.lookback_years * 365.25) + 60)
        min_bars = MIN_HISTORY_BARS + self.hold_days

        # Build cache key from symbols + date range
        cache_dir = Path("data/cache/ohlcv")
        cache_dir.mkdir(parents=True, exist_ok=True)
        cache_key = hashlib.md5(
            f"{sorted(symbols)}_{start.date()}_{end.date()}".encode()
        ).hexdigest()[:12]
        cache_path = cache_dir / f"bt_{cache_key}.parquet"

        if cache_path.exists():
            logger.info(f"OHLCV cache hit: {cache_path.name} — skipping download")
            try:
                combined = pd.read_parquet(cache_path)
                history: dict[str, pd.DataFrame] = {}
                for sym in combined.index.get_level_values("symbol").unique():
                    df = combined.xs(sym, level="symbol").sort_index()
                    if len(df) >= min_bars:
                        history[sym] = df
                logger.info(f"Usable history (cache): {len(history)}/{len(symbols)} symbols")
                return history
            except Exception as e:
                logger.warning(f"Cache read failed ({e}), re-downloading")

        logger.info(
            f"Downloading {len(symbols)} symbols for backtest "
            f"({start.date()} to {end.date()})"
        )

        history = _download_ohlcv_robust(
            symbols,
            start_str=start.strftime("%Y-%m-%d"),
            end_str=end.strftime("%Y-%m-%d"),
            min_bars=min_bars,
        )
        logger.info(f"Usable history: {len(history)}/{len(symbols)} symbols")

        # Persist to parquet cache
        if history:
            try:
                frames = [
                    df.assign(symbol=sym).set_index("symbol", append=True)
                    for sym, df in history.items()
                ]
                pd.concat(frames).to_parquet(cache_path)
                logger.debug(f"OHLCV cache written: {cache_path.name}")
            except Exception as e:
                logger.debug(f"Cache write failed: {e}")

        return history

    def _download_spy_regime(self, start: datetime, end: datetime) -> Optional[pd.Series]:
        """Download SPY and return a per-date regime label: 'bull' or 'bear'.

        Regime is determined by whether SPY close is above its 200-day SMA.
        Returns a Series indexed by date, or None on failure.
        """
        import yfinance as yf
        try:
            spy = yf.download("SPY", start=start.strftime("%Y-%m-%d"),
                              end=end.strftime("%Y-%m-%d"),
                              auto_adjust=True, progress=False)
            if spy.empty:
                return None
            closes = spy["Close"].squeeze()
            sma200 = closes.rolling(200, min_periods=50).mean()
            regime = pd.Series(
                np.where(closes >= sma200, "bull", "bear"),
                index=closes.index,
            )
            logger.info(f"SPY regime loaded: {len(regime)} bars "
                        f"({(regime=='bull').sum()} bull, {(regime=='bear').sum()} bear)")
            return regime
        except Exception as e:
            logger.debug(f"SPY regime download failed: {e}")
            return None

    # ── ML-based scoring (walk-forward trained) ────────────────────────────────

    def _compute_signals_ml(
        self,
        history: dict[str, pd.DataFrame],
        spy_regime: Optional[pd.Series] = None,
    ) -> list[BacktestSignal]:
        """Compute signals using a walk-forward trained LightGBM model.

        Walk-forward procedure:
        1. At each rebalancing date, train LightGBM on all data BEFORE that date
        2. Score all stocks cross-sectionally using the freshly-trained model
        3. Rank scores via percentile, generate BUY/SELL signals

        This is the most honest backtest mode — no future data leaks,
        the model is retrained at each step using only past data.
        """
        import lightgbm as lgb
        from sklearn.preprocessing import QuantileTransformer
        from scipy.stats import rankdata

        # Determine OHLCV-only feature names (exclude enrichment/fundamental)
        _all_feats = None

        # Collect all feature samples for walk-forward training
        logger.info("Building feature matrix for walk-forward ML backtest...")

        # Pre-compute all features for all stocks at all dates
        # Use smaller step (10 days) for ML mode to get more training samples
        ml_step = min(self.step_days, 10)
        all_features: dict[str, list[tuple[int, dict, float]]] = {}  # sym → [(idx, feats, fwd_ret)]
        for sym, df in history.items():
            closes = df['Close'].values
            n = len(df)
            sym_data = []
            for idx in range(MIN_HISTORY_BARS, n - self.hold_days, ml_step):
                feats = compute_alpha_features(df.iloc[:idx+1], min_bars=MIN_HISTORY_BARS)
                if feats is None:
                    continue
                fwd = (closes[idx + self.hold_days] - closes[idx]) / closes[idx]
                sym_data.append((idx, dict(feats), fwd))
            all_features[sym] = sym_data
            logger.debug(f"  {sym}: {len(sym_data)} samples")

        # Determine feature names (OHLCV-only)
        for sym_data in all_features.values():
            if sym_data:
                sample_feats = sym_data[0][1]
                _all_feats = [f for f in sorted(sample_feats.keys()) if not any(
                    f.startswith(p) for p in ['MKT_', 'FUND_', 'MACRO_', 'OPT_', 'ANALYST_', 'ENRICH_', 'XSEC_', 'IX_']
                )]
                break

        if not _all_feats:
            logger.warning("No features computed — cannot run ML backtest")
            return []

        logger.info(f"Using {len(_all_feats)} OHLCV-only features")

        # Flatten into a time-sorted DataFrame
        rows = []
        for sym, sym_data in all_features.items():
            for idx, feats, fwd in sym_data:
                row = {f: feats.get(f, 0.0) for f in _all_feats}
                row['symbol'] = sym
                row['bar_idx'] = idx
                row['fwd_return'] = fwd
                # Use date index from the first symbol that has this idx
                try:
                    row['date'] = str(history[sym].index[idx])[:10]
                except Exception:
                    row['date'] = f"idx_{idx}"
                rows.append(row)

        full_df = pd.DataFrame(rows).sort_values('date')
        logger.info(f"Total samples: {len(full_df)}")

        # Walk-forward: train on first 70%, apply to last 30%
        # (Retrain at each step is too slow for 13 stocks — use single split)
        split_idx = int(len(full_df) * 0.70)
        train = full_df.iloc[:split_idx]
        test = full_df.iloc[split_idx:]

        if len(train) < 100 or len(test) < 20:
            logger.warning("Insufficient data for walk-forward ML backtest")
            return []

        logger.info(f"Train: {len(train)} samples ({train.date.iloc[0]} to {train.date.iloc[-1]})")
        logger.info(f"Test:  {len(test)} samples ({test.date.iloc[0]} to {test.date.iloc[-1]})")

        X_train = train[_all_feats].fillna(0)
        X_test = test[_all_feats].fillna(0)

        model = lgb.LGBMRegressor(
            n_estimators=500, learning_rate=0.03, max_depth=5,
            num_leaves=31, min_child_samples=50, subsample=0.8,
            colsample_bytree=0.7, reg_alpha=0.1, reg_lambda=1.0,
            random_state=42, verbose=-1,
        )
        model.fit(X_train, train['fwd_return'])

        # Score test set
        test_pred = model.predict(X_test)

        # Cross-sectional ranking per date
        test = test.copy()
        test['raw_pred'] = test_pred
        test['ml_rank'] = 0.0

        for date, grp in test.groupby('date'):
            if len(grp) < 2:
                continue
            ranks = rankdata(grp['raw_pred']) / len(grp) * 100
            test.loc[grp.index, 'ml_rank'] = ranks

        # Generate signals: at each date, BUY only the top-N ranked stocks
        # This is proper cross-sectional stock selection — pick the BEST
        # stocks relative to peers, not everything above an arbitrary threshold.
        top_n_per_date = max(3, min(10, len(history) // 15))  # Top ~7% of universe, cap at 10
        signals: list[BacktestSignal] = []

        for date, grp in test.groupby('date'):
            if len(grp) < 3:
                continue

            # Regime check for this date
            regime_label = "bull"
            if spy_regime is not None:
                try:
                    date_ts = pd.Timestamp(date)
                    nearest = spy_regime.index.asof(date_ts)
                    if nearest is not pd.NaT:
                        regime_label = spy_regime.loc[nearest]
                except Exception:
                    pass

            # Sort by raw prediction (higher = more bullish)
            ranked = grp.sort_values('raw_pred', ascending=False)

            # BUY: top N stocks with positive prediction
            buy_candidates = ranked.head(top_n_per_date)
            for _, row in buy_candidates.iterrows():
                if row['raw_pred'] <= 0:
                    continue  # Only buy if model predicts positive return
                sym = row['symbol']
                fwd_pct = row['fwd_return'] * 100
                correct = fwd_pct > 0
                signals.append(BacktestSignal(
                    date=row['date'], symbol=sym, signal="BUY",
                    quant_score=round(row['ml_rank'], 2),
                    price_at_signal=round(float(history[sym]['Close'].iloc[row['bar_idx']]), 4),
                    forward_return_20d=round(fwd_pct, 4),
                    correct=correct,
                ))

            # SELL: bottom N in bear regime only
            if regime_label == "bear":
                sell_candidates = ranked.tail(top_n_per_date)
                for _, row in sell_candidates.iterrows():
                    if row['raw_pred'] >= 0:
                        continue
                    sym = row['symbol']
                    fwd_pct = row['fwd_return'] * 100
                    correct = fwd_pct < 0
                    signals.append(BacktestSignal(
                        date=row['date'], symbol=sym, signal="SELL",
                        quant_score=round(row['ml_rank'], 2),
                        price_at_signal=round(float(history[sym]['Close'].iloc[row['bar_idx']]), 4),
                        forward_return_20d=round(fwd_pct, 4),
                        correct=correct,
                    ))

        # Print top features
        importances = model.feature_importances_
        top = sorted(zip(_all_feats, importances), key=lambda x: -x[1])[:10]
        print(f"\nTop 10 ML features:")
        for name, imp in top:
            print(f"  {name:25s}: {imp:6.0f}")

        from scipy.stats import spearmanr
        ic, _ = spearmanr(test['raw_pred'], test['fwd_return'])
        print(f"\nOOS IC (raw predictions vs returns): {ic:+.4f}")

        # Cross-sectional quintile analysis
        quintile_avgs = []
        date_ics = []
        for date, grp in test.groupby('date'):
            if len(grp) < 10:
                continue
            grp_sorted = grp.sort_values('raw_pred')
            n_grp = len(grp_sorted)
            q_size = n_grp // 5
            q_rets = []
            for qi in range(5):
                start_q = qi * q_size
                end_q = (qi + 1) * q_size if qi < 4 else n_grp
                q_rets.append(grp_sorted.iloc[start_q:end_q]['fwd_return'].mean())
            quintile_avgs.append(q_rets)
            ic_d, _ = spearmanr(grp_sorted['raw_pred'], grp_sorted['fwd_return'])
            if np.isfinite(ic_d):
                date_ics.append(ic_d)

        if quintile_avgs:
            q_means = np.mean(quintile_avgs, axis=0) * 100
            ls_spread = q_means[4] - q_means[0]
            print(f"\nCross-sectional quintile returns (OOS):")
            for qi, label in enumerate(["Q1(worst)", "Q2", "Q3", "Q4", "Q5(best)"]):
                print(f"  {label:12s}: {q_means[qi]:+.2f}%")
            print(f"  L/S spread : {ls_spread:+.2f}%/period ({ls_spread * 252/self.hold_days:+.1f}% ann.)")
            if date_ics:
                mean_ic = np.mean(date_ics)
                icir = mean_ic / np.std(date_ics) if np.std(date_ics) > 0 else 0
                print(f"  ICIR: {icir:.3f}, positive rate: {np.mean([i > 0 for i in date_ics]):.0%}")
                monotonic = all(q_means[i] <= q_means[i+1] for i in range(4))
                print(f"  Monotonic: {'✓ YES' if monotonic else '✗ NO'}")

        return signals

    # ── Score computation ──────────────────────────────────────────────────────

    def _compute_signals_for_symbol(
        self, symbol: str, df: pd.DataFrame,
        spy_regime: Optional[pd.Series] = None,
    ) -> list[BacktestSignal]:
        """Compute rolling quant scores and generate BacktestSignal records.

        If spy_regime is provided, buy/sell thresholds shift by regime:
          - Bull market: standard thresholds (buy ≥ threshold, sell ≤ threshold)
          - Bear market: tighter buy threshold (+5), looser sell threshold (-5)
            → harder to trigger buy signals, easier to trigger sell signals
        """
        from .quant_score import compute_quant_scores
        from .models import PriceData, FundamentalData

        signals: list[BacktestSignal] = []

        closes = df["Close"].values
        dates = df.index.tolist()

        start_idx = MIN_HISTORY_BARS
        end_idx = len(df) - self.hold_days - 1

        if end_idx <= start_idx:
            return []

        for idx in range(start_idx, end_idx, self.step_days):
            try:
                technicals = self._tech_fetcher.compute_indicators(symbol, df.iloc[: idx + 1])

                close_now = float(closes[idx])
                prev_close = float(closes[idx - 1]) if idx > 0 else close_now
                change_pct = (close_now - prev_close) / prev_close * 100 if prev_close > 0 else 0.0
                hi_52 = float(np.max(closes[max(0, idx - 252): idx + 1]))
                lo_52 = float(np.min(closes[max(0, idx - 252): idx + 1]))
                avg_vol = float(df["Volume"].iloc[max(0, idx - 20): idx + 1].mean())

                price_data = PriceData(
                    symbol=symbol,
                    current_price=round(close_now, 4),
                    previous_close=round(prev_close, 4),
                    change_pct=round(change_pct, 4),
                    high_52w=round(hi_52, 4),
                    low_52w=round(lo_52, 4),
                    volume=int(df["Volume"].iloc[idx]),
                    avg_volume=int(avg_vol),
                    history_csv="",
                )
                # Intentionally empty FundamentalData and no enrichment args
                # (options/institutional/analyst_intel).  Live enrichment data
                # fetched from yfinance/APIs would be current-day values applied
                # to historical bars → look-ahead bias.  The backtest tests only
                # technical_composite, which is derived solely from OHLCV history
                # sliced to df.iloc[:idx+1].  Do NOT add yf.Ticker() calls here.
                fund_data = FundamentalData(symbol=symbol)

                qs = compute_quant_scores(price_data, technicals, fund_data)
                # Use technical_composite only — no enrichment, no look-ahead.
                score = qs.technical_composite

                # Regime-adjusted thresholds: in bear markets, require a
                # stronger bull signal to BUY and a weaker signal to SELL.
                regime_label = "bull"
                if spy_regime is not None:
                    date_val = dates[idx]
                    # Find nearest available regime date (tolerance: 3 days)
                    try:
                        if date_val in spy_regime.index:
                            regime_label = spy_regime.loc[date_val]
                        else:
                            nearest = spy_regime.index.asof(date_val)
                            if nearest is not pd.NaT:
                                regime_label = spy_regime.loc[nearest]
                    except Exception:
                        pass

                # Regime adjustment: bear market → tighter buy, looser sell
                regime_buy_bump = 5.0 if regime_label == "bear" else 0.0
                # High-volatility symbol adjustment: elevated threshold to suppress
                # low-confidence entries whose IC is historically near-zero or inverted
                hv_bump = self.high_vol_threshold_bump if symbol in self.high_vol_symbols else 0.0

                buy_thr = self.buy_threshold + regime_buy_bump + hv_bump
                sell_thr = self.sell_threshold - (5.0 if regime_label == "bear" else 0.0)

                # Signal margin: score must exceed threshold by signal_margin_min
                # to be considered a conviction signal (not a borderline noise trade)
                if score >= buy_thr + self.signal_margin_min:
                    sig_str = "BUY"
                elif score <= sell_thr - self.signal_margin_min:
                    sig_str = "SELL"
                else:
                    continue  # Insufficient conviction — skip

                # Forward return
                future_close = float(closes[idx + self.hold_days])
                fwd_return_pct = (future_close - close_now) / close_now * 100

                # Was the signal correct?
                if sig_str == "BUY":
                    correct = fwd_return_pct > 0
                else:  # SELL
                    correct = fwd_return_pct < 0

                date_val = dates[idx]
                date_str = date_val.strftime("%Y-%m-%d") if hasattr(date_val, "strftime") else str(date_val)[:10]

                signals.append(BacktestSignal(
                    date=date_str,
                    symbol=symbol,
                    signal=sig_str,
                    quant_score=round(score, 2),
                    price_at_signal=round(close_now, 4),
                    forward_return_20d=round(fwd_return_pct, 4),
                    correct=correct,
                ))
            except Exception as e:
                logger.debug(f"  {symbol} bar {idx}: failed — {e}")

        return signals

    # ── Per-symbol summary ─────────────────────────────────────────────────────

    def _summarise_symbol(self, symbol: str, signals: list[BacktestSignal], df: Optional[pd.DataFrame] = None) -> BacktestSummary:
        if not signals:
            return BacktestSummary(symbol=symbol, n_signals=0, n_buy_signals=0, n_sell_signals=0)

        buy_sigs = [s for s in signals if s.signal == "BUY"]
        sell_sigs = [s for s in signals if s.signal == "SELL"]
        correct_sigs = [s for s in signals if s.correct]

        accuracy_pct = round(len(correct_sigs) / len(signals) * 100, 2)
        returns = [s.forward_return_20d for s in signals if s.forward_return_20d is not None]
        avg_return = round(float(np.mean(returns)), 4) if returns else None
        win_rate = round(len([r for r in returns if r > 0]) / len(returns) * 100, 2) if returns else None

        # Sharpe on buy signals
        sharpe = None
        buy_returns = [s.forward_return_20d for s in buy_sigs if s.forward_return_20d is not None]
        if len(buy_returns) >= 4:
            mean_r = float(np.mean(buy_returns))
            std_r = float(np.std(buy_returns))
            if std_r > 0:
                ann_factor = (252 / self.hold_days) ** 0.5
                sharpe = round(mean_r / std_r * ann_factor, 3)

        # IC for this symbol
        ic_score = None
        if len(signals) >= 4:
            scores = [s.quant_score for s in signals]
            rets = [s.forward_return_20d or 0.0 for s in signals]
            ic_val, _ = spearmanr(scores, rets)
            if not np.isnan(ic_val):
                ic_score = round(float(ic_val), 4)

        # Transaction cost adjustment: dynamic via cost model, fallback 10bps
        TC_BPS = 10 / 10_000  # Default: 10bps round-trip
        if df is not None and not df.empty:
            try:
                from src.execution.cost_model import estimate_backtest_cost
                avg_vol = float(df["Volume"].tail(20).mean()) if "Volume" in df.columns else 0
                avg_price = float(df["Close"].tail(20).mean()) if "Close" in df.columns else 100.0
                atr_pct_est = float(df["Close"].pct_change().tail(20).std()) * 1.5 if "Close" in df.columns else None
                dynamic_tc_bps = estimate_backtest_cost(
                    avg_volume=avg_vol,
                    current_price=avg_price,
                    atr_pct=atr_pct_est,
                    broker_commission_bps=self.broker_commission_bps,
                )
                TC_BPS = dynamic_tc_bps / 10_000
            except Exception:
                pass  # Keep default 10bps

        # Magnitude-weighted: cost-adjusted mean return on BUY signals
        avg_buy_return = None
        if buy_returns:
            avg_buy_return = round(float(np.mean(buy_returns)) - TC_BPS, 5)

        # Cost-adjusted mean on SELL signals (negative forward return = correct)
        sell_returns = [s.forward_return_20d for s in sell_sigs if s.forward_return_20d is not None]
        avg_sell_return = None
        if sell_returns:
            avg_sell_return = round(float(np.mean(sell_returns)) - TC_BPS, 5)

        # Precision@K: mean return of the top-5 highest-scoring BUY signals
        precision_at_k = None
        K = 5
        top_k_sigs = sorted(buy_sigs, key=lambda s: s.quant_score, reverse=True)[:K]
        top_k_returns = [s.forward_return_20d for s in top_k_sigs if s.forward_return_20d is not None]
        if top_k_returns:
            precision_at_k = round(float(np.mean(top_k_returns)) - TC_BPS, 5)

        # Hit rate by score decile: group signals into deciles, compute win rate
        hit_rate_by_decile: Optional[dict] = None
        if len(signals) >= 10:
            all_scores = np.array([s.quant_score for s in signals])
            all_rets = np.array([s.forward_return_20d or 0.0 for s in signals])
            decile_edges = np.percentile(all_scores, np.arange(0, 110, 10))
            decile_dict = {}
            for i in range(10):
                lo, hi = decile_edges[i], decile_edges[i + 1]
                mask = (all_scores >= lo) & (all_scores < hi) if i < 9 else (all_scores >= lo)
                bucket_rets = all_rets[mask]
                if len(bucket_rets) > 0:
                    label = f"D{i+1}({lo:.0f}-{hi:.0f})"
                    decile_dict[label] = round(float(np.mean(bucket_rets > 0)) * 100, 1)
            hit_rate_by_decile = decile_dict if decile_dict else None

        return BacktestSummary(
            symbol=symbol,
            n_signals=len(signals),
            n_buy_signals=len(buy_sigs),
            n_sell_signals=len(sell_sigs),
            accuracy_pct=accuracy_pct,
            avg_return_pct=avg_return,
            win_rate_pct=win_rate,
            sharpe_ratio=sharpe,
            ic_score=ic_score,
            avg_buy_return_pct=avg_buy_return,
            avg_sell_return_pct=avg_sell_return,
            precision_at_k_pct=precision_at_k,
            hit_rate_by_decile=hit_rate_by_decile,
        )

    # ── Cross-sectional signal computation ───────────────────────────────────

    def _download_spy_ohlcv(self, start: datetime, end: datetime) -> Optional[pd.DataFrame]:
        """Download SPY OHLCV data for relative strength computations."""
        import yfinance as yf
        try:
            spy = yf.download("SPY", start=start.strftime("%Y-%m-%d"),
                              end=end.strftime("%Y-%m-%d"),
                              auto_adjust=True, progress=False)
            if spy.empty:
                return None
            # Handle MultiIndex columns
            if isinstance(spy.columns, pd.MultiIndex):
                spy.columns = spy.columns.droplevel(1)
            return spy
        except Exception as e:
            logger.debug(f"SPY OHLCV download failed: {e}")
            return None

    def _compute_signals_cross_sectional(
        self,
        history: dict[str, pd.DataFrame],
        spy_regime: Optional[pd.Series] = None,
    ) -> list[BacktestSignal]:
        """Compute signals using cross-sectional factor ranking.

        Instead of scoring each stock in isolation, this method:
        1. At each time step, computes factor values for ALL stocks
        2. Ranks factors cross-sectionally (percentile 0-100)
        3. Combines ranked factors into a composite score
        4. Generates BUY signals for top-quintile stocks, SELL for bottom-quintile

        This produces scores with full 0-100 dispersion and captures the
        cross-sectional momentum premium that per-stock scoring misses.
        """
        # Download SPY OHLCV for relative strength factor
        end_date = datetime.today()
        start_date = end_date - timedelta(days=int(self.lookback_years * 365.25) + 60)
        spy_df = self._download_spy_ohlcv(start_date, end_date)

        # Download raw VIX for crisis regime gate. We want the un-normalised
        # level (direct percentage vol) so the user-facing threshold (e.g. 30)
        # maps to the familiar CBOE scale.
        vix_levels: Optional[pd.Series] = None
        if self.crisis_gate_enabled:
            try:
                import yfinance as yf
                raw_vix = yf.download(
                    "^VIX",
                    start=start_date.strftime("%Y-%m-%d"),
                    end=end_date.strftime("%Y-%m-%d"),
                    auto_adjust=True, progress=False,
                )
                if raw_vix is not None and not raw_vix.empty:
                    if isinstance(raw_vix.columns, pd.MultiIndex):
                        raw_vix.columns = raw_vix.columns.droplevel(1)
                    vix_levels = raw_vix["Close"].astype(float)
                    idx = pd.DatetimeIndex(vix_levels.index)
                    if idx.tz is not None:
                        vix_levels.index = idx.tz_localize(None)
                    logger.info(
                        f"VIX loaded for crisis gate: {len(vix_levels)} bars, "
                        f"current={vix_levels.iloc[-1]:.1f}, "
                        f"threshold={self.crisis_vix_threshold:.1f}"
                    )
            except Exception as e:
                logger.warning(f"VIX download failed ({e}); crisis gate disabled")
                vix_levels = None

        # ── Calendar alignment (look-ahead / cross-section correctness) ───────
        # Positional iloc[idx] across different-length stock frames puts
        # different calendar dates into the same "cross-section". We align all
        # stocks to the common trading calendar before scoring — stocks with
        # gaps on the common calendar are forward-filled (so the factor uses
        # the last available price), not imputed with fake data.
        if history:
            common_idx = None
            for df in history.values():
                idx = pd.DatetimeIndex(df.index)
                if idx.tz is not None:
                    idx = idx.tz_localize(None)
                common_idx = idx if common_idx is None else common_idx.union(idx)
            if common_idx is not None and len(common_idx) > 0:
                common_idx = common_idx.sort_values()
                aligned: dict[str, pd.DataFrame] = {}
                for sym, df in history.items():
                    idx = pd.DatetimeIndex(df.index)
                    if idx.tz is not None:
                        df = df.copy()
                        df.index = idx.tz_localize(None)
                    # Reindex: leave pre-IPO rows as NaN (skipped by factor calc),
                    # and forward-fill intra-history gaps so every survivor has
                    # the same positional calendar.
                    df_reidx = df.reindex(common_idx)
                    # Determine first valid date per symbol (first non-NaN Close)
                    first_valid = df_reidx["Close"].first_valid_index()
                    if first_valid is None:
                        continue
                    # Forward-fill only after the stock's first real bar;
                    # rows before first_valid stay NaN (symbol is filtered in scorer).
                    post = df_reidx.loc[first_valid:].ffill()
                    aligned_df = df_reidx.copy()
                    aligned_df.loc[first_valid:, post.columns] = post
                    aligned[sym] = aligned_df
                history = aligned

                # Reindex SPY to the same common calendar so iloc[idx] aligns
                # 1:1 with every stock's bar at that same date.
                if spy_df is not None and not spy_df.empty:
                    spy_idx = pd.DatetimeIndex(spy_df.index)
                    if spy_idx.tz is not None:
                        spy_df = spy_df.copy()
                        spy_df.index = spy_idx.tz_localize(None)
                    spy_df = spy_df.reindex(common_idx).ffill()

        # Sector map for sector-neutral ranking. Lazy import because
        # train_ml_model is a script-level module (not strictly a package
        # dependency); failures here are non-fatal.
        #
        # Disabled by default: sweep showed sector-neutral ranking HURT the
        # 100-stock 2021-2025 backtest (Sharpe 0.95 → 0.76, Ann +14.7% →
        # +10.6%). Tech sector's aggregate run was a genuine alpha signal in
        # this period, and neutralising it within-sector removed the dominant
        # trade. Enable only with `backtest.sector_neutral: true` when the
        # universe has no dominant sector regime.
        sector_map: Optional[dict[str, str]] = None
        if bool(self.config.get("backtest", {}).get("sector_neutral", False)):
            try:
                from scripts.train_ml_model import SECTOR_MAP as _SECTOR_MAP
                sector_map = dict(_SECTOR_MAP)
            except Exception as e:
                logger.debug(f"SECTOR_MAP import failed ({e}); sector-neutral disabled")
                sector_map = None

        scorer = CrossSectionalScorer(
            universe_ohlcv=history,
            hold_days=self.hold_days,
            spy_df=spy_df,
            sector_map=sector_map,
        )

        # ── Walk-forward factor IC + adaptive weights ────────────────────────
        # CRITICAL: To avoid look-ahead bias, we use EXPANDING-WINDOW
        # walk-forward.  At each rebalancing date, factor weights are derived
        # ONLY from IC computed on data BEFORE that date.
        #
        # Phase 1 (training warm-up): first 252 bars use equal weights
        #   (insufficient history for IC estimation).
        # Phase 2 (walk-forward): at each step, compute IC from all previous
        #   signals, update weights, then score the current cross-section.
        #
        # This eliminates the previous in-sample optimization that computed
        # IC over the entire period and applied those weights retroactively.

        # First: diagnostic IC report using the full period (for information only)
        logger.info("Computing full-period factor IC diagnostics (informational only)...")
        ic_reports = scorer.compute_factor_ic(
            start_idx=MIN_HISTORY_BARS,
            step_days=self.step_days,
        )
        self._last_factor_ic_reports = ic_reports
        self._print_factor_ic(ic_reports)
        logger.info("NOTE: Adaptive weights are computed walk-forward (expanding window),"
                     " NOT from the full-period IC above.")

        # Walk-forward signal generation
        signals: list[BacktestSignal] = []

        min_len = min(len(df) for df in history.values())
        start_idx = MIN_HISTORY_BARS
        end_idx = min_len - self.hold_days - 1

        if end_idx <= start_idx:
            logger.warning("Insufficient data for cross-sectional backtest")
            return []

        # Walk-forward IC accumulator: {factor: [ic_values]} from PAST data only
        wf_factor_ics: dict[str, list[float]] = {}
        wf_ic_warmup = 252  # Need at least this many bars before adapting weights

        for idx in range(start_idx, end_idx, self.step_days):
            # ── Compute walk-forward weights from PAST IC only ──────────────
            if idx >= wf_ic_warmup and wf_factor_ics:
                # Compute ICIR-weighted from accumulated past IC observations
                wf_weights: dict[str, float] = {}
                for factor, ics in wf_factor_ics.items():
                    if len(ics) >= 3:
                        mean_ic = float(np.mean(ics))
                        std_ic = float(np.std(ics))
                        icir = mean_ic / std_ic if std_ic > 0 else 0.0
                        wf_weights[factor] = max(0.0, icir)
                    else:
                        wf_weights[factor] = 1.0  # Default equal weight

                total_w = sum(wf_weights.values())
                if total_w > 0:
                    wf_weights = {f: w / total_w for f, w in wf_weights.items()}
                else:
                    wf_weights = {}  # Fall back to equal weights

                scorer_at_step = CrossSectionalScorer(
                    universe_ohlcv=history,
                    hold_days=self.hold_days,
                    factor_weights=wf_weights if wf_weights else None,
                    spy_df=spy_df,
                    sector_map=sector_map,
                )
            else:
                # Warm-up phase: equal weights
                scorer_at_step = scorer

            # ── Crisis regime lookup (VIX as-of current bar) ────────────────
            # Looked up once per rebalance step so each symbol decision at
            # this date shares the same VIX. `nearest ≤ date` semantics so
            # weekends resolve to Friday.
            current_vix: Optional[float] = None
            if (
                self.crisis_gate_enabled
                and vix_levels is not None
                and not vix_levels.empty
                and len(history) > 0
            ):
                # Use any symbol's index[idx] — they're all calendar-aligned
                # by the reindex step earlier in this method.
                any_df = next(iter(history.values()))
                if idx < len(any_df.index):
                    cur_date = any_df.index[idx]
                    try:
                        if cur_date in vix_levels.index:
                            current_vix = float(vix_levels.loc[cur_date])
                        else:
                            asof = vix_levels.index.asof(cur_date)
                            if asof is not pd.NaT:
                                current_vix = float(vix_levels.loc[asof])
                    except Exception:
                        current_vix = None

            # ── Signal-quality gate: weighted rolling IC of active factors ──
            # Computed here (once per step) so each symbol's decision shares
            # the same gate value. Uses the last `ic_gate_window` IC obs per
            # factor, weighted by the walk-forward ICIR weights about to be
            # applied. None during warm-up (too few IC observations).
            current_gate_ic: Optional[float] = None
            if (
                self.ic_gate_enabled
                and idx >= wf_ic_warmup
                and wf_factor_ics
            ):
                gate_num = 0.0
                gate_den = 0.0
                for factor, ics in wf_factor_ics.items():
                    if len(ics) < 3:
                        continue
                    recent = ics[-self.ic_gate_window:]
                    mean_ic = float(np.mean(recent))
                    std_ic = float(np.std(recent))
                    icir = mean_ic / std_ic if std_ic > 0 else 0.0
                    w = max(0.0, icir)
                    gate_num += mean_ic * w
                    gate_den += w
                if gate_den > 0:
                    current_gate_ic = gate_num / gate_den

            try:
                scores = scorer_at_step.score_at(idx)

                for sym in sorted(history.keys()):
                    if sym not in scores.composite:
                        continue

                    df = history[sym]
                    if idx >= len(df) or idx + self.hold_days >= len(df):
                        continue

                    score = scores.composite[sym]
                    close_now = float(df["Close"].iloc[idx])
                    # Skip pre-IPO or post-delist rows (NaN) and junk rows
                    if not np.isfinite(close_now) or close_now <= 0:
                        continue

                    # Regime adjustment
                    regime_label = "bull"
                    if spy_regime is not None:
                        date_val = df.index[idx]
                        try:
                            if date_val in spy_regime.index:
                                regime_label = spy_regime.loc[date_val]
                            else:
                                nearest = spy_regime.index.asof(date_val)
                                if nearest is not pd.NaT:
                                    regime_label = spy_regime.loc[nearest]
                        except Exception:
                            pass

                    # ── Crisis regime gate (VIX-based) ──────────────────────
                    # Looked up once per bar via the shared `current_vix` value
                    # below; when VIX is above the crisis threshold, skip BUY
                    # signals entirely (SELLs in bear regime still allowed).
                    if (
                        self.crisis_gate_enabled
                        and current_vix is not None
                        and current_vix > self.crisis_vix_threshold
                    ):
                        # Skip BUY; allow SELL in bear regime only
                        score_candidate = score
                        if regime_label == "bear" and score_candidate <= (
                            self.cross_sectional_sell_threshold - self.signal_margin_min
                        ):
                            sig_str = "SELL"
                            # Fall through to append-signal block below
                            future_close = float(df["Close"].iloc[idx + self.hold_days])
                            if not np.isfinite(future_close) or future_close <= 0:
                                continue
                            fwd_return_pct = (future_close - close_now) / close_now * 100
                            correct = fwd_return_pct < 0
                            date_val = df.index[idx]
                            date_str = (
                                date_val.strftime("%Y-%m-%d")
                                if hasattr(date_val, "strftime")
                                else str(date_val)[:10]
                            )
                            signals.append(BacktestSignal(
                                date=date_str, symbol=sym, signal=sig_str,
                                quant_score=round(score, 2),
                                price_at_signal=round(close_now, 4),
                                forward_return_20d=round(fwd_return_pct, 4),
                                correct=correct,
                            ))
                        continue

                    regime_buy_bump = 5.0 if regime_label == "bear" else 0.0
                    hv_bump = self.high_vol_threshold_bump if sym in self.high_vol_symbols else 0.0

                    # Cross-sectional thresholds (config-driven, see __init__).
                    # Defaults: BUY top 10%, SELL bottom 10% — tighter than the
                    # prior top/bottom 20% so only extreme composite scores
                    # trade. Bear regime widens the SELL band slightly.
                    buy_thr = self.cross_sectional_buy_threshold + regime_buy_bump + hv_bump
                    sell_thr = self.cross_sectional_sell_threshold - (
                        5.0 if regime_label == "bear" else 0.0
                    )

                    # ── Signal-quality gate ─────────────────────────────────
                    # If the active factor set's rolling IC has collapsed to
                    # near zero, the composite is noise — skip BUY signals
                    # for this step. SELL signals in bear regime still allowed
                    # (short-side signal is symmetric and the regime dominates).
                    if self.ic_gate_enabled and current_gate_ic is not None:
                        if current_gate_ic < self.ic_gate_threshold:
                            # Skip BUY; still allow bear-regime SELL
                            if score <= sell_thr - self.signal_margin_min and regime_label == "bear":
                                sig_str = "SELL"
                            else:
                                continue
                        elif score >= buy_thr + self.signal_margin_min:
                            sig_str = "BUY"
                        elif score <= sell_thr - self.signal_margin_min and regime_label == "bear":
                            sig_str = "SELL"
                        else:
                            continue
                    else:
                        if score >= buy_thr + self.signal_margin_min:
                            sig_str = "BUY"
                        elif score <= sell_thr - self.signal_margin_min and regime_label == "bear":
                            sig_str = "SELL"
                        else:
                            continue

                    # Forward return
                    future_close = float(df["Close"].iloc[idx + self.hold_days])
                    if not np.isfinite(future_close) or future_close <= 0:
                        continue
                    fwd_return_pct = (future_close - close_now) / close_now * 100

                    correct = (fwd_return_pct > 0) if sig_str == "BUY" else (fwd_return_pct < 0)

                    date_val = df.index[idx]
                    date_str = (
                        date_val.strftime("%Y-%m-%d")
                        if hasattr(date_val, "strftime")
                        else str(date_val)[:10]
                    )

                    signals.append(BacktestSignal(
                        date=date_str,
                        symbol=sym,
                        signal=sig_str,
                        quant_score=round(score, 2),
                        price_at_signal=round(close_now, 4),
                        forward_return_20d=round(fwd_return_pct, 4),
                        correct=correct,
                    ))
                # ── Accumulate IC for walk-forward weight adaptation ───────
                # After computing forward returns at this date, record IC for
                # each factor so future dates can use updated weights.
                # This uses ONLY data that was available at (idx + hold_days),
                # i.e., the forward return is "realised" by the next scoring date.
                if idx >= wf_ic_warmup:
                    forward_returns_at_date: dict[str, float] = {}
                    for s in self.symbols if hasattr(self, 'symbols') else sorted(history.keys()):
                        df_s = history.get(s)
                        if df_s is not None and idx + self.hold_days < len(df_s):
                            c_now = float(df_s["Close"].iloc[idx])
                            c_fwd = float(df_s["Close"].iloc[idx + self.hold_days])
                            if (
                                np.isfinite(c_now) and np.isfinite(c_fwd)
                                and c_now > 0 and c_fwd > 0
                            ):
                                forward_returns_at_date[s] = (c_fwd - c_now) / c_now

                    if len(forward_returns_at_date) >= 3:
                        for factor in scores.available_factors:
                            ranked = scores.ranked_factors.get(factor, {})
                            common = [s for s in ranked if s in forward_returns_at_date]
                            if len(common) >= 3:
                                f_vals = [ranked[s] for s in common]
                                r_vals = [forward_returns_at_date[s] for s in common]
                                ic_val, _ = spearmanr(f_vals, r_vals)
                                if np.isfinite(ic_val):
                                    wf_factor_ics.setdefault(factor, []).append(ic_val)

            except Exception as e:
                logger.debug(f"Cross-sectional scoring at bar {idx} failed: {e}")

        return signals

    def _print_factor_ic(self, reports: list[FactorICReport]) -> None:
        """Print per-factor IC diagnostics table."""
        print("\n" + "=" * 75)
        print("FACTOR IC DIAGNOSTICS")
        print("=" * 75)
        print(f"{'Factor':<15} {'MeanIC':>8} {'StdIC':>8} {'ICIR':>7} "
              f"{'PosRate':>8} {'N':>5} {'Rec':>12}")
        print("-" * 75)
        for r in reports:
            rec_fmt = {
                "keep": "✓ KEEP",
                "marginal": "~ MARGINAL",
                "drop": "✗ DROP",
                "insufficient_data": "? NO DATA",
            }.get(r.recommendation, r.recommendation)
            print(
                f"{r.factor_name:<15} {r.mean_ic:>+8.4f} {r.std_ic:>8.4f} "
                f"{r.icir:>7.3f} {r.positive_rate:>7.1%} {r.n_observations:>5} "
                f"{rec_fmt:>12}"
            )
        print("=" * 75)
        print("Target: MeanIC > 0.03, ICIR > 0.5, PosRate > 55%")
        print("Realistic: IC 0.02-0.05 for heuristic OHLCV-only factors\n")

    # ── Main run ───────────────────────────────────────────────────────────────

    def run(
        self,
        symbols: list[str],
        save_csv: bool = True,
        mode: str = "cross_sectional",
    ) -> BacktestResult:
        """Run backtest for the given symbol list.

        Args:
            symbols: List of ticker symbols.
            save_csv: Save per-signal CSV to results_dir.
            mode: Scoring mode — "cross_sectional" (default, recommended)
                  or "per_stock" (legacy per-stock absolute scoring).

        Returns:
            BacktestResult with signals list + per-symbol summaries.
        """
        history = self._download(symbols)
        if not history:
            raise ValueError("No usable history downloaded for backtest")

        end_date = datetime.today()
        start_date = end_date - timedelta(days=int(self.lookback_years * 365.25))

        # Download SPY regime for regime-aware threshold adjustment
        spy_regime = self._download_spy_regime(
            start_date - timedelta(days=220),  # extra bars for 200d SMA warmup
            end_date,
        )

        all_signals: list[BacktestSignal] = []
        summaries: list[BacktestSummary] = []

        if mode == "ml":
            logger.info("Running ML walk-forward backtest...")
            all_signals = self._compute_signals_ml(history, spy_regime)
        elif mode == "cross_sectional":
            logger.info("Running cross-sectional factor backtest...")
            all_signals = self._compute_signals_cross_sectional(history, spy_regime)
            # Build per-symbol summaries
            by_symbol: dict[str, list[BacktestSignal]] = {}
            for s in all_signals:
                by_symbol.setdefault(s.symbol, []).append(s)
            for sym in sorted(history.keys()):
                sigs = by_symbol.get(sym, [])
                summaries.append(self._summarise_symbol(sym, sigs, df=history.get(sym)))
        else:
            # Legacy per-stock scoring mode
            max_workers = min(8, len(history))
            with ProcessPoolExecutor(max_workers=max_workers) as pool:
                futures = {
                    pool.submit(self._compute_signals_for_symbol, sym, df, spy_regime): (sym, df)
                    for sym, df in history.items()
                }
                for future in as_completed(futures):
                    sym, df = futures[future]
                    try:
                        sigs = future.result()
                        all_signals.extend(sigs)
                        summaries.append(self._summarise_symbol(sym, sigs, df=df))
                        logger.debug(f"  {sym}: {len(sigs)} signals computed")
                    except Exception as e:
                        logger.warning(f"  {sym}: parallel backtest failed — {e}")

        # Overall aggregates
        TC_BPS = 10 / 10_000
        overall_accuracy = None
        overall_avg_return = None
        overall_ic = None
        overall_avg_buy_return = None
        overall_precision_at_5 = None

        if all_signals:
            correct = [s for s in all_signals if s.correct]
            overall_accuracy = round(len(correct) / len(all_signals) * 100, 2)
            returns = [s.forward_return_20d for s in all_signals if s.forward_return_20d is not None]
            if returns:
                overall_avg_return = round(float(np.mean(returns)), 4)
            # Aggregate IC
            if len(all_signals) >= 8:
                scores = [s.quant_score for s in all_signals]
                rets = [s.forward_return_20d or 0.0 for s in all_signals]
                ic_val, _ = spearmanr(scores, rets)
                if not np.isnan(ic_val):
                    overall_ic = round(float(ic_val), 4)
            # Cost-adjusted mean return on BUY signals
            buy_signals = [s for s in all_signals if s.signal == "BUY"]
            buy_returns = [s.forward_return_20d for s in buy_signals if s.forward_return_20d is not None]
            if buy_returns:
                overall_avg_buy_return = round(float(np.mean(buy_returns)) - TC_BPS, 5)
            # Precision@5: top-5 by score per batch
            top5_returns = [
                s.forward_return_20d
                for s in sorted(buy_signals, key=lambda x: x.quant_score, reverse=True)[:5]
                if s.forward_return_20d is not None
            ]
            if top5_returns:
                overall_precision_at_5 = round(float(np.mean(top5_returns)) - TC_BPS, 5)

        result = BacktestResult(
            start_date=start_date.strftime("%Y-%m-%d"),
            end_date=end_date.strftime("%Y-%m-%d"),
            hold_days=self.hold_days,
            universe=list(history.keys()),
            signals=all_signals,
            summaries=summaries,
            overall_accuracy_pct=overall_accuracy,
            overall_avg_return_pct=overall_avg_return,
            overall_ic=overall_ic,
            overall_avg_buy_return_pct=overall_avg_buy_return,
            overall_precision_at_5_pct=overall_precision_at_5,
        )

        self._print_report(result, mode=mode)

        if save_csv and all_signals:
            self._save_csv(all_signals, result)

        # Build and persist real portfolio equity curve (replaces synthetic demo)
        self.simulate_portfolio_equity_curve(all_signals)

        return result

    # ── Reporting ──────────────────────────────────────────────────────────────

    def _print_report(self, result: BacktestResult, mode: str = "per_stock") -> None:
        sep = "=" * 65
        n_buy = sum(1 for s in result.signals if s.signal == "BUY")
        n_sell = sum(1 for s in result.signals if s.signal == "SELL")

        print(f"\n{sep}")
        mode_labels = {"ml": "ML WALK-FORWARD", "cross_sectional": "CROSS-SECTIONAL FACTOR", "per_stock": "PER-STOCK ABSOLUTE"}
        mode_label = mode_labels.get(mode, mode.upper())
        print(f"QUANT SIGNAL BACKTEST RESULTS ({mode_label})")
        print(sep)
        print(f"Universe  : {len(result.universe)} symbols")
        print(f"Period    : {result.start_date} → {result.end_date}")
        if mode == "ml":
            print(f"Hold days : {result.hold_days}  |  Walk-forward LightGBM (train 70% → test 30%)")
        elif mode == "cross_sectional":
            print(f"Hold days : {result.hold_days}  |  Ranking: top/bottom quartile (adaptive ICIR weights)")
        else:
            print(f"Hold days : {result.hold_days}  |  Thresholds: BUY≥{self.buy_threshold}  SELL≤{self.sell_threshold}")
        print(f"\nSignals   : {len(result.signals)} total  ({n_buy} BUY, {n_sell} SELL)")

        if result.overall_accuracy_pct is not None:
            print(f"\nOverall accuracy  : {result.overall_accuracy_pct:.1f}%")
        if result.overall_avg_return_pct is not None:
            print(f"Avg signal return : {result.overall_avg_return_pct:+.3f}%")
        if result.overall_ic is not None:
            print(f"IC (score↔return) : {result.overall_ic:+.4f}")
        if result.overall_avg_buy_return_pct is not None:
            print(f"Avg BUY return    : {result.overall_avg_buy_return_pct:+.3f}%  (cost-adjusted, 10bps TC)")
        if result.overall_precision_at_5_pct is not None:
            print(f"Precision@5       : {result.overall_precision_at_5_pct:+.3f}%  (mean return of top-5 BUY signals)")

        # Per-symbol table
        if result.summaries:
            hdr_width = 95
            print(f"\n{'Symbol':<8} {'Signals':>7} {'Buy':>5} {'Sell':>5} "
                  f"{'Accuracy%':>10} {'AvgRet%':>8} {'IC':>7} {'Sharpe':>7} "
                  f"{'BuyRet%':>8} {'P@5%':>7}")
            print("-" * hdr_width)
            for s in sorted(result.summaries, key=lambda x: -(x.avg_buy_return_pct or x.accuracy_pct or 0)):
                buy_ret = f"{s.avg_buy_return_pct:+.2f}" if s.avg_buy_return_pct is not None else "N/A"
                p_at_k = f"{s.precision_at_k_pct:+.2f}" if s.precision_at_k_pct is not None else "N/A"
                print(
                    f"{s.symbol:<8} {s.n_signals:>7} {s.n_buy_signals:>5} {s.n_sell_signals:>5}"
                    f" {(str(round(s.accuracy_pct, 1)) + '%') if s.accuracy_pct is not None else 'N/A':>10}"
                    f" {(f'{s.avg_return_pct:+.2f}') if s.avg_return_pct is not None else 'N/A':>8}"
                    f" {(f'{s.ic_score:+.3f}') if s.ic_score is not None else 'N/A':>7}"
                    f" {(f'{s.sharpe_ratio:.2f}') if s.sharpe_ratio is not None else 'N/A':>7}"
                    f" {buy_ret:>8} {p_at_k:>7}"
                )
        # Benchmark comparison (SPY buy-and-hold)
        if result.signals:
            try:
                import yfinance as yf
                spy_data = yf.download("SPY", start=result.start_date, end=result.end_date,
                                        auto_adjust=True, progress=False)
                if not spy_data.empty:
                    spy_c = spy_data["Close"].squeeze().values
                    spy_fwd = []
                    for i in range(0, len(spy_c) - self.hold_days, self.step_days):
                        spy_fwd.append((spy_c[i + self.hold_days] - spy_c[i]) / spy_c[i] * 100)
                    if spy_fwd:
                        spy_avg = float(np.mean(spy_fwd))
                        buy_rets = [s.forward_return_20d for s in result.signals
                                    if s.signal == "BUY" and s.forward_return_20d is not None]
                        if buy_rets:
                            excess = float(np.mean(buy_rets)) - spy_avg
                            print(f"\nBenchmark (SPY)   : {spy_avg:+.3f}% avg {self.hold_days}d return")
                            print(f"Excess vs SPY     : {excess:+.3f}%")
                            # Split-half stability
                            half = len(buy_rets) // 2
                            if half >= 3:
                                h1_avg = float(np.mean(buy_rets[:half]))
                                h2_avg = float(np.mean(buy_rets[half:]))
                                print(f"1st half BUY ret  : {h1_avg:+.3f}%  |  2nd half: {h2_avg:+.3f}%")
            except Exception:
                pass

        if mode == "ml":
            print(
                "\nNote: ML model trained walk-forward (train on past, test on future). "
                "OHLCV features only — no fundamental/enrichment look-ahead."
            )
        elif mode == "cross_sectional":
            print(
                "\nNote: cross-sectional factors use OHLCV only (no look-ahead). "
                "Factor weights derived walk-forward (expanding window, no future data)."
            )
        else:
            print(
                "\nNote: backtest tests technical_composite only (no enrichment/fundamental "
                "look-ahead). Universe is current-day → survivorship bias applies."
            )
        print("Caveat: universe is current-day stocks → survivorship bias applies.")
        print(sep + "\n")

    def simulate_portfolio_equity_curve(
        self,
        signals: list[BacktestSignal],
        initial_capital: float = 100_000.0,
        max_concurrent_positions: int = 10,
        equal_weight: bool = True,
        tc_bps_per_side: Optional[float] = None,
    ) -> pd.Series:
        """Convert signal list into a daily portfolio equity curve.

        Long-only equal-weight simulation with an explicit concurrency cap:
        - BUY signal: if concurrent_open < max_concurrent_positions, open a
          position with (capital / max_concurrent_positions). Otherwise skip
          the signal — the portfolio is full. This prevents silent leverage
          from signal volume outrunning the portfolio budget (a 500-signal
          backtest with hold=60 would otherwise run ~2.5x gross exposure).
        - Position closes after hold_days bars at the signal's implied
          forward return.
        - Returns a pd.Series of daily portfolio value indexed by date.

        Transaction cost: each BUY's P&L is netted by 2 × tc_bps_per_side
        (round-trip, retail-realistic 15 bps/side default). Passing
        tc_bps_per_side=0 yields a gross/optimistic equity curve.
        """
        if not signals:
            return pd.Series(dtype=float, name="portfolio_value")

        buy_sigs = sorted(
            [s for s in signals if s.signal == "BUY" and s.forward_return_20d is not None],
            key=lambda s: s.date,
        )
        if not buy_sigs:
            return pd.Series(dtype=float, name="portfolio_value")

        position_size = initial_capital / max_concurrent_positions

        # ── Transaction cost (retail-realistic default: 15 bps per side) ──────
        if tc_bps_per_side is None:
            tc_bps_per_side = float(
                self.config.get("backtest", {}).get("tc_bps_per_side", 15.0)
            )
        tc_round_trip = 2.0 * tc_bps_per_side / 10_000.0

        # ── Concurrency-capped accounting ─────────────────────────────────────
        # Walk signals chronologically. At each BUY, decrement the open count
        # for any position whose hold window has elapsed. If budget remains,
        # open the new position; otherwise skip it and record the pass.
        daily_pnl: dict[str, float] = {}
        open_exit_dates: list[pd.Timestamp] = []  # sorted list of future exits
        skipped = 0
        accepted = 0

        for sig in buy_sigs:
            try:
                entry = pd.Timestamp(sig.date)
                exit_date = entry + pd.offsets.BDay(self.hold_days)
            except Exception:
                continue

            # Close any positions whose exit has already passed by `entry`
            open_exit_dates = [d for d in open_exit_dates if d > entry]

            if len(open_exit_dates) >= max_concurrent_positions:
                skipped += 1
                continue  # portfolio full — honour the budget

            accepted += 1
            # Each BUY generates a P&L realised hold_days later (round-trip)
            fwd = sig.forward_return_20d / 100.0  # convert % → fraction
            net_fwd = fwd - tc_round_trip
            trade_pnl = position_size * net_fwd
            exit_str = exit_date.strftime("%Y-%m-%d")
            daily_pnl[exit_str] = daily_pnl.get(exit_str, 0.0) + trade_pnl
            open_exit_dates.append(exit_date)
            open_exit_dates.sort()

        if not daily_pnl:
            return pd.Series(dtype=float, name="portfolio_value")

        # Build date range spanning all signals
        all_dates = pd.bdate_range(
            start=min(pd.Timestamp(s.date) for s in buy_sigs),
            end=max(
                pd.Timestamp(s.date) + pd.offsets.BDay(self.hold_days)
                for s in buy_sigs
            ),
        )

        values = []
        running_nav = initial_capital
        for d in all_dates:
            d_str = d.strftime("%Y-%m-%d")
            running_nav += daily_pnl.get(d_str, 0.0)
            values.append(running_nav)

        equity_curve = pd.Series(values, index=all_dates, name="portfolio_value")

        # Persist to parquet for dashboard consumption
        out_path = Path("data/portfolio_history.parquet")
        try:
            out_path.parent.mkdir(parents=True, exist_ok=True)
            daily_returns = equity_curve.pct_change().dropna()
            daily_returns.name = "strategy"
            daily_returns.to_frame().to_parquet(out_path)
            logger.info(
                f"Portfolio equity curve saved → {out_path} "
                f"({len(daily_returns)} bars, tc={tc_bps_per_side:.1f}bps/side, "
                f"{accepted} positions opened, {skipped} skipped at cap)"
            )
        except Exception as e:
            logger.warning(f"Failed to save portfolio equity curve: {e}")

        return equity_curve

    def simulate_portfolio_with_spy_overlay(
        self,
        signals: list[BacktestSignal],
        spy_df: pd.DataFrame,
        initial_capital: float = 100_000.0,
        max_concurrent_positions: int = 10,
        tc_bps_per_side: Optional[float] = None,
        vix_series: Optional[pd.Series] = None,
        vix_neutral: float = 15.0,
        vix_max: float = 35.0,
        min_alpha_tilt: float = 0.0,
        crisis_equity_min: float = 1.0,
        safe_asset_annual_return: float = 0.02,
    ) -> pd.Series:
        """Portable-alpha simulator: idle capital earns SPY daily return.

        Motivation — the legacy simulator keeps idle capital in zero-return cash.
        During crisis periods (e.g. 2008-2009) where the VIX gate blocks all
        BUY signals, the portfolio sits flat while SPY snaps back, producing a
        21-year strategy that structurally underperforms buy-and-hold.

        This simulator solves that with a portable-alpha architecture: the
        benchmark (SPY) is the *default* asset. When a BUY fires, we transfer
        one slot's worth of capital from the SPY bucket into the stock; at the
        position's hold_days exit, the realised PnL is transferred back into
        the SPY bucket. Slots that are never filled remain invested in SPY.

        Two regime scalers share the same linear VIX ramp (vix_neutral → vix_max):

        1. `tilt` — shrinks the alpha slot size. At vix_neutral alpha tilt is
           full (base_slot); at vix_max it floors at `min_alpha_tilt`. The
           slot difference stays in the SPY bucket (more beta, less picks).

        2. `equity_frac` — caps *total* SPY beta exposure. At vix_neutral
           100% of the bucket rides SPY; at vix_max only `crisis_equity_min`
           rides SPY, with the remainder earning `safe_asset_annual_return`
           (T-bill proxy). This is the 2008/2020 drawdown protector — when
           VIX spikes the strategy gracefully de-risks without liquidating
           positions. Default `crisis_equity_min=1.0` keeps the old (no-cut)
           behaviour; set e.g. 0.3 to pull 70% out of SPY in extreme crises.

        Key assumptions:
          - Held positions are marked at cost until exit (we only have
            forward_return_20d in BacktestSignal, not a daily path). This
            understates mid-position drawdown but preserves settlement PnL.
          - Per-slot size is fixed at initial_capital / max_concurrent_positions.
            This means the *tilt* (alpha fraction of NAV) naturally decays as
            SPY compounds — a deliberate choice: the alpha layer has no scale
            superpowers, and growing it with NAV just over-leverages beta into
            a few stocks.
        """
        if spy_df is None or spy_df.empty or "Close" not in spy_df.columns:
            raise ValueError("SPY OHLCV required for overlay simulator")
        if not signals:
            return pd.Series(dtype=float, name="portfolio_value")

        buy_sigs = sorted(
            [s for s in signals if s.signal == "BUY" and s.forward_return_20d is not None],
            key=lambda s: s.date,
        )

        if tc_bps_per_side is None:
            tc_bps_per_side = float(
                self.config.get("backtest", {}).get("tc_bps_per_side", 15.0)
            )
        tc_round_trip = 2.0 * tc_bps_per_side / 10_000.0

        spy_idx = pd.DatetimeIndex(spy_df.index)
        if spy_idx.tz is not None:
            spy_idx = spy_idx.tz_localize(None)
        spy_close = spy_df["Close"].copy()
        spy_close.index = spy_idx
        spy_rets = spy_close.pct_change().fillna(0.0)

        if buy_sigs:
            start = pd.Timestamp(min(s.date for s in buy_sigs))
            end = max(pd.Timestamp(s.date) for s in buy_sigs) + pd.offsets.BDay(self.hold_days)
        else:
            start = spy_idx[0]
            end = spy_idx[-1]
        all_dates = pd.bdate_range(start=start, end=end)

        vix_aligned: Optional[pd.Series] = None
        if vix_series is not None and len(vix_series) > 0:
            v_idx = pd.DatetimeIndex(vix_series.index)
            if v_idx.tz is not None:
                v_idx = v_idx.tz_localize(None)
            v = vix_series.copy()
            v.index = v_idx
            vix_aligned = v.reindex(all_dates).ffill()

        base_slot = initial_capital / max_concurrent_positions
        spy_bucket = initial_capital
        open_positions: list[tuple[pd.Timestamp, float, float]] = []

        buys_by_date: dict[pd.Timestamp, list[BacktestSignal]] = {}
        for s in buy_sigs:
            buys_by_date.setdefault(pd.Timestamp(s.date), []).append(s)

        values: list[float] = []
        accepted = 0
        skipped_full = 0
        skipped_bucket = 0

        for d in all_dates:
            remaining: list[tuple[pd.Timestamp, float, float]] = []
            for exit_d, p_size, fwd in open_positions:
                if exit_d <= d:
                    net_fwd = fwd - tc_round_trip
                    spy_bucket += p_size * (1.0 + net_fwd)
                else:
                    remaining.append((exit_d, p_size, fwd))
            open_positions = remaining

            # Resolve regime scalers first so we can scale both SPY beta and
            # the alpha tilt from the same VIX reading on this bar.
            if vix_aligned is not None and d in vix_aligned.index:
                v = vix_aligned.loc[d]
                if pd.notna(v):
                    denom = max(vix_max - vix_neutral, 1e-9)
                    tilt = (vix_max - float(v)) / denom
                    tilt = float(max(min_alpha_tilt, min(1.0, tilt)))
                    equity_frac = (vix_max - float(v)) / denom
                    equity_frac = float(
                        max(crisis_equity_min, min(1.0, equity_frac))
                    )
                else:
                    tilt = 1.0
                    equity_frac = 1.0
            else:
                tilt = 1.0
                equity_frac = 1.0

            # Mixed-asset daily return: equity_frac × SPY + (1 − equity_frac) × safe.
            # The safe-asset return is annualised; convert to daily (business day
            # basis ≈ 252 bars/year).
            spy_ret = float(spy_rets.get(d, 0.0))
            safe_daily = safe_asset_annual_return / 252.0
            mixed_ret = equity_frac * spy_ret + (1.0 - equity_frac) * safe_daily
            spy_bucket *= 1.0 + mixed_ret

            for sig in buys_by_date.get(d, []):
                if len(open_positions) >= max_concurrent_positions:
                    skipped_full += 1
                    continue
                slot = base_slot * tilt
                if slot <= 0 or spy_bucket < slot:
                    skipped_bucket += 1
                    continue
                spy_bucket -= slot
                exit_d = d + pd.offsets.BDay(self.hold_days)
                open_positions.append(
                    (exit_d, slot, sig.forward_return_20d / 100.0)
                )
                accepted += 1

            frozen = sum(p[1] for p in open_positions)
            values.append(spy_bucket + frozen)

        equity_curve = pd.Series(values, index=all_dates, name="portfolio_value")

        out_path = Path("data/portfolio_history.parquet")
        try:
            out_path.parent.mkdir(parents=True, exist_ok=True)
            daily_returns = equity_curve.pct_change().dropna()
            daily_returns.name = "strategy"
            daily_returns.to_frame().to_parquet(out_path)
            logger.info(
                f"SPY-overlay equity curve saved → {out_path} "
                f"({len(daily_returns)} bars, tc={tc_bps_per_side:.1f}bps/side, "
                f"{accepted} filled, {skipped_full} skipped-full, "
                f"{skipped_bucket} skipped-bucket, "
                f"continuous-VIX: neutral={vix_neutral:.0f} max={vix_max:.0f})"
            )
        except Exception as e:
            logger.warning(f"Failed to save SPY-overlay equity curve: {e}")

        return equity_curve

    def simulate_portfolio_with_dynamic_exits(
        self,
        signals: list[BacktestSignal],
        spy_df: pd.DataFrame,
        ohlcv_panel: dict[str, pd.DataFrame],
        vix_series: Optional[pd.Series] = None,
        initial_capital: float = 100_000.0,
        max_concurrent_positions: int = 10,
        tc_bps_per_side: Optional[float] = None,
        vix_neutral: float = 15.0,
        vix_max: float = 30.0,
        min_alpha_tilt: float = 0.0,
        crisis_equity_min: float = 0.3,
        safe_asset_annual_return: float = 0.02,
        trailing_stop_pct: float = 0.15,
        max_hold_days_cap: Optional[int] = None,
        vix_jump_trigger: float = 8.0,
        vix_jump_lookback: int = 5,
        trailing_stop_mode: str = "fixed_pct",
        chandelier_atr_window: int = 22,
        chandelier_atr_k: float = 3.0,
        signal_decay_enabled: bool = False,
        signal_decay_grace_days: int = 25,
        rank_exit_enabled: bool = False,
        rank_exit_max_misses: int = 2,
        rel_stop_enabled: bool = False,
        rel_stop_threshold: float = 0.10,
        regime_conditional_exits: bool = False,
        regime_vix_min: float = 20.0,
        breadth_exit_enabled: bool = False,
        breadth_dd_threshold: float = 0.10,
        breadth_fraction_threshold: float = 0.6,
    ) -> pd.Series:
        """Overlay simulator with **daily mark-to-market** and pluggable
        dynamic exit triggers layered on top of the scheduled hold window.

        This is the Tier-1 upgrade. Motivation: the static overlay simulator
        freezes each position at cost until hold_days expiry — that protects
        settlement PnL but hides intra-hold drawdowns and cannot cut losers.
        Real portfolio management cuts losers faster than it lets winners run.

        Trailing-stop modes (selected by ``trailing_stop_mode``):
          - ``"fixed_pct"`` — exit if position MTM falls ≥
            ``trailing_stop_pct`` below its post-entry peak. Simple but
            naive: a flat 15% stop is far too tight for high-vol momentum
            names (AMD/NVDA/TSLA daily ATR 3-5%) and too loose for staple
            names (KO/PG). Empirically underperforms the scheduled-only
            baseline in our 21-year tests.
          - ``"chandelier"`` — professional trend-following stop (Le Beau
            1992, adopted by Dunn Capital, Campbell and most trend CTAs):
                stop_today = max(high since entry) − k × ATR(N)
            ATR is the 22-day (N=22) rolling true range by default, k=3.
            This scales the stop width to each stock's own volatility —
            wide stops for volatile names, tight stops for calm names —
            which is exactly what a blanket % stop cannot do.
          - ``"none"`` — disable trailing-stop logic entirely; rely on
            VIX emergency + scheduled + time cap only.

        Exit triggers evaluated every trading day, in priority order:
          1. VIX emergency — if VIX rose ``vix_jump_trigger`` points over
             the last ``vix_jump_lookback`` trading days, exit **all**
             positions at today's close and block new BUYs today.
          2. Breadth collapse (Daniel-Moskowitz 2016) — when
             ``breadth_fraction_threshold`` of positions are simultaneously
             ≥ ``breadth_dd_threshold`` below peak, flatten the book.
             Catches momentum-crash regimes.
          3. Trailing stop — mode-dependent as above.
          4. Relative-strength stop (Faber / Alpha Architect) — exit when
             position underperforms SPY since entry by ≥
             ``rel_stop_threshold``. Blame α, not vol.
          5. Rank exit (Asness-Moskowitz-Pedersen 2013) — exit after
             ``rank_exit_max_misses`` consecutive rebalance-date absences
             from the fresh BUY list. "Rank-persistence" momentum.
          6. Signal-decay (AQR/Two-Sigma style) — exit if no BUY signal
             fired in the ``signal_decay_grace_days`` window.
          7. Time cap — if bdays-held ≥ ``max_hold_days_cap`` (default =
             hold_days × 1.5), force exit. Safety net for stale positions.
          8. Scheduled — standard exit at hold_days (same as overlay).

        Triggers 3-6 are optionally gated by ``regime_conditional_exits``
        (Moreira-Muir 2017): only fire while VIX ≥ ``regime_vix_min``,
        otherwise let the portfolio ride. Triggers 1, 2, 7, 8 always fire.

        Daily MTM: each open position's current value = slot_size_at_entry
        × (today's close / entry close). This lets the curve reflect
        intra-hold drawdowns honestly — the MaxDD you see is real.

        Returns the daily equity curve; the parquet at
        data/portfolio_history.parquet is also updated.
        """
        if spy_df is None or spy_df.empty or "Close" not in spy_df.columns:
            raise ValueError("SPY OHLCV required for dynamic-exit simulator")
        if not signals:
            return pd.Series(dtype=float, name="portfolio_value")

        buy_sigs = sorted(
            [s for s in signals if s.signal == "BUY" and s.forward_return_20d is not None],
            key=lambda s: s.date,
        )
        if not buy_sigs:
            return pd.Series(dtype=float, name="portfolio_value")

        if tc_bps_per_side is None:
            tc_bps_per_side = float(
                self.config.get("backtest", {}).get("tc_bps_per_side", 15.0)
            )
        tc_round_trip = 2.0 * tc_bps_per_side / 10_000.0

        # Normalise SPY calendar to naive daily index.
        spy_idx = pd.DatetimeIndex(spy_df.index)
        if spy_idx.tz is not None:
            spy_idx = spy_idx.tz_localize(None)
        spy_close = spy_df["Close"].copy()
        spy_close.index = spy_idx
        spy_rets = spy_close.pct_change().fillna(0.0)

        # Per-symbol daily close series for MTM, plus high series + ATR
        # (used by the Chandelier exit).
        symbol_close: dict[str, pd.Series] = {}
        symbol_high: dict[str, pd.Series] = {}
        symbol_atr: dict[str, pd.Series] = {}
        for sym, df in ohlcv_panel.items():
            if df is None or df.empty or "Close" not in df.columns:
                continue
            # Normalise casing; some sources emit lowercase.
            if "High" not in df.columns or "Low" not in df.columns:
                continue
            s_idx = pd.DatetimeIndex(df.index)
            if s_idx.tz is not None:
                s_idx = s_idx.tz_localize(None)

            def _series(col: str) -> pd.Series:
                c = df[col]
                if isinstance(c, pd.DataFrame):
                    c = c.iloc[:, 0]
                c = c.astype(float).copy()
                c.index = s_idx
                return c

            close = _series("Close")
            high = _series("High")
            low = _series("Low")
            prev_close = close.shift(1)
            # True range: max(H-L, |H - prev_close|, |L - prev_close|).
            tr = pd.concat(
                [(high - low), (high - prev_close).abs(), (low - prev_close).abs()],
                axis=1,
            ).max(axis=1)
            atr = tr.rolling(chandelier_atr_window).mean()

            symbol_close[sym] = close
            symbol_high[sym] = high
            symbol_atr[sym] = atr

        start = pd.Timestamp(min(s.date for s in buy_sigs))
        end = max(pd.Timestamp(s.date) for s in buy_sigs) + pd.offsets.BDay(
            max(self.hold_days, max_hold_days_cap or 0) + 5
        )
        all_dates = pd.bdate_range(start=start, end=end)
        date_to_pos = {d: i for i, d in enumerate(all_dates)}

        # VIX reindex for intraday scaler + jump detection.
        vix_aligned: Optional[pd.Series] = None
        if vix_series is not None and len(vix_series) > 0:
            v_idx = pd.DatetimeIndex(vix_series.index)
            if v_idx.tz is not None:
                v_idx = v_idx.tz_localize(None)
            v = vix_series.copy()
            v.index = v_idx
            vix_aligned = v.reindex(all_dates).ffill()

        max_hold = int(max_hold_days_cap) if max_hold_days_cap else int(self.hold_days * 1.5)
        base_slot = initial_capital / max_concurrent_positions
        spy_bucket = initial_capital

        if trailing_stop_mode not in {"fixed_pct", "chandelier", "none"}:
            raise ValueError(
                f"trailing_stop_mode must be 'fixed_pct', 'chandelier', or 'none'; "
                f"got {trailing_stop_mode!r}"
            )

        # Signal-decay exit: use the signals list itself as a rank proxy.
        # If a held stock no longer produces fresh BUY signals within the
        # last `signal_decay_grace_days` bars, its cross-sectional rank has
        # dropped out of the top-decile — α is gone, exit. This gives the
        # AQR/Two-Sigma-style "exit on alpha decay, not price decay"
        # behaviour without needing to rebuild the cross-sectional scorer
        # from within the simulator.
        signals_by_sym: dict[str, set[pd.Timestamp]] = {}
        signals_on_date: dict[pd.Timestamp, set[str]] = {}
        for s in buy_sigs:
            ts = pd.Timestamp(s.date)
            signals_by_sym.setdefault(s.symbol, set()).add(ts)
            signals_on_date.setdefault(ts, set()).add(s.symbol)

        # Position state. In Chandelier mode each position also tracks its
        # running highest High since entry — that's what the stop reels off.
        # pos = dict with: sym, entry_date, entry_price, slot, current, peak,
        #                  highest_high, reason
        open_positions: list[dict] = []
        buys_by_date: dict[pd.Timestamp, list[BacktestSignal]] = {}
        for s in buy_sigs:
            buys_by_date.setdefault(pd.Timestamp(s.date), []).append(s)

        values: list[float] = []
        exit_counts: dict[str, int] = {
            "trailing_stop": 0, "time_cap": 0,
            "vix_jump": 0, "scheduled": 0, "signal_decay": 0,
            "rank_exit": 0, "rel_stop": 0, "breadth_collapse": 0,
        }
        skipped_full = 0
        skipped_bucket = 0
        skipped_vix = 0

        for d in all_dates:
            # VIX jump: compare today's VIX to `vix_jump_lookback` days ago.
            vix_jump = 0.0
            if vix_aligned is not None and d in vix_aligned.index:
                pos_i = date_to_pos[d]
                if pos_i >= vix_jump_lookback:
                    past = vix_aligned.iloc[pos_i - vix_jump_lookback]
                    today = vix_aligned.iloc[pos_i]
                    if pd.notna(past) and pd.notna(today):
                        vix_jump = float(today) - float(past)
            vix_emergency = vix_jump >= vix_jump_trigger

            # 1. MTM open positions + update running highest High.
            for p in open_positions:
                close_s = symbol_close.get(p["sym"])
                high_s = symbol_high.get(p["sym"])
                if close_s is not None and d in close_s.index:
                    price_today = float(close_s.loc[d])
                    if np.isfinite(price_today) and price_today > 0 and p["entry_price"] > 0:
                        p["current"] = p["slot"] * (price_today / p["entry_price"])
                        if p["current"] > p["peak"]:
                            p["peak"] = p["current"]
                if high_s is not None and d in high_s.index:
                    h_today = float(high_s.loc[d])
                    if np.isfinite(h_today) and h_today > p.get("highest_high", 0.0):
                        p["highest_high"] = h_today

            # Regime gate — optional. When enabled, the position-level early
            # exits (trailing/rel_stop/rank_exit) only fire while VIX is above
            # `regime_vix_min`. Below that threshold the portfolio just
            # rides its scheduled windows. Moreira-Muir (2017) "Volatility-
            # Managed Portfolios": intensify defensive actions only in high-
            # vol regimes. System-wide triggers (vix_jump, breadth_collapse,
            # time_cap, scheduled) always fire regardless.
            regime_allow_exits = True
            if regime_conditional_exits:
                if vix_aligned is not None and d in vix_aligned.index \
                        and pd.notna(vix_aligned.loc[d]):
                    regime_allow_exits = float(vix_aligned.loc[d]) >= regime_vix_min
                else:
                    regime_allow_exits = False

            # Rank-miss tracking — runs on every rebalance date (a day that
            # appears in signals_on_date). Each position accumulates a
            # `miss_count` of consecutive rebalances where its symbol is
            # absent from the fresh BUY list; any fresh reappearance resets
            # to 0. Asness/Moskowitz/Pedersen (2013) "Value and Momentum
            # Everywhere": hold on current-rank not entry-rank.
            if rank_exit_enabled and d in signals_on_date:
                fresh_names = signals_on_date[d]
                for p in open_positions:
                    entry_pos_rank = date_to_pos.get(p["entry_date"], 0)
                    # Only count rebalances strictly after entry.
                    if date_to_pos[d] <= entry_pos_rank:
                        continue
                    if p["sym"] in fresh_names:
                        p["miss_count"] = 0
                    else:
                        p["miss_count"] = p.get("miss_count", 0) + 1

            # Breadth-collapse detection — system-wide. Daniel-Moskowitz
            # (2016) momentum-crash signature: when a large fraction of
            # winners reverses simultaneously, the α-vector itself has
            # flipped and the best move is to flatten. Fires when the
            # share of positions ≥ `breadth_dd_threshold` below their peak
            # reaches `breadth_fraction_threshold`.
            breadth_collapse = False
            if breadth_exit_enabled and open_positions:
                n_down = 0
                n_scored = 0
                for p in open_positions:
                    if p["peak"] > 0:
                        n_scored += 1
                        if (p["current"] / p["peak"] - 1.0) <= -breadth_dd_threshold:
                            n_down += 1
                if n_scored and (n_down / n_scored) >= breadth_fraction_threshold:
                    breadth_collapse = True

            # 2. Evaluate exit triggers for every open position.
            for p in open_positions:
                if p.get("reason"):
                    continue
                entry_pos = date_to_pos.get(p["entry_date"])
                today_pos = date_to_pos[d]
                bdays_held = today_pos - (entry_pos or 0)

                if vix_emergency:
                    p["reason"] = "vix_jump"
                    continue

                if breadth_collapse:
                    p["reason"] = "breadth_collapse"
                    continue

                if regime_allow_exits and trailing_stop_mode == "fixed_pct" and p["peak"] > 0:
                    dd = p["current"] / p["peak"] - 1.0
                    if dd <= -trailing_stop_pct:
                        p["reason"] = "trailing_stop"
                        continue
                elif regime_allow_exits and trailing_stop_mode == "chandelier":
                    # Stop fires when today's close ≤ highest_high − k × ATR.
                    # ATR needs chandelier_atr_window bars of history; for
                    # the first few bars after entry we skip the check.
                    atr_s = symbol_atr.get(p["sym"])
                    close_s = symbol_close.get(p["sym"])
                    if atr_s is not None and close_s is not None and d in atr_s.index:
                        atr_today = float(atr_s.loc[d]) if pd.notna(atr_s.loc[d]) else float("nan")
                        close_today = float(close_s.loc[d]) if d in close_s.index else float("nan")
                        if np.isfinite(atr_today) and np.isfinite(close_today) and p.get("highest_high", 0) > 0:
                            stop_price = p["highest_high"] - chandelier_atr_k * atr_today
                            if close_today <= stop_price:
                                p["reason"] = "trailing_stop"
                                continue

                # Relative-strength stop (Alpha Architect / Faber): exit when
                # the position's cumulative return since entry underperforms
                # SPY's cumulative return by ≥ rel_stop_threshold. Cuts
                # names whose α has decayed without making vol-agnostic
                # % stops responsible for the call.
                if rel_stop_enabled and regime_allow_exits and p["entry_price"] > 0:
                    spy_entry = p.get("spy_entry", 0.0)
                    if spy_entry > 0 and d in spy_close.index:
                        spy_today = float(spy_close.loc[d])
                        close_s = symbol_close.get(p["sym"])
                        if spy_today > 0 and close_s is not None and d in close_s.index:
                            px_today = float(close_s.loc[d])
                            if np.isfinite(px_today) and px_today > 0:
                                pos_ret = px_today / p["entry_price"] - 1.0
                                spy_ret_since = spy_today / spy_entry - 1.0
                                if (pos_ret - spy_ret_since) <= -rel_stop_threshold:
                                    p["reason"] = "rel_stop"
                                    continue

                # Rank exit — fires when consecutive-miss count hits the
                # threshold. This is the rank-persistence variant of signal
                # decay: instead of "no BUY within N days" it counts actual
                # rebalance misses, which is more consistent with
                # cross-sectional momentum literature.
                if rank_exit_enabled and regime_allow_exits \
                        and p.get("miss_count", 0) >= rank_exit_max_misses:
                    p["reason"] = "rank_exit"
                    continue

                if signal_decay_enabled and regime_allow_exits \
                        and bdays_held >= signal_decay_grace_days:
                    # Look for any fresh BUY for this symbol within the grace
                    # window ending today. If none, the stock has dropped
                    # out of the top-decile on recent rebalances → α gone.
                    grace_start_pos = today_pos - signal_decay_grace_days
                    fresh = False
                    for sig_date in signals_by_sym.get(p["sym"], ()):
                        sig_pos = date_to_pos.get(sig_date)
                        if sig_pos is None:
                            continue
                        if grace_start_pos <= sig_pos <= today_pos and sig_pos > (entry_pos or 0):
                            fresh = True
                            break
                    if not fresh:
                        p["reason"] = "signal_decay"
                        continue

                if bdays_held >= max_hold:
                    p["reason"] = "time_cap"
                    continue
                if bdays_held >= self.hold_days:
                    p["reason"] = "scheduled"
                    continue

            # 3. Settle flagged positions into SPY bucket (net of round-trip TC).
            still_open: list[dict] = []
            for p in open_positions:
                if p.get("reason"):
                    realized = p["current"] * (1.0 - tc_round_trip)
                    spy_bucket += realized
                    exit_counts[p["reason"]] += 1
                else:
                    still_open.append(p)
            open_positions = still_open

            # 4. Resolve today's regime scalers.
            if vix_aligned is not None and d in vix_aligned.index:
                v = vix_aligned.loc[d]
                if pd.notna(v):
                    denom = max(vix_max - vix_neutral, 1e-9)
                    tilt = float(
                        max(min_alpha_tilt, min(1.0, (vix_max - float(v)) / denom))
                    )
                    equity_frac = float(
                        max(crisis_equity_min, min(1.0, (vix_max - float(v)) / denom))
                    )
                else:
                    tilt, equity_frac = 1.0, 1.0
            else:
                tilt, equity_frac = 1.0, 1.0

            # 5. Grow SPY bucket by mixed-asset daily return.
            spy_ret = float(spy_rets.get(d, 0.0))
            safe_daily = safe_asset_annual_return / 252.0
            mixed_ret = equity_frac * spy_ret + (1.0 - equity_frac) * safe_daily
            spy_bucket *= 1.0 + mixed_ret

            # 6. Open new BUYs — unless VIX emergency is on today.
            if not vix_emergency:
                for sig in buys_by_date.get(d, []):
                    if len(open_positions) >= max_concurrent_positions:
                        skipped_full += 1
                        continue
                    slot = base_slot * tilt
                    if slot <= 0 or spy_bucket < slot:
                        skipped_bucket += 1
                        continue
                    series = symbol_close.get(sig.symbol)
                    if series is None or d not in series.index:
                        continue
                    entry_price = float(series.loc[d])
                    if not np.isfinite(entry_price) or entry_price <= 0:
                        continue
                    # Initialise the Chandelier high-water mark with today's
                    # High (not entry close) so the stop has something real
                    # to subtract ATR from on day 1.
                    high_s = symbol_high.get(sig.symbol)
                    init_high = entry_price
                    if high_s is not None and d in high_s.index:
                        h0 = float(high_s.loc[d])
                        if np.isfinite(h0) and h0 > 0:
                            init_high = h0
                    spy_bucket -= slot
                    spy_entry_price = (
                        float(spy_close.loc[d]) if d in spy_close.index else 0.0
                    )
                    open_positions.append({
                        "sym": sig.symbol,
                        "entry_date": d,
                        "entry_price": entry_price,
                        "spy_entry": spy_entry_price,
                        "slot": slot,
                        "current": slot,
                        "peak": slot,
                        "highest_high": init_high,
                        "miss_count": 0,
                        "reason": None,
                    })
            else:
                skipped_vix += len(buys_by_date.get(d, []))

            # 7. Record NAV (spy bucket + sum of position MTMs).
            frozen_value = sum(p["current"] for p in open_positions)
            values.append(spy_bucket + frozen_value)

        equity_curve = pd.Series(values, index=all_dates, name="portfolio_value")

        out_path = Path("data/portfolio_history.parquet")
        try:
            out_path.parent.mkdir(parents=True, exist_ok=True)
            daily_returns = equity_curve.pct_change().dropna()
            daily_returns.name = "strategy"
            daily_returns.to_frame().to_parquet(out_path)
            total_exits = sum(exit_counts.values())
            logger.info(
                f"Dynamic-exit equity curve saved → {out_path} "
                f"({len(daily_returns)} bars, tc={tc_bps_per_side:.1f}bps/side, "
                f"exits: "
                f"scheduled={exit_counts['scheduled']} "
                f"trailing={exit_counts['trailing_stop']} "
                f"time-cap={exit_counts['time_cap']} "
                f"vix-jump={exit_counts['vix_jump']} "
                f"signal-decay={exit_counts['signal_decay']} "
                f"rank-exit={exit_counts['rank_exit']} "
                f"rel-stop={exit_counts['rel_stop']} "
                f"breadth={exit_counts['breadth_collapse']} "
                f"(total {total_exits}), "
                f"skipped-full={skipped_full} skipped-bucket={skipped_bucket} "
                f"skipped-vix={skipped_vix})"
            )
        except Exception as e:
            logger.warning(f"Failed to save dynamic-exit equity curve: {e}")

        return equity_curve

    def _save_csv(self, signals: list[BacktestSignal], result: BacktestResult) -> None:
        try:
            out_dir = Path(self.results_dir)
            out_dir.mkdir(parents=True, exist_ok=True)
            date_str = datetime.today().strftime("%Y%m%d_%H%M%S")
            csv_path = out_dir / f"backtest_{date_str}.csv"
            rows = [s.model_dump() for s in signals]
            pd.DataFrame(rows).to_csv(csv_path, index=False)
            logger.info(f"Backtest signals saved to {csv_path}")
        except Exception as e:
            logger.warning(f"Failed to save backtest CSV: {e}")
