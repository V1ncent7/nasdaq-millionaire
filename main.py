#!/usr/bin/env python3
"""Nasdaq Millionaire V2 — AI-Powered Stock Analysis & Recommendation System."""

import argparse
import logging
import os
import sys

from dotenv import load_dotenv

from src.config import load_and_validate_config
from src.pipeline import AnalysisPipeline


def load_config(config_path: str = "config/settings.yaml") -> dict:
    return load_and_validate_config(config_path)


def setup_logging(config: dict):
    log_cfg = config.get("logging", {})
    level = getattr(logging, log_cfg.get("level", "INFO").upper(), logging.INFO)
    log_file = log_cfg.get("file")

    handlers: list[logging.Handler] = [logging.StreamHandler(sys.stdout)]
    if log_file:
        os.makedirs(os.path.dirname(log_file), exist_ok=True)
        handlers.append(logging.FileHandler(log_file))

    logging.basicConfig(
        level=level,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
        handlers=handlers,
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Nasdaq Millionaire V2 — AI Stock Analysis",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python main.py                          # Analyze default watchlist
  python main.py --stock NVDA             # Analyze single stock
  python main.py --stock NVDA --debate    # With bull/bear debate
  python main.py --scan                   # Run market scanner
  python main.py --scan --analyze         # Scan then analyze top picks
  python main.py --lang zh                # Chinese output
  python main.py --lang both --chart      # Bilingual + charts
  python main.py --schedule               # Run on cron schedule
  python main.py --bot                    # Start Feishu bot (query via chat)
  python main.py --reflect NVDA:180.50    # Record post-trade reflection
  python main.py --backtest               # Backtest quant signals on watchlist
  python main.py --backtest --backtest-symbols AAPL MSFT NVDA  # Custom universe
  python main.py --backtest --backtest-symbols sp500           # Full S&P 500 backtest
  python scripts/train_ml_model.py        # Train ML model (run once)
        """,
    )
    parser.add_argument("--stock", "-s", type=str, help="Analyze a single stock ticker (e.g., NVDA)")
    parser.add_argument("--scan", action="store_true", help="Run market scanner")
    parser.add_argument("--analyze", action="store_true", help="After scan, analyze top picks")
    parser.add_argument("--lang", type=str, choices=["en", "zh", "both"], default=None,
                        help="Output language (overrides config)")
    parser.add_argument("--debate", action="store_true", help="Enable bull/bear debate")
    parser.add_argument("--philosophy", action="store_true",
                        help="Enable named investor philosophy agents (Buffett, Damodaran, Wood, Burry, Lynch)")
    parser.add_argument("--chart", action="store_true", help="Generate candlestick charts")
    parser.add_argument("--schedule", action="store_true", help="Run in scheduled mode")
    parser.add_argument("--reflect", type=str, metavar="SYMBOL:PRICE",
                        help="Record post-trade reflection (e.g., NVDA:180.50)")
    parser.add_argument("--bot", action="store_true",
                        help="Start Feishu bot server (receives /query commands)")
    parser.add_argument("--backtest", action="store_true",
                        help="Run quant signal backtest (no LLM calls, measures historical accuracy)")
    parser.add_argument("--backtest-symbols", nargs="+", metavar="SYM",
                        help="Symbols to backtest (default: watchlist; use 'sp500' for full universe)")
    parser.add_argument("--backtest-mode", choices=["ml", "heuristic", "quick"],
                        default="ml",
                        help="Backtest mode: ml (default, production walk-forward LightGBM), "
                             "heuristic (walk-forward threshold calibration), "
                             "or quick (fast smoke test, not for validation)")
    return parser.parse_args()


def apply_cli_overrides(config: dict, args: argparse.Namespace):
    """Apply CLI arguments as overrides on top of config."""
    if args.lang:
        config["language"] = args.lang
    if args.debate:
        config.setdefault("debate", {})["enabled"] = True
    if args.philosophy:
        config.setdefault("philosophy", {})["enabled"] = True
    if args.chart:
        config.setdefault("charts", {})["enabled"] = True
    if args.stock:
        config["watchlist"] = [{"symbol": args.stock.upper(), "name": ""}]


def print_results(results):
    print("\n" + "=" * 78)
    print("  NASDAQ MILLIONAIRE V3 — Analysis Complete")
    print("=" * 78)

    # Print market regime if available
    if results and results[0].market_regime:
        regime_line = results[0].market_regime.split("\n")[0]
        print(f"  📊 {regime_line}")
        print("-" * 78)

    for rec in results:
        emoji = {"STRONG_BUY": "🟢🟢", "BUY": "🟢", "HOLD": "🟡", "SELL": "🔴", "STRONG_SELL": "🔴🔴"}
        e = emoji.get(rec.signal.value, "")
        target = f" → ${rec.price_target:.2f}" if rec.price_target else ""
        earn = " ⏰EARNINGS" if rec.earnings_warning else ""
        quant = f" Q:{rec.quant_score:.0f}" if rec.quant_score is not None else ""
        debate = f" [Debate: {rec.debate_summary[:40]}...]" if rec.debate_summary else ""
        print(
            f"  {e} {rec.symbol:6s} ${rec.current_price:>8.2f}{target:14s}  "
            f"{rec.signal.value:12s} ({rec.confidence:.0%})  "
            f"Risk: {rec.risk_assessment.risk_level}{quant}{earn}{debate}"
        )
    print("=" * 78 + "\n")


def run_once(config: dict):
    pipeline = AnalysisPipeline(config)
    results = pipeline.run()
    if results:
        print_results(results)
    return results


def run_scan(config: dict, analyze_after: bool = False):
    pipeline = AnalysisPipeline(config)
    if analyze_after:
        results = pipeline.run_scan_and_analyze()
        if results:
            print_results(results)
        return results
    else:
        scan_results = pipeline.run_scan()
        print("\n" + "=" * 70)
        print("  MARKET SCANNER RESULTS")
        print("=" * 70)
        for r in scan_results:
            tags = " ".join(r.filter_tags)
            rsi = f" RSI:{r.rsi_14:.0f}" if r.rsi_14 else ""
            print(f"  {r.symbol:6s} ${r.current_price:>8.2f} ({r.change_pct:+5.1f}%) Vol:{r.volume_ratio:.1f}x{rsi}  Score:{r.scan_score:.0f}  [{tags}]")
        print("=" * 70 + "\n")
        return scan_results


def run_backtest(config: dict, symbols: list[str], mode: str = "ml") -> None:
    """Run quant signal backtest and print results.

    Modes:
      ml (default):  Production walk-forward LightGBM backtest using
                     scripts/backtest_ml.py — proper CPCV, feature pruning,
                     transaction costs, quintile analysis. This is the real system.
      heuristic:    Walk-forward threshold calibration on quant scores
                     (scripts/walk_forward.py).
      quick:        Fast in-engine backtest (BacktestEngine) — smoke test only,
                     NOT suitable for strategy validation.
    """
    if mode == "ml":
        _run_backtest_ml(config, symbols)
    elif mode == "heuristic":
        _run_backtest_heuristic(config, symbols)
    else:
        # Quick mode — legacy in-engine backtest
        from src.data.backtest import BacktestEngine
        engine = BacktestEngine(config)
        engine.run(symbols, mode=mode)


def _run_backtest_ml(config: dict, symbols: list[str]) -> None:
    """Run production walk-forward ML backtest."""
    import warnings
    warnings.filterwarnings("ignore")

    from scripts.backtest_ml import (
        run_walk_forward, print_summary,
        download_history, download_fundamentals, download_analyst_snapshot,
    )
    from scripts.train_ml_model import FALLBACK_UNIVERSE, SECTOR_MAP, HOLD_DAYS, DEAD_BAND
    from src.data.alpha_features import precompute_vix_daily

    bt_cfg = config.get("backtest", {})
    train_years = bt_cfg.get("train_years", 3)
    test_months = bt_cfg.get("test_months", 6)
    step_months = bt_cfg.get("step_months", 3)
    total_years = bt_cfg.get("total_years", 7)
    expanding = bt_cfg.get("expanding", True)

    # Use provided symbols or fall back to full training universe
    universe = symbols if symbols else FALLBACK_UNIVERSE[:]

    import logging
    logger = logging.getLogger("backtest")
    logger.info(f"Production ML backtest: {len(universe)} stocks, "
                f"train={train_years}yr, test={test_months}mo, step={step_months}mo")

    # Download data
    history = download_history(universe, years=total_years)
    if not history:
        print("ERROR: No usable history downloaded")
        return

    logger.info("Downloading fundamentals...")
    fundamentals = download_fundamentals(list(history.keys()))

    logger.info("Downloading analyst data...")
    analyst_data = download_analyst_snapshot(list(history.keys()))

    # SPY and VIX
    spy_df = None
    vix_daily = None
    try:
        import yfinance as yf
        from datetime import datetime, timedelta
        end = datetime.today()
        start = end - timedelta(days=int(total_years * 365))
        spy_raw = yf.download("SPY", start=start, end=end, auto_adjust=True, progress=False)
        if not spy_raw.empty:
            import pandas as pd
            if hasattr(spy_raw.columns, "get_level_values"):
                spy_raw.columns = spy_raw.columns.get_level_values(0)
            spy_df = spy_raw
            spy_df.index = pd.to_datetime(spy_df.index)

        vix_raw = yf.download("^VIX", start=start, end=end, auto_adjust=True, progress=False)
        if not vix_raw.empty:
            if hasattr(vix_raw.columns, "get_level_values"):
                vix_raw.columns = vix_raw.columns.get_level_values(0)
            import pandas as pd
            vix_daily = pd.DataFrame({"VIX": vix_raw["Close"]})
            vix_daily.index = pd.to_datetime(vix_daily.index)
    except Exception as e:
        logger.warning(f"SPY/VIX download failed: {e}")

    # Run walk-forward
    results_df = run_walk_forward(
        history=history,
        fundamentals=fundamentals,
        analyst_data=analyst_data,
        vix_daily=vix_daily,
        spy_df=spy_df,
        train_days=int(train_years * 252),
        test_days=int(test_months * 21),
        step_days=int(step_months * 21),
        expanding=expanding,
    )

    print_summary(results_df)

    # Save results
    if not results_df.empty:
        from pathlib import Path
        out_dir = Path("out/backtest")
        out_dir.mkdir(parents=True, exist_ok=True)
        from datetime import datetime
        out_path = out_dir / f"wf_ml_{datetime.today().strftime('%Y%m%d_%H%M%S')}.csv"
        results_df.to_csv(out_path, index=False)
        logger.info(f"Results saved to {out_path}")


def _run_backtest_heuristic(config: dict, symbols: list[str]) -> None:
    """Run walk-forward heuristic threshold calibration."""
    from scripts.walk_forward import run_walk_forward as run_wf_heuristic
    run_wf_heuristic(symbols, config)


def run_reflect(config: dict, reflect_arg: str):
    """Record a post-trade reflection. Format: SYMBOL:CURRENT_PRICE"""
    parts = reflect_arg.split(":")
    if len(parts) != 2:
        print("Error: --reflect format is SYMBOL:PRICE (e.g., NVDA:180.50)")
        sys.exit(1)
    symbol, price_str = parts[0].upper(), parts[1]
    try:
        price_after = float(price_str)
    except ValueError:
        print(f"Error: invalid price '{price_str}'")
        sys.exit(1)

    from src.memory.episodic import EpisodicMemory
    from src.llm import create_llm_provider

    memory_dir = config.get("memory", {}).get("dir", "data/memory")
    llm = create_llm_provider(config)
    memory = EpisodicMemory(memory_dir=memory_dir, llm=llm)

    # Find the most recent recommendation for this symbol
    matching = [m for m in memory.memories if m.symbol == symbol]
    if not matching:
        # No memory yet — need to run analysis first, then reflect
        print(f"No prior recommendation found for {symbol}. Running analysis first...")
        pipeline = AnalysisPipeline(config)
        config["watchlist"] = [{"symbol": symbol, "name": ""}]
        results = pipeline.run()
        if results:
            entry = pipeline.memory.reflect_and_remember(results[0], price_after)
            print(f"\nReflection stored for {symbol}:")
            print(f"  Signal: {entry.signal} | Return: {entry.return_pct:+.2f}%")
            print(f"  {entry.reflection}")
            for lesson in entry.lessons:
                print(f"  - {lesson}")
    else:
        # Reconstruct a FinalRecommendation-like object from the most recent memory
        last = matching[-1]
        from src.data.models import FinalRecommendation, RiskAssessment, Signal
        rec = FinalRecommendation(
            symbol=last.symbol, company_name=last.symbol,
            current_price=last.price_at_signal,
            signal=Signal(last.signal), confidence=last.confidence,
            technical_summary="(from memory)", fundamental_summary="(from memory)",
            sentiment_summary="(from memory)",
            risk_assessment=RiskAssessment(
                risk_level="MEDIUM", max_position_pct=5, stop_loss_pct=5,
                risk_reward_ratio=1, key_risks=[], reasoning="(from memory)",
            ),
            catalysts=[],
        )
        entry = memory.reflect_and_remember(rec, price_after)
        print(f"\nReflection stored for {symbol}:")
        print(f"  Signal: {entry.signal} | Return: {entry.return_pct:+.2f}%")
        print(f"  {entry.reflection}")
        for lesson in entry.lessons:
            print(f"  - {lesson}")


def run_scheduled(config: dict):
    from apscheduler.schedulers.blocking import BlockingScheduler
    from apscheduler.triggers.cron import CronTrigger

    schedule_cfg = config.get("schedule", {})
    cron_expr = schedule_cfg.get("cron_expression", "0 21 * * 1-5")
    timezone = schedule_cfg.get("timezone", "Asia/Shanghai")

    parts = cron_expr.split()
    trigger = CronTrigger(
        minute=parts[0], hour=parts[1], day=parts[2],
        month=parts[3], day_of_week=parts[4], timezone=timezone,
    )

    scheduler = BlockingScheduler()
    scheduler.add_job(run_once, trigger, args=[config], id="stock_analysis")

    log = logging.getLogger(__name__)
    log.info(f"Scheduler started. Cron: {cron_expr} ({timezone})")
    log.info("Press Ctrl+C to stop.")

    # Run once immediately
    run_once(config)

    try:
        scheduler.start()
    except KeyboardInterrupt:
        log.info("Scheduler stopped.")


def main():
    os.chdir(os.path.dirname(os.path.abspath(__file__)))
    load_dotenv()

    args = parse_args()
    config = load_config()
    apply_cli_overrides(config, args)
    setup_logging(config)

    if args.backtest:
        if args.backtest_symbols and args.backtest_symbols != ["sp500"]:
            bt_symbols = [s.upper() for s in args.backtest_symbols]
        elif args.backtest_symbols == ["sp500"]:
            from src.data.scanner import MarketScanner
            bt_symbols = MarketScanner(config).get_universe()
        else:
            # Fall back to watchlist
            bt_symbols = [w["symbol"] for w in config.get("watchlist", [])]
        run_backtest(config, bt_symbols, mode=args.backtest_mode)
    elif args.bot:
        from src.notify.feishu_bot import FeishuBot
        bot = FeishuBot(config)
        bot.run()
    elif args.reflect:
        run_reflect(config, args.reflect)
    elif args.schedule:
        run_scheduled(config)
    elif args.scan:
        run_scan(config, analyze_after=args.analyze)
    else:
        run_once(config)


if __name__ == "__main__":
    main()
