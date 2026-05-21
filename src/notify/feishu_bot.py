"""Feishu Bot — receives messages via WebSocket (long-polling) and handles stock queries.

Uses the official lark-oapi SDK. No public domain or callback URL needed.

Commands
────────
  查询 NVDA [AAPL TSLA]  /query NVDA [AAPL TSLA]  — 1-3 stocks, live progress
  扫描分析               /scan-analyze /sa          — scan → deep analyze ⭐
  扫描                   /scan /s                   — fast scan only
  今日                   /today                     — analyze configured watchlist
  自选股                 /watchlist                 — show personal watchlist
  自选股 添加 NVDA       /watchlist add NVDA        — add ticker
  自选股 删除 NVDA       /watchlist remove NVDA     — remove ticker
  自选股 分析            /watchlist analyze         — analyze personal watchlist
  帮助                   /help /h                   — show this help

Requires:
  - pip install lark-oapi
  - Feishu Custom App (自建应用) with App ID + App Secret
  - Permission: im:message, im:message:send_as_bot
  - Enable "Bot" capability in app settings
  - Enable WebSocket mode (长连接) in event subscription settings

Usage:
  python main.py --bot
"""

import json
import logging
import os
import re
import threading
from pathlib import Path

import lark_oapi as lark
from lark_oapi.api.im.v1 import (
    P2ImMessageReceiveV1,
    ReplyMessageRequest,
    ReplyMessageRequestBody,
)

logger = logging.getLogger(__name__)

MAX_CONCURRENT = 3          # max simultaneous pipeline runs
MAX_QUERY_SYMBOLS = 3       # max tickers per /query
MAX_WATCHLIST_SIZE = 20     # max personal watchlist items

SIGNAL_EMOJI = {
    "STRONG_BUY": "🟢🟢", "BUY": "🟢",
    "HOLD": "🟡", "SELL": "🔴", "STRONG_SELL": "🔴🔴",
}


# ──────────────────────────────────────────────────────────────────────────────
# Watchlist persistence
# ──────────────────────────────────────────────────────────────────────────────

class _WatchlistManager:
    """Per-chat watchlist stored as data/bot_watchlists.json."""

    def __init__(self, path: str = "data/bot_watchlists.json"):
        self._path = Path(path)
        self._lock = threading.Lock()
        self._data: dict[str, list[str]] = {}
        self._load()

    def _load(self):
        try:
            if self._path.exists():
                self._data = json.loads(self._path.read_text())
        except Exception:
            self._data = {}

    def _save(self):
        self._path.parent.mkdir(parents=True, exist_ok=True)
        self._path.write_text(json.dumps(self._data, ensure_ascii=False, indent=2))

    def get(self, chat_id: str) -> list[str]:
        with self._lock:
            return list(self._data.get(chat_id, []))

    def add(self, chat_id: str, symbol: str) -> tuple[bool, str]:
        """Returns (success, message)."""
        with self._lock:
            lst = self._data.setdefault(chat_id, [])
            if symbol in lst:
                return False, f"{symbol} 已在自选股中"
            if len(lst) >= MAX_WATCHLIST_SIZE:
                return False, f"自选股已满（最多{MAX_WATCHLIST_SIZE}只），请先删除再添加"
            lst.append(symbol)
            self._save()
            return True, f"✅ 已添加 {symbol}（共 {len(lst)} 只）"

    def remove(self, chat_id: str, symbol: str) -> tuple[bool, str]:
        with self._lock:
            lst = self._data.get(chat_id, [])
            if symbol not in lst:
                return False, f"{symbol} 不在自选股中"
            lst.remove(symbol)
            self._data[chat_id] = lst
            self._save()
            return True, f"✅ 已删除 {symbol}（剩余 {len(lst)} 只）"


# ──────────────────────────────────────────────────────────────────────────────
# Progress helper
# ──────────────────────────────────────────────────────────────────────────────

class _Progress:
    """Sends intermediate progress replies during a long-running analysis."""

    def __init__(self, bot: "FeishuBot", msg_id: str):
        self._bot = bot
        self._msg_id = msg_id

    def __call__(self, text: str):
        self._bot._reply_text(self._msg_id, text)


# ──────────────────────────────────────────────────────────────────────────────
# Main bot class
# ──────────────────────────────────────────────────────────────────────────────

class FeishuBot:
    """Feishu bot using lark-oapi SDK with WebSocket long-polling."""

    def __init__(self, config: dict):
        self.config = config
        bot_cfg = config.get("feishu_bot") or {}
        self.app_id     = bot_cfg.get("app_id")     or os.getenv("FEISHU_APP_ID", "")
        self.app_secret = bot_cfg.get("app_secret") or os.getenv("FEISHU_APP_SECRET", "")

        if not self.app_id or not self.app_secret:
            raise ValueError(
                "FEISHU_APP_ID and FEISHU_APP_SECRET are required for bot mode.\n"
                "Create a Custom App at https://open.feishu.cn and set these in .env"
            )

        self.api_client = lark.Client.builder() \
            .app_id(self.app_id) \
            .app_secret(self.app_secret) \
            .log_level(lark.LogLevel.WARNING) \
            .build()

        self._watchlist = _WatchlistManager()

        # Concurrency controls
        self._semaphore   = threading.Semaphore(MAX_CONCURRENT)
        self._in_progress: set[str] = set()
        self._ip_lock     = threading.Lock()

        # Deduplication
        self._processed: set[str] = set()

    # ── Low-level send ──────────────────────────────────────────────────────

    def _reply_text(self, message_id: str, text: str) -> bool:
        request = ReplyMessageRequest.builder() \
            .message_id(message_id) \
            .request_body(ReplyMessageRequestBody.builder()
                .content(json.dumps({"text": text}))
                .msg_type("text")
                .build()) \
            .build()
        resp = self.api_client.im.v1.message.reply(request)
        if not resp.success():
            logger.error(f"Reply failed: {resp.code} {resp.msg}")
            return False
        return True

    def _reply_card(self, message_id: str, card: dict) -> bool:
        request = ReplyMessageRequest.builder() \
            .message_id(message_id) \
            .request_body(ReplyMessageRequestBody.builder()
                .content(json.dumps(card))
                .msg_type("interactive")
                .build()) \
            .build()
        resp = self.api_client.im.v1.message.reply(request)
        if not resp.success():
            logger.error(f"Card reply failed: {resp.code} {resp.msg}")
            return False
        return True

    # ── Message routing ─────────────────────────────────────────────────────

    def _on_message(self, data: P2ImMessageReceiveV1) -> None:
        msg    = data.event.message
        msg_id = msg.message_id

        if msg_id in self._processed:
            return
        self._processed.add(msg_id)
        if len(self._processed) > 1000:
            self._processed = set(list(self._processed)[-500:])

        if msg.message_type != "text":
            return

        try:
            text = json.loads(msg.content).get("text", "").strip()
        except Exception:
            return
        if not text:
            return

        chat_id = getattr(msg, "chat_id", "") or ""
        logger.info(f"[{chat_id}] Received: {text!r}")

        command, args = self._parse_command(text)

        if command == "query":
            self._handle_query(msg_id, args)
        elif command == "scan_analyze":
            self._handle_scan_analyze(msg_id)
        elif command == "scan":
            self._handle_scan(msg_id)
        elif command == "today":
            self._handle_today(msg_id)
        elif command == "watchlist_show":
            self._handle_watchlist_show(msg_id, chat_id)
        elif command == "watchlist_add":
            self._handle_watchlist_add(msg_id, chat_id, args)
        elif command == "watchlist_remove":
            self._handle_watchlist_remove(msg_id, chat_id, args)
        elif command == "watchlist_analyze":
            self._handle_watchlist_analyze(msg_id, chat_id)
        elif command == "help":
            self._handle_help(msg_id)
        else:
            # Bare ticker(s): NVDA  or  NVDA AAPL
            cleaned = re.sub(r'@\S+\s*', '', text).strip().upper()
            tickers = [t for t in cleaned.split() if re.match(r'^[A-Z]{1,5}$', t)]
            if tickers:
                self._handle_query(msg_id, " ".join(tickers[:MAX_QUERY_SYMBOLS]))

    def _parse_command(self, text: str) -> tuple[str, str]:
        # Strip @mention
        text = re.sub(r'@_user_\d+\s*', '', text).strip()
        text = re.sub(r'@\S+\s*', '', text).strip()
        lo   = text.lower()

        # ── EN commands ───────────────────────────────────────────
        if lo.startswith(("/query ", "/q ")):
            return "query", text.split(maxsplit=1)[1].strip().upper()
        if lo in ("/scan-analyze", "/sa"):
            return "scan_analyze", ""
        if lo in ("/scan", "/s"):
            return "scan", ""
        if lo in ("/today", "/t"):
            return "today", ""
        if lo in ("/help", "/h"):
            return "help", ""

        # Watchlist EN
        if lo.startswith("/watchlist"):
            rest = text[len("/watchlist"):].strip()
            return self._parse_watchlist_cmd(rest)

        # ── ZH commands ───────────────────────────────────────────
        if text.startswith("查询"):
            args = text.replace("查询", "", 1).strip().upper()
            return ("query", args) if args else ("help", "")
        if text.startswith("扫描分析"):
            return "scan_analyze", ""
        if text.startswith("扫描"):
            return "scan", ""
        if text.startswith("今日"):
            return "today", ""
        if text.startswith("帮助"):
            return "help", ""

        # Watchlist ZH
        if text.startswith("自选股"):
            rest = text[3:].strip()
            return self._parse_watchlist_cmd(rest, zh=True)

        return "", text

    def _parse_watchlist_cmd(self, rest: str, zh: bool = False) -> tuple[str, str]:
        lo = rest.lower()
        add_kw     = ("添加", "加") if zh else ("add",)
        remove_kw  = ("删除", "移除") if zh else ("remove", "rm", "del")
        analyze_kw = ("分析",) if zh else ("analyze", "run")

        if not rest:
            return "watchlist_show", ""
        if any(lo.startswith(k) for k in add_kw):
            sym = re.sub(r'[^\w]', ' ', rest).split()[-1].upper()
            return ("watchlist_add", sym) if re.match(r'^[A-Z]{1,5}$', sym) else ("watchlist_show", "")
        if any(lo.startswith(k) for k in remove_kw):
            sym = re.sub(r'[^\w]', ' ', rest).split()[-1].upper()
            return ("watchlist_remove", sym) if re.match(r'^[A-Z]{1,5}$', sym) else ("watchlist_show", "")
        if any(lo.startswith(k) for k in analyze_kw):
            return "watchlist_analyze", ""
        return "watchlist_show", ""

    # ── Concurrency helpers ─────────────────────────────────────────────────

    def _try_lock_symbols(self, symbols: list[str]) -> bool:
        """Return True and acquire locks, or False if any symbol already running."""
        with self._ip_lock:
            if any(s in self._in_progress for s in symbols):
                return False
            self._in_progress.update(symbols)
            return True

    def _unlock_symbols(self, symbols: list[str]):
        with self._ip_lock:
            self._in_progress.difference_update(symbols)

    # ── Handlers ────────────────────────────────────────────────────────────

    def _handle_query(self, msg_id: str, args: str):
        """Analyze 1-3 stocks with live progress updates."""
        raw_symbols = [s for s in args.split() if re.match(r'^[A-Z]{1,5}$', s)][:MAX_QUERY_SYMBOLS]
        if not raw_symbols:
            self._reply_text(msg_id, "❌ 无效的股票代码\n示例: 查询 NVDA  或  /query NVDA AAPL")
            return

        # Check for duplicates in-progress
        if not self._try_lock_symbols(raw_symbols):
            already = [s for s in raw_symbols if s in self._in_progress]
            self._reply_text(msg_id, f"⏳ {' · '.join(already)} 正在分析中，请等待结果")
            return

        count = len(raw_symbols)
        eta = "2-3分钟" if count == 1 else f"{count*2}-{count*3}分钟"
        self._reply_text(
            msg_id,
            f"🔍 开始分析 **{' · '.join(raw_symbols)}** ({count}只) · 预计{eta}\n"
            f"分析过程中将实时推送进度..."
        )

        def _do():
            try:
                from ..pipeline import AnalysisPipeline
                from .feishu import FeishuNotifier

                cfg = dict(self.config)
                cfg["language"] = "zh"
                cfg["watchlist"] = [{"symbol": s, "name": ""} for s in raw_symbols]

                progress = _Progress(self, msg_id)
                pipeline = AnalysisPipeline(cfg)
                notifier = FeishuNotifier(config=cfg)

                recommendations = []
                for stock in cfg["watchlist"]:
                    sym = stock["symbol"]
                    try:
                        rec = pipeline.analyze_stock(sym, "", on_progress=progress)
                        recommendations.append(rec)
                        self._reply_card(msg_id, notifier.build_card(rec))
                    except Exception as e:
                        logger.error(f"Query failed for {sym}: {e}", exc_info=True)
                        self._reply_text(msg_id, f"❌ {sym} 分析失败: {str(e)[:150]}")

                if len(recommendations) > 1:
                    self._reply_card(msg_id, _build_summary_card(recommendations))

            except Exception as e:
                logger.error(f"Query thread error: {e}", exc_info=True)
                self._reply_text(msg_id, f"❌ 分析出错: {str(e)[:200]}")
            finally:
                self._unlock_symbols(raw_symbols)

        threading.Thread(target=_do, daemon=True).start()

    def _handle_scan(self, msg_id: str):
        self._reply_text(msg_id, "🔍 正在扫描市场... 约30-60秒")

        def _do():
            try:
                from ..pipeline import AnalysisPipeline
                pipeline = AnalysisPipeline(self.config)
                results  = pipeline.run_scan()
                if results:
                    self._reply_card(msg_id, _build_scan_card(results))
                else:
                    self._reply_text(msg_id, "📭 扫描未发现符合条件的股票，当前市场机会较少")
            except Exception as e:
                logger.error(f"Scan failed: {e}", exc_info=True)
                self._reply_text(msg_id, f"❌ 扫描出错: {str(e)[:200]}")

        threading.Thread(target=_do, daemon=True).start()

    def _handle_scan_analyze(self, msg_id: str):
        self._reply_text(
            msg_id,
            "🚀 **扫描+深度分析** 已启动\n"
            "第①步：全市场扫描 (~30秒)\n"
            "第②步：对精选股票进行AI深度分析 (~5-10分钟)\n"
            "完成后将推送分析卡片..."
        )

        def _do():
            try:
                from ..pipeline import AnalysisPipeline
                from .feishu import FeishuNotifier

                cfg = dict(self.config)
                cfg["language"] = "zh"
                pipeline = AnalysisPipeline(cfg)
                notifier = FeishuNotifier(config=cfg)
                progress = _Progress(self, msg_id)

                # ① Scan
                scan_results = pipeline.run_scan()
                if not scan_results:
                    self._reply_text(msg_id, "📭 扫描未发现符合条件的股票")
                    return

                self._reply_card(msg_id, _build_scan_card(
                    scan_results,
                    title=f"🔍 扫描完成 · {len(scan_results)}只候选 · 开始深度分析",
                ))

                # ② Analyze
                pipeline.config["watchlist"] = [
                    {"symbol": r.symbol, "name": r.company_name} for r in scan_results
                ]
                recommendations = []
                for stock in pipeline.config["watchlist"]:
                    sym = stock["symbol"]
                    try:
                        rec = pipeline.analyze_stock(sym, stock["name"], on_progress=progress)
                        recommendations.append(rec)
                        self._reply_card(msg_id, notifier.build_card(rec))
                    except Exception as e:
                        logger.error(f"Scan-analyze failed for {sym}: {e}", exc_info=True)
                        self._reply_text(msg_id, f"❌ {sym} 分析失败: {str(e)[:150]}")

                if recommendations:
                    self._reply_card(msg_id, _build_summary_card(
                        recommendations, title="📋 扫描分析完成 · 汇总",
                    ))

            except Exception as e:
                logger.error(f"Scan+analyze failed: {e}", exc_info=True)
                self._reply_text(msg_id, f"❌ 扫描分析出错: {str(e)[:200]}")

        threading.Thread(target=_do, daemon=True).start()

    def _handle_today(self, msg_id: str):
        """Analyze the default watchlist from config."""
        watchlist = self.config.get("watchlist", [])
        if not watchlist:
            self._reply_text(msg_id, "❌ 配置文件中未设置自选股 (watchlist)")
            return

        symbols = [s["symbol"] for s in watchlist]
        if not self._try_lock_symbols(symbols):
            self._reply_text(msg_id, "⏳ 今日分析正在进行中，请稍候")
            return

        names = " · ".join(symbols)
        self._reply_text(
            msg_id,
            f"📅 **今日分析** 已启动 · {len(symbols)}只股票\n{names}\n预计{len(symbols)*2}-{len(symbols)*3}分钟..."
        )

        def _do():
            try:
                from ..pipeline import AnalysisPipeline
                from .feishu import FeishuNotifier

                cfg = dict(self.config)
                cfg["language"] = "zh"
                pipeline = AnalysisPipeline(cfg)
                notifier = FeishuNotifier(config=cfg)
                progress = _Progress(self, msg_id)

                recommendations = []
                for stock in watchlist:
                    sym = stock["symbol"]
                    try:
                        rec = pipeline.analyze_stock(sym, stock.get("name", ""), on_progress=progress)
                        recommendations.append(rec)
                        self._reply_card(msg_id, notifier.build_card(rec))
                    except Exception as e:
                        logger.error(f"Today failed for {sym}: {e}", exc_info=True)
                        self._reply_text(msg_id, f"❌ {sym} 分析失败: {str(e)[:150]}")

                if recommendations:
                    self._reply_card(msg_id, _build_summary_card(
                        recommendations, title="📅 今日分析汇总",
                    ))

            except Exception as e:
                logger.error(f"Today analysis failed: {e}", exc_info=True)
                self._reply_text(msg_id, f"❌ 今日分析出错: {str(e)[:200]}")
            finally:
                self._unlock_symbols(symbols)

        threading.Thread(target=_do, daemon=True).start()

    # ── Watchlist handlers ──────────────────────────────────────────────────

    def _handle_watchlist_show(self, msg_id: str, chat_id: str):
        lst = self._watchlist.get(chat_id)
        if not lst:
            self._reply_text(
                msg_id,
                "📋 自选股为空\n\n添加方式:\n  自选股 添加 NVDA\n  /watchlist add NVDA"
            )
            return
        lines = ["**📋 我的自选股**\n"]
        for i, sym in enumerate(lst, 1):
            lines.append(f"  {i}. **{sym}**")
        lines.append(f"\n共 {len(lst)} 只 · 发送「自选股 分析」进行深度分析")
        card = {
            "header": {"title": {"tag": "plain_text", "content": "📋 我的自选股"}, "template": "blue"},
            "elements": [{"tag": "markdown", "content": "\n".join(lines)}],
        }
        self._reply_card(msg_id, card)

    def _handle_watchlist_add(self, msg_id: str, chat_id: str, symbol: str):
        ok, msg = self._watchlist.add(chat_id, symbol)
        suffix = "\n发送「自选股」查看列表" if ok else ""
        self._reply_text(msg_id, msg + suffix)

    def _handle_watchlist_remove(self, msg_id: str, chat_id: str, symbol: str):
        ok, msg = self._watchlist.remove(chat_id, symbol)
        self._reply_text(msg_id, msg)

    def _handle_watchlist_analyze(self, msg_id: str, chat_id: str):
        lst = self._watchlist.get(chat_id)
        if not lst:
            self._reply_text(msg_id, "📋 自选股为空，请先添加股票\n示例: 自选股 添加 NVDA")
            return
        # Reuse _handle_query with all personal watchlist symbols
        self._handle_query(msg_id, " ".join(lst[:MAX_QUERY_SYMBOLS]))

    def _handle_help(self, msg_id: str):
        card = {
            "header": {
                "title": {"tag": "plain_text", "content": "📖 纳斯达克百万富翁 · 命令列表"},
                "template": "blue",
            },
            "elements": [
                {"tag": "markdown", "content": (
                    "**🔍 股票查询**\n"
                    "  `查询 NVDA` 或 `/query NVDA` — 深度分析单只股票\n"
                    "  `查询 NVDA AAPL TSLA` — 同时分析多只（最多3只）\n"
                    "  直接输入 `NVDA` — 快速查询\n"
                )},
                {"tag": "hr"},
                {"tag": "markdown", "content": (
                    "**📅 批量分析**\n"
                    "  `今日` 或 `/today` — 分析配置文件中的默认自选股\n"
                    "  `扫描分析` 或 `/scan-analyze` — 全市场扫描→深度分析精选 ⭐\n"
                    "  `扫描` 或 `/scan` — 仅扫描（不含AI分析）\n"
                )},
                {"tag": "hr"},
                {"tag": "markdown", "content": (
                    "**⭐ 个人自选股**\n"
                    "  `自选股` — 查看我的自选股\n"
                    "  `自选股 添加 NVDA` — 添加股票\n"
                    "  `自选股 删除 NVDA` — 删除股票\n"
                    "  `自选股 分析` — 分析我的自选股\n"
                )},
                {"tag": "hr"},
                {"tag": "markdown", "content": (
                    "⏱ **预计耗时**\n"
                    "  单股分析: 2-3分钟 | 扫描: 30-60秒 | 扫描+分析: 5-10分钟\n\n"
                    "📊 **分析内容**: 技术面 · 基本面 · 市场情绪 · 量化评分 · "
                    "哲学投资者视角 · 新手建议\n\n"
                    "_以上为AI辅助分析，不构成投资建议_"
                )},
            ],
        }
        self._reply_card(msg_id, card)

    # ── WebSocket entry ─────────────────────────────────────────────────────

    def run(self):
        event_handler = lark.EventDispatcherHandler.builder("", "") \
            .register_p2_im_message_receive_v1(self._on_message) \
            .build()

        ws_client = lark.ws.Client(
            self.app_id,
            self.app_secret,
            event_handler=event_handler,
            log_level=lark.LogLevel.WARNING,
        )

        logger.info("Feishu bot started (WebSocket mode). Listening for messages...")
        ws_client.start()


# ──────────────────────────────────────────────────────────────────────────────
# Card builders (module-level, reused by multiple handlers)
# ──────────────────────────────────────────────────────────────────────────────

def _build_scan_card(results, title: str = "🔍 市场扫描结果") -> dict:
    lines = [f"**{title}**\n"]
    for r in results:
        tags      = " ".join(f"`{t}`" for t in r.filter_tags)
        rsi_str   = f" RSI:{r.rsi_14:.0f}" if r.rsi_14 else ""
        score_str = f" 🎯**{r.scan_score:.0f}pt**" if r.scan_score else ""
        lines.append(
            f"**{r.symbol}** ${r.current_price:.2f} ({r.change_pct:+.1f}%) "
            f"Vol:{r.volume_ratio:.1f}x{rsi_str}{score_str}  {tags}"
        )
    return {
        "header": {"title": {"tag": "plain_text", "content": title}, "template": "purple"},
        "elements": [{"tag": "markdown", "content": "\n".join(lines)}],
    }


def _build_summary_card(recommendations, title: str = "📋 分析汇总") -> dict:
    lines = [f"**{title}**\n"]
    for rec in recommendations:
        e         = SIGNAL_EMOJI.get(rec.signal.value, "")
        target    = f" → ${rec.price_target:.2f}" if rec.price_target else ""
        quant     = f" Q:{rec.quant_score:.0f}" if rec.quant_score is not None else ""
        earn      = " ⏰" if rec.earnings_warning else ""
        regime    = ""
        if rec.market_regime:
            first = rec.market_regime.split("\n")[0]
            regime = f" [{first}]" if first else ""
        lines.append(
            f"{e} **{rec.symbol}** ${rec.current_price:.2f}{target} "
            f"| {rec.signal.value} ({rec.confidence:.0%}) "
            f"| Risk:{rec.risk_assessment.risk_level}{quant}{earn}{regime}"
        )
    lines.append("\n---\n_以上为AI辅助分析，不构成投资建议_")
    return {
        "header": {"title": {"tag": "plain_text", "content": title}, "template": "blue"},
        "elements": [{"tag": "markdown", "content": "\n".join(lines)}],
    }
