"""Shared logging filters for noisy third-party libraries.

These filters let entry points (cron scripts, verification tools) opt in to
suppressing log records that are known-benign AND already handled by the
pipeline's own try/except layer.

Side-effect: `install_benign_yfinance_suppressor()` mutates the global
`yfinance` logger. Entry points should call it explicitly once at startup;
tests must not call it so that legitimate regressions remain visible.
"""

from __future__ import annotations

import logging
import re
from typing import Final

# Message substrings that are always benign: yfinance internally retries or
# the pipeline's gating logic already skips the symbol. Patterns are compiled
# once at import time.
_BENIGN_PATTERNS: Final[tuple[re.Pattern[str], ...]] = (
    # ETF / index fundamentals lookup — we intentionally skip these via
    # `_INDEX_SYMBOLS` in pipeline.py but yfinance still makes the request.
    re.compile(r"HTTP Error 404.*quoteSummary"),
    re.compile(r"No fundamentals data found for symbol"),
    re.compile(r"No earnings dates found, symbol may be delisted"),
    # Yahoo crumb refresh under concurrent load — yfinance's internal
    # retry handles the fallback transparently.
    re.compile(r"HTTP Error 401.*Invalid Crumb"),
)


class _BenignYFinanceFilter(logging.Filter):
    """Demote matching ERROR records to DEBUG so INFO-level handlers skip them."""

    def filter(self, record: logging.LogRecord) -> bool:  # noqa: D401
        if record.levelno < logging.ERROR:
            return True
        message = record.getMessage()
        for pat in _BENIGN_PATTERNS:
            if pat.search(message):
                record.levelno = logging.DEBUG
                record.levelname = "DEBUG"
                return False  # drop from default handler
        return True


_INSTALLED: bool = False


def install_benign_yfinance_suppressor() -> None:
    """Attach the benign-pattern filter to yfinance's logger.

    Idempotent — repeated calls are no-ops so modules can invoke it from
    multiple entry points without worrying about duplicate filters.
    """
    global _INSTALLED
    if _INSTALLED:
        return
    logging.getLogger("yfinance").addFilter(_BenignYFinanceFilter())
    _INSTALLED = True
