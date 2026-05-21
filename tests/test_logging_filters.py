"""Tests for the benign-yfinance log suppressor.

The filter demotes known-benign ERROR records emitted by yfinance to DEBUG,
keeping operator log files clean without masking real failures.
"""

import logging

import pytest

from src.logging_filters import install_benign_yfinance_suppressor


@pytest.fixture(autouse=True)
def _reset_installed_flag(monkeypatch):
    """Each test installs fresh; reset the module-level guard."""
    import src.logging_filters as lf
    monkeypatch.setattr(lf, "_INSTALLED", False, raising=True)
    # Remove any filters on the yfinance logger left behind from other tests.
    yf_logger = logging.getLogger("yfinance")
    for flt in list(yf_logger.filters):
        yf_logger.removeFilter(flt)


def _capture(logger_name: str, caplog: pytest.LogCaptureFixture) -> logging.Logger:
    logger = logging.getLogger(logger_name)
    logger.setLevel(logging.DEBUG)
    caplog.set_level(logging.ERROR, logger=logger_name)
    return logger


@pytest.mark.parametrize("msg", [
    'HTTP Error 404: {"quoteSummary":{"result":null,"error":{"code":"Not Found"}}}',
    "No fundamentals data found for symbol: KWEB",
    "XLE: No earnings dates found, symbol may be delisted",
    'HTTP Error 401: {"finance":{"error":{"code":"Unauthorized","description":"Invalid Crumb"}}}',
])
def test_benign_error_suppressed(msg, caplog):
    install_benign_yfinance_suppressor()
    logger = _capture("yfinance", caplog)
    logger.error(msg)
    # Filter returned False → record dropped from default handler.
    assert not any(r.levelno >= logging.ERROR for r in caplog.records), (
        f"benign ERROR leaked through: {msg}"
    )


def test_real_error_passes_through(caplog):
    install_benign_yfinance_suppressor()
    logger = _capture("yfinance", caplog)
    logger.error("HTTP Error 500: Internal Server Error (real failure)")
    assert any(r.levelno >= logging.ERROR for r in caplog.records), (
        "genuine ERROR was incorrectly suppressed"
    )


def test_below_error_level_unaffected(caplog):
    install_benign_yfinance_suppressor()
    logger = _capture("yfinance", caplog)
    caplog.set_level(logging.DEBUG, logger="yfinance")
    # A WARNING with a benign pattern should pass through unchanged —
    # the filter only acts on ERROR or above.
    logger.warning("HTTP Error 404: quoteSummary (downgraded upstream)")
    assert any(
        r.levelno == logging.WARNING and "quoteSummary" in r.getMessage()
        for r in caplog.records
    )


def test_install_is_idempotent():
    install_benign_yfinance_suppressor()
    install_benign_yfinance_suppressor()
    install_benign_yfinance_suppressor()
    yf_logger = logging.getLogger("yfinance")
    # Exactly one filter attached regardless of call count.
    assert sum(
        1 for f in yf_logger.filters
        if f.__class__.__name__ == "_BenignYFinanceFilter"
    ) == 1
