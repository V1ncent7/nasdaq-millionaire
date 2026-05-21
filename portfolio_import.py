"""Portfolio data import — CSV/Excel and screenshot recognition.

Supports:
  - CSV/Excel exports from Fidelity, Schwab, IBKR, Robinhood, TD Ameritrade,
    and any generic CSV that contains symbol + quantity + cost columns.
  - Screenshot recognition via the configured vision LLM (requires a
    vision-capable model endpoint such as doubao-vision or claude-3).

Usage (standalone):
    from portfolio_import import parse_holdings_file
    holdings, msg = parse_holdings_file(raw_b64_content, filename)
"""
from __future__ import annotations

import base64
import io
import json
import logging
import re
from pathlib import Path
from typing import Optional

import pandas as pd

logger = logging.getLogger(__name__)

# ── Theme constants (inline to avoid circular imports) ─────────────────────────
BG     = "#0d1117"
CARD   = "#161b22"
TEXT   = "#c9d1d9"
GREEN  = "#3fb950"
RED    = "#f85149"
GOLD   = "#d29922"
BLUE   = "#58a6ff"
BORDER = "#30363d"

# ── Money-market / cash symbols to skip ───────────────────────────────────────
_CASH_SYMBOLS = {
    "SPAXX", "FDRXX", "FZFXX", "FCASH", "FCMXX",
    "SWVXX", "SNVXX", "VMFXX", "VMMXX",
    "$$CASH", "USD", "CASH", "--",
}

# ── Column name fuzzy-matching maps ───────────────────────────────────────────
_SYMBOL_COLS  = ["symbol", "ticker", "sym", "stock", "security"]
_SHARES_COLS  = ["quantity", "qty", "shares", "units", "amount", "position"]

# Per-share cost columns (preferred — unambiguously per-share)
_COST_PER_SHARE_COLS = [
    "average cost per share", "avg cost per share", "cost per share",
    "average price", "avg price", "avg cost", "average cost",
    "cost/share", "avg_cost", "unit cost", "price paid",
    "book value per share",
]
# Total cost columns (need dividing by shares to get per-share)
_COST_TOTAL_COLS = [
    "cost basis total", "total cost basis", "total cost",
    "book value",
]
# Fallback — ambiguous; we'll auto-detect by magnitude
_COST_AMBIGUOUS_COLS = ["cost basis", "basis"]


def _fuzzy_match(header: str, candidates: list[str]) -> bool:
    h = header.lower().strip()
    return any(c in h for c in candidates)


def _clean_number(val) -> Optional[float]:
    """Strip currency symbols, commas, and percentage signs; return float or None."""
    if val is None or (isinstance(val, float) and pd.isna(val)):
        return None
    s = str(val).replace(",", "").replace("$", "").replace("%", "").strip()
    if s in ("", "--", "N/A", "n/a"):
        return None
    try:
        return float(s)
    except ValueError:
        return None


# ─────────────────────────────────────────────────────────────────────────────
# CSV / Excel parsing
# ─────────────────────────────────────────────────────────────────────────────

def _find_header_row(lines: list[str]) -> int:
    """Scan for the first row that looks like a CSV header (contains 'symbol'
    or 'ticker' case-insensitively).  Returns row index (0-based)."""
    for i, line in enumerate(lines[:25]):
        low = line.lower()
        if "symbol" in low or "ticker" in low:
            return i
    return 0


def _parse_csv_bytes(raw: bytes) -> tuple[list[dict], str]:
    """Parse raw CSV bytes into holdings.  Returns (holdings, status_message)."""
    text = raw.decode("utf-8", errors="replace")
    lines = text.splitlines()

    header_idx = _find_header_row(lines)
    csv_text = "\n".join(lines[header_idx:])

    try:
        df = pd.read_csv(io.StringIO(csv_text))
    except Exception as exc:
        return [], f"CSV parse error: {exc}"

    df.columns = [str(c).strip() for c in df.columns]

    # Map columns
    sym_col    = next((c for c in df.columns if _fuzzy_match(c, _SYMBOL_COLS)), None)
    shares_col = next((c for c in df.columns if _fuzzy_match(c, _SHARES_COLS)), None)

    # Detect cost column — prefer unambiguous per-share, then total, then ambiguous
    cost_col        = next((c for c in df.columns if _fuzzy_match(c, _COST_PER_SHARE_COLS)), None)
    cost_is_total   = False
    if cost_col is None:
        cost_col = next((c for c in df.columns if _fuzzy_match(c, _COST_TOTAL_COLS)), None)
        if cost_col:
            cost_is_total = True
    if cost_col is None:
        cost_col = next((c for c in df.columns if _fuzzy_match(c, _COST_AMBIGUOUS_COLS)), None)
        # Ambiguous — will auto-detect per-row below

    # Also look for current price column to help with magnitude check
    price_col = next((
        c for c in df.columns
        if any(p in c.lower() for p in ["last price", "current price", "price", "last"])
    ), None)

    if sym_col is None:
        return [], "Could not detect a Symbol/Ticker column in the CSV."

    holdings: list[dict] = []
    skipped = 0

    for _, row in df.iterrows():
        sym = str(row[sym_col]).strip().upper()
        if not sym or sym in _CASH_SYMBOLS or sym.startswith("--"):
            skipped += 1
            continue
        if re.search(r"total|subtotal|summary|account", sym, re.I):
            skipped += 1
            continue

        shares   = _clean_number(row[shares_col]) if shares_col else None
        raw_cost = _clean_number(row[cost_col])   if cost_col   else None
        price    = _clean_number(row[price_col])  if price_col  else None

        avg_cost = raw_cost
        if avg_cost is not None and shares and shares > 0:
            if cost_is_total:
                # Explicitly total cost column — divide
                avg_cost = avg_cost / shares
            elif price is not None and price > 0:
                # Heuristic: decide if raw value is per-share or total cost.
                # Compare how close each interpretation is to the current price:
                #   ratio_direct = raw / price  (treating as per-share)
                #   ratio_divided = (raw/shares) / price  (treating as total)
                # If treating as per-share is >2× more distorted than treating
                # as total, and the total interpretation lands within 3× of the
                # current price, we assume it is a total figure.
                ratio_direct  = avg_cost / price
                ratio_divided = (avg_cost / shares) / price
                dist_direct   = abs(ratio_direct  - 1.0)
                dist_divided  = abs(ratio_divided - 1.0)
                if (
                    ratio_direct > 2.0            # raw >> price → suspicious
                    and dist_divided < dist_direct  # dividing lands closer to price
                    and 0.1 <= ratio_divided <= 5.0  # sanity: still a plausible price
                ):
                    avg_cost = avg_cost / shares

        holdings.append({
            "symbol":   sym,
            "shares":   round(shares, 6)   if shares   is not None else 0,
            "avg_cost": round(avg_cost, 4) if avg_cost is not None else 0,
        })

    msg_parts = [f"Imported {len(holdings)} position(s) from CSV"]
    if skipped:
        msg_parts.append(f"({skipped} cash/header rows skipped)")
    if shares_col is None:
        msg_parts.append("⚠ Shares column not detected — set manually")
    if cost_col is None:
        msg_parts.append("⚠ Cost column not detected — set manually")

    return holdings, " · ".join(msg_parts)


def _parse_excel_bytes(raw: bytes) -> tuple[list[dict], str]:
    """Parse raw Excel bytes.  Tries each sheet; uses first sheet with a
    recognisable symbol column."""
    try:
        xl = pd.ExcelFile(io.BytesIO(raw))
    except Exception as exc:
        return [], f"Excel parse error: {exc}"

    for sheet in xl.sheet_names:
        df = xl.parse(sheet, header=None)
        # Find header row within this sheet
        header_idx = 0
        for i, row_vals in df.iterrows():
            row_str = " ".join(str(v).lower() for v in row_vals)
            if "symbol" in row_str or "ticker" in row_str:
                header_idx = i
                break
        df.columns = df.iloc[header_idx]
        df = df.iloc[header_idx + 1:].reset_index(drop=True)
        df.columns = [str(c).strip() for c in df.columns]

        sym_col = next((c for c in df.columns if _fuzzy_match(c, _SYMBOL_COLS)), None)
        if sym_col is None:
            continue

        # Reuse CSV path by converting to CSV string
        csv_str = df.to_csv(index=False)
        return _parse_csv_bytes(csv_str.encode())

    return [], "No sheet with a Symbol/Ticker column found in the Excel file."


# ─────────────────────────────────────────────────────────────────────────────
# Screenshot / image recognition
# ─────────────────────────────────────────────────────────────────────────────

_VISION_PROMPT = """You are a financial data extraction assistant.
The attached image shows a brokerage account holdings / positions page.
Extract each stock holding and return ONLY a JSON array with this exact schema:

[
  {"symbol": "AAPL", "shares": 10, "avg_cost": 150.25},
  ...
]

Rules:
- Use the official ticker symbol (uppercase, no suffixes like .US).
- "shares" is the number of shares/units held (numeric, not a string).
- "avg_cost" is the average cost per share in USD (numeric). If not shown, use 0.
- Skip cash, money market funds, and bonds.
- Return ONLY the JSON array — no explanation, no markdown code fences.
"""


def _call_vision_llm(img_b64: str, media_type: str) -> tuple[list[dict], str]:
    """Send image to the configured LLM and parse the JSON response."""
    import sys
    sys.path.insert(0, str(Path(__file__).parent))

    try:
        from src.config import load_and_validate_config
        cfg = load_and_validate_config("config/settings.yaml")
        provider = cfg.get("llm", {}).get("provider", "volcengine")
    except Exception:
        provider = "volcengine"

    # ── Volcengine (OpenAI-compatible) ─────────────────────────────────────
    if provider == "volcengine":
        import os
        from openai import OpenAI

        api_key  = os.environ.get("ARK_API_KEY") or os.environ.get("VOLCENGINE_API_KEY", "")
        base_url = os.environ.get("ARK_BASE_URL", "https://ark.cn-beijing.volces.com/api/v3")
        # Use vision model — try env override, fall back to vision endpoint
        model = (
            os.environ.get("ARK_VISION_ENDPOINT_ID")
            or os.environ.get("ARK_VISION_MODEL", "doubao-vision-pro-32k")
        )

        client = OpenAI(api_key=api_key, base_url=base_url)
        response = client.chat.completions.create(
            model=model,
            messages=[{
                "role": "user",
                "content": [
                    {"type": "text",        "text": _VISION_PROMPT},
                    {"type": "image_url",   "image_url": {
                        "url": f"data:{media_type};base64,{img_b64}",
                    }},
                ],
            }],
            max_tokens=1024,
            temperature=0,
        )
        raw = response.choices[0].message.content or ""

    # ── Claude / Anthropic ─────────────────────────────────────────────────
    elif provider == "claude":
        import anthropic
        import os

        client = anthropic.Anthropic(api_key=os.environ.get("ANTHROPIC_API_KEY", ""))
        msg = client.messages.create(
            model="claude-opus-4-5",
            max_tokens=1024,
            messages=[{
                "role": "user",
                "content": [
                    {"type": "image",  "source": {
                        "type":       "base64",
                        "media_type": media_type,
                        "data":       img_b64,
                    }},
                    {"type": "text",   "text": _VISION_PROMPT},
                ],
            }],
        )
        raw = msg.content[0].text

    else:
        return [], f"Vision not supported for provider '{provider}'."

    # ── Parse JSON ─────────────────────────────────────────────────────────
    # Strip accidental markdown fences
    raw = re.sub(r"```(?:json)?", "", raw).strip()
    data = json.loads(raw)
    if not isinstance(data, list):
        return [], "LLM returned unexpected format (not a JSON array)."

    holdings = []
    for item in data:
        sym = str(item.get("symbol", "")).strip().upper()
        if not sym or sym in _CASH_SYMBOLS:
            continue
        holdings.append({
            "symbol":   sym,
            "shares":   float(item.get("shares", 0) or 0),
            "avg_cost": float(item.get("avg_cost", 0) or 0),
        })

    return holdings, f"Screenshot recognition: extracted {len(holdings)} position(s)"


# ─────────────────────────────────────────────────────────────────────────────
# Public API
# ─────────────────────────────────────────────────────────────────────────────

def parse_holdings_file(
    content_b64: str,
    filename: str,
) -> tuple[list[dict], str]:
    """Dispatch to the correct parser based on file extension / MIME type.

    ``content_b64`` is the raw base64-encoded file content as supplied by
    Dash's ``dcc.Upload`` component (format ``data:<mime>;base64,<data>``).

    Returns ``(holdings, status_message)``.
    """
    # Strip the data-URL prefix that Dash prepends
    if "," in content_b64:
        header, b64_data = content_b64.split(",", 1)
    else:
        header, b64_data = "", content_b64

    raw_bytes = base64.b64decode(b64_data)
    ext = Path(filename).suffix.lower()

    if ext in (".csv", ".txt"):
        return _parse_csv_bytes(raw_bytes)

    if ext in (".xls", ".xlsx"):
        return _parse_excel_bytes(raw_bytes)

    if ext in (".png", ".jpg", ".jpeg", ".webp", ".gif"):
        media_type = {
            ".png":  "image/png",
            ".jpg":  "image/jpeg",
            ".jpeg": "image/jpeg",
            ".webp": "image/webp",
            ".gif":  "image/gif",
        }.get(ext, "image/png")
        try:
            return _call_vision_llm(b64_data, media_type)
        except Exception as exc:
            logger.error("Vision LLM failed: %s", exc)
            return [], (
                f"Screenshot recognition failed: {exc}. "
                "Tip: set ARK_VISION_ENDPOINT_ID in .env to a vision-capable model, "
                "or export your positions as CSV instead."
            )

    return [], f"Unsupported file type '{ext}'. Use CSV, Excel, PNG, or JPG."


# ─────────────────────────────────────────────────────────────────────────────
# Dash UI section (imported by portfolio_tab.py)
# ─────────────────────────────────────────────────────────────────────────────

def build_import_section() -> "dbc.Card":
    """Return the import card UI component."""
    from dash import dcc, html
    import dash_bootstrap_components as dbc

    return dbc.Card([
        dbc.CardBody([
            dbc.Row([
                dbc.Col(
                    html.H6(
                        "Import Holdings",
                        style={"color": GOLD, "fontWeight": 600, "marginBottom": "0"},
                    ),
                    width="auto",
                ),
                dbc.Col(
                    html.P(
                        "Drag & drop or click to upload  ·  "
                        "CSV/Excel from any broker  ·  "
                        "or a screenshot (PNG/JPG) for AI recognition",
                        style={
                            "color": TEXT, "fontSize": "11px",
                            "marginBottom": 0, "opacity": "0.7",
                        },
                    ),
                    className="d-flex align-items-center",
                ),
            ], align="center", className="mb-3"),

            dcc.Upload(
                id="portfolio-upload",
                children=html.Div([
                    html.Span("📂 ", style={"fontSize": "20px"}),
                    html.Span(
                        "Drop file here or ",
                        style={"color": TEXT, "fontSize": "13px"},
                    ),
                    html.A(
                        "browse",
                        style={"color": BLUE, "fontSize": "13px", "cursor": "pointer"},
                    ),
                    html.Br(),
                    html.Span(
                        "Supported: CSV · Excel (.xlsx) · Screenshot (.png/.jpg)",
                        style={"color": TEXT, "fontSize": "11px", "opacity": "0.6"},
                    ),
                ]),
                style={
                    "width": "100%",
                    "borderWidth": "1px",
                    "borderStyle": "dashed",
                    "borderRadius": "8px",
                    "borderColor": BORDER,
                    "textAlign": "center",
                    "padding": "20px 12px",
                    "cursor": "pointer",
                    "backgroundColor": BG,
                },
                multiple=False,
            ),

            html.Div(
                id="import-status",
                style={
                    "marginTop": "10px",
                    "fontSize": "12px",
                    "fontFamily": "JetBrains Mono, monospace",
                    "color": TEXT,
                    "minHeight": "18px",
                },
            ),

            dbc.Row([
                dbc.Col(
                    html.Details([
                        html.Summary(
                            "📋 Broker CSV export instructions",
                            style={"cursor": "pointer", "color": BLUE,
                                   "fontSize": "12px", "marginTop": "10px"},
                        ),
                        html.Ul([
                            html.Li("Fidelity: Accounts → Portfolio → Download (CSV)"),
                            html.Li("Schwab: Accounts → Positions → Export"),
                            html.Li("IBKR: Reports → Statements → Activity → Positions (CSV)"),
                            html.Li("TD Ameritrade: My Account → Balances → Export"),
                            html.Li("Robinhood: Account → Statements → Export"),
                            html.Li("Generic: Any CSV with Symbol, Quantity, and Cost columns"),
                        ], style={"fontSize": "11px", "color": TEXT, "opacity": "0.75",
                                  "marginTop": "6px", "paddingLeft": "16px"}),
                    ]),
                ),
            ], className="mt-1"),
        ]),
    ], style={
        "backgroundColor": CARD,
        "border": f"1px solid {BORDER}",
        "borderRadius": "8px",
        "marginBottom": "16px",
    })


def register_import_callbacks(app: "dash.Dash") -> None:
    """Register the file-upload callback on the Dash app."""
    from dash import Input, Output, State

    @app.callback(
        Output("portfolio-table", "data", allow_duplicate=True),
        Output("import-status", "children"),
        Output("import-status", "style"),
        Input("portfolio-upload", "contents"),
        State("portfolio-upload", "filename"),
        State("portfolio-table", "data"),
        prevent_initial_call=True,
    )
    def handle_upload(contents, filename, current_data):
        base_style = {
            "marginTop": "10px",
            "fontSize": "12px",
            "fontFamily": "JetBrains Mono, monospace",
            "minHeight": "18px",
        }
        if not contents or not filename:
            return current_data, "", {**base_style, "color": TEXT}

        holdings, msg = parse_holdings_file(contents, filename)

        if not holdings:
            return current_data, f"⚠ {msg}", {**base_style, "color": RED}

        # Merge: keep existing rows for symbols not in the import,
        # overwrite/add rows for imported symbols
        existing = {
            str(r.get("symbol", "")).upper(): r
            for r in (current_data or [])
        }
        for h in holdings:
            existing[h["symbol"]] = h

        merged = list(existing.values())
        return merged, f"✓ {msg}", {**base_style, "color": GREEN}
