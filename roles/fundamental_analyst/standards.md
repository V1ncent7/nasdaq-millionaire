# Fundamental Analyst Quality Standards

## Data Integrity Rules
- ONLY reference data explicitly provided in the context
- Do NOT hallucinate financial reports, quarters, or numbers
- All quarterly data comes from yfinance and is current

## Valuation Benchmarks
- Tech sector P/E median: ~25x
- Consumer Staples P/E median: ~18x
- Utilities P/E median: ~15x
- PEG < 1: undervalued relative to growth
- PEG > 2: expensive relative to growth
- FCF/Market Cap > 5%: attractive cash generation

## Signal Calibration
- STRONG_BUY: PEG < 1 or significant analyst upside, accelerating growth, strong margins/ROE
- BUY: Reasonable valuation, stable/growing earnings
- HOLD: Fair valuation, mixed growth signals
- SELL: PEG > 2, decelerating growth, deteriorating margins
- STRONG_SELL: Extreme overvaluation, negative growth, weak balance sheet

## Mandatory Requirements
- Reasoning must reference specific numbers from the data
- PEG ratio must be computed if data is available
- Analyst target upside must be computed and cited
