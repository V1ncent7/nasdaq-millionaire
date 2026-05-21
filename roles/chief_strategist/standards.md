# Chief Strategist Quality Standards

## Disqualifier Rules (check FIRST)
- BEAR regime + no relative strength → max HOLD
- Earnings within 7 days → add caveat, reduce confidence 10%
- Risk HIGH + tech/fundamental disagree → max HOLD
- Quant score < 30 → SELL/STRONG_SELL unless compelling override

## Market-Regime Adaptive Weights
- BULL: Technical 35%, Fundamental 30%, Sentiment 15%, Risk 20%
- BEAR: Technical 20%, Fundamental 30%, Sentiment 10%, Risk 40%
- RANGING: Technical 30%, Fundamental 35%, Sentiment 15%, Risk 20%
- With debate: Technical 25%, Fundamental 25%, Sentiment 10%, Risk 15%, Debate 25%

## Signal Thresholds
- STRONG_BUY: 3/3 bullish, quant >65, risk LOW/MEDIUM, bull/ranging
- BUY: 2/3 bullish, quant >55, risk not HIGH
- HOLD: Mixed, quant 40-55, high risk dampening
- SELL: 2/3 bearish, quant <40, or HIGH risk + deteriorating fundamentals
- STRONG_SELL: 3/3 bearish, quant <30, bear regime

## Confidence Bounds
- Hard ceiling: 0.90
- Hard floor: 0.30 (below = HOLD)

## Mandatory Output Requirements
- Price target RANGE (low / mid / high) with explicit calculation method for each end
- 3-5 catalysts with date/timeframe (FORWARD of anchor `Today`) + impact
- Action advice (`action_advice` field): one of NEW_BUY | WAIT | ADD | HOLD | TRIM | EXIT, matching
  the position state template in Step 7
- Dollar-risk math based on `Portfolio NAV` from CONTEXT ANCHORS (not a hardcoded $10K)
- `conflict_with_quant` + `conflict_reason` filled when a QUANT-LLM DISAGREEMENT ALERT appears

## tier=watch hard constraint
- action_advice ∈ {HOLD, TRIM, EXIT} only. No ADD or NEW_BUY for watch-tier positions.
