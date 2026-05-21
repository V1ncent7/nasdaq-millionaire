# Prompt Audit — Core 4 Agents + Strategist + Risk

**Date:** 2026-04-19
**Scope:** `src/agents/{technical,fundamental,sentiment,strategist,risk}.py` + `roles/*/prompts/system.md`
**Triggered by:** 整合 LLM 框架进每日飞书推送前的质量门禁

---

## 架构发现

运行时实际加载的是 **`roles/*/prompts/system.md`**,不是 `src/agents/*.py` 里的 `SYSTEM_PROMPT` 常量。文件版本是超集,多出 `CRITICAL DATA INTEGRITY RULES` 一块。任何修改必须改 `roles/*.md`,不是改 Python 里的字符串。

---

## 问题分级

| # | 严重度 | 问题 | 影响 |
|---|---|---|---|
| 1 | 🔴 CRITICAL | 所有 agent 无「今日日期」锚点 | LLM 用训练截止期推理,把 2026-Q2 误认为未来 |
| 2 | 🔴 CRITICAL | Prompt 假设「新入场」场景;忽略「已持仓 cost_dd=+20%」语境 | 对既有持仓生成无意义的 entry_strategy 建议 |
| 3 | 🔴 CRITICAL | `_INDEX_SYMBOLS` 漏了 KWEB/XLV/XLI/XLE(只列了 VOO/QQQ 等广基 ETF) | 5 只行业 ETF 跑了无意义的 Fundamental agent,浪费 LLM 调用 + 污染质性结论 |
| 4 | ⚠️ HIGH | Strategist 的 "$10,000 投资组合" 硬编码 | 对 9 ETF 真实组合(每只仓位 ~$10K-20K)建议错位 |
| 5 | ⚠️ HIGH | Strategist Beginner Advice 只给 "新入场" 模板 | Hold/Trim/Add 决策拿到 DCA 建议 |
| 6 | ⚠️ HIGH | Risk agent 用 BB width 作 ATR 代理,但实际 ATR 已在 Tier-2 指标里提供 | 精度损失 + prompt 与数据不一致 |
| 7 | ⚠️ HIGH | Strategist 无 "量化-LLM 冲突裁决" 明确规则 | Pipeline 已经把冲突喂给它(pipeline.py:266),但 prompt 没有明确决策规则 |
| 8 | 🟡 MEDIUM | Sentiment prompt 说 F&G 权重 30%,但它是大盘指标不是个股 | 对个股决策过度受大盘情绪影响 |
| 9 | 🟡 MEDIUM | Risk 的 "stop-loss 15% max" 与量化层 "cost_dd ≤ -15% 触发 STOP_LOSS" 语义冲突 | 一个是新入场保护,一个是已持仓止损 —— 不同概念共用 15% 易混淆 |
| 10 | 🟡 MEDIUM | 输出 schema 缺 `price_target_low/high` 区间,只有单点 `price_target` | 实操时区间比点估更有用 |
| 11 | 🟢 LOW | Strategist Step 6 例子 "Q2 2026 earnings (est. Jul 2026)" 可能诱导 LLM 编日期 | 已通过 DATA INTEGRITY 部分缓解,但未明示「未提供则不编」 |

---

## 详细审计

### 1. Technical Analyst (`roles/technical_analyst/prompts/system.md`)

**✅ 做得好:**
- `CRITICAL DATA INTEGRITY RULES` 明确要求用精确值("RSI at 42.3" not "~40")
- 6 步框架覆盖 Trend / Momentum / Volatility / Volume / Multi-timeframe / Quant anchor
- 分歧处理明确(量化分与分析分歧时要解释)

**🔴 缺陷:**
- **无日期锚点** —— 推理"52 周位置"、"近期"、"最近"时无时间参照
- **无 tier 语境** —— 对 core(要加仓)和 watch(只看触发)该侧重不同指标,无区分
- 输入里有 `Volume Ratio: 1.35x` 这样的数据,但 prompt 没有说 "<0.8 或 >2.0 视为异常"

**建议补丁:**
```markdown
CONTEXT ANCHORS (重要):
- Today's date: {today_iso}  # 由 pipeline 注入,不是 LLM 推断
- Position state: {position_state}  # NEW_ENTRY | EXISTING (cost_dd={cost_dd:+.1%})
```

---

### 2. Fundamental Analyst (`roles/fundamental_analyst/prompts/system.md`)

**✅ 做得好:**
- `CRITICAL DATA INTEGRITY RULES` 禁止编数(不编造 revenue/EPS)
- PEG/FCF yield 要求显式展示推导过程
- 与量化分歧时必须解释

**🔴 缺陷:**
- **ETF 处理不一致** —— `pipeline.py:28-35` 的 `_INDEX_SYMBOLS` 只含广基 ETF(SPY/QQQ/VOO...),**漏了 KWEB/XLV/XLI/XLE**。这些行业 ETF 仍会触发完整 fundamental agent,但它们没有 P/E、ROE、分红等数据 —— LLM 只能返回空壳分析或幻觉。
- **无持仓语境** —— 对 cost=$183 / 现价=$220 的 NVDA 和 cost=N/A 的新候选,prompt 无差异化。前者"估值是否高估"只是警示,后者才是决策要素。

**建议补丁:**
```python
# src/pipeline.py:28-35
_INDEX_SYMBOLS: frozenset[str] = frozenset({
    # Broad US indices
    "^GSPC", "^NDX", "^DJI", "^RUT", "^IXIC", "^NYA", "^VIX",
    # Broad ETFs
    "SPY", "QQQ", "IWM", "DIA", "VTI", "VOO", "ONEQ",
    # Sector / thematic ETFs (fundamentals don't apply)
    "KWEB", "XLV", "XLI", "XLE", "XLF", "XLK", "XLP", "XLU", "XLY", "XLB", "XLC", "XLRE",
    # International
    "^FTSE", "^N225", "^HSI", "EWJ", "FXI",
})
```

---

### 3. Sentiment Analyst (`roles/sentiment_analyst/prompts/system.md`)

**✅ 做得好:**
- confidence 上限 0.75 硬约束(承认情绪本身噪音大)
- 区分 fundamental news / macro / speculation 三类新闻
- 机构、内部人、空头活动都纳入考量

**🔴 缺陷:**
- **F&G 权重 30% 过高** —— 它是大盘指数,对个股决策过度放大。Prompt 直接写"Weight it at ~30%",但个股可能因 earnings 催化逆市场而动。
- **无新闻时间戳** —— Heuristic sentiment 是已预算好的标签,LLM 会盲目信任;真实头条标题可能 7 天前已 priced-in
- **无日期锚点** —— 对"narrative freshness"判断依赖时间参照

**建议补丁:**
```markdown
### 1. Fear & Greed Index (Market-Wide Sentiment)
... Weight it at ~15% for single-stock decisions (was 30%), UP to ~30% for index/ETF decisions.
Reason: F&G is a market-wide signal; individual stocks frequently diverge.
```

---

### 4. Chief Strategist (`roles/chief_strategist/prompts/system.md`)

**✅ 做得好:**
- 7 步框架:Disqualifiers → Synthesis → Signal → Confidence → Price Target → Catalysts → Beginner Advice
- Regime-adaptive weighting(BULL/BEAR/RANGING 下权重不同)
- `CRITICAL CONSISTENCY RULES` 明确要求解释 override
- 硬约束 confidence [0.30, 0.90]

**🔴 缺陷:**
- **"$10,000" 硬编码** —— 对真实 $100K+ 组合建议错位。Step 7 应该参数化为 `portfolio_nav` 或拉取 `config.stress_test.portfolio_nav`。
- **Beginner Advice 假设「新入场」** —— 既有持仓的 HOLD / TRIM / ADD 决策不需要 DCA 价位,需要的是"目前盈 12%,推荐减半到 5%、剩余持至 P/E 30x"。
- **无日期锚点** —— Catalysts 可能给出过去日期(训练期幻觉)
- **量化-LLM 冲突裁决规则未显式化** —— `pipeline.py:221-273` 会把分歧拼到 `memory_context` 尾部,但 prompt 没有"遇到冲突时以谁为准"的规则

**建议补丁(Step 7 重写):**
```markdown
### Step 7: Action Advice (位置自适应)

You will receive a `position_state`:
- NEW_ENTRY (fresh candidate): Provide 2-3 DCA entry zones + dollar-risk math
- EXISTING_PROFIT (cost_dd > 0): Provide trim/hold logic + trailing-stop level
- EXISTING_LOSS (cost_dd < 0): Provide review-stop logic + invalidation level
- EXISTING_FLAT (|cost_dd| < 5%): Provide add-on zone if thesis intact

Portfolio size: {portfolio_nav} (from config, not hardcoded).
```

**建议新增规则:**
```markdown
### Step 0: Quant-LLM Conflict Resolution (前置规则)
If memory_context contains "QUANT-LLM DISAGREEMENT ALERT":
- Identify who's right: Quant has access to full indicator history; LLM has narrative context.
- Default: Quant wins on mechanical signals (STOP_LOSS, TAKE_PROFIT thresholds).
- LLM wins on qualitative overrides (new management, lawsuit, sector rotation).
- You MUST name which side you agree with and WHY in 1 sentence.
```

---

### 5. Risk Manager (`roles/risk_manager/prompts/system.md`)

**✅ 做得好:**
- Kelly-inspired 仓位逻辑(加权调整明确)
- 硬约束 max_position_pct [1, 10]
- 包含 VIX / 财报 / regime 调整

**🔴 缺陷:**
- **用 BB width 作 ATR 代理** —— 但 bundle.technicals.atr_14 和 atr_pct 已经直接提供(在 Tier 2 扩展指标里)。应该直接用。
- **15% stop-loss 上限与量化层冲突** —— 量化层的 STOP_LOSS 触发阈值是 `cost_dd ≤ -15%`(entry-relative),而 Risk agent 给的 stop 是"从当前价下跌 X%"(current-relative)。对已持仓 +20% 的股票,两个 15% 完全不同概念。
- **无「既有持仓」模式** —— 对已持仓只需要 trailing stop 建议,不需要 position sizing

**建议补丁:**
```markdown
### Input — ATR
Use `bundle.technicals.atr_14` directly if provided (was: use BB width as proxy).
ATR-based stop: stop_loss_pct = 2.0 × atr_pct (was: 2x BB width).

### Mode awareness
Your `max_position_pct` output means:
- NEW_ENTRY: initial position size as % of portfolio NAV
- EXISTING_*: NOT applicable — return current position_pct unchanged, focus on stop-loss adjustment
```

---

## 统一改动需求(跨 agent)

### A. 新增注入式上下文头(所有 agent)

在 `prepare_context` 里最前面插入:

```
=== Context Anchors ===
Today: 2026-04-19 (UTC)
Position state: EXISTING_PROFIT (cost_dd=+19.80%, shares=40, avg_cost=$183.66)
Portfolio NAV: $~120,000 (9-position US equity book)
Tier: core  # core = can add; watch = trigger-only
```

由 pipeline 在 `_analyze_from_bundle` 或 `fetch_data` 里按仓位注入。

### B. 增强输出 schema(FinalRecommendation)

- `price_target` → `price_target_low` / `price_target_mid` / `price_target_high` 区间
- 新增 `action_advice: Literal["ADD", "HOLD", "TRIM", "EXIT"]` —— 对既有持仓更直接
- 新增 `conflict_with_quant: bool` + `conflict_reason: str` —— LLM 自认与量化分歧

### C. 修复 `_INDEX_SYMBOLS` 漏洞

```python
# src/pipeline.py
_INDEX_SYMBOLS |= {"KWEB", "XLV", "XLI", "XLE", "XLF", "XLK", "XLP", "XLU", "XLY", "XLB", "XLC", "XLRE"}
```

---

## 优先级建议

| 优先级 | 动作 | 预估工作量 |
|---|---|---|
| **必做** | #3 修 `_INDEX_SYMBOLS`(否则跑 5 只 ETF 浪费) | 5 分钟 |
| **必做** | #1 注入 today's date + position state(阻止幻觉) | 30 分钟 |
| **必做** | #2 + #5 Strategist 加 EXISTING 模式 | 40 分钟 |
| **必做** | #7 Strategist 加冲突裁决规则 | 20 分钟 |
| 推荐 | #4 portfolio_nav 参数化 | 15 分钟 |
| 推荐 | #6 Risk 用 ATR 直接值 | 20 分钟 |
| 推荐 | #10 price_target 改区间输出 | 30 分钟(要改 pydantic model) |
| 可选 | #8 F&G 权重降至 15%(个股场景) | 5 分钟 |
| 可选 | #9 明确 stop-loss 语义区分 | 10 分钟 |
| 可选 | #11 Catalysts 日期缺失规则 | 10 分钟 |

**总计必做部分:~1.5 小时,推荐部分:~1 小时**

---

## 建议的执行顺序

1. 立即修 #3(ETF 漏洞)—— 这是配置错误,不需要 prompt 改动
2. 合并 #1 + #2 + #5 + #7 到一次 roles/*.md 重写
3. 加 #4 参数化(config.yml 拉 portfolio_nav)
4. 其余按需排期

**等你点头:** 哪几条 fix 现在做,哪几条留作 backlog?
