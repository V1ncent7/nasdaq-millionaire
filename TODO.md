# TODO — Nasdaq-Millionaire 项目待办清单

最后更新：2026-04-18

---

## ✅ 已完成

### 阶段一：稳固未提交代码（2026-04-18）
- 横截面因子评分模块落地 (`src/data/cross_sectional_score.py`) — 12 因子 + IC 诊断 + ICIR 自适应权重
- ML 预测器 numpy 2.x/1.x pickle 兼容 shim (`src/ml/predictor.py`)
- 回测引擎新增 cross-sectional 模式 (`src/data/backtest.py`)
- `main.py` 新增 `--backtest-mode {ml,heuristic,quick}`
- `scripts/backtest_ml.py` 加入 quintile 收益分析和 L/S 价差
- Dash 工作台：风险分级 / 置信度 / 组合健康度可视化
- 测试：新增 5 文件共 **115 个用例**（1,423 行），全套 **307 passed**
- 环境：`aiosqlite` + `greenlet` 已安装

相关 commits：
- `1f1458f` feat: cross-sectional factor scoring + ML/backtest integration
- `9413ed3` feat: Dash workspace — risk tiering, confidence meter, portfolio health

---

## ⏸ 阶段二：飞书 IM 交互层（DEFERRED，暂不实现）

> 用户决定：先推进工作台 (Dash) 和统一入口抽象；飞书 Bot 等核心底层稳定后再激活。

### 目标
通过飞书聊天窗口完成日常量化投研轻量级操作。

### 待实现指令
| 指令 | 行为 | 依赖 |
|---|---|---|
| `/scan [ticker]` | Quick LLM 层 + 当日 LightGBM 预测分 → Markdown 卡片推送 | `src/pipeline.py` 快速路径 |
| `/report [ticker]` | 多智能体深度辩论 → 详细分析总结 | `src/pipeline.py` 完整路径 |
| `/market` | 播报大盘状态 + Regime 判定 | `src/data/macro.py`, `src/data/regime.py` |
| `/portfolio` | 当前持仓 + 当日盈亏 + 工作台 URL 链接 | SQLite (`aiosqlite`) + Dash URL |

### 设计草案
1. **FastAPI 回调端点** — 接收飞书 `im.message.receive_v1` 事件
   - 路由：`POST /feishu/webhook`
   - 验签：`FEISHU_VERIFICATION_TOKEN` + `FEISHU_ENCRYPT_KEY`
   - 异步处理：使用 `asyncio.create_task()` 避免阻塞响应
2. **指令路由** — `src/notify/feishu_commands.py` 中注册 `CommandRouter`
3. **输出格式** — 飞书 Interactive Card (`msg_type: interactive`)，含图表 URL
4. **环境变量前置检查** — 启动时校验 `FEISHU_APP_ID` / `FEISHU_APP_SECRET`，缺失时以降级模式启动（仅 Webhook，不接收命令）

### 技术栈前提
- ✅ `aiosqlite` 已安装
- ✅ `sqlalchemy[asyncio]` 已在 requirements
- ⚠️ FastAPI 需要与 Dash 共存（阶段四会处理）
- ⚠️ `FEISHU_APP_ID` / `FEISHU_APP_SECRET` 尚未在 `.env` 中配置

### 重启阶段二的前置条件
1. 阶段三（Dash 工作台）完成，确认 `pipeline.run_quick()` / `pipeline.run_full()` 可被外部调用
2. 阶段四（`src/pipeline.py` 抽象）完成，CLI 和 Bot 共享底层
3. 用户在 `.env` 配置飞书凭证

---

## 🚧 阶段三：Dash 工作台深度增强（进行中）

### 核心任务
1. **ML 洞察可视化**
   - 在 `dashboard.py` / `portfolio_tab.py` 展示 v9 模型的：
     - 当日横截面排名分 (Cross-Sectional Score)
     - SHAP 特征贡献图（SHAP pruning insights）
   - 数据源：`models/lgbm_ensemble_v9.pkl` payload 中的 `shap_importance` / `feature_importance`
2. **多维复盘视图**
   - `portfolio_tab.py` 读取并图表化：
     - 净值曲线（equity curve）
     - 最大回撤（MaxDD）热力图
     - 多空持仓比例
   - 数据源：SQLite `data/trading.db` + 回测引擎 `out/backtest/*.csv`
3. **服务共存**（移至阶段四）
   - Dash + FastAPI 在 `server.py` 中优雅共存
   - 方案选项：a) Dash 挂载为 FastAPI 子应用；b) 合理端口分配（Dash 8050, FastAPI 8000）

---

## 🚧 阶段四：统一入口抽象 & 交易安全锁

### 任务
1. **`src/pipeline.py` 抽象**
   - 将 `main.py` CLI 参数底层逻辑封装为可调用函数：
     - `run_quick(ticker: str) -> QuickAnalysisResult`
     - `run_full(ticker: str) -> FullAnalysisResult`
     - `run_scan(config) -> ScanResult`
     - `run_backtest(config, symbols, mode) -> BacktestResult`
   - 使飞书 Bot 和工作台 UI 都能直接调用同源的底层函数
2. **交易安全锁审计**
   - 审查 `src/broker/risk_gate.py` 的 `trading.live.acknowledged: false` 检查
   - 编写回归测试：确保任何 Bot / 工作台调用路径都经过 risk_gate
   - 验证 paper mode 下 Alpaca 实盘 API 绝不触发
3. **`server.py` 重构**
   - Dash App + FastAPI 共存
   - 启动脚本统一（`python main.py --serve` 同时启动两者）

---

## 🐛 观察到的非阻塞问题

1. `backtest.py:653` 和 `:1049` 在边缘场景下触发 `spearmanr ConstantInputWarning`
   - 场景：所有股票评分一致时
   - 建议：显式过滤 constant arrays 再调用 spearmanr
2. `QuantileTransformer feature name warning`
   - sklearn 版本不匹配 DataFrame 列名
   - 建议：传入 `.values` 而非 DataFrame

---

## 📚 参考与上下文

- 生产 ML 模型：v9（110 特征，SHAP pruning，Optuna 50 trials）
- 2025 OOS 表现：Ann.Sharpe=1.66，Ann.Return=38.9%，Max DD=-2.6%
- 关键修复：cross-sectional rank normalization 将 Sharpe 从 -1.45 修复到 +2.99
