# Meta-Team (六人角色方法论)

这是一套**方法论提示词集**,不是本仓库运行时模块。每次需要对 Nasdaq-Millionaire
做一次系统级评审和改进时,把下面 6 份 `system.md` 作为并行子 agent 的系统提示,
让 6 个视角同时审查当前代码/prompt/数据,最终目标是**直接产出对现有代码的改动**
(PR-style diff、prompt 修订、测试补充),而不是生产新的元工件。

## 角色清单

| Agent | 中文 | 视角 | 交付物 |
|---|---|---|---|
| `analyst` | 量化分析师 | OOS 回测 / Sharpe / MDD / alpha 衰减 | 验证计划 + GO/NO-GO |
| `trader` | 交易员 | 实盘可执行性 / 滑点 / 止损 / 仓位 | 阻塞条件 + 护栏 |
| `product_manager` | 产品经理 | 用户场景 / 单焦点 scope / 验收标准 | 可落地 spec |
| `engineer` | 研发专家 | 文件级 diff / 测试计划 / 回滚 | 实施方案 |
| `user` | 散户用户 | 零金融背景 / 地铁场景 / 下单心理 | 真实痛点 |
| `boss` | 老板 | 单一焦点纪律 / 打分 / 验收 | 裁决 + 下一轮方向 |

## 推荐使用流程

不建立独立 orchestrator。每次要推动一次改进时:

1. 准备 context:当前代码快照 / 最近推送的卡片 / 用户吐槽 / 线上日志
2. 并行召 6 个专家(`Agent` 工具,system prompt 用对应 `system.md`)
3. 让 `user` 先说痛点 → 串给 `pm` 出 spec → `analyst` 验证 → `trader` 审 → `engineer` 设计
4. `boss` 对 5 家的输出做裁决,给 ACCEPT / REVISE / REJECT / DEFER
5. **直接把 engineer 的方案落到代码**,走 TDD 改现有文件

## 硬规矩

- **不许为了跑流程而在仓库里建新子系统**。六个角色只是方法论,不落地成持久模块
- 每轮 **单一焦点**。PM 一次只处理一个痛点
- 所有 claim 必须 **可度量**(测试、回测门槛、prompt 合约)
- 所有改动必须 **直接落现有代码**(`src/`、`scripts/`、`roles/chief_strategist/...`、`tests/`)

## 历史参考

`bccf258 feat(retail-ux): enforce 8 hard rules for five-star pick beginner_advice` 
是用这套方法论产出的第一份真实改动 — 在现有 `zh_suffix.md` 加 Step 10、在现有
`feishu_card.py` 加止损独立行、新增 `src/framework/strategist_advice_validator.py`
验证器。那是**应该长的样子**:prompts 作方法论 → 输出是现有系统的改进。

`987cde8 / 9bdeeef / 37d0f6f` 一度把这套方法论搞成了独立子系统
(`src/meta_team/` orchestrator、CLI、JSON 工件、Feishu 渲染),偏离了
"帮助完善现有项目" 的初衷,在 bccf258 之后已被清理掉。保留此 README 作
经验教训:**先改现有代码,再考虑造工具;能用提示词方法论做完的事,不要动手建模块**。
