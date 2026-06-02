---
title: 训练研究 Skillpack 设计总结
version: 1.0.0
created: 2026-04-20
updated: 2026-05-13
author: Wang Zihao
status: draft
---

# 训练研究 Skillpack 设计总结

本文总结 Gym-Ocean 中新增的训练研究 skill-first 设计。它提取了两个项目的实验训练经验：

- `Auto-claude-code-research-in-sleep`：偏论文级实验治理，强调 claim-driven planning、实验桥接、队列、审计和结果到论断。
- `karpathy/autoresearch`：偏高频模型训练搜索内循环，强调固定 evaluator、短预算训练、baseline first、候选提交/取舍和结果表。

最终落地目标不是“让 agent 盲目跑更多实验”，而是建立一套可发现、可确认、可审计、可写入论文或报告的训练研究流程。

## 核心结论

最重要的融合判断是：

```text
autoresearch 负责发现候选，ARIS 负责证明候选。
```

短预算 pilot search 只能说明某个训练改动“值得进一步确认”；不能直接支撑“方法有效”“鲁棒提升”“全面优于 baseline”这类结论。真正能支撑 claim 的，是后续的多 seed/full budget confirmation、消融、复杂度检查、完整性审计和 result-to-claim 判断。

## 从 ARIS 提取的实验治理方法

ARIS 的价值在于把实验从“堆 benchmark”改造成“服务 claim 的证据链”。它的关键经验包括：

- 先冻结 claim：主 claim、支撑 claim、反 claim、最低说服证据。
- 再设计实验块：主结果、创新点隔离、简洁性检查、现代组件必要性检查、失败分析。
- 默认运行顺序是 `sanity -> baseline -> main method -> decisive ablation -> polish`。
- 每个实验块必须写清任务、数据划分、对比系统、指标、预算、seed、成功标准、失败解释和表图归属。
- 实验执行需要桥接层：把计划转成 argparse、固定 seed、JSON/CSV 结果、日志和可复现实验命令。
- 多 seed/grid 实验需要队列：状态持久化、阶段依赖、OOM retry、stale session cleanup。
- 实验结束后必须审计：检查 fake ground truth、自归一化、phantom results、scope inflation、seed cherry-pick。
- 最后再做 result-to-claim：判断结果支持、部分支持、不支持，或者因完整性问题不可用。

这些设计适合 Gym-Ocean 的论文型研究，尤其是 Safe-RL、Residual-RL、PINN、课程学习、任务环境泛化等方向。

## 从 autoresearch 提取的训练搜索方法

autoresearch 的价值在于把 agent 的训练搜索空间压得足够小、真实且可比较。它的关键经验包括：

- 锁住 evaluator/data/tokenizer，只开放训练侧候选空间。
- 先跑 baseline，再做任何修改。
- 每次只做一个 focused candidate。
- 每轮 candidate 都先形成 hypothesis 和可复现命令；若需要代码或配置修改，由主 Codex
  在批准的 editable tuning surface 内提交后再运行。
- 输出只机械解析关键指标和资源指标，不把完整日志灌入上下文。
- 结果写入 `results.tsv`，包括 crash、OOM 和 discard。
- 指标变好则保留候选；指标不变差但实现更简单或更省资源也可保留。
- 指标不变好且没有简洁性收益，则标记失败；如需 revert，只能由主 Codex 在隔离分支或专用 worktree 中执行。
- crash 暴露实现问题时，pilot execution path 输出 `ENGINEERING_HANDOFF`；设计本身坏掉就记录失败并继续。

这个机制适合 Gym-Ocean 中的训练侧候选发现，例如学习率、batch size、reward scale、optimizer、wrapper 配置、网络宽深、课程参数、cost penalty、残差策略等。

## Gym-Ocean 落地边界

本仓库的当前分支边界决定了训练研究流程应遵守以下规则：

- `gym_ocean/` 只承载环境、Gym 接口和通用基础能力。
- 训练、评估和算法实现统一维护在 `algorithms/`。
- 训练产物默认写入 `algorithms/<algo>/output/`。
- 评估、分析、审计和 claim 结果默认写入 `algorithms/<algo>/result/`。
- 训练流程应优先维护 `algorithms/<algo>/train.py` 和 `algorithms/<algo>/evaluate.py`。
- 不应把算法实现重新放回 `gym_ocean/`。
- artifact layout 是强制 contract；任何新实验、远程队列、automation、audit 或 claim
  必须先满足 `artifact-layout-manager` 定义的标准文件树。

因此，每个训练研究 run 必须建立：

```text
algorithms/<algo>/result/<run_id>/
├── RUN_CONTEXT.json
├── METHOD_CONTEXT.json
├── ENV_DEPENDENCIES.json
├── TRAINING_CONTRACT.md
├── EXPERIMENT_PLAN.md
├── queue_manifest.yaml
├── queue_state/
│   └── queue_state.json
├── remote_runs/
├── evaluations/
├── metrics/
│   └── results_summary.json
├── reports/
│   ├── TRAINING_MONITOR.md
│   └── AUTOMATION_STATE.json
├── audit/
│   ├── EXPERIMENT_AUDIT.md
│   └── EXPERIMENT_AUDIT.json
├── claims/
│   └── CLAIMS_FROM_RESULTS.md
├── verified_results.jsonl
├── index.json
├── results.tsv
├── EXPERIMENT_TRACKER.tsv
├── PILOT_SEARCH_NOTES.md
├── PILOT_CANDIDATES.md
└── CONFIRMATION_PLAN.md
```

旧 run 缺少上述文件时，先 backfill 或降级为 legacy/exploratory，不直接创建 automation
或正式 claim。

## 新增 Skill 结构

主 skill 位于：

```text
.agents/skills/training-research-loop/SKILL.md
```

它定义完整流程：

```text
contract
  -> baseline
  -> pilot search
  -> candidate promotion
  -> confirmation and ablation
  -> queue and monitor
  -> integrity audit
  -> result-to-claim
```

阶段入口 skills 位于：

| Skill | 用途 |
| --- | --- |
| `training-contract` | 锁定 evaluator、数据、指标、预算和 editable tuning surface |
| `training-pilot-search` | 执行短预算候选搜索；executor 只运行已批准候选 |
| `training-confirmation` | 把 pilot winner 升级为多 seed/full budget 验证 |
| `training-queue` | 编排多 job、多 seed、多配置实验队列 |
| `training-monitor` | 监控 NaN、发散、OOM、日志停滞和 GPU 状态 |
| `experiment-automation-manager` | 管理 Codex heartbeat/cron 只读监控生命周期和 `AUTOMATION_STATE.json` |
| `training-audit` | 审计实验完整性、结果真实性和 claim 范围 |
| `training-result-to-claim` | 把实验结果映射成支持/部分支持/不支持的 claim |

模板和脚本集中放在：

```text
.agents/skills/training-research-loop/templates/
.agents/skills/training-research-loop/scripts/
```

其中两个脚本可直接复用：

```bash
# 检查 contract 中 immutable files 的 SHA256 是否变化
python .agents/skills/training-research-loop/scripts/check_immutable_hashes.py \
  --contract algorithms/<algo>/result/<run_id>/TRAINING_CONTRACT.md \
  --root .

# 从训练日志中用正则提取 metric
python .agents/skills/training-research-loop/scripts/extract_metrics.py \
  --log path/to/run.log \
  --metric-name success_rate \
  --metric-regex '^success_rate:\s*([0-9.]+)' \
  --memory-regex 'peak_vram_mb:\s*([0-9.]+)' \
  --json-out path/to/metric.json
```

## Skill-First 角色设计

Gym-Ocean 当前采用 skill-first：主要功能放在 `.agents/skills/`，主 Codex 按任务串联
这些 skills。

| 角色 | 主要 Skills |
| --- | --- |
| 实验规划 | `training-research-loop`, `training-contract`, `drl-experiment-bridge` |
| 环境验证 | `env-validation-loop`, `env-trainability-gate`, `artifact-layout-manager` |
| 短预算候选搜索 | `training-pilot-search`, `stable-baselines3-specialist`, `remote-experiment-runner` |
| 监控 | `experiment-automation-manager`, `runtime-watchdog`, `training-quality-monitor`, `training-monitor` |
| 消融和确认 | `training-confirmation`, `training-audit`, `rl-eval-auditor` |
| claim 判断 | `verified-result-registry`, `training-result-to-claim` |

关键原则是：执行者不能自己给自己背书。默认做法不是启动 subagent，而是主 Codex 切换到
独立审计 skill pass，只读检查证据、registry 和 claim。`.agents/subagents/` 只作为可选兼容
角色卡保留，用户明确要求并行代理或隔离审计时才使用。

## 标准工作流

### M0：Contract 和 Sanity

目标是证明训练和评估 pipeline 没坏，而不是追指标。

需要完成：

- 固定评估脚本、metric、数据 split、seed policy。
- 记录 immutable file hashes。
- 确认 train/evaluate 命令能跑通。
- 做一个小预算 sanity run。
- 确认结果能写入 JSON/CSV/TSV。

### M1：Baseline

目标是建立可比较起点。

要求：

- baseline 使用 contract 中的命令。
- 不允许先改训练代码再补 baseline。
- 记录 commit、命令、seed、metric、VRAM、日志路径、结果路径。
- baseline 失败时先修 pipeline，不进入候选搜索。

### M2：Pilot Search

目标是高频发现候选。

每轮：

1. 记录起始 commit。
2. 写一句 hypothesis。
3. 确认候选只涉及 contract 允许的训练侧参数或文件。
4. 如需代码/配置改动，主 Codex 在批准的 `WRITE_SET` 内实现并提交；pilot execution path 不直接编辑。
5. 跑已批准候选的短预算训练。
6. 解析 metric。
7. 写入 `results.tsv`。
8. keep 或 fail；如需 revert，只在隔离分支或专用 worktree 中由主 Codex 执行。

注意：pilot winner 不是最终结论，只是 confirmation 候选。

### M3：Confirmation

目标是正式验证候选是否可靠。

至少包含：

- 相同预算下的 baseline rerun。
- candidate rerun。
- 多 seed。
- decisive ablation。
- cost/parameter/VRAM disclosure。
- 失败或压力场景分析。

默认 seed 策略是：pilot 1 seed，confirmation 3 seeds。若方差大或 delta 小，应增加 seeds。

### M4：Ablation 和 Simplicity Check

目标是回答“到底是什么造成了提升”。

推荐消融：

- 移除 claimed component。
- 替换为更简单替代。
- 匹配参数量或训练预算。
- 检查是否只是 baseline 调参解释了提升。
- 对宽 claim 加入 failure/stress case。

同等指标下，优先保留更简单、更低 VRAM、更少依赖、更少 hack 的方案。

### M5：Audit

目标是防止实验结果变成不诚实叙事。

检查重点：

- evaluator/data/metric 是否变过。
- ground truth 是否真实。
- metric 是否自归一化。
- claim 中每个数字是否有 result/log 支撑。
- metric 函数是否真的被调用。
- 是否只报告 best seed。
- crash/OOM 是否被隐藏。
- 叙事是否超过实际 evidence scope。

审计输出为 `PASS/WARN/FAIL`。`WARN` 和 `FAIL` 不意味着删除实验，而是要求标注风险、重跑或降级 claim。

### M6：Result-To-Claim

目标是把数字转成可写的结论。

claim verdict 包括：

- `supported`
- `partially_supported`
- `not_supported`
- `unsupported_due_to_integrity_concern`
- `not_evaluable_yet`

如果结果只覆盖一个任务、一个 seed、一个短预算，就只能写窄结论，不能写 general、robust、comprehensive 或 SOTA。

## 训练研究中的硬性防错规则

1. evaluator 变化后，旧结果不能直接比较。
2. metric parser 变化后，baseline 必须重跑。
3. 数据 split 或 tokenizer/preprocessing 变化后，旧结果必须标记 non-comparable。
4. pilot search 不能产生论文 claim。
5. crash/OOM 也是实验信息，不能从表里删除。
6. 不报告 only best seed。
7. 不用模型输出冒充 ground truth。
8. 不用模型自身输出的 max/min/mean 做分数归一化。
9. 不为 0.001 的小提升引入明显脆弱复杂度。
10. 不让同一个执行 agent 独立完成执行、审计和 claim 背书。

## 与远程 GPU 流程的关系

当用户要求远程 GPU、tmux、整夜实验、多 seed 队列或明确不要本地训练时，应组合使用：

```text
training-research-loop + remote-experiment-runner
```

其中：

- `training-research-loop` 负责实验 contract、claim、队列语义、审计和结论。
- `remote-experiment-runner` 负责把具体命令提交到 `5090`、`ouc-server` 或 `2080ti`，并同步 worktree、查看日志、收集产物。

正式训练推荐顺序：

```text
本地写 contract
  -> 远程 sanity run
  -> 远程 baseline
  -> pilot 或 confirmation 队列
  -> monitor
  -> collect results
  -> audit
  -> result-to-claim
```

## 适合 Gym-Ocean 的使用场景

这套流程适合：

- 优化 `algorithms/baseline/` 的 PPO/SAC/TD3 等训练设置。
- 对 Safe-RL 的 cost/reward/constraint 参数做候选搜索。
- 对 Residual-RL 的残差结构、baseline adapter、冻结策略做消融。
- 对 PINN + DRL 的融合训练做多 seed 验证。
- 比较不同任务环境、wrapper 或 curriculum 设计是否真的改善学习。
- 把已有训练结果整理成论文或组会报告里的可防守 claim。

不适合：

- 尚未跑通环境 step/reset 的任务环境开发。
- 没有固定 evaluator 的指标探索。
- 只想快速看一次 demo 的临时运行。
- 用户明确只需要代码修 bug、不涉及训练研究结论的任务。

## 一句话记忆

这套 skillpack 的核心价值是把“agent 会跑实验”提升为“agent 能维护实验可信度”：

```text
先锁评价，再跑 baseline；
短跑找方向，长跑做证明；
消融问原因，审计防幻觉；
最后才写 claim。
```
