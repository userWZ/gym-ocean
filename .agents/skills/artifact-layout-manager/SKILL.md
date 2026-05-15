---
name: artifact-layout-manager
description: >-
  管理 Gym-Ocean 环境验证和 DRL 训练 result layout：初始化 run 目录、维护 index.json、
  RUN_CONTEXT、METHOD_CONTEXT、ENV_DEPENDENCIES、metrics summary、reports、automation state、audit、claims 和 registry。
---

# Gym-Ocean Artifact Layout Manager

> **Canonical source:** `.agents/skills/_shared/artifact-layout.md` 是目录树与门槛的
> 唯一权威定义。本 SKILL.md 保留快速预览与执行流程；规则细节以 shared reference 为准。

## 目标

让所有算法、环境验证和 worktree 共享同一套可读写 artifact contract。

默认不创建目录。任何实验执行前必须先输出 `WRITE_SET` 并获得用户批准。

本 skill 是 Gym-Ocean 实验目录结构的唯一默认 contract。任何环境验证、quickrun、pilot、
confirmation、ablation、claim、远程队列或 automation 监控，都必须使用 shared reference
中定义的目录和文件。不得把新实验写到临时自造目录、散落的日志目录或只存在远程 tmux/log 的状态里。

## 环境验证目录

```text
analysis/env_validation/result/<env_validation_id>/
```

必须包含：

```text
analysis/env_validation/result/<env_validation_id>/
├── ENV_CONTEXT.json
├── ENV_CONTRACT.md
├── config_snapshot/
├── rollout_checks/
│   ├── random_policy_summary.json
│   └── random_policy_episodes.tsv
├── trainability_smoke/
│   └── results_summary.json
├── metrics/
├── reports/
│   └── ENV_VALIDATION_REPORT.md
├── audit/
│   └── ENV_AUDIT.json
└── index.json
```

## 训练目录

```text
algorithms/<method>/result/<run_id>/
```

必须包含：

```text
algorithms/<method>/result/<run_id>/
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
└── index.json
```

`reports/` 中优先维护：

- `TRAINING_MONITOR.md`
- `AUTOMATION_STATE.json`：Codex heartbeat/cron 监控状态、连续失败次数、最后决策和阻塞原因。

## 强制门槛

- `Plan Only` 阶段必须输出上述标准目录树、预期文件、临时产物和清理策略。
- `Dry Run` 阶段只能检查标准目录是否可创建、已有 CLI 是否可用、远程路径是否可读写。
- `Execute` 阶段的 `WRITE_SET` 必须精确到
  `analysis/env_validation/result/<env_validation_id>/` 或
  `algorithms/<method>/result/<run_id>/`；不得批准模糊的仓库根目录写入。
- 启动训练、创建 queue 或创建 automation 前，必须至少创建或确认 `index.json`、
  context、contract/dependencies 和 `reports/` 目录。
- 任何结果解释前必须运行 artifact verifier；verifier 失败时只能补证据、降级 verdict
  或输出 `ENGINEERING_HANDOFF`，不能继续写 claim。
- automation 只能写 `reports/TRAINING_MONITOR.md` 和 `reports/AUTOMATION_STATE.json`；
  不允许写旧式根目录 monitor 文件，也不允许借监控扩展 `WRITE_SET`。

## Quickrun 通道

`quickrun` 是 2026-05-13 引入的探索性快速 run，避免"先跑个 PPO 看曲线"被完整 contract
门槛劝退而绕过规则。最低门槛：

```text
algorithms/<method>/result/<run_id>/
├── RUN_CONTEXT.json     (必须有 "mode": "exploratory_quickrun")
└── index.json
```

允许写：训练 stdout/stderr、scratch 曲线、临时 metric JSON（任意目录名）。

**quickrun 禁止**：
- 写非空 `verified_results.jsonl`
- 创建 `reports/AUTOMATION_STATE.json`（即不允许给 quickrun run 配 automation）
- 写 `claims/CLAIMS_FROM_RESULTS.md`
- 把 quickrun 数字写入论文、组会 PPT 或正式报告

需要"升级"为 pilot/confirmation/claim 时：
1. 把 `RUN_CONTEXT.json.mode` 字段去掉或改为正式值。
2. 补齐 pilot 最低门槛文件（参见 `_shared/artifact-layout.md` §3）。
3. 运行 `verify_research_artifacts.py --mode pilot` 通过后再继续。

详见 `.agents/skills/_shared/artifact-layout.md` §3 的五档 mode 与最低门槛对照表。

## Verifier

唯一权威检查工具：

```bash
python .agents/skills/training-research-loop/scripts/verify_research_artifacts.py \
  --run-dir <run_dir> \
  --mode quickrun|pilot|confirmation|claim|automation
```

`status == "FAIL"` 时退出码为 1，shell pipeline 应直接卡断后续 promotion / audit /
claim 步骤。verdict 词表见 `.agents/skills/_shared/verdicts.md` §5。

## 硬规则

- 大模型、checkpoint、完整 TensorBoard、视频和长轨迹默认只登记路径，不默认复制。
- 跨 worktree 默认同步轻量摘要：index、context、metrics summary、audit、claims、verified result。
- `index.json` 是 agent/workflow 的优先读取入口。
- 禁止默认生成 task-specific helper `.py`；缺少工具时先报告，不要自建脚本。
- 环境验证目录只保留轻量证据。`model.zip`、checkpoint、TensorBoard、视频、长轨迹、
  完整大日志和 pycache 不属于默认保留证据。
- 临时文件只能写入已批准 result 目录下的 `tmp/`，并在最终报告前清理或列入清理清单。
- 实验执行 agent 只允许在批准的 result/run 目录写 JSON/TSV/MD 证据；不得新增代码文件。
- automation 只能写入批准 run 目录下的 `reports/TRAINING_MONITOR.md` 和
  `reports/AUTOMATION_STATE.json`；不得借监控扩大 `WRITE_SET`。
