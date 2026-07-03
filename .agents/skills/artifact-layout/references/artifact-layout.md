---
title: Artifact Layout Contract (Canonical)
version: 1.1.0
created: 2026-05-13
updated: 2026-05-14
author: Wang Zihao
status: draft
---

# Artifact Layout Contract

本节定义环境验证、训练 run、远程队列、automation 监控、audit 与 claim 的目录与文件 **schema**。
`train.py` / `evaluate.py` 在运行时**无条件写全套 daily+formal 产物**;**tier 决定 verifier 强制
校验哪些文件,不决定工具写哪些文件**(见 §3 五档 mode)。daily run 不因磁盘上存在
`TRAINING_CONTRACT.md` 就升级,也不因缺 `claims/` 就被 block。`audit/` / `claims/` /
`verified_results.jsonl` 只在 claim 档生成。

## 1. 环境验证目录

环境验证不归属于某个算法,独立目录:

```text
analysis/env_validation/result/<env_validation_id>/
├── ENV_CONTEXT.json
├── ENV_CONTRACT.md
├── config_snapshot/
├── rollout_checks/
│   ├── random_policy_summary.json
│   └── random_policy_episodes.tsv
├── trainability_smoke/
│   ├── results_summary.json
│   ├── ppo_smoke/
│   └── sac_smoke/
├── metrics/
│   ├── env_validation_summary.json
│   └── env_validation_summary.tsv
├── reports/
│   ├── ENV_VALIDATION_REPORT.md
│   ├── REWARD_TERMINATION_AUDIT.md
│   └── TRAINABILITY_REPORT.md
├── audit/
│   ├── ENV_AUDIT.json
│   └── invariant_checks.json
└── index.json
```

## 2. 训练 run 目录

训练 run 按方法归属:

```text
algorithms/<method>/result/<run_id>/
├── EXPERIMENT_PRESET.md
├── RUN_NOTE.md
├── commands.sh
├── metrics.json
├── RUN_CONTEXT.json
├── METHOD_CONTEXT.json
├── ENV_DEPENDENCIES.json
├── TRAINING_CONTRACT.md
├── EXPERIMENT_PLAN.md
├── config/
│   ├── algorithm.yaml
│   ├── env_preset.yaml
│   ├── resolved_env.yaml
│   ├── cli_overrides.yaml
│   └── config_sources.md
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

训练产物本体(model.zip、checkpoint、完整 TensorBoard、视频、长轨迹)写入:

```text
algorithms/<method>/output/
```

`result/<run_id>/` 只保存评估、摘要、索引和 artifact pointer,不默认复制大产物。

## 2.1 配置快照

训练 run 的配置规则由 `experiment-config-contract.md` 维护。最小要求:

- `EXPERIMENT_PRESET.md` 写清 scenario、matrix id、算法配置、CLI 覆盖、设备和通过标准。
- `commands.sh` 保留真实执行命令,包含 `--scenario`、算法 config、seed、timesteps、n_envs。
- `metrics.json` 在 run 根目录给日常实验快速索引;`metrics/results_summary.json` 给
  pilot/confirmation/audit/claim gate 使用。
- `config/algorithm.yaml` 是本次算法 YAML 副本。
- `config/env_preset.yaml` 是本次环境 preset 副本。
- `config/resolved_env.yaml` 是 `compose_config(<scenario>)` 后的环境配置快照。
- `config/cli_overrides.yaml` 记录命令行覆盖项。
- `config/config_sources.md` 记录来源、commit、hash 和人工备注。

环境 preset 不得写训练超参、seed、GPU、输出路径或 run id。算法 YAML 不得重新定义环境。

## 3. 五档 mode 与最低门槛

`artifact-layout/scripts/verify_research_artifacts.py --mode <mode>` 是唯一权威的 schema 检查工具。
每个 mode 的最低 artifact 集合如下:

| Mode | 最低门槛 | 用途 |
| --- | --- | --- |
| `quickrun` | `RUN_CONTEXT.json` + `index.json`,且 `RUN_CONTEXT.json.mode == "exploratory_quickrun"` | 探索性 pipeline smoke:看任务是否能 step、训练入口是否能跑、日志和产物是否能写。**不判断是否学会,不能写 verified_results,不能创建 automation,不能写 claim。** |
| `pilot` | 上面 + `EXPERIMENT_PRESET.md` / `commands.sh` / `metrics.json` / `config/` snapshots / `METHOD_CONTEXT` / `ENV_DEPENDENCIES` / `TRAINING_CONTRACT.md` / `EXPERIMENT_PLAN.md` / `queue_manifest.yaml` / `queue_state/` / `metrics/results_summary.json` / `reports/TRAINING_MONITOR.md` + 必要目录 | autoresearch 风格短预算候选搜索。 |
| `confirmation` | 上面 + 非占位 `metrics/results_summary.json` + `evaluations/` episode evidence(audit 在本档非必需,留到 claim 档强制) | 多 seed / full budget 正式验证;通过后再进入 audit。 |
| `claim` | 上面 + `audit/EXPERIMENT_AUDIT.json` + `audit/EXPERIMENT_AUDIT.md`(WARN 级) + 非空 `verified_results.jsonl`(每条带 `source_json_path`/`env_validation_id`,且 JSONPath 可解析到 source_file 中的真实值并与 `value` 字段匹配)+ `claims/CLAIMS_FROM_RESULTS.md` + audit verdict 非 FAIL/BLOCKED | 写入论文 / 报告 / 组会 claim 的最终 verdict 入口。 |
| `automation` | `RUN_CONTEXT.json` + `reports/AUTOMATION_STATE.json` + `reports/TRAINING_MONITOR.md` + `index.json`,且 `AUTOMATION_STATE.consecutive_failures < 3` | Codex heartbeat / cron 的只读健康检查。 |

调用示例:

```bash
python .agents/skills/artifact-layout/scripts/verify_research_artifacts.py \
  --run-dir algorithms/<method>/result/<run_id> \
  --mode quickrun|pilot|confirmation|claim|automation
```

`status == "FAIL"` 时退出码为 1,可被 shell pipeline 直接卡断后续步骤。

## 4. `verified_results.jsonl` 字段 contract

Registry 字段规则由 `../../experiment-evidence/references/registry-contract.md` 拥有。
本 layout 只规定 registry 文件名、位置和 claim mode 是否必须存在。字段级追溯和
跨 `env_validation_id` 比较规则由 `experiment-evidence` 处理。

## 5. `AUTOMATION_STATE.json` 字段 contract

必需字段:

```text
run_id, automation_kind, last_check_at, consecutive_failures, last_decision
```

可选字段:

```text
server, last_successful_check_at, last_log_size, last_result_mtime,
blocked_reason, next_action
```

`consecutive_failures >= 3` 时 verifier 直接 FAIL —— automation 必须暂停或关闭,
不允许"静默重试"。

## 6. 默认禁止产物

以下文件不得默认落入 `analysis/env_validation/result/` 或 `algorithms/<method>/result/`:

```text
task-specific helper *.py
__pycache__/  *.pyc
model.zip
checkpoint*
tensorboard/  events.out.tfevents*
*.mp4  *.avi  视频
完整长轨迹
完整大日志副本
```

如需保留只登记 artifact pointer(远程路径)。临时文件只能写入已批准 result 目录下的
`tmp/`,在最终报告前清理或列入清理清单。

## 7. 跨 worktree 同步规则

应同步:`index.json` / `RUN_CONTEXT.json` / `ENV_DEPENDENCIES.json` /
`EXPERIMENT_PRESET.md` / `RUN_NOTE.md` / `commands.sh` / `metrics.json` / `config/` /
`metrics/results_summary.json` / `verified_results.jsonl` /
`audit/EXPERIMENT_AUDIT.json` / `claims/CLAIMS_FROM_RESULTS.md`。

不默认同步:`algorithms/*/output/` / `remote_runs/long_logs` / 大 checkpoint /
完整 TensorBoard / 视频 / 完整轨迹。

代码同步只通过 Git/Gitee 传播已提交 commit;未提交 WIP 不进入远程实验。
