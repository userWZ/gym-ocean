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
`train.py` / `evaluate.py` / `aggregate_seeds.py` 按阶段写当前最小闭环产物;verifier mode
决定解释结果时必须满足哪些 gate。daily run 不因磁盘上存在 `TRAINING_CONTRACT.md` 就升级,
也不因缺 `claims/` 就被 block。`queue_*`、`reports/AUTOMATION_STATE.json`、`audit/` /
`claims/` / `verified_results.jsonl` 只在对应队列、automation 或 claim 阶段生成。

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
├── RUN_NOTE.md                  run 摘要:含 preset 要点(total_timesteps/n_envs/seed + commands.sh 指针)
├── commands.sh                  真实执行命令
├── metrics.json                 run 根快速索引
├── RUN_CONTEXT.json
├── METHOD_CONTEXT.json
├── ENV_DEPENDENCIES.json        env_validation_id + validation_verdict + config_hashes
├── TRAINING_CONTRACT.md
├── config/
│   ├── algorithm.yaml
│   ├── env_preset.yaml
│   ├── resolved_env.yaml
│   ├── cli_overrides.yaml
│   └── config_sources.md
├── remote_runs/
├── evaluations/                 evaluate.py 每 episode 证据(confirmation+ 必需非空)
├── metrics/
│   └── results_summary.json     evaluate.py 产出(status=evaluated);train 只写 running 占位
├── reports/
│   ├── TRAINING_MONITOR.md      训练摘要;监控工具可追加
│   └── AUTOMATION_STATE.json    仅监控/automation 工具产出,train.py 不写(automation 档才检查)
├── seeds_summary.json           aggregate_seeds.py 产出;confirmation/claim 必需(n_seeds>=3)
├── audit/                       experiment-evidence 产出(claim 档)
│   ├── EXPERIMENT_AUDIT.md
│   └── EXPERIMENT_AUDIT.json
├── claims/
│   └── CLAIMS_FROM_RESULTS.md
├── verified_results.jsonl
└── index.json
```

其中 `train.py` 只写单 run 证据:`RUN_NOTE` / `commands.sh` / `metrics.json` /
`RUN_CONTEXT` / `METHOD_CONTEXT` / `ENV_DEPENDENCIES` / `TRAINING_CONTRACT` / `config/` /
`metrics/results_summary.json`(running 占位) / `reports/TRAINING_MONITOR.md`(占位) / `index.json`。
`evaluations/`+`results_summary`(evaluated) 由 `evaluate.py` 写;`seeds_summary.json` 由
`aggregate_seeds.py` 写(载体默认放代表性 seed 的 run 根);`reports/AUTOMATION_STATE.json` 由
监控工具写;`audit/`+`verified_results.jsonl`+`claims/` 由 `experiment-evidence` 写。
per-run 不再产 `EXPERIMENT_PRESET.md` / `EXPERIMENT_PLAN.md` / `queue_manifest.yaml` /
`queue_state/`(单 seed 队列与 RUN_CONTEXT 冗余;多 job 队列由 `run_drl_benchmark.py` / 远程编排自持)。

训练产物本体(model.zip、checkpoint、完整 TensorBoard、视频、长轨迹)写入:

```text
algorithms/<method>/output/
```

`result/<run_id>/` 只保存评估、摘要、索引和 artifact pointer,不默认复制大产物。

## 2.1 配置快照

训练 run 的配置规则由 `experiment-config-contract.md` 维护。最小要求:

- `RUN_NOTE.md` 记录 run_id/status/scenario/algorithm、total_timesteps/n_envs/seed 与命令指针(`commands.sh`),取代旧的独立 `EXPERIMENT_PRESET.md`。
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
| `pilot` | 上面 + `RUN_NOTE.md` / `commands.sh` / `metrics.json` / `config/` snapshots / `METHOD_CONTEXT` / `ENV_DEPENDENCIES`(env_validation_id/verdict/config_hashes 键齐)/ `TRAINING_CONTRACT.md` / `metrics/results_summary.json` / `reports/TRAINING_MONITOR.md` + 必要目录。train 的占位 verdict 只 WARN 不 FAIL。 | autoresearch 风格短预算候选搜索。 |
| `confirmation` | 上面 + `metrics/results_summary.json` 为 evaluate.py 产出(`status == "evaluated"` 且 results/summary 非空)+ `evaluations/` 非空 + `ENV_DEPENDENCIES` 为真实 env-validation verdict/id(非 train 占位)+ `seeds_summary.json` 且 `n_seeds >= 3`(不能靠单/少 seed 下结论) | 多 seed / full budget 正式验证;通过后再进入 audit。 |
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

`reports/AUTOMATION_STATE.json` 由 heartbeat / cron 监控工具(experiment-execution 远程编排、
training-monitor)产出,`train.py` **不写**它;只有 `--mode automation` 检查它。本地单机
训练不产该文件属于正常。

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
`RUN_NOTE.md` / `commands.sh` / `metrics.json` / `config/` /
`metrics/results_summary.json` / `seeds_summary.json` / `verified_results.jsonl` /
`audit/EXPERIMENT_AUDIT.json` / `claims/CLAIMS_FROM_RESULTS.md`。

不默认同步:`algorithms/*/output/` / `remote_runs/long_logs` / 大 checkpoint /
完整 TensorBoard / 视频 / 完整轨迹。

代码同步只通过 Git/Gitee 传播已提交 commit;未提交 WIP 不进入远程实验。
