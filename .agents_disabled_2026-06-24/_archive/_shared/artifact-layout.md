---
title: Artifact Layout Contract (Canonical)
version: 1.1.0
created: 2026-05-13
updated: 2026-05-14
author: Wang Zihao
status: draft
---

# Artifact Layout Contract

所有环境验证、训练 run、远程队列、automation 监控、audit 与 claim 必须使用本节定义的目录与文件。
**这是强制 contract,不是建议。**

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

训练产物本体(model.zip、checkpoint、完整 TensorBoard、视频、长轨迹)写入:

```text
algorithms/<method>/output/
```

`result/<run_id>/` 只保存评估、摘要、索引和 artifact pointer,不默认复制大产物。

## 3. 五档 mode 与最低门槛

`verify_research_artifacts.py --mode <mode>` 是唯一权威的 schema 检查工具。
每个 mode 的最低 artifact 集合如下:

| Mode | 最低门槛 | 用途 |
| --- | --- | --- |
| `quickrun` | `RUN_CONTEXT.json` + `index.json`,且 `RUN_CONTEXT.json.mode == "exploratory_quickrun"` | 探索性快速 run:跑个 PPO 看曲线、看任务是否能 step、看 reward 量级。**不能写 verified_results,不能创建 automation,不能写 claim。** |
| `pilot` | 上面 + `METHOD_CONTEXT` / `ENV_DEPENDENCIES` / `TRAINING_CONTRACT.md` / `EXPERIMENT_PLAN.md` / `queue_manifest.yaml` / `queue_state/` / `metrics/results_summary.json` / `reports/TRAINING_MONITOR.md` + 必要目录 | autoresearch 风格短预算候选搜索。 |
| `confirmation` | 上面 + 非占位 `metrics/results_summary.json` + `evaluations/` episode evidence(audit 在本档非必需,留到 claim 档强制) | 多 seed / full budget 正式验证;通过后再进入 audit。 |
| `claim` | 上面 + `audit/EXPERIMENT_AUDIT.json` + `audit/EXPERIMENT_AUDIT.md`(WARN 级) + 非空 `verified_results.jsonl`(每条带 `source_json_path`/`env_validation_id`,且 JSONPath 可解析到 source_file 中的真实值并与 `value` 字段匹配)+ `claims/CLAIMS_FROM_RESULTS.md` + audit verdict 非 FAIL/BLOCKED | 写入论文 / 报告 / 组会 claim 的最终 verdict 入口。 |
| `automation` | `RUN_CONTEXT.json` + `reports/AUTOMATION_STATE.json` + `reports/TRAINING_MONITOR.md` + `index.json`,且 `AUTOMATION_STATE.consecutive_failures < 3` | Codex heartbeat / cron 的只读健康检查。 |

调用示例:

```bash
python .agents/skills/training-research-loop/scripts/verify_research_artifacts.py \
  --run-dir algorithms/<method>/result/<run_id> \
  --mode quickrun|pilot|confirmation|claim|automation
```

`status == "FAIL"` 时退出码为 1,可被 shell pipeline 直接卡断后续步骤。

## 4. `verified_results.jsonl` 字段 contract

每行一个数字,必需字段:

```text
id, run_id, metric, value, source_file, source_json_path,
commit, config_hash, env_validation_id
```

推荐字段(verifier 给 WARN 不给 FAIL):

```text
seed, algo, scenario, direction, verified_at
```

示例:

```json
{"id":"metric_001","run_id":"baseline_path_following_hard_pilot_20260422_a13f9c","env_validation_id":"env_path_following_hard_20260422_a13f9c","method":"baseline","algo":"sac","scenario":"path_following/benchmarks/hard_current_obstacles","seed":42,"metric":"mean_reward","value":890.4833505007476,"direction":"higher_is_better","source_file":"metrics/results_summary.json","source_json_path":"$.jobs[?algo=='sac'].mean_reward","commit":"abc1234","config_hash":"sha256:...","verified_at":"2026-04-22T00:00:00+08:00"}
```

`source_file` + `source_json_path` 一起构成 **字段级可追溯**:任何 reviewer 都能用 JSONPath
直接定位到原始文件里的那个数。`env_validation_id` 把数字钉死在一个已验证环境上,
跨 `env_validation_id` 的数字不可直接比较(参见 `verdicts.md`)。

**verifier 行为**(`--mode claim`,2026-05-14 起):

- `source_file` 不可为绝对路径或包含 `..`,必须落在 `run_dir` 内,否则 FAIL。
- `source_file` 不存在,FAIL。
- 解析 `source_file` 为 JSON 失败,FAIL。
- 在该 JSON 上 resolve `source_json_path` 拿不到任何值,FAIL。
- resolve 拿到的值集合中没有一个能和 `value` 字段相等(数值用 1e-9 容差,bool 用严格相等),
  FAIL,并打印 `expected=... resolved=[...]` 便于诊断。

支持的 JSONPath 子集(自实现 mini-parser,不依赖第三方库):
`$`、`.key`、`[idx]`、`[-idx]`、`[?key=='value']`、`[?key==value]`。
不支持 wildcard `*`、deep search `..` 和函数调用 —— 需要时把 source 数据预处理成
更扁平结构,而不是让 verifier 变复杂。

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
`metrics/results_summary.json` / `verified_results.jsonl` /
`audit/EXPERIMENT_AUDIT.json` / `claims/CLAIMS_FROM_RESULTS.md`。

不默认同步:`algorithms/*/output/` / `remote_runs/long_logs` / 大 checkpoint /
完整 TensorBoard / 视频 / 完整轨迹。

代码同步只通过 Git/Gitee 传播已提交 commit;未提交 WIP 不进入远程实验。
