---
title: Queue and Automation Details (Gym-Ocean)
version: 1.0.0
status: draft
---

# 队列与只读监控细则(formal 档)

`experiment-execution` 编排多 job 队列或 heartbeat 监控时读取本文件。

## 队列状态机

```text
planned -> pending -> running -> completed
                 \-> failed_oom -> pending / stuck
                 \-> failed_other -> stuck
```

- 多 job 队列由编排器(`run_drl_benchmark.py` / 远程编排)写在 benchmark run 根:
  `queue_manifest.yaml` + `queue_state_worker_<n>.json`。单 seed `train.py` run 不再写
  per-run 队列(与 `RUN_CONTEXT` 冗余)。
- 每 job 记录:`scenario`、`algorithm_config`、CLI 覆盖、seed、预算、`env_validation_id`
  或 inherited `ENV_DEPENDENCIES.json`、expected outputs(evaluation JSON、episode TSV、result summary)。
- 多配置队列中环境变化必须引用不同 `gym_ocean/config/<task>/...` scenario;算法变化引用
  `algorithms/<method>/drl/configs/` 变体或 CLI 覆盖。
- 完成后进入 `experiment-evidence`,不直接写 claim。

## AUTOMATION_STATE.json 字段

必需:`run_id`、`automation_kind`、`last_check_at`、`consecutive_failures`、`last_decision`。
可选:`server`、`last_successful_check_at`、`last_log_size`、`last_result_mtime`、`blocked_reason`、`next_action`。

`consecutive_failures >= 3` 时 `verify_research_artifacts.py --mode automation` 直接 FAIL——
automation 必须暂停或关闭,不允许失明的 heartbeat 继续报平安。

## 只读约束

- automation 每次唤醒:用 `training-monitor` 汇总 runtime + quality,追加 `reports/TRAINING_MONITOR.md`,
  更新 `reports/AUTOMATION_STATE.json`。
- 禁止启动新实验、同步代码、改代码/配置/evaluator/metric/环境定义、删除远程产物。
- 只为已批准且符合标准 layout 的 run 创建 automation;否则先 backfill 或降级为手动只读检查。
- 不在 automation prompt 中要求写正式 claim;claim 交给 `experiment-evidence`。
