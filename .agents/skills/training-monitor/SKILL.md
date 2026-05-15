---
name: training-monitor
description: >-
  监控正在运行的 Gym-Ocean/DRL 训练：协调 runtime-watchdog 与
  training-quality-monitor，检查 SSH/tmux/GPU/log/result growth、NaN/Inf、发散、
  plateau、eval 异常、success mismatch、queue state 和 automation state。输出
  CONTINUE/WAIT/STOP/INSPECT/COMPLETED，并为 Codex heartbeat/cron 监控提供只读检查结果。
---

# Training Monitor Entry

这是 `training-research-loop` 的阶段入口。先读取 `../training-research-loop/SKILL.md`，然后执行 Phase T5 的 monitor 部分。

先分层判断：

- runtime health：优先使用 `runtime-watchdog`。
- training quality：优先使用 `training-quality-monitor`。

每次监控必须追加到 `reports/TRAINING_MONITOR.md`。旧 run 没有 `reports/` 时，先要求
`artifact-layout-manager` backfill 标准 layout，或返回 `ARTIFACT_LAYOUT_VIOLATION`：

```markdown
## [timestamp] [run/job id]
Decision: CONTINUE | WAIT | STOP | INSPECT | COMPLETED
Evidence:
- Runtime: tmux/session/GPU/log growth/result files
- Training: reward/loss/eval/success_rate/NaN/plateau
- Log path:
- Result path:
- Automation state:
Reason:
Action taken:
```

## Automation 模式

当本 skill 由 Codex heartbeat/cron 唤醒时，同时使用 `experiment-automation-manager`。
automation 只负责定时唤醒；本 skill 才负责汇总判断。每次检查后更新：

```text
reports/AUTOMATION_STATE.json
```

最少记录 `last_check_at`、`last_successful_check_at`、`consecutive_failures`、
`last_decision`、`last_log_size`、`last_result_mtime`、`blocked_reason` 和 `next_action`。

automation prompt 必须只读，禁止启动新实验、同步代码、修改代码、修改配置、删除远程产物、
改变 evaluator/metric/环境定义或写正式 claim。

## 结束条件

- `COMPLETED`：全部 worker 完成且结果文件可读；停止 automation，并建议进入 result ingest、
  `verified-result-registry` 和 `training-audit`。
- `STOP`：有明确证据表明继续会浪费资源或污染结果；保留证据，不删除产物。
- `INSPECT`：需要主 Codex 或用户判断；automation 可以暂停或降频。
- `BLOCKED`：连续 3 次 SSH/权限/路径失败或 automation 自身无法读取状态；写入
  `AUTOMATION_STATE.json` 并通知用户。

不要因单个噪声点停止训练；STOP 需要明确证据。全部 worker 完成时返回 COMPLETED 并转入 result ingest、verified result registry、audit。
