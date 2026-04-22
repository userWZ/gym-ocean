---
name: training-monitor
description: >-
  监控正在运行的 Gym-Ocean/DRL 训练：协调 runtime-watchdog 与
  training-quality-monitor，检查 SSH/tmux/GPU/log/result growth、NaN/Inf、发散、
  plateau、eval 异常、success mismatch 和 queue state。输出
  CONTINUE/WAIT/STOP/INSPECT/COMPLETED。
---

# Training Monitor Entry

这是 `training-research-loop` 的阶段入口。先读取 `../training-research-loop/SKILL.md`，然后执行 Phase T5 的 monitor 部分。

先分层判断：

- runtime health：优先使用 `runtime-watchdog`。
- training quality：优先使用 `training-quality-monitor`。

每次监控追加到 `reports/TRAINING_MONITOR.md`；旧 run 没有 `reports/` 时可追加到 `TRAINING_MONITOR.md`：

```markdown
## [timestamp] [run/job id]
Decision: CONTINUE | WAIT | STOP | INSPECT | COMPLETED
Evidence:
- Runtime: tmux/session/GPU/log growth/result files
- Training: reward/loss/eval/success_rate/NaN/plateau
- Log path:
- Result path:
Reason:
Action taken:
```

不要因单个噪声点停止训练；STOP 需要明确证据。全部 worker 完成时返回 COMPLETED 并转入 result ingest、verified result registry、audit。
