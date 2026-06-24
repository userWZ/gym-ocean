---
title: 训练监控记录模板
version: 1.0.0
created: 2026-06-25
updated: 2026-06-25
author: Wang Zihao
status: draft
---

# <run_id> 训练监控

## <timestamp> <remote_run_id>

Decision: CONTINUE | WAIT | STOP | INSPECT | COMPLETED

Runtime:

- host / gpu：
- tmux / process：
- log growth：
- GPU util / memory：
- error tail：无 | 有（摘录）

Training:

- timesteps / progress：
- mean_reward：
- success_rate：
- loss / entropy / critic：
- 异常：NaN | plateau | reward 高但 success 0 | train/eval mismatch | 无

Artifacts:

- remote log：
- output dir：
- eval result：

Action:

- 继续等待 | 停止 | 需要诊断 | 已完成进入同步
