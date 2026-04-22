---
name: runtime-watchdog
description: >-
  只监控 Gym-Ocean 远程训练运行时健康：SSH、tmux/session、GPU util/memory、run.log 增长、
  result file growth、OOM、stale log、missing output。与训练质量判断分离。
---

# Gym-Ocean Runtime Watchdog

## 目标

判断训练是否还在正常运行，不解释算法是否学得好。

## 检查项

- `remote_experiment status`。
- tmux/session 是否存在。
- GPU util/memory 是否符合预期。
- `run.log` 是否增长，尾部是否有 Traceback/OOM。
- `queue_state/`、worker TSV、evaluation JSON 是否生成或增长。
- 远程目录、权限、conda/PATH/PYTHONPATH 是否异常。

## 输出

Decision:

- `CONTINUE`：运行时健康。
- `WAIT`：信号不足，稍后再看。
- `STOP`：OOM loop、进程死、日志长期停滞、缺关键产物。
- `INSPECT`：需要主 agent 判断。
- `COMPLETED`：所有 worker 完成，可进入 result ingest。

## 记录

每次检查追加到 `reports/TRAINING_MONITOR.md` 或旧 run 的 `TRAINING_MONITOR.md`。

## 硬规则

- 不启动新实验。
- 不修改代码或配置。
- 不删除远程产物。
- 当前环境无 SSH 权限时，通知主 agent 并建议删除 heartbeat。
