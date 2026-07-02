---
name: runtime-watchdog
description: >-
  只监控 Gym-Ocean 远程训练运行时健康：SSH、tmux/session、GPU util/memory、run.log 增长、
  result file growth、OOM、stale log、missing output 和 automation 自身阻塞。与训练质量判断分离。
---
# Gym-Ocean Runtime Watchdog

## 治理元数据

```yaml
tier: subcheck
status: active
owner_agent: remote-ops-agent
used_by_agents: [monitor-diagnosis-agent]
tool_generated_artifacts:
  - "remote status / tail : scripts/remote_gpu/remote_experiment.py"
```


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

每次检查只能追加到标准 layout 下的 `reports/TRAINING_MONITOR.md`。
旧 run 没有 `reports/` 时，返回 `ARTIFACT_LAYOUT_VIOLATION` 或要求主 agent 先 backfill；
不要再写 run 根目录的旧式 `TRAINING_MONITOR.md`。
由 automation 唤醒时，还必须更新 `reports/AUTOMATION_STATE.json` 中的 runtime 字段：

- `last_check_at`
- `last_successful_check_at`
- `consecutive_failures`
- `last_log_size`
- `last_result_mtime`
- `blocked_reason`

连续 3 次 SSH 失败、远程路径不可读、权限错误或状态文件缺失且无法推断时，返回
`INSPECT` 或 `STOP`，并建议主 agent 暂停/关闭 automation。不要让失明的 heartbeat
继续报平安。

## 硬规则

- 不启动新实验。
- 不修改代码或配置。
- 不删除远程产物。
- 当前环境无 SSH 权限时，通知主 agent 并建议删除 heartbeat。
- 不解释算法是否学得好；学习信号交给 `training-quality-monitor`。
