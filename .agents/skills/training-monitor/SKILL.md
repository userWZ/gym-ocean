---
name: training-monitor
description: >-
  监控正在运行的 Gym-Ocean/DRL 训练并输出 CONTINUE、WAIT、STOP、INSPECT、
  COMPLETED 或 BLOCKED。协调 runtime-watchdog 与 training-quality-monitor，检查
  SSH/tmux/GPU/log/result growth、NaN/Inf、发散、plateau、eval 异常、success mismatch、
  queue state 和 automation state。
---
# Training Monitor

## 治理元数据

```yaml
tier: daily
status: active
owner_agent: monitor-diagnosis-agent
subchecks: [runtime-watchdog, training-quality-monitor]
tool_generated_artifacts:
  - "reports/TRAINING_MONITOR.md : algorithms/baseline/drl/train.py"
  - "TensorBoard logs : algorithms/baseline/output/**/logs"
```


## 目标

把 runtime health 和 training quality 汇总成一次只读监控判断。此 skill 独立执行。

## 资源

- Verdicts：`references/monitor-verdicts.md`
- Runtime layer：`runtime-watchdog`
- Quality layer：`training-quality-monitor`
- Layout/backfill：`artifact-layout-manager`

## 工作流

1. 读取 run context、`EXPERIMENT_PRESET.md`、`metrics.json`、`config/` 快照、queue state、
   remote run 指针、已有 `reports/TRAINING_MONITOR.md`。
2. 用 `runtime-watchdog` 判断 SSH、tmux/session、GPU、log growth、result files、OOM、stale output。
3. 用 `training-quality-monitor` 判断 reward/loss/eval/success_rate、NaN/Inf、plateau、divergence、metric mismatch。
4. 合并证据并输出 verdict。
5. 追加记录到 `reports/TRAINING_MONITOR.md`。
6. 若由 heartbeat/cron 唤醒，交给 `experiment-automation-manager` 更新 `reports/AUTOMATION_STATE.json`。

## 记录模板

```markdown
## <timestamp> <run/job id>
Decision: CONTINUE | WAIT | STOP | INSPECT | COMPLETED | BLOCKED
Evidence:
- Runtime:
- Training:
- Log path:
- Result path:
- Automation state:
Reason:
Action taken:
```

## 硬规则

- 监控只读，不启动新实验，不同步代码，不改代码、配置、evaluator、metric、环境定义或 claim。
- `STOP` 必须有明确证据；不要因单个噪声点停止训练。
- `BLOCKED` 表示监控本身失明，应暂停或关闭 automation。
