---
name: training-quality-monitor
description: >-
  监控 Gym-Ocean DRL 训练质量：reward/loss/eval/success_rate、NaN/Inf、plateau、发散、
  reward 高但 success 为 0、TD3/DDPG 异常一致、eval wrapper mismatch。与 runtime watchdog 分离，
  可由 Codex automation 周期性唤醒但只做只读质量判断。
---
# Gym-Ocean Training Quality Monitor

## 治理元数据

```yaml
tier: subcheck
status: active
owner_agent: monitor-diagnosis-agent
tool_generated_artifacts:
  - "TensorBoard logs / metrics.json : algorithms/baseline/drl/train.py"
```


## 目标

判断训练信号是否可信、是否需要继续等待、停止或进入审计，不负责进程存活判断。

## 检查项

- reward curve、eval mean reward、success_rate。
- scenario、算法 config、CLI 覆盖是否与 `EXPERIMENT_PRESET.md` / `config/` 快照一致。
- episode length、termination reason、collision/failure rate。
- policy/value/critic loss、entropy、learning rate。
- NaN/Inf、发散、长期 plateau。
- reward 高但 success_rate 为 0。
- TD3/DDPG 结果异常一致。
- train/eval wrapper 或 VecEnv 不一致。

## 输出

- `CONTINUE`
- `WAIT`
- `STOP`
- `INSPECT`
- `COMPLETED`

证据必须包含 metric source path 和最近关键数值。

## Automation 模式

由 heartbeat/cron 唤醒时，必须先确认 runtime 层没有阻塞；如果 SSH、日志或 result 文件不可读，
返回 `INSPECT` 并交给 `runtime-watchdog`，不要凭空判断训练质量。

质量判断应写入 `reports/TRAINING_MONITOR.md`，并把摘要交给
`experiment-automation-manager` 更新 `reports/AUTOMATION_STATE.json`：

- 最近可读 metric 文件。
- 最近 eval step/episode。
- `success_rate`、`mean_reward`、`mean_length`、termination reason 摘要。
- NaN/Inf、plateau、发散、reward-success mismatch 等 warning。

`COMPLETED` 只表示质量层可进入结果 ingest；正式结论仍必须经过
`verified-result-registry`、`training-audit` 和 `training-result-to-claim`。

## 硬规则

- 不因单个噪声点停止训练。
- 训练质量异常不等于环境错误；需要时交给 `rl-eval-auditor` 或 `env-validation-loop`。
- pilot 信号只能生成候选，不能生成正式 claim。
- 不修改训练配置、evaluator、success metric、环境真值或 claim 数字来源。
