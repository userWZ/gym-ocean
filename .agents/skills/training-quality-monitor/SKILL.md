---
name: training-quality-monitor
description: >-
  监控 Gym-Ocean DRL 训练质量：reward/loss/eval/success_rate、NaN/Inf、plateau、发散、
  reward 高但 success 为 0、TD3/DDPG 异常一致、eval wrapper mismatch。与 runtime watchdog 分离。
---

# Gym-Ocean Training Quality Monitor

## 目标

判断训练信号是否可信、是否需要继续等待、停止或进入审计，不负责进程存活判断。

## 检查项

- reward curve、eval mean reward、success_rate。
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

## 硬规则

- 不因单个噪声点停止训练。
- 训练质量异常不等于环境错误；需要时交给 `rl-eval-auditor` 或 `env-validation-loop`。
- pilot 信号只能生成候选，不能生成正式 claim。
