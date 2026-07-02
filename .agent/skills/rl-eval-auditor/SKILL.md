---
name: rl-eval-auditor
description: >-
  审计 Gym-Ocean DRL 评估一致性：success_rate、termination reason、reward components、
  evaluation JSON、episode evidence、train/eval wrapper、reward 高但 success 为 0、TD3/DDPG 异常一致。
---
# Gym-Ocean RL Eval Auditor

## 治理元数据

```yaml
tier: daily
status: active
owner_agent: monitor-diagnosis-agent
used_by_agents: [evidence-audit-agent]
tool_generated_artifacts:
  - "evaluation.json / episodes.tsv / success_source : algorithms/baseline/drl/evaluate.py"
```


## 目标

确认 DRL evaluation 结果真实、可解释、可比较。

## 检查项

- success condition 是否来自环境定义，而不是从 reward 猜测。
- termination/truncation reason 是否完整记录。
- `evaluation.json` 与 `episodes.tsv` 聚合值是否一致。
- evaluation 使用的 scenario、algorithm config、VecNormalize/wrapper 是否与 run `config/` 快照一致。
- mean_reward、success_rate、mean_length 的计算是否正确。
- reward components 是否能解释最终指标。
- train/eval wrapper、VecEnv、Monitor 是否一致。
- reward 高但 success_rate 为 0 是否需要 success threshold 或任务设计 warning。
- TD3/DDPG 结果异常一致是否来自 seed、action noise、加载逻辑或实现等价。

## 输出

- `PASS`
- `WARN`
- `FAIL`
- `UNVERIFIABLE`

WARN/FAIL 不删除结果，只标记 claim 风险和下一步检查。
