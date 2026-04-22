---
name: failure-diagnosis
description: >-
  将 Gym-Ocean 环境验证和 DRL 训练失败结构化分类：runtime、training、
  environment definition、RL evaluation、claim integrity。用于 repair prompt、重跑策略和审计记录。
---

# Gym-Ocean Failure Diagnosis

## 失败类型

| 类型 | 例子 |
| --- | --- |
| `runtime_failure` | SSH 失败、tmux 消失、GPU idle、OOM、stale log、missing output |
| `training_failure` | NaN/Inf、reward collapse、plateau、critic divergence、eval 异常 |
| `environment_definition_failure` | API 不合规、space mismatch、reward 符号错误、termination 错误 |
| `rl_evaluation_failure` | reward 高但 success 为 0、success 判定过严、TD3/DDPG 异常一致 |
| `claim_integrity_failure` | 数字无来源、seed cherry-pick、verified result 缺失 |

## 输出字段

- `failure_type`
- `severity`
- `evidence_paths`
- `minimal_repair_allowed`
- `requires_user_or_main_agent_decision`
- `rerun_required`

## Repair 边界

可自动修 setup/pipeline bug；不可自动改 evaluator、success metric、environment truth、任务定义或 claim 数字。
