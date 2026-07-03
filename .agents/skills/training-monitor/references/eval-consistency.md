---
title: Evaluation Consistency Checklist (Gym-Ocean)
version: 1.0.0
status: draft
---

# 评估一致性排查清单(原 rl-eval-auditor)

`training-monitor` C 层做 daily 初筛、`experiment-evidence` audit 做 claim 前深审时读取本文件。
确认 DRL evaluation 结果真实、可解释、可比较。

## 检查项

- success condition 来自环境定义,不从 reward 猜测;来源必须是 `info` 明确字段
  (`termination.success` / `episode_summary.success` / `episode.success`),`evaluate.py` 已写 `success_source`。
- termination/truncation reason 完整记录。
- `evaluations/evaluation.json` 与 `episodes.tsv` 聚合值一致。
- 评估使用的 scenario、algorithm config、VecNormalize/wrapper 与 run `config/` 快照一致。
- `mean_reward`、`success_rate`、`mean_length` 计算正确。
- reward components(`info["reward_terms"]`)能解释最终指标。
- train/eval wrapper、VecEnv、Monitor 一致。

## 高风险信号

- **reward 高但 success_rate 为 0**:DRL 最常见 silent failure;标 success threshold 或任务设计 warning,
  不能据此认为"任务已解决"。
- **TD3/DDPG 结果异常一致**:查 seed、action noise、加载逻辑或实现等价。
- **train/eval 口径不一致**:VecNormalize 未加载、wrapper 顺序不同 → 结果 non-comparable。

## 输出

`PASS` / `WARN` / `FAIL` / `UNVERIFIABLE`。WARN/FAIL 不删除结果,只标记 claim 风险和下一步检查。
