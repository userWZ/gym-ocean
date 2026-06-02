---
name: env-trainability-gate
description: >-
  对 Gym-Ocean 新建或修改后的 DRL 任务环境运行可训练性 gate。包括 random policy rollout、
  reward/length/termination 分布、PPO/SAC 短预算 smoke、可学性 warning 和
  trainability_smoke/results_summary.json。
---

# Gym-Ocean Env Trainability Gate

## 目标

确认任务环境不是明显不可 rollout、不可训练或训练管线损坏。它是环境验证的一部分，
不是正式算法比较。

## 输入

- scenario 或 Gym id。
- `ENV_CONTEXT.json` 和 `ENV_CONTRACT.md`。
- random rollout seeds。
- PPO/SAC smoke 预算和通过标准。

## 必查项

- random policy 能稳定 reset/step，不出现 NaN/Inf。
- reward、episode length、termination reason、collision、success 分布可解释。
- PPO/SAC 短预算训练能启动、保存模型、写 evaluation JSON/TSV。
- 短训结果若 success 仍为 0，应检查 reward 是否提供学习信号。
- 若 reward 高但 success 为 0，标记 success threshold / termination 需要审计。

## 输出

```text
trainability_smoke/
├── results_summary.json
├── ppo_smoke/
└── sac_smoke/
rollout_checks/
├── random_policy_summary.json
└── random_policy_episodes.tsv
```

## Verdict

- `pass`：可进入训练实验。
- `pass_with_warnings`：可训练但 claim 需披露 warning。
- `exploratory_only`：只可用于调试或 pilot。
- `fail`：禁止作为正式训练环境。

## 硬规则

- 不在本地跑长训练；短训需要 GPU 时使用 `remote-experiment-runner`。
- 不修改 reward、success 或 termination 来“修到可训练”，除非用户明确要求环境设计改动。
