---
title: Stable-Baselines3 Checklist (Gym-Ocean)
version: 1.0.0
status: draft
---

# SB3 训练/评估一致性排查清单

在 `training-setup` 需要逐项核对 SB3 配置、复现性和公平比较时读取本文件。

## VecNormalize 时点对齐

- 训练开启 VecNormalize → 评估必须加载**同一**统计,不能用未归一化 env 评估。
- `best_model.zip` ↔ `vec_normalize.pkl`;`final_model.zip` ↔ `vec_normalize_final.pkl`。
- `train.py` 在 `RUN_CONTEXT.vec_normalize_gate` 写了 `best_stats_sha256`、`best_stats_aligned`、
  `final_stats_aligned`;核对 aligned 是否为 true、文件是否存在。
- 评估侧(`evaluate.py`)使用与 run `config/` 快照一致的 wrapper / VecEnv。

## seed 覆盖

- seed 同时作用于:环境 `reset(seed=...)`、action space、SB3 model(`model.set_random_seed` 或构造参数)。
- 单 seed 只形成观察;正式结论 3 seed 起,聚合用 `aggregate_seeds.py`,不 cherry-pick best seed。

## on-policy vs off-policy

- PPO 用多 `n_envs` + `n_steps`;SAC/TD3/DDPG 关注 replay buffer、`learning_starts`、`train_freq`、
  `gradient_steps`、target update、eval frequency。
- 两类 `n_envs` 差异必须在 `RUN_CONTEXT` / `config/` 快照中可见。

## TD3/DDPG 异常一致排查

不同算法结果异常一致时,按顺序排查:action noise 是否配置且合理 → seed → policy kwargs →
模型保存/加载逻辑 → 是否实际加载了错误的 checkpoint。

## 配置快照可追溯

- policy kwargs、learning_starts、buffer、batch、gamma、tau、learning_rate 等写入算法 config 与
  `config/algorithm.yaml` 快照。
- 模型 best/final/checkpoint/TensorBoard 路径在 `RUN_CONTEXT` / `RUN_NOTE` 中可追溯(大产物只记 pointer)。
