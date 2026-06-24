---
title: 实验结果记录模板
version: 1.0.0
created: 2026-06-25
updated: 2026-06-25
author: Wang Zihao
status: draft
---

# <run_id>

## 目标

<为什么跑这次实验>

## 执行摘要

- host：
- remote_run_id：
- command：
- commit：
- started_at：
- finished_at：
- exit_code：

## 关键变量

- scenario：
- algo：
- timesteps：
- n_envs：
- seed(s)：
- 相对上次改变：

## 结果

- mean_reward：
- success_rate：
- mean_episode_length：
- best_model：
- final_model：
- tensorboard：
- evaluation：

## 监控结论

- runtime：
- training signal：
- 异常：

## 结论

- 本次是否达到预期：
- 失败分类：runtime | training | env_definition | rl_eval | algorithm | none
- 下一步：
