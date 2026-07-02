---
title: 实验预设条件模板
version: 1.1.0
created: 2026-06-25
updated: 2026-06-27
author: Wang Zihao
status: draft
---

# <run_id>

## 目标

- 问题：<这次要验证什么>
- 预期信号：<成功时应看到什么>
- 不做的事：<本次明确不验证什么>

## 代码状态

- branch：
- commit：
- git status：clean | dirty（dirty 时说明哪些文件不进入远程）
- 远程同步方式：remote_experiment.py --sync

## 环境与任务

- method：baseline | safe_rl | residual_rl | pinn
- scenario / preset：`gym_ocean/config/<task>/<category>/<preset>.yaml` 对应的加载名
- matrix id：无 | `gym_ocean/config/<task>/matrix.md::<id>`
- env 变更：无 | 有（列出文件）
- env 验证：random rollout | smoke | 已有记录 <env_id>

## 算法与预算

- algo：PPO | SAC | TD3 | DDPG | other
- algorithm config：algorithms/<method>/drl/configs/<algo>.yaml
- timesteps：
- n_envs：
- seeds：
- eval episodes：
- VecNormalize / wrapper：

## 配置快照

- env preset source：`gym_ocean/config/<task>/<category>/<preset>.yaml`
- algorithm config source：
- CLI overrides：
- resolved env snapshot：config/resolved_env.yaml
- output config snapshot：algorithms/<method>/output/<...>/config.yaml

## 设备

- host：5090 | ouc-server | 2080ti
- gpus：
- 预计时长：
- 选择理由：

## 产物位置

- output：algorithms/<method>/output/<...>
- result：algorithms/<method>/result/<run_id>/
- remote run：<提交后回填>

## 通过标准

- runtime：无 OOM / 无 Traceback / 日志持续增长
- training：reward 趋势 / success_rate / loss
- eval：mean_reward / success_rate / mean_length

## 风险

- 可能失败点：
- 若失败，优先诊断方向：runtime | training | env_definition | rl_eval | algorithm
