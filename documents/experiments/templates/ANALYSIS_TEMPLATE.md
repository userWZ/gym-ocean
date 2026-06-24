---
title: 实验结果分析模板
version: 1.0.0
created: 2026-06-25
updated: 2026-06-25
author: Wang Zihao
status: draft
---

# <run_id> 结果分析

## 结论先行

- 一句话结论：
- 是否值得继续：
- 下一步动作：

## 指标

| 指标 | 数值 | 说明 |
| --- | --- | --- |
| mean_reward | | |
| success_rate | | |
| mean_episode_length | | |
| wall_clock | | |

## 曲线与可视化

- reward curve：
- success curve：
- trajectory / rollout：
- 3D screenshot / video：

## 现象解释

- 学到了什么：
- 没学到什么：
- 是否存在 reward 高但 success 低：
- 是否存在 train/eval mismatch：

## 失败分类

- runtime：
- training：
- env_definition：
- rl_eval：
- algorithm：

## 下一轮候选

1. <最小改动候选>
2. <备选候选>
3. <如果失败继续查什么>
