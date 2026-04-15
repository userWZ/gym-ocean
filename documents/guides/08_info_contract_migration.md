---
title: Info Contract 迁移指南
version: 1.0.0
created: 2026-04-09
updated: 2026-04-09
author: Gym-Ocean Team
status: published
---

# `v0.4.0` Info Contract 迁移指南

从 `v0.4.0` 起，`gym_ocean` 不再保留旧版顶层 `info` 字段兼容层。所有研究代码应迁移到统一 schema。

## 1. 新的顶层字段

`reset()` / `step()` 的 `info` 统一包含：

- `task_name`
- `task`
- `bounds`
- `episode`
- `termination`
- `reward_terms`
- `cost_terms`
- `task_metrics`
- `safety_metrics`

## 2. 旧字段到新字段映射

| 旧字段 | 新字段 |
|--------|--------|
| `info["rewards"]` | `info["reward_terms"]` |
| `info["collision"]` | `info["safety_metrics"]` |
| `info["progress"]` | `info["task_metrics"]["progress"]` |
| `info["termination_reason"]` | `info["termination"]["reason"]` |
| `info["is_success"]` | `info["episode"]["success"]` |
| `info["cross_track_error"]` | `info["task_metrics"]["cross_track_error"]` |
| `info["heading_error"]` | `info["task_metrics"]["heading_error"]` |
| `info["clearance_error"]` | `info["task_metrics"]["clearance_error"]` |

## 3. 示例

旧写法：

```python
obs, reward, terminated, truncated, info = env.step(action)

rewards = info["rewards"]
collided = info["collision"]["collided"]
progress = info["progress"]
termination_reason = info["termination_reason"]
is_success = info["is_success"]
```

新写法：

```python
obs, reward, terminated, truncated, info = env.step(action)

rewards = info["reward_terms"]
collided = info["safety_metrics"]["collided"]
progress = info["task_metrics"]["progress"]
termination_reason = info["termination"]["reason"]
is_success = info["episode"]["success"]
```

## 4. 迁移建议

- 训练与评估脚本优先改读 `task_metrics` 和 `safety_metrics`
- 可视化脚本优先改读 `termination` 和 `episode`
- Safe RL 代码优先改读 `cost_terms` 与 `safety_metrics`
- 不要再新增任何旧字段读取逻辑
