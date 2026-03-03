---
title: Residual RL 实验评估状态与问题分析
version: 1.0.0
created: 2026-03-03
updated: 2026-03-03
author: Auto
status: published
---

# Residual RL 实验评估状态与问题分析

## 1. 当前实验概况

### 1.1 已完成实验

| 实验 | 任务 | 方法 | 训练步数 | 模型位置 |
|------|------|------|---------|---------|
| Multi-task | PathFollowing (intermediate) | PID / Pure PPO / Res-PPO | 200K | `results/residual_rl/multi_task_20260302_001622/` |
| Multi-task | Hover (hover_stability) | PID / Pure PPO / Res-PPO | 200K | 同上 |
| Multi-task | TrajectoryTracking (default) | PID / Pure PPO / Res-PPO | 200K | 同上 |
| Multi-task | Docking (default) | PID / Pure PPO / Res-PPO | 200K | 同上 |
| Scale 消融 | PathFollowing | Res-PPO α=0.1/0.2/0.3/0.5 | 200K | `results/residual_rl/overnight_20260302_010925/scale_ablation/` |
| 扩展训练 | PathFollowing | Pure PPO / Res-PPO | 500K | `results/residual_rl/overnight_20260302_010925/extended_500k/` |
| Paper 实验 | PathFollowing (calm) | PID/PPO/Res-PPO/AR-PPO/DA-PPO | 1M | `results/residual_rl_paper/path_following/calm/` |
| Paper 实验 | PathFollowing (moderate/rough) | 仅 PID | — | `results/residual_rl_paper/path_following/` |
| Paper 实验 | TrajectoryTracking (calm/moderate/rough) | 仅 PID | — | `results/residual_rl_paper/trajectory_tracking/` |
| Paper 实验 | Docking (calm/moderate/rough) | 仅 PID | — | `results/residual_rl_paper/docking/` |

### 1.2 之前报告的奖励数据（overnight 实验 2026-03-02）

| 任务 | PID Return | PPO Return | Res-PPO Return | Res-PPO vs PID |
|------|:----------:|:----------:|:--------------:|:--------------:|
| PathFollowing | -63.4 ± 26.2 | -273.0 ± 187.6 | **-17.5 ± 11.3** | +72.4% |
| Hover | 312.2 ± 159.3 | 251.3 ± 45.5 | **361.9 ± 270.1** | +15.9% |
| TrajectoryTracking | 2482.0 ± 0.1 | 2561.1 ± 0.4 | 2502.7 ± 0.9 | +0.8% |
| Docking | **2.4 ± 3.2** | -48.1 ± 35.9 | -4.4 ± 22.5 | -279.8% |

## 2. 已发现的评估问题（严重）

### 2.1 问题 1：overnight 实验没有收集任务完成率

**文件**: `residual_rl/overnight_experiment.py` → `evaluate_method()`

该函数只收集 `returns` 和 `lengths`，**完全没有记录** `terminated`/`truncated`/`success`。我们不知道上表中的任何方法是否真正完成了任务。

### 2.2 问题 2：evaluate_residual.py 使用了错误的 info key

**文件**: `residual_rl/evaluate_residual.py` line 88

```python
# 错误：key 是 'is_success'
'completed': info.get('episode', {}).get('is_success', False),

# 正确应为：
'completed': info.get('episode', {}).get('success', False),
```

`base_env.py` 写入的 key 是 `info['episode']['success']`，不是 `is_success`。即使任务成功也永远返回 False。

### 2.3 问题 3：没有任务级 KPI 指标

所有评估脚本只看 reward，但 reward 的绝对值不能反映任务是否完成。例如：
- PathFollowing Res-PPO return=-17.5、mean_length=51.78——**无法判断是更快完成了路径还是更早崩溃了**
- TrajectoryTracking 所有方法 length=2500（max_steps），**没有一个触发 terminated**

### 2.4 问题 4：各环境的成功条件

| 环境 | `terminated=True` 条件 | `truncated=True` 条件 | 正确的 success 判定 |
|------|----------------------|---------------------|-------------------|
| PathFollowing | `reached_goal` (所有航路点到达) | 碰撞、路径偏离、步数超限、姿态超限、奖励过低 | `terminated and not collided` |
| Hover | `consecutive_stable_steps >= hold_duration` | 位置误差过大、碰撞、步数超限 | `terminated` |
| TrajectoryTracking | `trajectory_complete` (轨迹时间结束) | 位置误差过大、碰撞、步数超限 | `terminated` |

### 2.5 问题 5：TrajectoryTracking 的 success 定义可能有问题

`trajectory_complete` 依赖 `self.trajectory.is_complete(self.current_time)`。如果 max_steps < 轨迹持续时间对应的步数，则永远无法 `terminated=True`，所有 episode 都会因 truncated 结束。从 overnight 数据看（所有方法 length=2500），确实如此。

## 3. 关键待回答的问题

| 问题 | 为什么重要 | 如何回答 |
|------|----------|--------|
| PathFollowing Res-PPO 是否真正到达了目标？ | Return 改善可能只是"死得更快" | 检查 `success` 和 `progress_pct` |
| Hover Res-PPO 是否维持了稳定悬停？ | Return 高但方差大，可能不稳定 | 检查 `consecutive_stable_steps` 和 `position_error` |
| TrajectoryTracking 是否有方法完成了轨迹？ | 所有 length=2500 暗示全部超时 | 检查 `trajectory_complete` 和 max_steps 配置 |
| 各方法的终止原因分布如何？ | 区分"成功完成"vs"碰撞"vs"偏离"vs"超时" | 收集 `termination_reason` |

## 4. 决策：暂时放弃 Docking

**原因**：
- PID 基线本身 success_rate 很低（Docking PID return=2.4，说明任务本身就极难）
- Res-PPO 训练曲线在 40K 步后快速退化
- Docking 任务奖励稀疏，200K 训练步数不足
- 当前 Docking PID 适配器设计可能不够好

**后续计划**：先在 PathFollowing/Hover/TrajectoryTracking 上做出可靠结果后，再考虑 Docking。

## 5. 修复方案：evaluate_comprehensive.py

已创建 `residual_rl/evaluate_comprehensive.py`，修复上述所有问题：

### 5.1 收集的指标

**通用指标**（所有任务）：
- `success`: 来自 `info['episode']['success']`（正确的 key）
- `terminated` / `truncated`: 区分成功终止 vs 失败截断
- `termination_reason` / `termination_category`: 来自 TerminationTracker
- `return`, `length`

**PathFollowing 专属**：
- `cross_track_error` (mean, max, RMSE): 路径跟踪精度
- `heading_error` (mean, max): 航向跟踪精度
- `progress_pct`: 路径完成百分比 (0-100%)
- `goal_distance`: 终止时离目标的距离

**Hover 专属**：
- `position_error` (mean, max, RMSE, final): 位置跟踪精度
- `max_stable_steps`: 最大连续稳定步数

**TrajectoryTracking 专属**：
- `position_error` (mean, max, RMSE): 轨迹跟踪精度

### 5.2 使用方法

```bash
# 在远程 GPU 服务器上运行
cd /path/to/gym_ocean

# 完整评估（3 任务 × 3 方法 × 50 episodes）
python residual_rl/evaluate_comprehensive.py

# 单任务
python residual_rl/evaluate_comprehensive.py --task path_following

# 更多 episodes
python residual_rl/evaluate_comprehensive.py --episodes 100

# 自定义模型路径
python residual_rl/evaluate_comprehensive.py \
    --model-base results/residual_rl/multi_task_20260302_001622
```

### 5.3 输出

```
results/residual_rl/comprehensive_eval_{timestamp}/
├── results.json    # 每个 episode 的详细数据
└── summary.json    # 汇总统计（含终止原因分布）
```

## 6. 下一步行动

### 6.1 立即执行（远程 GPU 服务器）

1. **运行完整评估**：`python residual_rl/evaluate_comprehensive.py --episodes 50`
2. **检查 TrajectoryTracking 配置**：确认 max_steps vs trajectory_duration 是否匹配
3. **根据评估结果决定**：
   - 如果 PathFollowing success_rate 高 → 核心结果可靠，继续完善
   - 如果 PathFollowing success_rate 低 → 需要排查原因，可能需要调整训练

### 6.2 后续实验

1. 多 seed 训练（至少 3 seeds）
2. 在 moderate/rough 条件下训练 RL 方法
3. 修复 Adaptive Blending 的 GatingNetwork 梯度问题
4. TrajectoryTracking 的 max_steps / trajectory_duration 配置调整
