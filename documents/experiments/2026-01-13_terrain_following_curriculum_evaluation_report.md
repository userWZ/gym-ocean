---
title: 地形跟随Curriculum评估报告
version: 1.1.0
created: 2026-01-13
updated: 2026-01-19
author: Claude Code
status: deprecated
---

# 地形跟随Curriculum评估报告

> ⚠️ **注意**: 此报告基于旧的课程设计（含独立悬浮障碍物）。2026-01-19 已重构课程设计，
> Stage 4 从 `stage4_obstacles` 重命名为 `stage4_complex`，Stage 4-5 已移除独立障碍物，
> 改用增强的地形复杂度。详见 [2026-01-19_terrain_following_curriculum_redesign.md](../changelog/2026-01-19_terrain_following_curriculum_redesign.md)。

## 评估概述

本报告对地形跟随（Terrain Following）curriculum学习的5个阶段进行了系统评估，每个阶段评估了20个episode，使用各阶段最新训练的PPO模型。

**评估日期**: 2026-01-13
**评估方法**: 确定性策略评估（deterministic=True）
**随机种子**: 42
**Episode数**: 每阶段20个

## Curriculum阶段定义（旧版本）

| 阶段 | 名称 | 描述 |
|------|------|------|
| Stage 1 | Basic | 平坦地形，固定高度，无障碍物，无海流 |
| Stage 2 | Slope | 斜坡地形，学习适应地形变化 |
| Stage 3 | Rocky | 崎岖地形，更复杂的地形特征 |
| Stage 4 | Obstacles | ~~障碍物环境，需要避障能力~~ **已废弃，改为 Complex（高复杂度地形）** |
| Stage 5 | Full | ~~崎岖地形 + 障碍物 + 海流~~ **已更新为：极高复杂度地形 + 中等海流** |

## 评估结果汇总

### 整体表现

| 阶段 | 模型 | 平均奖励 | 成功率 | 平均步数 | 状态 |
|------|------|----------|--------|----------|------|
| Stage 1 (Basic) | stage1_basic_ppo_20260112_230613 | -1003.00 ± 3.63 | **0%** | 865.2 | ❌ 失败 |
| Stage 2 (Slope) | stage2_slope_ppo_20260112_230759 | -1001.54 ± 1.92 | **0%** | 960.2 | ❌ 失败 |
| Stage 3 (Rocky) | stage3_rocky_ppo_20260112_231056 | **378.25 ± 160.91** | **75%** | 1292.5 | ✅ 良好 |
| Stage 4 (Obstacles) | stage4_obstacles_ppo_20260112_231549 | -276.59 ± 391.30 | **0%** | 957.0 | ❌ 失败 |
| Stage 5 (Full) | stage5_full_ppo_20260112_231930 | -166.29 ± 269.61 | **0%** | 846.9 | ❌ 失败 |

### 详细分析

#### Stage 1: Basic (基础地形)
- **成功率**: 0% (0/20)
- **奖励范围**: -1014.70 ~ -1000.04
- **平均步数**: 865.2 steps
- **问题分析**:
  - 所有episode均以失败告终
  - 奖励接近-1000，表明触发了主要的失败惩罚
  - 可能原因：模型训练不足或任务配置过于严格

#### Stage 2: Slope (斜坡地形)
- **成功率**: 0% (0/20)
- **奖励范围**: -1007.15 ~ -1000.02
- **平均步数**: 960.2 steps
- **问题分析**:
  - 所有episode均失败
  - 与Stage 1类似的失败模式
  - 可能是训练不充分或curriculum过渡过快

#### Stage 3: Rocky (崎岖地形) ⭐
- **成功率**: 75% (15/20)
- **奖励范围**: 59.61 ~ 541.77
- **平均步数**: 1292.5 steps
- **成功案例**:
  - Episode 1: 511.30 (成功)
  - Episode 2: 506.31 (成功)
  - Episode 6: 522.90 (成功)
  - Episode 16: 541.77 (成功，最高奖励)
- **失败案例**:
  - Episode 3: 152.28 (失败，步数过少)
  - Episode 10: 77.56 (失败)
  - Episode 12: 59.61 (失败，最低奖励)
- **优势**: 这是唯一表现良好的阶段，可能训练更充分或任务难度合适

#### Stage 4: Obstacles (障碍物)
- **成功率**: 0% (0/20)
- **奖励范围**: -1006.85 ~ 95.51
- **平均步数**: 957.0 steps
- **问题分析**:
  - 所有episode均失败
  - 奖励方差很大 (±391.30)，表明策略不稳定
  - 障碍物避让能力不足

#### Stage 5: Full (综合环境)
- **成功率**: 0% (0/20)
- **奖励范围**: -866.37 ~ 137.33
- **平均步数**: 846.9 steps
- **问题分析**:
  - 所有episode均失败
  - 表明模型未能掌握综合技能
  - 需要更长的训练时间或改进curriculum设计

## 问题诊断

### 主要发现

1. **只有Stage 3表现良好** (75%成功率)
   - 这表明curriculum学习可能存在问题
   - 各阶段之间可能缺乏有效的知识迁移

2. **Stage 1和Stage 2完全失败**
   - 基础阶段的失败表明训练可能存在问题
   - 可能需要检查训练配置和超参数

3. **Stage 4和Stage 5完全失败**
   - 障碍物避让能力不足
   - 综合环境表现差，说明泛化能力弱

### 可能原因

1. **训练不充分**:
   - 训练步数可能不足
   - 学习率或其他超参数可能不合适

2. **Curriculum设计问题**:
   - 阶段间难度跳跃可能过大
   - 缺乏渐进式难度增加

3. **任务配置问题**:
   - 终止条件可能过于严格
   - 奖励函数可能需要调整

4. **模型保存问题**:
   - best_model.zip 可能未正确保存
   - 可能需要保存更多的checkpoint

## 建议

### 短期改进

1. **检查训练日志**:
   - 查看各阶段的训练曲线
   - 确认模型是否真正收敛

2. **重新训练失败阶段**:
   - Stage 1, 2, 4, 5 需要重新训练
   - 考虑增加训练步数

3. **调整奖励函数**:
   - 检查终止惩罚（-1000）是否合理
   - 考虑添加中间奖励引导学习

### 长期改进

1. **改进Curriculum设计**:
   - 使用更渐进的难度增加
   - 考虑使用自适应curriculum

2. **使用Curriculum Learning策略**:
   - 从Stage 3的模型作为预训练
   - 逐步fine-tune到其他阶段

3. **改进评估方法**:
   - 添加更多评估指标（高度误差、障碍物碰撞等）
   - 可视化更多episode以理解失败模式

## 可视化结果

评估生成了以下可视化图表（保存在 `baselines/results/terrain_following/curriculum/evaluation_plots/`）:

每个episode包含6个图表:
- `trajectory_3d.png` - 3D轨迹
- `summary.png` - 摘要统计
- `state_history.png` - 状态历史
- `control_history.png` - 控制输入历史
- `error_history.png` - 跟踪误差历史
- `terrain_clearance_history.png` - 地形间隙历史

## 附录：评估数据

详细的评估结果保存在:
- `baselines/results/terrain_following/curriculum/stage1_evaluation.yaml`
- `baselines/results/terrain_following/curriculum/stage2_evaluation.yaml`
- `baselines/results/terrain_following/curriculum/stage3_evaluation.yaml`
- `baselines/results/terrain_following/curriculum/stage4_evaluation.yaml`
- `baselines/results/terrain_following/curriculum/stage5_evaluation.yaml`

## 结论

本次评估揭示了地形跟随curriculum学习存在显著问题：

1. **唯一成功的阶段**: Stage 3 (75%成功率)
2. **失败率高达80%**: 5个阶段中有4个完全失败
3. **需要深入调查**: 训练过程、curriculum设计、任务配置

建议优先检查训练日志，确认模型是否正确训练，然后考虑重新训练失败阶段或调整curriculum策略。
