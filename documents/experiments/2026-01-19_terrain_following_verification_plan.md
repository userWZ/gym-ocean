---
title: 地形跟踪任务验证方案
version: 1.1.0
created: 2025-12-01
updated: 2026-01-19
author: Gym-Ocean Team
status: published
---

# 地形跟踪任务验证方案

此文档描述了如何逐步验证 `TerrainFollowingEnv` (地形跟踪) 任务的稳定性、正确性和可学习性。

> **设计理念 (2026-01-19 更新)**：地形跟踪任务中，挑战来自**地形本身**（山丘、岩石、起伏），
> 而不是独立的悬浮障碍物。Stage 4-5 已移除 `obstacle_avoidance` 奖励，改用增强的地形复杂度。

## 1. 验证目标

1.  **功能正确性**：确保地形生成、贴地路径生成、奖励计算和观测构建符合预期。
2.  **任务可行性**：确保生成的路径在物理上是可跟踪的（没有瞬间的高度突变）。
3.  **梯度合理性**：验证课程学习的难度梯度（从平坦地形到复杂地形+海流）是否合理。

## 2. 验证阶段规划

我们建议分五个阶段进行验证，每个阶段对应特定的测试脚本和检查点。

### 阶段一：组件功能验证 (Component Verification)

**目标**：在不启动完整 Environment 的情况下，验证核心算法逻辑。

*   **重点内容**：
    *   **地形生成**：检查 `ShapeNetTerrain` 或其他地形生成器的输出是否正常（范围、高度分布）。
    *   **路径生成**：验证 `generate_terrain_following_waypoints` 生成的航点：
        *   是否位于地形上方目标 `clearance` 高度。
        *   航点间距是否符合 `spread` 参数。
        *   是否存在从起点到终点的连通性。
    *   **奖励计算**：手动构造状态字典，验证 `TerrainFollowingReward` 的输出（特别是 `clearance` 和 `tracking` 奖励）是否符合公式预期。

*   **产出**：
    *   `scripts/verify_components.py`: 单元测试风格的脚本。
    *   `plots/path_terrain_overlay.png`: 路径与地形剖面叠加图，直观检查高度保持情况。

### 阶段二：环境集成验证 (Environment Integration)

**目标**：验证 Gym API 兼容性和仿真循环的基本功能。

*   **重点内容**：
    *   **初始化**：`env.reset()` 是否成功，是否根据 config 加载了正确的地形。
    *   **步进循环**：`env.step(action)` 是否返回正确的 `obs`, `reward`, `done`, `info` 格式。
    *   **观测空间**：检查 `obs` 的形状和数值范围（是否包含 NaN/Inf）。
    *   **终止条件**：
        *   **碰撞测试**：故意降低高度撞击海床，验证 `TerminationReason.COLLISION_SEAFLOOR`。
        *   **边界测试**：飞出边界，验证是否截断。

*   **产出**：
    *   `scripts/verify_env_loop.py`: 跑 100 steps 随机动作，检查是否有崩溃。

### 阶段三：基准控制验证 (Baseline Control)

**目标**：使用规则控制器（PID 或理想控制器）验证任务在物理上是可解的。

*   **重点内容**：
    *   构建一个 "Cheat Pilot"（上帝视角控制器），它知道航点位置。
    *   运行 Stage 1 (Basic) 和 Stage 2 (Slope)。
    *   如果 Cheat Pilot 经常失败，说明物理参数（如最大速度、转弯半径）或路径生成参数（如航点间距太近）不合理，需要调整 `default.yaml`。

*   **产出**：
    *   `scripts/run_pid_baseline.py`
    *   验证报告：PID 控制器在 Stage 1/2 的成功率。

### 阶段四：课程梯度验证 (Curriculum Progression)

**目标**：确保课程难度从 Stage 1 到 Stage 5 逐步递增。

*   **重点内容**：
    *   编写并在所有 Stage 上运行评估脚本。
    *   检查关键指标变化：
        *   **地形复杂度**：Stage 1 应平坦，Stage 4-5 应陡峭（高密度岩石）。
        *   **安全距离保持**：在复杂地形下，保持恒定高度的难度应增加。
        *   **海流影响**：Stage 5 添加中等海流，增加姿态稳定挑战。
    *   验证 Config 加载：确保 `stage1_basic.yaml` 到 `stage5_full.yaml` 正确覆盖了默认参数。
    *   **确认无独立障碍物**：Stage 4-5 不应有 `obstacles` 配置块或 `obstacle_avoidance` 奖励。

*   **产出**：
    *   `scripts/verify_curriculum.py`: 打印每个 Stage 加载后的关键参数（地形起伏度、岩石数量）。
    *   (可选) 可视化对比：生成每个 Stage 的 PyVista 截图。

### 阶段五：性能测试 (Performance)

**目标**：确保训练效率。

*   **重点内容**：
    *   测量 SPS (Steps Per Second)。
    *   地形碰撞检测通常是性能瓶颈，重点测试 Raycasting 的性能。

*   **产出**：
    *   性能基准数据 (例如：GTX 3090 上应达到 2000+ SPS)。

## 3. 建议执行计划

1.  **编写和运行组件验证脚本** (预计 10 分钟): 重点看路径和地形的 Z 轴关系。
2.  **可视化确认** (预计 5 分钟): 使用 PyVista 渲染 3D 场景，人工确认 "看起来对不对"。
3.  **Env 冒烟测试** (预计 5 分钟): 跑通随机循环。
4.  **构建 PID 基准** (预计 20 分钟): 这是一个重要的里程碑，能证明任务"能做"。
