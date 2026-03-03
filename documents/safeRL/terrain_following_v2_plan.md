---
title: 研究方向A v2方案：地形跟踪安全强化学习重构计划
version: 1.0.0
created: 2026-02-27
updated: 2026-02-27
author: wzh
status: draft
---

# 研究方向 A v2 方案：地形跟踪安全强化学习重构计划

## 一、摘要

本文档提出研究方向 A（基于安全约束的 AUV 地形跟踪控制）的 **v2 重构方案**。v1 方案（5 阶段课程学习 + PPO）在实际训练中仅 Stage 3 达到 ~75% 成功率，其余阶段接近 0%。根因分析表明失败并非课程学习方法论本身的问题，而是 **观测设计、奖励函数、终止条件、训练预算和课程管道** 五个维度同时存在根本性缺陷。

v2 方案的核心策略：**先修复基础设施让普通 PPO 在所有阶段稳定收敛，再叠加 Safe RL（Lagrangian PPO + CACRL）产出论文级实验数据**。

**目标期刊**：Ocean Engineering（IF ~5.0）

**论文标题**：*Safety-Constrained Deep Reinforcement Learning for Terrain-Following Control of Autonomous Underwater Vehicles*

---

## 二、v1 方案失败根因分析

### 2.1 失败事实

| 阶段 | 成功率 | 平均奖励 | 训练步数 | 状态 |
|------|--------|---------|---------|------|
| Stage 1 (平坦) | 0% | -1003 | 150K | ❌ |
| Stage 2 (斜坡) | 0% | -1001 | 200K | ❌ |
| Stage 3 (崎岖) | 74-80% | +363~385 | 250K | ✅ 唯一成功 |
| Stage 4 (复杂) | 0-1% | -259~-340 | 300K | ❌ |
| Stage 5 (完整) | 0-1% | -140~-167 | 400K | ❌ |

### 2.2 五大根因（按严重程度排序）

#### 根因 1：观测空间中 92.6% 为无效信息（P0 致命）

当前观测空间 243 维，其中 **225 维声纳**（15×15 射线）占 92.6%。声纳系统仅检测球形障碍物，**不检测地形表面**。在 v1 重构后（Stage 4-5 移除独立障碍物），以及 Stage 1-3 本身无障碍物的情况下，225 维声纳输出 **全为零**，成为纯噪声。

真正携带地形信息的观测仅 **1 维**（净空误差 = `(clearance - target) / target`），严重不足——AUV 完全不知道前方地形的变化趋势，无法提前调整姿态。

**当前观测构成**：

| 组件 | 维度 | 信息价值 |
|------|------|---------|
| 载具状态 (速度+姿态+角速度) | 9 | ✅ 高 |
| 海流速度 | 3 | ✅ 中 |
| 航向/俯仰误差 | 2 | ✅ 高 |
| **声纳读数** | **225** | **❌ 无（无障碍物时全为零）** |
| 能量状态 | 3 | ⚠️ 低（不影响决策） |
| 净空误差 | 1 | ✅ 高但信息不足 |

#### 根因 2：奖励函数信号冲突且正反馈极弱（P0 致命）

- **冲突**：`tracking` 的进度奖励鼓励前进，`clearance` 在净空不足时施加最高 -10/步 的惩罚。地形变化剧烈时两个目标矛盾——前进 vs 抬升保持高度。
- **正负不对称**：安全区正奖励仅 +0.3/步，危险区惩罚 -10/步，正负比率 1:33。策略学到"高飞远离地形"而非"贴地跟踪"。
- **进度奖励太弱**：每步前进 ~0.015 归一化距离，即使 `k_progress=8`，进度奖励也仅 ~0.12/步，远不足以抵消负向惩罚。
- **完成奖励过于稀疏**：100 分的终点 bonus 在 2500-5000 步的 episode 中几乎不可见。
- **低效组件增加噪声**：`energy` 和 `smoothness` 贡献极小（~0.01/步）但增加优化噪声。

#### 根因 3：`min_reward` 终止条件过早截断探索（P0 致命）

Stage 1-2 的 `min_reward` 设为 -3000。以平均每步 -1.5 的奖励计算，约 **650 步**（总步数的 16%）即触发终止。智能体在 episode 开始阶段就被强制终止，根本无法积累有效经验。

#### 根因 4：训练步数严重不足（P0 致命）

Stage 1 仅 150K 步（8 并行环境 = ~19K 次参数更新）。PPO 在 243 维观测、连续动作空间中至少需要 **500K-1M 步** 才能学到基本策略。对比独立训练实验中，Stage 1 在 1.5M 步时稳定收敛至奖励 397.76。

#### 根因 5：课程管道无模型迁移（P1 严重）

早期训练配置中 `pretrained_model: null`，阶段间**没有加载上一阶段的模型**。所谓"课程学习"实际上只是按顺序在不同配置上从零训练。后期虽修复了迁移逻辑，但因前 4 个根因的存在，迁移的模型本身质量极差。

---

## 三、v2 方案整体设计

### 3.1 设计原则

1. **先通后优**：先确保普通 PPO 在所有阶段稳定收敛（成功率 ≥ 80%），再叠加 Safe RL
2. **观测精简**：移除无效维度，注入真正有价值的地形前视信息
3. **奖励单纯**：减少组件数量，消除冲突，确保梯度方向一致
4. **充分探索**：移除过早截断，给予足够训练预算
5. **渐进验证**：每完成一个修复，立即跑短实验验证效果

### 3.2 方案分两大阶段

| 阶段 | 目标 | 预计耗时 |
|------|------|---------|
| **Phase 1：基础修复** | 普通 PPO 在 3 个难度级别稳定收敛 | 1-2 周 |
| **Phase 2：Safe RL 落地** | Lagrangian PPO + CACRL 对比实验 + 论文数据 | 2-3 周 |

---

## 四、Phase 1：基础修复（6 个步骤）

### Step 1：重构观测空间

**目标**：将观测从 243 维降至 ~25 维，注入前视地形信息。

#### 1.1 移除声纳观测

当前 225 维声纳在无障碍物场景中完全无效。直接从 `_get_obs()` 中移除声纳部分。

如果后续需要重新引入障碍物感知，可以使用声纳的下采样模式（`sonar_mode: features`，5 维）或地形感知替代方案。

#### 1.2 新增前视地形剖面观测

沿 AUV 当前航向前方，等距采样 **N=10** 个点的地形高度差（相对于 AUV 当前深度），提供前视地形感知能力。

**设计方案**：

```
前视距离范围: [5m, 50m]（10 个采样点，间距 5m）
每个采样点输出: terrain_z_relative = (terrain_z_at_point - auv_z) / normalization_factor
归一化: / 50.0，clip 到 [-1, 1]
```

**物理意义**：值接近 0 表示地形与 AUV 同深度（危险），负值表示地形在 AUV 下方（安全），正值表示地形高于 AUV（极度危险，可能碰撞）。

#### 1.3 新增地形梯度观测

在 AUV 正下方和前方各计算一个地形梯度值，表示地形的变化速率（上升/下降趋势）。

**设计方案**：

```
local_gradient: 当前位置附近的地形 z 轴梯度（前后差分 / dx）
forward_gradient: 前方 10m 处的地形梯度
归一化: / max_gradient, clip 到 [-1, 1]
```

#### 1.4 新观测空间总结

| 组件 | 维度 | 归一化 | 说明 |
|------|------|--------|------|
| 载具状态 | 9 | 保持原有 | 线速度(3)+姿态(3)+角速度(3) |
| 海流速度 | 3 | /1.0 m/s | 仅在有海流阶段有效 |
| 航向/俯仰误差 | 2 | [-1, 1] | LOS 导引律输出 |
| **前视地形剖面** | **10** | /50m, clip[-1,1] | **新增：前方 5-50m 的地形高度差** |
| **地形梯度** | **2** | 归一化 | **新增：当前+前方梯度** |
| 净空误差 | 1 | /target, clip[-1,1] | 保持原有 |
| **绝对净空高度** | **1** | /max_clearance | **新增：当前实际净空值** |
| **总计** | **28** | | 从 243 维降至 28 维 |

> **移除的组件**：声纳 225 维、能量状态 3 维（对决策无实质影响）

#### 1.5 涉及文件修改

| 文件 | 修改内容 |
|------|---------|
| `gym_ocean/envs/terrain_following_env.py` | `_get_obs()`、`observation_space`、新增 `_get_terrain_profile()` 方法 |
| `gym_ocean/environment/terrain.py` | 新增 `get_height_at(x, y)` 插值方法（如果不存在） |
| `gym_ocean/config/defaults.yaml` | 新增 `terrain_profile` 观测配置项 |
| 各 stage YAML 配置 | 更新 `sonar: enabled: false` |

---

### Step 2：重设计奖励函数

**目标**：消除信号冲突，增强正反馈，减少组件数量。

#### 2.1 新奖励架构（4 个组件）

v2 奖励函数从 7 个组件精简为 **4 个**：

| 组件 | 功能 | 权重 | 设计思路 |
|------|------|------|---------|
| `tracking_v2` | 路径跟踪 + 进度 | 1.0 | 合并横向/航向/进度 |
| `clearance_v2` | 高度保持 | 0.8 | 连续势能场替代分段惩罚 |
| `waypoint_bonus` | 航点通过奖励 | 1.0 | 里程碑式正反馈 |
| `attitude` | 姿态稳定 | 0.3 | 仅保留关键约束 |

**移除**：`energy`（贡献 ~0.01/步）、`smoothness`（贡献 ~0.01/步）、`obstacle_avoidance`（v2 已无障碍物）、`completion`（被 `waypoint_bonus` 替代）。

#### 2.2 各组件详细设计

**tracking_v2**：

```
r_tracking = -k_cross * (cross_track_error / max_cross_track)²     # 归一化横向偏差
           + -k_heading * heading_error²                             # 航向误差
           + k_progress * max(0, Δprogress)                          # 前进奖励（仅正值）
```

关键改进：
- 横向误差归一化到 [0, 1] 后再平方，避免量纲不一致
- `k_progress` 提高到 **15.0**，确保前进有足够正反馈
- 移除 `pitch_error` 惩罚——俯仰角应由 clearance 组件间接控制，避免冲突

**clearance_v2**（连续势能场）：

```
error = clearance - target_altitude
if error >= 0:  # 在目标高度以上（安全侧）
    r_clearance = exp(-k_above * error²) * max_reward    # 高斯衰减，峰值在 target
else:           # 在目标高度以下（危险侧）
    r_clearance = -k_below * error² - k_critical * max(0, critical_threshold - clearance)
```

关键改进：
- **连续可微**，无分段跳变，梯度信号稳定
- **不对称设计**：高于目标只是奖励衰减（仍为正），低于目标才产生惩罚
- 峰值奖励 `max_reward=1.0` 在精确保持目标高度时给出
- 极端惩罚只在 `clearance < critical_threshold`（默认 2m）时触发

参数：`k_above=0.1`, `k_below=0.5`, `k_critical=5.0`, `max_reward=1.0`, `critical_threshold=2.0m`

**waypoint_bonus**：

```
if waypoint_just_passed:
    r_waypoint = base_bonus + progress_bonus * (waypoint_index / total_waypoints)
if all_waypoints_passed:
    r_waypoint += completion_bonus
```

关键改进：
- 每通过一个航点给予 **+15** 分的即时奖励
- 越靠后的航点奖励越高（递增系数），鼓励持续前进
- 全部通过额外 **+50** 分（替代原有的 100 分稀疏 completion）

**attitude**：

```
r_attitude = -k_roll * roll² - k_yawrate * yaw_rate²
```

保留滚转稳定性和偏航率约束，移除独立 `smoothness` 组件。

#### 2.3 涉及文件修改

| 文件 | 修改内容 |
|------|---------|
| `gym_ocean/envs/rewards/` | 新增 `clearance_v2.py`、`tracking_v2.py`、`waypoint_bonus.py` |
| `gym_ocean/envs/terrain_following_env.py` | 更新 `_compute_reward()` 使用新组件 |
| 各 stage YAML 配置 | 更新 `rewards` 列表和权重 |

---

### Step 3：放宽终止条件

**目标**：让智能体有足够时间探索和学习，不被过早终止。

#### 3.1 修改方案

| 条件 | v1 值 | v2 值 | 说明 |
|------|-------|-------|------|
| `min_reward` | -1000~-10000 | **禁用 (-999999)** | 让 `max_steps` 自然截断 |
| `max_pitch` | 70° | **85°** | 地形剧变时瞬态 pitch 可能较大 |
| `max_roll` | 60° | **75°** | 放宽但仍保留安全性 |
| 航向偏离 | 108° | **135°** | 放宽初期探索空间 |
| `max_steps` | 4000-5000 | **保持** | 作为主要截断条件 |
| 路径偏离 | `max_cross_track_error` | **保持** | 仍需限制横向偏差 |
| 碰撞海底 | 立即终止 | **保持** | 安全底线不变 |

#### 3.2 增加碰撞缓冲机制

碰撞不再立即终止，而是给予 **3 次碰撞机会**（碰撞计数器），每次碰撞施加 -20 的即时惩罚并将 AUV 弹回安全高度。第 4 次碰撞才终止 episode。

**目的**：允许智能体从碰撞中学习恢复策略，而非一次碰撞就丧失整个 episode 的经验。

#### 3.3 涉及文件修改

| 文件 | 修改内容 |
|------|---------|
| `gym_ocean/envs/terrain_following_env.py` | 更新终止逻辑、新增碰撞缓冲 |
| 各 stage YAML 配置 | 更新终止条件参数 |

---

### Step 4：调整训练预算与超参数

**目标**：确保每个阶段有充足的训练步数，网络结构适配新观测空间。

#### 4.1 训练预算

| 阶段 | v1 步数 | v2 步数 | 说明 |
|------|---------|---------|------|
| Stage 1 (平坦) | 150K | **1M** | 学习基本控制 |
| Stage 2 (斜坡) | 200K | **1.5M** | 学习高度跟踪 |
| Stage 3 (崎岖) | 250K | **2M** | 学习地形适应 |

> v2 简化为 **3 个阶段**（合并原 Stage 4-5 为 Stage 3 的高难度变体），减少课程过渡次数。

#### 4.2 PPO 超参数调整

| 参数 | v1 值 | v2 值 | 说明 |
|------|-------|-------|------|
| 网络结构 | [256, 256] | **[128, 128]** | 观测维度降低，减小网络防止过拟合 |
| `n_steps` | 2048 | **4096** | 增大 rollout 长度收集更完整轨迹 |
| `batch_size` | 128 | **256** | 匹配增大的 rollout |
| `n_epochs` | 10 | **5** | 减少过拟合 |
| `ent_coef` | 0.01 | **0.02** | 增强前期探索 |
| `learning_rate` | 3e-4 | **线性衰减 3e-4→1e-5** | 后期稳定 |
| `gamma` | 0.99 | **0.995** | 更长视野，鼓励远期进度 |
| `n_envs` | 8 | **16** | 增加并行度 |

#### 4.3 涉及文件修改

| 文件 | 修改内容 |
|------|---------|
| `baselines/configs/ppo.yaml` | 更新超参数（或新建 `ppo_v2.yaml`） |
| 各 stage YAML 配置 | 更新训练步数 |

---

### Step 5：修复课程学习管道

**目标**：实现真正的渐进式课程学习，带自动达标检测和模型迁移。

#### 5.1 简化课程为 3 阶段

v1 的 5 阶段跨度太大且 Stage 4-5 参数过于激进。v2 简化为 3 阶段：

| 阶段 | 地形 | 岩石数 | 高度 | 海流 | 目标成功率 |
|------|------|--------|------|------|-----------|
| Level 1: 基础 | flat → gentle slope | 0 | — | 无 | ≥ 90% |
| Level 2: 中等 | slope + rocks | 15 | [5, 12]m | 无 | ≥ 85% |
| Level 3: 困难 | dense rocks | 30 | [5, 18]m | moderate | ≥ 75% |

**关键变化**：
- 减少阶段数量，每个阶段内部参数跨度也减小
- 每阶段 **内置渐进随机化**：在阶段内逐步增加噪声和地形复杂度（而非阶段间跳变）
- Level 3 的岩石参数对标 v1 的 Stage 4（而非 Stage 5），降低最终难度以确保可行性

#### 5.2 自动达标检测与模型迁移

```
训练流程：
1. 在 Level N 开始训练（Level 1 从零开始，Level N>1 从 Level N-1 的 best_model 加载）
2. 每 50K 步评估 50 个 episode
3. 如果连续 3 次评估成功率 ≥ target_success_rate:
   a. 保存 best_model
   b. 如果还有下一 Level，加载 best_model 并切换到 Level N+1
   c. 学习率重置为 base_lr * 0.5（迁移衰减）
4. 如果达到阶段最大步数仍未达标：
   a. 保存 checkpoint
   b. 记录警告日志
   c. 仍然继续到下一 Level（避免卡死）
```

#### 5.3 涉及文件修改

| 文件 | 修改内容 |
|------|---------|
| `baselines/train.py` | 新增课程管理逻辑（或新建 `train_v2.py`） |
| 新建 `baselines/configs/curriculum_v2.yaml` | 3 阶段课程配置 |
| 新建各阶段 YAML 配置 | Level 1/2/3 环境配置 |

---

### Step 6：跑出经典控制基线

**目标**：证明任务可行性，为论文提供对比基线数据。

#### 6.1 已有基线（直接运行）

| 基线 | 实现位置 | 状态 | 行动 |
|------|---------|------|------|
| PID 控制器 | `baselines/classical/path_following/pid_controller.py` | ✅ 完整 | 在 3 个 Level 上运行评估 |
| LOS-PID | `baselines/classical/terrain_following/los_pid_controller.py` | ✅ 完整 | 在 3 个 Level 上运行评估 |
| SMC 滑模 | `baselines/classical/terrain_following/smc_controller.py` | ✅ 完整 | 在 3 个 Level 上运行评估 |

#### 6.2 评估协议

每个基线在每个 Level 上运行 **100 个 episode**，收集以下指标：

| 指标 | 符号 | 说明 |
|------|------|------|
| 成功率 | $SR$ | 到达终点的 episode 比例 |
| 平均高度误差 | $\bar{e}_h$ | 与目标净空的 MAE (m) |
| 最大高度误差 | $e_h^{max}$ | 最差情况偏差 (m) |
| 碰撞率 | $CR$ | 发生碰撞的 episode 比例 |
| 约束满足率 | $CSR$ | 始终保持安全净空的 episode 比例 |
| 平均能耗 | $E$ | 每 episode 总能耗 (J) |
| 路径跟踪误差 | $\bar{e}_{ct}$ | 横向偏差 MAE (m) |

#### 6.3 涉及文件修改

| 文件 | 修改内容 |
|------|---------|
| 新建 `baselines/classical/evaluate_baselines.py` | 统一评估脚本 |
| 新建 `baselines/classical/configs/` | 各 Level 评估配置 |

---

## 五、Phase 2：Safe RL 落地（4 个步骤）

> **前置条件**：Phase 1 完成后，普通 PPO 在 Level 1-3 上成功率 ≥ 75%。

### Step 7：启用 Lagrangian PPO

**目标**：在修复后的环境上训练 Safe RL，验证约束满足效果。

#### 7.1 Cost 函数设计

复用已实现的 `ConstraintEvaluator`，定义 4 类 cost 信号：

| 约束类型 | Cost 计算 | 含义 |
|---------|----------|------|
| 碰撞约束 | `c_collision = max(0, safety_distance - clearance) / safety_distance` | 净空低于安全距离 |
| 速度约束 | `c_velocity = max(0, |v| - v_max) / v_max` | 超速 |
| 姿态约束 | `c_attitude = max(0, |roll| - roll_safe) / roll_max + max(0, |pitch| - pitch_safe) / pitch_max` | 姿态超限 |
| 梯度约束 | `c_gradient = max(0, terrain_gradient - safe_gradient) * speed_factor` | 在陡坡上高速飞行 |

**总 cost**：`c_total = max(c_collision, c_velocity, c_attitude, c_gradient)`

**cost_limit**：从 0.1 开始（宽松），逐步收紧到 0.01（严格）。

#### 7.2 Lagrangian PPO 训练配置

```yaml
algorithm: lagrangian_ppo
cost_limit: 0.05           # 起始约束
lagrangian_lr: 0.01
lagrangian_init: 0.1
lagrangian_max: 10.0
update_mode: simple         # 先用简单模式，稳定后尝试 PID 模式
total_timesteps: 2_000_000  # 每个 Level
```

#### 7.3 涉及文件修改

| 文件 | 修改内容 |
|------|---------|
| `safe_rl/algorithms/lagrangian_ppo.py` | 适配新观测空间，验证 cost 计算逻辑 |
| `safe_rl/configs/lagrangian_ppo.yaml` | 更新超参数 |
| 新建 `safe_rl/train_v2.py` | 适配 v2 环境的训练入口 |

---

### Step 8：实施 CACRL 双维度课程

**目标**：验证 CACRL 的核心创新——地形难度与约束严格度的协同递进。

#### 8.1 CACRL v2 阶段设计

| 阶段 | 地形 | cost_limit | min_clearance | 训练步数 |
|------|------|-----------|--------------|---------|
| CACRL-1 | Level 1 (平坦) | 0.15 (宽松) | 10.0m | 1M |
| CACRL-2 | Level 2 (斜坡+岩石) | 0.08 (中等) | 7.0m | 1.5M |
| CACRL-3 | Level 3 (复杂+海流) | 0.03 (严格) | 5.0m | 2M |

**进阶条件**：`success_rate ≥ 85% AND CSR ≥ 90% AND min_episodes ≥ 50`

#### 8.2 地形感知动态约束（论文核心创新）

```
dynamic_safe_distance = h_min × (1 + k_grad × terrain_gradient) + velocity × reaction_time
```

其中：
- `h_min`：当前阶段的最小净空要求
- `k_grad`：地形梯度放大系数（默认 2.0）
- `terrain_gradient`：前方地形梯度（来自新观测）
- `velocity`：当前速度
- `reaction_time`：反应时间常数（默认 2.0s）

**物理意义**：在陡峭上升地形前方，安全距离自动增大；在平坦地形上可以飞得更贴近海底。

#### 8.3 涉及文件修改

| 文件 | 修改内容 |
|------|---------|
| `safe_rl/curriculum/cacrl_manager.py` | 适配 v2 的 3 阶段设计 |
| `safe_rl/curriculum/cacrl_config.py` | 更新阶段参数 |
| 新建 `safe_rl/configs/cacrl_v2.yaml` | CACRL v2 配置 |

---

### Step 9：论文对比实验

**目标**：产出论文所需的全部实验数据。

#### 9.1 实验矩阵

| 实验编号 | 实验名称 | 方法 | 环境 | 种子数 | 评估 episode |
|---------|---------|------|------|--------|-------------|
| E1 | 经典控制基线 | PID, LOS-PID, SMC | Level 1-3 | — | 100×3 |
| E2 | 普通 RL 基线 | PPO (无课程) | Level 1-3 各自独立训练 | 3 | 100×3×3 |
| E3 | 课程 RL | PPO + 3 阶段课程 | Level 1→3 | 3 | 100×3 |
| E4 | Safe RL | Lagrangian PPO (无课程) | Level 1-3 各自独立训练 | 3 | 100×3×3 |
| **E5** | **CACRL (核心)** | **Lagrangian PPO + CACRL v2** | **Level 1→3** | **3** | **100×3** |
| E6 | 消融: 无动态约束 | CACRL - dynamic constraint | Level 1→3 | 3 | 100×3 |
| E7 | 消融: 无课程 | Lagrangian PPO 直接在 Level 3 | Level 3 | 3 | 100 |
| E8 | 泛化测试 | E5 最佳模型 | GEBCO 真实地形 | 1 | 50 |

#### 9.2 评估指标

| 指标 | 符号 | 论文表格列 |
|------|------|-----------|
| 成功率 | $SR$ ↑ | ✅ |
| 约束满足率 | $CSR$ ↑ | ✅ |
| 碰撞率 | $CR$ ↓ | ✅ |
| 平均高度误差 | $\bar{e}_h$ (m) ↓ | ✅ |
| 路径跟踪误差 | $\bar{e}_{ct}$ (m) ↓ | ✅ |
| 平均能耗 | $E$ (kJ) ↓ | ✅ |
| 训练效率 | $T_{conv}$ (steps) ↓ | 仅学习曲线图 |

#### 9.3 预期结果

| 方法 | SR | CSR | $\bar{e}_h$ | 预期优势 |
|------|-----|-----|-------------|---------|
| PID | ~60% | ~50% | ~3.0m | — |
| LOS-PID | ~70% | ~55% | ~2.5m | — |
| SMC | ~75% | ~60% | ~2.0m | — |
| PPO (无课程) | ~70% | ~65% | ~2.0m | — |
| PPO + 课程 | ~80% | ~70% | ~1.5m | 课程提升 |
| **LPPO + CACRL** | **~85%** | **~90%** | **~1.0m** | **安全约束显著提升 CSR** |

---

### Step 10：论文撰写数据支撑

#### 10.1 论文需要的图表

| 图表 | 类型 | 数据来源 |
|------|------|---------|
| Fig.1 | 系统架构图 | 手动绘制 |
| Fig.2 | 地形跟踪任务示意图 | 可视化脚本 |
| Fig.3 | 训练曲线 (reward + cost) | TensorBoard 日志 |
| Fig.4 | 方法对比柱状图 (SR, CSR, CR) | E1-E5 数据 |
| Fig.5 | 高度保持轨迹对比 | 评估轨迹数据 |
| Fig.6 | 消融实验结果 | E6-E7 数据 |
| Fig.7 | CACRL 课程进阶过程 | 课程日志 |
| Fig.8 | 动态约束效果展示 | E5 vs E6 轨迹 |
| Tab.1 | 方法全面对比 | E1-E5 全部指标 |
| Tab.2 | 消融实验结果 | E5-E7 对比 |
| Tab.3 | 泛化测试结果 | E8 数据 |

---

## 六、实施时间线

| 周 | 日期范围 | 任务 | 里程碑 |
|----|---------|------|--------|
| W1 | 2/27 - 3/5 | Step 1-3：观测重构 + 奖励重设计 + 终止条件 | ✅ 环境 v2 可运行 |
| W2 | 3/6 - 3/12 | Step 4-5：超参数调整 + 课程管道 + 短实验验证 | ✅ PPO Level 1 收敛 |
| W3 | 3/13 - 3/19 | Step 5 续 + Step 6：完整 PPO 课程训练 + 经典基线 | ✅ PPO 全阶段 ≥75% |
| W4 | 3/20 - 3/26 | Step 7-8：Lagrangian PPO + CACRL 训练 | ✅ Safe RL 训练启动 |
| W5 | 3/27 - 4/2 | Step 9：对比实验 + 消融实验 + 多种子 | ✅ 全部实验数据 |
| W6 | 4/3 - 4/9 | Step 10：数据整理 + 图表生成 + 论文初稿 | ✅ 论文初稿 |

---

## 七、风险与应对

| 风险 | 概率 | 影响 | 应对策略 |
|------|------|------|---------|
| 观测重构后 PPO 仍不收敛 | 中 | 高 | 1) 检查归一化是否正确 2) 增加 `ent_coef` 到 0.05 3) 尝试 SAC 替代 |
| Safe RL 约束过强导致保守策略 | 中 | 中 | 1) 提高 `cost_limit` 2) 减小 `lagrangian_lr` 3) 预热阶段不启用约束 |
| CACRL 对比无显著优势 | 低 | 高 | 1) 强调 CSR 指标的绝对值 2) 在高难度场景中对比 3) 调整论文重心到"安全保障"而非"性能提升" |
| Stage 3 (困难)成功率 < 50% | 中 | 中 | 1) 降低 Stage 3 难度 2) 增加训练步数到 3M 3) 引入域随机化 |
| 经典控制基线意外表现很好 | 低 | 中 | 好事！说明任务设计合理，用"RL 在泛化/鲁棒性/自适应上的优势"做对比论述 |

---

## 八、论文创新点总结

经过 v2 重构，论文的创新点矩阵：

| # | 创新点 | 对应实验 | 力度 |
|---|--------|---------|------|
| 1 | **CACRL 框架**：首次提出地形难度×约束严格度双维度课程学习 | E3 vs E5 | ⭐⭐⭐ 主创新 |
| 2 | **地形感知动态安全约束**：根据地形梯度和速度自适应调整安全距离 | E5 vs E6 | ⭐⭐⭐ 主创新 |
| 3 | **前视地形剖面观测设计**：用地形采样替代声纳，提供预测性感知 | 消融实验 | ⭐⭐ 辅创新 |
| 4 | **首次将 Constrained DRL 应用于 AUV 地形跟踪问题** | E2 vs E4 | ⭐⭐ 应用创新 |
| 5 | **Gym-Ocean 仿真平台与 benchmark** | 全部 | ⭐ 工程贡献 |
