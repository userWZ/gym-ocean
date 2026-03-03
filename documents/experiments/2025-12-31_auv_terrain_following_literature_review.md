---
title: AUV Terrain Following and Bathymetric Mapping - Literature Review
version: 1.0.0
created: 2025-12-31
updated: 2025-12-31
author: Wang Zihao
status: draft
---

# AUV 地形跟踪与海底测绘文献综述

## 1. 研究概述

本综述总结了自主水下航行器（AUV）在**地形跟踪（Terrain Following）**和**海底测绘（Bathymetric Mapping）**领域的研究现状。这两个任务是海洋勘探、海底管线巡检、水文调查等应用的核心技术。

### 1.1 核心问题

| 问题 | 描述 | 挑战 |
|------|------|------|
| **地形跟踪** | AUV在保持与海底恒定距离的同时沿规划路径航行 | 未知起伏海底、海流扰动、定位漂移 |
| **海底测绘** | 构建高精度海底地形图 | 传感器局限、覆盖效率、数据关联 |
| **地形辅助导航** | 利用地形特征修正AUV位置估计 | 先验地图缺失、特征提取困难 |

---

## 2. 研究分类

根据方法特点，现有研究可分为以下几类：

### 2.1 按任务类型分类

```
┌─────────────────────────────────────────────────────────────┐
│                    AUV地形相关任务分类                        │
├─────────────────┬─────────────────┬─────────────────────────┤
│  地形跟随        │  海底测绘        │   地形辅助导航            │
│  (保持定高)     │  (构建地图)      │   (地形匹配定位)         │
├─────────────────┴─────────────────┴─────────────────────────┤
│                                                                 │
│  ┌─────────────┐  ┌─────────────┐  ┌─────────────────────┐   │
│  │ S形路径     │  │ Lawnmower   │  │ Terrian Aided       │   │
│  │ 跟踪策略    │  │ 覆盖路径    │  │ Navigation (TAN)    │   │
│  └─────────────┘  └─────────────┘  └─────────────────────┘   │
│                                                                 │
│  ┌─────────────────────────────────────────────────────────┐ │
│  │          深度学习 + 贝叶斯优化 + SLAM                     │ │
│  └─────────────────────────────────────────────────────────┘ │
└─────────────────────────────────────────────────────────────┘
```

---

## 3. 关键研究论文

### 3.1 深度学习与神经渲染

#### **[1] NeuRSS: Enhancing AUV Localization and Bathymetric Mapping** (2024)
- **arXiv**: [2405.05807](https://arxiv.org/abs/2405.05807)
- **作者**: Yiping Xie, Jun Zhang, Nils Bore, John Folkesson (KTH)
- **核心贡献**:
  - 提出NeuRSS框架，结合**神经渲染**和**侧扫声纳SLAM**
  - 使用SIREN（隐式神经表示）从SSS数据重建海底地形
  - 通过地形先验解决SLAM中的**高程退化问题**
  - 迭代优化定位和地形估计

```python
# 核心思想：迭代改进
for iteration in range(J):
    # 1. 使用当前位姿估计训练SIREN地形模型
    bathymetry = train_siren(sss_data, current_pose)

    # 2. 使用地形先验进行SLAM优化
    refined_pose = slam_optimization(sss_data, bathymetry_prior)

    # 3. 用改进的位姿更新地形估计
    bathymetry = update_bathymetry(refined_pose)
```

- **实验结果**:
  - Dataset 1: ATE从9.75m降至0.82m（两轮迭代）
  - Dataset 2: ATE从7.35m降至1.67m
  - 平均高程误差: 0.069m（复杂地形）, 0.284m（平缓地形）

- **局限性**: 未解决数据关联问题，主要适用于离线优化

---

### 3.2 自适应路径规划与测绘

#### **[2] Adaptive Path Planning for Depth Constrained Bathymetric Mapping** (2016)
- **arXiv**: [1603.06324](https://arxiv.org/abs/1603.06324)
- **作者**: Troy Wilson, Stefan B. Williams (USYD)
- **核心贡献**:
  - 提出基于**高斯过程（GP）**的深度约束测绘方法
  - 自适应跟踪目标深度的等深线（depth contour）
  - 多边形分割算法支持高效覆盖路径规划

```python
# 主要流程
1. 给定目标深度和边界多边形
2. 使用GP建模在线更新海底地形
3. 找到边界与目标等深线的交集
4. 在交集区域内规划覆盖路径
5. 实时更新GP模型并重规划
```

- **特点**:
  - 适用于ASV（水面无人船）
  - 在线拟合、预测和超参数优化
  - 实现了仿真和实地测试

---

#### **[3] Adaptive and Collaborative Bathymetric Channel-Finding** (2022)
- **arXiv**: [2209.09720](https://arxiv.org/abs/2209.09720)
- **作者**: Nikolai Gershfeld, Tyler M. Paine, Michael R. Benjamin (MIT)
- **核心贡献**:
  - **PBACS算法**（Proposal Based Adaptive Channel Search）
  - 多USV协作的快速通道识别
  - 结合Fast GPR + MDKC共识 + MOOS-IvP行为优化

```python
# PBACS两阶段算法
# Stage 1: Exploratory Sweep
- 初始扫描覆盖起始/目标区域
- 消除不满足深度要求的区域

# Stage 2: Path Exploration
- 提出候选路径（A*规划器）
- 基于市场机制的拍卖分配路径
- 动态重分配避免冲突
```

- **实验结果**:
  - 多车PBACS在3辆以上时表现最佳
  - 平均优于lawnmower和MDP方法
  - Charles River和Lake Popolopen实地验证

---

### 3.3 贝叶斯优化与信息路径规划

#### **[4] Efficient Non-Myopic Layered Bayesian Optimization for IPP** (2024)
- **arXiv**: [2410.15720](https://arxiv.org/abs/2410.15720)
- **作者**: Alexander Kiessling et al. (KTH)
- **核心贡献**:
  - **双层BO IPP框架**用于海底测绘
  - 非近视规划，考虑未来信息价值
  - SVGP-UI处理定位不确定性

```python
# 双层BO框架
# Layer 1: 视点选择
next_viewpoint = tree_search_over_svpg(
    current_pose,
    acquisition_function=qUCB,
    tree_depth=2,
    branching_factor=3
)

# Layer 2: 路径优化
optimal_path = optimize_heading(
    current_pose,
    next_viewpoint,
    dubins_path_constraint
)
```

- **实验结果**:
  - 相比lawnmower减少**40-50%**的测绘时间
  - 在Jetson Orin上实现实时性能（15s/迭代）
  - 处理500万-1000万MBES波束数据

---

### 3.4 导航与定位

#### **[5] Automated Tuning of Nonlinear Kalman Filters for AUVs** (2023)
- **arXiv**: [2304.03565](https://arxiv.org/abs/2304.03565)
- **作者**: Maximilian Nitsch et al. (RWTH Aachen University)
- **核心贡献**:
  - 使用**贝叶斯优化**自动调优UKF参数
  - 比较SINS vs HMM预测模型
  - 开环和闭环性能优化

- **关键发现**:
  - BO调优使跟踪误差减少**50%**
  - SINS预测在闭环中优于HMM
  - 最优状态估计参数 ≠ 最优跟踪参数

---

### 3.5 中文研究进展

#### **[6] 利用前视和测高声呐的UUV地形跟踪动态路径生成方法** (2024)
- **期刊**: 水下无人系统学报
- **作者**: 陈涛 等
- **核心贡献**:
  - 提出基于**慎思式路径滚动生成**的地形跟踪方法
  - 结合前视声呐和测高声呐信息
  - 实现对未知起伏海底的实时跟踪

#### **[7] 基于多项式拟合的UUV海底地形跟踪路径滚动生成方法** (专利)
- **专利号**: CN112082558A
- **核心方法**:
  - 多项式拟合地形轮廓
  - 滚动优化路径生成
  - 避免与海底碰撞

#### **[8] 一种AUV海底地形匹配的动态路径规划方法** (专利)
- **专利号**: CN108871351A
- **核心特点**:
  - 环境建模（地形信息、置信度）
  - 离线路径规划 + 在线路径重规划
  - 考虑障碍物和地形来源置信度

---

## 4. 技术方法对比

### 4.1 地形建模方法

| 方法 | 优点 | 缺点 | 适用场景 |
|------|------|------|----------|
| **高斯过程 (GP)** | 理论保证、不确定性量化 | O(N³)计算复杂度 | 小规模、高精度需求 |
| **SVGP** | 可扩展到大规模数据 | 需要诱导点设计 | 实时大规模测绘 |
| **神经隐式表示** | 高分辨率、连续表示 | 需要大量训练数据 | 离线高精重建 |
| **多项式拟合** | 计算高效 | 分辨率受限 | 实时地形跟踪 |

### 4.2 路径规划策略

| 策略 | 特点 | 效率 | 适用场景 |
|------|------|------|----------|
| **Lawnmower** | 确定性全覆盖 | 低 | 工业标准测绘 |
| **自适应采样** | 信息驱动 | 中 | 特征搜索 |
| **信息路径规划 (IPP)** | 优化信息增益 | 高 | 大规模快速测绘 |
| **S形路径** | 平滑跟踪 | 中 | 地形跟随 |

---

## 5. 研究空白与Gym-Ocean机会

### 5.1 当前研究的局限性

1. **缺乏统一基准**:
   - 没有标准的地形跟随任务评估协议
   - 现有方法在不同数据集上难以比较

2. **仿真与现实差距**:
   - 大多数研究仅仿真验证
   - 缺乏开源的高保真AUV仿真环境

3. **强化学习应用不足**:
   - 现有方法主要是规划和优化
   - RL在地形跟随中应用较少

4. **多任务集成**:
   - 地形跟随、测绘、导航通常分开研究
   - 缺乏统一框架

### 5.2 Gym-Ocean的独特优势

| 特性 | 描述 | 论文价值 |
|------|------|----------|
| **6-DOF动力学** | NTNU/Remus100高保真模型 | 比简单运动学模型更真实 |
| **JONSWAP海浪** | 真实海流和波浪谱 | 研究扰动下的鲁棒性 |
| **多种任务** | PathFollowing + TerrainFollowing | 统一框架比较 |
| **可配置地形** | GEBCO数据支持 | 可重复实验 |
| **Safe RL支持** | 约束RL环境 | 安全关键应用 |

---

## 6. 论文写作建议

### 6.1 可能的研究方向

#### **方向1: 基于强化学习的AUV地形跟随**
```python
# 研究问题：如何使用RL学习鲁棒的地形跟随策略？

# 实验设计
env = gym.make('Ocean-TerrainFollowing-v0')
config = Config.from_yaml('terrain_following/curriculum/beginner')

# 对比方法
1. PPO (Proximal Policy Optimization)
2. SAC (Soft Actor-Critic)
3. TD3 (Twin Delayed DDPG)

# 评估指标
- 平均高度误差
- 碰撞率
- 能耗
- 泛化能力（不同地形）
```

**论文角度**:
- "Reinforcement Learning for Robust Terrain Following in Underwater Vehicles"
- 与传统LOS/ILOS引导对比
- 课程学习（curriculum learning）加速训练

---

#### **方向2: 信息驱动的自适应地形测绘**
```python
# 研究问题：如何结合IPP和Gym-Ocean进行高效测绘？

# 方法
- 使用SVGP建模海底
- 双层BO选择下一个观测点
- 在Gym-Ocean中验证

# 贡献
- 开源AUV仿真环境中的IPP验证
- 与lawnmower基准对比
- 实时性能分析
```

**论文角度**:
- "Information-Driven Adaptive Bathymetric Mapping in Simulation"
- 提供可复现的基准

---

#### **方向3: 地形辅助导航（TAN）在Gym-Ocean中的实现**
```python
# 研究问题：如何利用地形特征修正AUV定位漂移？

# 方法
- 粒子滤波匹配地形轮廓
- 或使用深度学习进行地形匹配

# 实验
- 配置GEBCO地形
- 注入DVL/USBL故障
- 评估定位精度提升
```

---

### 6.2 建议的论文结构

```markdown
# Title: [Your Title] - A Study in Gym-Ocean Simulation Environment

## 1. Introduction
- 海底勘探的重要性
- 现有方法的局限性
- 强化学习/信息驱动方法的优势
- Gym-Ocean作为贡献

## 2. Related Work
- 地形跟随方法综述（引用本文献）
- 海底测绘与IPP
- RL在AUV控制中的应用

## 3. Methodology
- 问题形式化（MDP/POMDP）
- 提出的方法
- Gym-Ocean环境配置

## 4. Experiments
- 基准设置（不同复杂度地形）
- 对比方法
- 评估指标

## 5. Results
- 主要性能指标
- 消融实验
- 可视化分析

## 6. Discussion
- 方法优势与局限
- 与真实系统的差距
- 未来工作

## 7. Conclusion
```

---

## 7. 论文写作参考文献（按论文章节分类）

### 7.1 Introduction：研究背景与重要性

#### AUV 综述与应用价值

| 序号 | 文献 | 期刊/会议 | 引用数 | 用途 |
|------|------|----------|--------|------|
| [R1] | "A review of subsea AUV technology" (Zhou et al., 2023) | J. Mar. Sci. Eng. | 118 | AUV 技术现状综述 |
| [R2] | "Advances in unmanned underwater vehicles technologies" (Budiyono, 2009) | Indian J. Mar. Sci. | 102 | AUV 建模、控制与导引综述 |
| [R3] | "Survey on advances on terrain based navigation for AUVs" (Melo & Matos, 2017) | Ocean Engineering | 308 | ⭐ **地形导航综述，高度相关** |
| [R4] | "AUV technology for seabed characterization" (Campbell et al., 2015) | The Leading Edge | 27 | AUV 海床探测应用 |

#### 地形跟踪任务定义与重要性

| 序号 | 文献 | 期刊/会议 | 引用数 | 用途 |
|------|------|----------|--------|------|
| [R5] | "Low-altitude terrain following and collision avoidance" (McPhail et al., 2010) | Proc. IMechE | 37 | ⭐ 经典地形跟踪任务定义 |
| [R6] | "Aggressive terrain following for motion-constrained AUVs" (Houts et al., 2012) | IEEE AUV | 22 | 复杂地形跟踪挑战 |
| [R7] | "Experimental analysis of low-altitude terrain following" (Schillai et al., 2019) | J. Field Robotics | 10 | 实验分析与挑战 |
| [R8] | "A Terrain-Following Control Method for AUVs with Single-Beam Sensor" (Yan et al., 2024) | J. Mar. Sci. Eng. | 新 | ⭐ 最新地形跟踪控制方法 |
| [R9] | "Prediction-based seabed terrain following control" (Cai et al., 2019) | IEEE Trans. Instrum. Meas. | 47 | ⭐ 预测式地形跟踪 |
| [R10] | "Depth-based pseudo-terrain-following navigation" (Kim et al., 2023) | Control Eng. Practice | 6 | 深度伪地形跟踪 |

---

### 7.2 Related Work：传统控制方法

#### PID 控制方法

| 序号 | 文献 | 期刊/会议 | 引用数 | 用途 |
|------|------|----------|--------|------|
| [R11] | "Intelligent PID guidance control for AUV path tracking" (Li et al., 2015) | J. Central South Univ. | 64 | PID + LOS 导引 |
| [R12] | "Trajectory following using self-tuning fuzzy PID" (Hammad et al., 2017) | PLoS ONE | 58 | 自适应 PID 控制 |
| [R13] | "Intelligent-PID with PD feedforward trajectory tracking" (Bingul & Gul, 2023) | Machines | 74 | i-PID 方法 |
| [R14] | "An adaptive PID controller based on SAC" (Wang et al., 2024) | Ocean Engineering | 28 | ⭐ PID + RL 结合，可作对比 |

#### MPC 控制方法

| 序号 | 文献 | 期刊/会议 | 引用数 | 用途 |
|------|------|----------|--------|------|
| [R15] | "Trajectory tracking control using Lyapunov-based MPC" (Shen et al., 2017) | IEEE Trans. Ind. Electron. | 624 | ⭐ MPC 经典文献 |
| [R16] | "Path-following control: A multiobjective MPC approach" (Shen et al., 2018) | IEEE Trans. Control Syst. | 177 | MPC 路径跟踪 |
| [R17] | "MPC for trajectory tracking with external disturbances" (Yan et al., 2020) | Ocean Engineering | 139 | 抗干扰 MPC |
| [R18] | "Improved tube-based MPC approach" (Hao et al., 2023) | IEEE Trans. Intell. Vehicles | 55 | 最新 MPC 改进 |
| [R19] | "NMPC applied to an AUV" (Saback et al., 2019) | IEEE JOE | 52 | 非线性 MPC |
| [R20] | "MPC based on Physics Informed Neural Network" (Liu et al., 2024) | Ocean Engineering | 26 | PINN + MPC |

#### LOS 导引与滑模控制

| 序号 | 文献 | 期刊/会议 | 引用数 | 用途 |
|------|------|----------|--------|------|
| [R21] | "Guidance-based path following for AUVs" (Breivik & Fossen, 2005) | OCEANS | 121 | ⭐ LOS 导引经典文献 |
| [R22] | "Robust nonlinear path-following control" (Lapierre & Jouvencel, 2008) | IEEE JOE | 326 | 鲁棒非线性控制 |
| [R23] | "Adaptive second order sliding mode path following" (Zhang et al., 2018) | Ocean Engineering | 111 | 滑模控制 |
| [R24] | "AUV trajectory tracking models and control strategies: A review" (Li & Du, 2021) | J. Mar. Sci. Eng. | 176 | ⭐ 控制策略综述 |

#### 底部/地形跟踪专用控制

| 序号 | 文献 | 期刊/会议 | 引用数 | 用途 |
|------|------|----------|--------|------|
| [R25] | "Bottom estimation and following with MARES AUV" (Melo & Matos, 2012) | OCEANS | 17 | ⭐ 底部跟踪控制 |
| [R26] | "Bottom-following for ROVs: Algorithms and experiments" (Caccia et al., 2003) | Autonomous Robots | 19 | 底部跟踪算法 |
| [R27] | "Low-speed and low-altitude AUV control" (Eguchi et al., 2020) | IEEE AUV Symposium | 3 | 低速低空控制 |
| [R28] | "Design of an advanced AUV for deployment close to seabed" (Molnar et al., 2005) | Europe OCEANS | 17 | 近海床 AUV 设计 |

---

### 7.3 Related Work：深度强化学习方法

#### 路径跟踪 DRL（高引用核心文献）

| 序号 | 文献 | 期刊/会议 | 引用数 | 算法 | 用途 |
|------|------|----------|--------|------|------|
| [R29] | "Neural network model-based RL for AUV 3-D path following" (Ma et al., 2023) | IEEE Trans. Instrum. Meas. | 84 | PPO | ⭐ 高引用，PPO 路径跟踪 |
| [R30] | "Deep interactive RL for path following" (Zhang et al., 2020) | IEEE Access | 129 | DDPG | 交互式 RL |
| [R31] | "DRL for adaptive path planning and control" (Hadi et al., 2022) | Applied Ocean Research | 121 | TD3 | ⭐ 自适应路径规划 |
| [R32] | "DRL-based controller for path following of USV" (Woo et al., 2019) | Ocean Engineering | 260 | DRL | ⭐ 最高引用 |
| [R33] | "3D path tracking based on DDPG" (Sun et al., 2019) | J. Mar. Sci. Eng. | 31 | DDPG | 3D 路径跟踪 |
| [R34] | "AUV path tracking with real-time obstacle avoidance" (Zhang et al., 2022) | Ocean Engineering | 61 | RL | 避障 + 路径跟踪 |

#### 位置/轨迹跟踪 DRL

| 序号 | 文献 | 期刊/会议 | 引用数 | 算法 | 用途 |
|------|------|----------|--------|------|------|
| [R35] | "DRL based optimal trajectory tracking" (Yu et al., 2017) | CCC | 163 | Actor-Critic | 早期 DRL 轨迹跟踪 |
| [R36] | "AUV position tracking using end-to-end DRL" (Carlucho et al., 2018) | OCEANS | 75 | DDPG | 端到端控制 |
| [R37] | "Position tracking and trajectory control based on fast-deployed DRL" (Fang et al., 2022) | Ocean Engineering | 127 | DRL | X 舵 AUV 控制 |
| [R38] | "Adaptive formation motion planning using DRL" (Hadi et al., 2024) | IEEE JOE | - | DRL | 编队控制 |

#### 6-DOF 控制与 Sim2Real（最新研究 2024-2025）

| 序号 | 文献 | 期刊/会议 | 年份 | 用途 |
|------|------|----------|------|------|
| [R39] | "Fast Policy Learning for 6-DOF Position Control" (Tunçay et al.) | arXiv | 2025 | 6-DOF 位置控制 |
| [R40] | "Sim2Swim: Zero-Shot Velocity Control" (Fosso et al.) | arXiv | 2025 | ⭐ Sim2Real 迁移 |
| [R41] | "Sim-to-Real Transfer of Adaptive Control Parameters" (Chaffre et al.) | arXiv | 2023 | Sim2Real 参数迁移 |
| [R42] | "6-DOF Energy-Aware Position Control based on DRL" (Boré et al.) | arXiv | 2025 | 能量感知控制 |
| [R43] | "Learning to Swim: RL for 6-DOF Control" (Cai et al.) | ICRA | 2025 | 6-DOF 学习控制 |
| [R44] | "Learning to Dock: Closing the Sim2Real Gap" (Chang et al.) | ICRA Workshop | 2025 | 对接 Sim2Real |

#### 其他 AUV RL 应用

| 序号 | 文献 | 期刊/会议 | 引用数 | 用途 |
|------|------|----------|--------|------|
| [R45] | "DRL for Continuous Docking Control: Benchmarking" (Patil et al., 2021) | Global Oceans | - | 对接控制基准 |
| [R46] | "DRL Controller for 3D Path-following and Collision Avoidance" (Havenstrøm et al., 2020) | arXiv | - | 避障 + 路径跟踪 |
| [R47] | "PID controller assisted RL for path following" (Havenstrøm et al., 2020) | arXiv | - | PID + RL 结合 |
| [R48] | "A selected review on RL based control for AUVs" (Hsu et al., 2019) | arXiv | - | ⭐ AUV RL 综述 |
| [R49] | "Depth Control of Model-Free AUVs via RL" (Wu et al., 2017) | arXiv | - | 深度控制 |

---

### 7.4 传统方法局限性论述（用于阐述 RL 动机）

| 局限性 | 来源文献 | 引用观点 |
|--------|----------|----------|
| **依赖精确模型** | Shen et al. [R15], Hadi et al. [R31] | MPC 需要精确动力学模型，难以应对未建模动态 |
| **参数整定困难** | Hammad et al. [R12], Wang et al. [R14] | PID 参数需要针对特定环境手动调整 |
| **鲁棒性有限** | Lapierre & Jouvencel [R22] | 面对外部干扰性能下降 |
| **计算复杂度** | Yan et al. [R17] | 在线优化计算开销大 |
| **泛化能力差** | Hadi et al. [R31] | 难以适应新环境 |

---

### 7.5 研究空白总结

从文献调研来看：

| 领域 | 现有研究 | 空白 |
|------|----------|------|
| DRL + AUV 路径跟踪 | 文献较多（Ma 2023, Hadi 2022, Woo 2019） | ✅ 已有研究 |
| 传统方法地形跟踪 | 有一定研究（Cai 2019, Melo 2012） | ✅ 已有研究 |
| **DRL + 地形跟踪** | **文献极少** | ❌ **研究空白** |
| 课程学习 + AUV | 基本未见专门研究 | ❌ **研究空白** |

**结论**：将 DRL 应用于 AUV 地形跟踪任务是一个明确的研究空白，具有较强的创新性。

---

## 8. 推荐阅读顺序

### 入门级（了解基础）
1. Li & Du (2021) [R24] - AUV 控制策略综述
2. Melo & Matos (2017) [R3] - 地形导航综述
3. Hsu et al. (2019) [R48] - AUV RL 综述

### 核心级（深入方法）
4. Breivik & Fossen (2005) [R21] - LOS 导引经典
5. Shen et al. (2017) [R15] - MPC 经典
6. Ma et al. (2023) [R29] - PPO 路径跟踪
7. Hadi et al. (2022) [R31] - TD3 自适应控制

### 前沿级（最新进展）
8. Yan et al. (2024) [R8] - 最新地形跟踪
9. Cai et al. (2019) [R9] - 预测式地形跟踪
10. Fosso et al. (2025) [R40] - Sim2Real 最新

---

## 9. 参考文献完整列表

### 9.1 AUV 综述与应用

1. **Zhou, J., Si, Y., & Chen, Y. (2023)**. A review of subsea AUV technology. *Journal of Marine Science and Engineering*, 11(6), 1119.

2. **Budiyono, A. (2009)**. Advances in unmanned underwater vehicles technologies: Modeling, control and guidance perspectives. *Indian Journal of Marine Sciences*, 38(3), 282-295.

3. **Melo, J., & Matos, A. (2017)**. Survey on advances on terrain based navigation for autonomous underwater vehicles. *Ocean Engineering*, 139, 250-264.

### 9.2 地形跟踪专用文献

4. **McPhail, S., Furlong, M., et al. (2010)**. Low-altitude terrain following and collision avoidance in a flight-class autonomous underwater vehicle. *Proceedings of the Institution of Mechanical Engineers, Part M*.

5. **Houts, S. E., Rock, S. M., & McEwen, R. (2012)**. Aggressive terrain following for motion-constrained AUVs. *IEEE AUV Symposium*.

6. **Cai, M., Wang, Y., Wang, S., & Wang, R. (2019)**. Prediction-based seabed terrain following control for an underwater vehicle-manipulator system. *IEEE Transactions on Instrumentation and Measurement*, 69(7), 4458-4469.

7. **Kim, K., Sato, T., & Oono, A. (2023)**. Depth-based pseudo-terrain-following navigation for cruising AUVs. *Control Engineering Practice*, 130, 105360.

8. **Yan, Z., Hao, L., Wang, Y., & Chen, T. (2024)**. A Terrain-Following Control Method for Autonomous Underwater Vehicles with Single-Beam Sensor Configuration. *Journal of Marine Science and Engineering*, 12(3), 366.

### 9.3 传统控制方法

9. **Breivik, M., & Fossen, T. I. (2005)**. Guidance-based path following for autonomous underwater vehicles. *OCEANS 2005 MTS/IEEE*.

10. **Lapierre, L., & Jouvencel, B. (2008)**. Robust nonlinear path-following control of an AUV. *IEEE Journal of Oceanic Engineering*, 33(2), 89-102.

11. **Shen, C., Shi, Y., & Buckham, B. (2017)**. Trajectory tracking control of an autonomous underwater vehicle using Lyapunov-based model predictive control. *IEEE Transactions on Industrial Electronics*, 65(7), 5796-5805.

12. **Shen, C., Shi, Y., & Buckham, B. (2018)**. Path-following control of an AUV: A multiobjective model predictive control approach. *IEEE Transactions on Control Systems Technology*, 27(3), 1334-1342.

13. **Li, D., & Du, L. (2021)**. AUV trajectory tracking models and control strategies: A review. *Journal of Marine Science and Engineering*, 9(9), 1020.

### 9.4 深度强化学习方法

14. **Ma, D., Chen, X., Ma, W., & Zheng, H. (2023)**. Neural network model-based reinforcement learning control for AUV 3-D path following. *IEEE Transactions on Instrumentation and Measurement*, 72, 1-14.

15. **Zhang, Q., Lin, J., Sha, Q., He, B., & Li, G. (2020)**. Deep interactive reinforcement learning for path following of autonomous underwater vehicle. *IEEE Access*, 8, 24258-24268.

16. **Hadi, B., Khosravi, A., & Sarhadi, P. (2022)**. Deep reinforcement learning for adaptive path planning and control of an autonomous underwater vehicle. *Applied Ocean Research*, 129, 103326.

17. **Woo, J., Yu, C., & Kim, N. (2019)**. Deep reinforcement learning-based controller for path following of an unmanned surface vehicle. *Ocean Engineering*, 183, 155-166.

18. **Yu, R., Shi, Z., Huang, C., Li, T., & Ma, Q. (2017)**. Deep reinforcement learning based optimal trajectory tracking control of autonomous underwater vehicle. *36th Chinese Control Conference*.

19. **Carlucho, I., De Paula, M., Wang, S., et al. (2018)**. AUV position tracking control using end-to-end deep reinforcement learning. *OCEANS 2018 MTS/IEEE*.

20. **Fang, Y., Huang, Z., Pu, J., & Zhang, J. (2022)**. AUV position tracking and trajectory control based on fast-deployed deep reinforcement learning method. *Ocean Engineering*, 245, 110452.

### 9.5 Sim2Real 与最新研究

21. **Tunçay, S., Andres, A., & Carlucho, I. (2025)**. Fast Policy Learning for 6-DOF Position Control of Underwater Vehicles. *arXiv:2512.13359*.

22. **Fosso, L. R., Amundsen, H. B., Xanthidis, M., & Ohrem, S. J. (2025)**. Sim2Swim: Zero-Shot Velocity Control for Agile AUV Maneuvering in 3 Minutes. *arXiv:2512.08656*.

23. **Chaffre, T., Wheare, J., Lammas, A., et al. (2023)**. Sim-to-Real Transfer of Adaptive Control Parameters for AUV Stabilization under Current Disturbance. *arXiv:2310.11075*.

24. **Hsu, Y., Wu, H., You, K., & Song, S. (2019)**. A selected review on reinforcement learning based control for autonomous underwater vehicles. *arXiv:1911.11991*.

### 9.6 神经渲染与测绘

25. **Xie, Y., Zhang, J., Bore, N., & Folkesson, J. (2024)**. NeuRSS: Enhancing AUV Localization and Bathymetric Mapping with Neural Rendering for Sidescan SLAM. *arXiv:2405.05807*.

26. **Wilson, T., & Williams, S. B. (2016)**. Adaptive Path Planning for Depth Constrained Bathymetric Mapping with an Autonomous Surface Vessel. *arXiv:1603.06324*.

27. **Kiessling, A., Torroba, I., Sidrane, C. R., et al. (2024)**. Efficient Non-Myopic Layered Bayesian Optimization For Large-Scale Bathymetric Informative Path Planning. *arXiv:2410.15720*.

### 9.7 中文文献

28. **陈涛 等 (2024)**. 利用前视和测高声呐的UUV地形跟踪动态路径生成方法. *水下无人系统学报*.

29. **CN112082558A**. 基于多项式拟合的UUV海底地形跟踪路径滚动生成方法.

30. **CN108871351A**. 一种AUV海底地形匹配的动态路径规划方法.

---

## 10. 附录：关键术语

| 术语 | 英文 | 解释 |
|------|------|------|
| 地形跟随 | Terrain Following | 保持与海底恒定高度航行 |
| 海底测绘 | Bathymetric Mapping | 构建海底地形图 |
| 等深线 | Depth Contour | 深度相同的点的连线 |
| 高斯过程 | Gaussian Process (GP) | 非参数贝叶斯模型 |
| 隐式神经表示 | Implicit Neural Representation | 用神经网络表示连续函数 |
| 侧扫声纳 | Sidescan Sonar (SSS) | 高分辨率海底成像 |
| 多波束回声测深仪 | Multibeam Echosounder (MBES) | 直接测量3D海底 |
| 信息路径规划 | Informative Path Planning (IPP) | 优化信息收集的路径规划 |
| 地形辅助导航 | Terrain-Aided Navigation (TAN) | 利用地形进行定位 |
| 非近视 | Non-myopic | 考虑未来信息价值 |
| SIREN | Sinusoidal Representation Networks | 使用正弦激活的MLP |
| LOS | Line-of-Sight | 视线导引法 |
| PPO | Proximal Policy Optimization | 近端策略优化算法 |
| SAC | Soft Actor-Critic | 软演员-评论家算法 |
| DDPG | Deep Deterministic Policy Gradient | 深度确定性策略梯度 |
| TD3 | Twin Delayed DDPG | 双延迟 DDPG |
| MPC | Model Predictive Control | 模型预测控制 |

---

## 11. 下一步行动

### 立即可做
1. [ ] 在Gym-Ocean中配置TerrainFollowing环境
2. [ ] 实现简单的LOS引导作为baseline
3. [ ] 准备不同复杂度的GEBCO地形数据

### 短期目标
4. [ ] 实现PPO/SAC用于地形跟随
5. [ ] 设计评估协议和指标
6. [ ] 完成初步实验

### 中期目标
7. [ ] 添加课程学习（curriculum learning）
8. [ ] 实现Safe RL约束（避免碰撞）
9. [ ] 撰写初稿

---

## 12. 建议的论文结构

```
Title: Deep Reinforcement Learning for Terrain-Following Control 
       of Autonomous Underwater Vehicles

1. Introduction
   ├── 海底勘探的重要性 [R1, R2, R4]
   ├── 地形跟踪任务定义 [R5, R6, R9]
   ├── 现有方法的局限性 [R15, R22]
   └── DRL方法的优势与贡献

2. Related Work
   ├── 2.1 传统控制方法
   │   ├── PID控制 [R11, R12, R13]
   │   ├── MPC [R15, R16, R17]
   │   └── 底部跟踪 [R25, R26, R9]
   ├── 2.2 DRL在AUV中的应用
   │   ├── 路径跟踪 [R29, R31, R32]
   │   └── 综述 [R24, R48]
   └── 2.3 研究空白：DRL + 地形跟踪

3. Problem Formulation
   ├── 3.1 AUV动力学模型
   ├── 3.2 地形跟踪任务定义
   └── 3.3 MDP建模

4. Methodology
   ├── 4.1 状态空间设计
   ├── 4.2 动作空间设计
   ├── 4.3 奖励函数设计
   └── 4.4 课程学习策略

5. Experiments
   ├── 5.1 实验设置
   │   ├── Gym-Ocean仿真环境
   │   └── GEBCO真实地形数据
   ├── 5.2 对比方法
   │   ├── PID + LOS基线
   │   └── 不同RL算法对比
   └── 5.3 评估指标

6. Results
   ├── 6.1 主要性能对比
   ├── 6.2 消融实验
   ├── 6.3 泛化测试
   └── 6.4 可视化分析

7. Discussion
   └── 方法优势与局限

8. Conclusion
```

---

*本综述最后更新: 2025-12-31*
*总计收录文献: 50+ 篇*
