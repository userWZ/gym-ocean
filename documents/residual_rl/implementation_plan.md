---
title: 残差强化学习 (Residual RL) 实施方案
version: 1.0.0
created: 2026-02-28
updated: 2026-02-28
author: Wang Zihao
status: draft
---

# 残差强化学习 (Residual RL) 实施方案

## 一、研究概述

### 1.1 核心思想

传统 RL 从零学习 AUV 控制策略 `u = π_RL(s)`，面临高训练成本和安全风险。残差 RL 将控制分解为：

```
u = π_base(s) + Δπ_RL(s)
```

其中 `π_base` 是经典 PID/LOS 控制器（已验证、安全），`Δπ_RL` 是 RL 学到的残差修正量（有限幅度）。即使 RL 完全失效（输出零），系统仍由 PID 兜底。

### 1.2 与现有代码的关系

| 组件 | 已有代码 | 状态 |
|------|---------|------|
| PID 控制器 (PathFollowing) | `baselines/classical/path_following/pid.py::PIDController` | ✅ 可直接使用 |
| LOS+PID 控制器 (TerrainFollowing) | `baselines/classical/terrain_following/los_pid.py::LOSPIDController` | ✅ 可直接使用 |
| Wrapper 设计模式 | `gym_ocean/envs/wrappers/safe_rl_wrapper.py::SafeRLWrapper` | ✅ 参考模式 |
| SB3 训练脚本 | `baselines/train.py` | ✅ 可扩展 |
| 环境配置系统 | `gym_ocean/config/` | ✅ 新增 preset |

### 1.3 论文定位

**核心创新点**:
1. 残差 RL 范式在水下航行器控制中的首次系统性研究
2. 残差幅度约束作为隐式安全机制（无需显式 CMDP）
3. Offline 预训练 + Online 微调的两阶段训练，利用 PID 运行数据加速收敛
4. 在 PID 失效场景（复杂地形/强洋流）下展示 RL 修正的关键价值

**目标期刊**: Ocean Engineering / J. Marine Science and Engineering

---

## 二、系统架构

### 2.1 整体数据流

```
                    ┌──────────────────────────────────────────────┐
                    │            ResidualRLWrapper                  │
                    │                                              │
  RL Agent          │    ┌────────────┐                            │
  (SB3 PPO)         │    │ Baseline   │  u_base                   │
     │              │    │ Controller ├─────────┐                  │
     │ Δu           │    │ (PID/LOS)  │         │                  │
     ▼              │    └─────┬──────┘    ┌────▼─────┐           │
  ┌──────┐         │          │ obs       │  Action   │  u_final  │   ┌──────────┐
  │Residual│────────►│         │           │  Combiner ├──────────►│──►│BaseAUVEnv│
  │Action  │         │          ▼           │  clip()   │           │   └──────────┘
  └──────┘         │    ┌────────────┐    └──────────┘           │
                    │    │ Obs Space  │                            │
                    │    │ Augmentor  │◄───── env.obs + u_base    │
                    │    └────────────┘                            │
                    └──────────────────────────────────────────────┘
```

### 2.2 动作组合策略

RL agent 输出残差动作 `Δu ∈ [-1, 1]`，经过幅度缩放后与基线动作相加：

```python
residual_scaled = residual_action * self.residual_scale  # e.g. scale=0.3
u_final = np.clip(u_base + residual_scaled, action_low, action_high)
```

`residual_scale` 是核心超参数，限制 RL 的修正幅度：
- `0.1`: 保守模式，RL 只做微调
- `0.3`: 标准模式，RL 可在基线上做 ±30% 修正
- `0.5`: 激进模式，RL 有较大修正空间

### 2.3 观测空间增强

除原始环境观测外，将基线控制器的输出作为额外特征，帮助残差策略理解"基线打算做什么"：

```python
augmented_obs = np.concatenate([
    original_obs,       # 环境原始观测
    u_base,             # 基线动作 (2D or 3D)
    [baseline_heading_error],  # 基线感知的航向误差
    [baseline_pitch_error],    # 基线感知的俯仰误差
])
```

---

## 三、实现计划

### 3.1 Phase 1: ResidualRLWrapper 核心实现

**文件**: `gym_ocean/envs/wrappers/residual_rl_wrapper.py`

```python
class ResidualRLWrapper(gym.Wrapper):
    """
    残差 RL 包装器。
    
    将 RL agent 的输出解释为基线控制器动作的残差修正。
    u_final = u_baseline + scale * u_residual
    
    Args:
        env: 基础 AUV 环境
        baseline_controller: 基线控制器实例
        residual_scale: 残差缩放系数 (0, 1]
        augment_obs: 是否将基线动作加入观测
    """
    
    def __init__(
        self,
        env: gym.Env,
        baseline_controller,
        residual_scale: float = 0.3,
        augment_obs: bool = True,
    ):
        ...
    
    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        self.baseline_controller.reset()
        self._last_baseline_action = np.zeros(self._baseline_action_dim)
        if self.augment_obs:
            obs = self._augment_observation(obs)
        info['baseline_action'] = self._last_baseline_action
        return obs, info
    
    def step(self, residual_action):
        # 1. 计算基线动作
        baseline_action = self._compute_baseline_action()
        
        # 2. 组合动作
        scaled_residual = residual_action * self.residual_scale
        combined_action = np.clip(
            baseline_action + scaled_residual,
            self.env.action_space.low,
            self.env.action_space.high,
        )
        
        # 3. 执行
        obs, reward, terminated, truncated, info = self.env.step(combined_action)
        
        # 4. 记录信息
        info['baseline_action'] = baseline_action
        info['residual_action'] = residual_action
        info['combined_action'] = combined_action
        info['residual_norm'] = np.linalg.norm(scaled_residual)
        
        # 5. 增强观测
        self._last_baseline_action = baseline_action
        if self.augment_obs:
            obs = self._augment_observation(obs)
        
        return obs, reward, terminated, truncated, info
```

**要点**:
- 动作空间不变（RL agent 输出维度 = 基线控制器输出维度）
- 观测空间扩展（+基线动作维度 +2 误差特征）
- 可与 SafeRLWrapper 叠加使用

**基线控制器适配器**:

两个现有控制器的接口不同，需要统一适配：

```python
class BaselineControllerAdapter:
    """统一基线控制器接口。"""
    
    def compute_action(self, env) -> np.ndarray:
        """根据当前环境状态计算基线动作。"""
        raise NotImplementedError
    
    def reset(self) -> None:
        raise NotImplementedError

class PIDBaselineAdapter(BaselineControllerAdapter):
    """适配 baselines/classical/path_following/pid.py::PIDController"""
    
    def compute_action(self, env) -> np.ndarray:
        # PIDController.compute_action(env) -> [thrust, rudder, elevator]
        action_3d = self.controller.compute_action(env)
        if env.thrust_mode == 'auto':
            return action_3d[1:]  # [rudder, elevator]
        return action_3d

class LOSPIDBaselineAdapter(BaselineControllerAdapter):
    """适配 baselines/classical/terrain_following/los_pid.py::LOSPIDController"""
    
    def compute_action(self, env) -> np.ndarray:
        # LOSPIDController.compute_action(...) -> [elevator, rudder]
        # 需要从 env 中提取 position, velocity, attitude, clearance, path, progress
        action = self.controller.compute_action(
            position=env.vehicle.position,
            velocity=env.vehicle.velocity,
            attitude=env.vehicle.attitude,
            clearance=env._get_clearance(),
            path=env.path,
            progress=env.path_follower.progress,
        )
        return action  # [elevator, rudder] → 需统一顺序为 [rudder, elevator]
```

> **注意**: `PIDController` 输出 `[thrust, rudder, elevator]`，`LOSPIDController` 输出 `[elevator, rudder]`，顺序不同。适配器需要统一为环境期望的格式。

### 3.2 Phase 2: Offline 数据收集

用 PID 控制器运行环境，收集 `(s, a_pid, r, s', done)` 转移对，保存为 SB3 兼容的 replay buffer 格式。

**文件**: `baselines/residual_rl/collect_pid_data.py`

```python
def collect_pid_data(
    env_name: str,          # e.g. 'path_following/curriculum/beginner'
    controller_type: str,   # 'pid' or 'los_pid'
    n_episodes: int = 500,
    output_path: str = 'data/pid_rollouts/',
):
    """
    运行 PID 控制器收集 offline 数据。
    
    保存格式兼容 d3rlpy / SB3 ReplayBuffer：
    - observations: (N, obs_dim)
    - actions: (N, act_dim)        # 基线动作 + 零残差
    - rewards: (N,)
    - next_observations: (N, obs_dim)
    - terminals: (N,)
    """
```

**数据集规模估算**:
- 每 episode ~2000 步，500 episodes = 1M 转移对
- 观测 ~50D, 动作 2D → 每条约 420 bytes
- 总计约 420 MB（压缩后 ~100 MB）

### 3.3 Phase 3: Offline 预训练残差策略

用收集的 PID 数据预训练残差策略。核心思想：PID 数据中的 `(s, a_pid)` 对应"零残差"，但 PID 在困难场景下的次优行为可以被 offline RL 学习改进。

**方案 A: 行为克隆预热** （简单，推荐优先尝试）

```python
# 用 PID 数据做行为克隆，初始化 RL 策略
# 残差策略初始输出 ≈ 0（因为 PID 数据的"残差"就是 0）
# 这给了策略一个好的初始化：不破坏 PID 基线
bc_model = BehaviorCloning(policy_net, lr=1e-3)
bc_model.train(pid_dataset, epochs=50)

# 用 BC 预训练的权重初始化 PPO 策略
ppo = PPO('MlpPolicy', env)
ppo.policy.load_state_dict(bc_model.policy.state_dict())
```

**方案 B: Cal-QL Offline 预训练** （更强，但实现复杂度高）

```python
# 使用 d3rlpy 库的 CQL/Cal-QL
import d3rlpy

cql = d3rlpy.algos.CQLConfig().create()
cql.fit(pid_dataset, n_steps=100000)

# 将 CQL 学到的 Q 函数用于初始化在线 RL
```

**推荐路径**: 先做方案 A 验证可行性，再视情况升级到方案 B。

### 3.4 Phase 4: Online 训练残差策略

**文件**: `baselines/residual_rl/train_residual.py`

```python
def train_residual_rl(
    task: str = 'terrain_following',
    config_preset: str = 'curriculum/stage1_basic',
    baseline_type: str = 'los_pid',
    residual_scale: float = 0.3,
    pretrained_path: Optional[str] = None,
    total_timesteps: int = 1_000_000,
):
    # 1. 创建环境
    config = Config.from_yaml(f'{task}/{config_preset}')
    base_env = TerrainFollowingEnv(env_config=config)
    
    # 2. 创建基线控制器
    baseline = create_baseline_controller(baseline_type, task)
    
    # 3. 包装残差环境
    env = ResidualRLWrapper(
        base_env,
        baseline_controller=baseline,
        residual_scale=residual_scale,
        augment_obs=True,
    )
    
    # 4. 创建 RL agent
    if pretrained_path:
        model = PPO.load(pretrained_path, env=env)
    else:
        model = PPO(
            'MlpPolicy', env,
            learning_rate=3e-4,
            n_steps=2048,
            batch_size=64,
            n_epochs=10,
            gamma=0.99,
            policy_kwargs=dict(net_arch=[256, 256]),
        )
    
    # 5. 训练
    model.learn(total_timesteps=total_timesteps, callback=callbacks)
```

**训练策略**: 

课程学习复用现有框架，从简单场景逐步过渡：

| 阶段 | 配置 | 目标 |
|------|------|------|
| Stage 1 | `stage1_basic` (平坦地形，无洋流) | 学会零残差/小残差 |
| Stage 2 | `stage2_slope` (坡度地形) | 学会俯仰修正 |
| Stage 3 | `stage3_rocky` (复杂地形) | 学会快速方向修正 |
| Stage 4 | `stage4_complex` (复杂 + 中等洋流) | 学会抗流修正 |
| Stage 5 | `stage5_full` (复杂 + 强洋流) | 全能力验证 |

---

## 四、实验设计

### 4.1 实验矩阵

| 实验 ID | 实验名称 | 对比方法 | 核心度量 | 环境 |
|---------|---------|---------|---------|------|
| **E1** | 基础性能对比 | PID / PPO / Residual-PPO | 跟踪误差, 完成率, 碰撞率 | Stage 1-5 |
| **E2** | 残差幅度消融 | scale=0.1/0.2/0.3/0.5/1.0 | 性能 vs 安全 trade-off 曲线 | Stage 3 |
| **E3** | PID 失效场景 | PID / Residual-PPO | 极端工况表现 | 强洋流/陡峭地形 |
| **E4** | 训练安全性 | PPO / Residual-PPO | 训练过程碰撞次数 | Stage 3 |
| **E5** | Offline 预训练 | 冷启动 / BC 预训练 / Cal-QL | 收敛速度, 样本效率 | Stage 3 |
| **E6** | 跨任务迁移 | TerrainFollowing → PathFollowing | 零样本/少样本迁移性能 | 两种任务 |

### 4.2 评估指标

**性能指标**:
- 平均跟踪误差 (Mean Absolute Cross-Track Error, MACTE)
- 平均离底高度偏差 (Mean Clearance Error)
- 路径完成率 (Path Completion Rate)
- 平均 episode 回报 (Mean Return)

**安全指标**:
- 碰撞率 (Collision Rate per episode)
- 训练过程总碰撞次数 (Training Collisions)
- 最大姿态偏差 (Max Roll / Max Pitch)
- 安全裕度 (Min Clearance)

**效率指标**:
- 收敛步数 (Steps to Convergence)
- 能耗 (Total Energy Consumption)
- 动作平滑度 (Action Smoothness, Σ|a_t - a_{t-1}|)

**残差分析指标** (本文独有):
- 残差激活比例 (|Δu| > threshold 的时间步占比)
- 残差-误差相关性 (残差方向是否与跟踪误差相关)
- 残差空间分布图 (不同状态区域的残差分布热力图)

### 4.3 关键可视化

1. **学习曲线**: Return vs 训练步数（PID/PPO/Residual 三线对比）
2. **安全曲线**: 碰撞次数 vs 训练步数（训练安全性对比）
3. **残差幅度 Pareto 前沿**: 安全性 vs 性能随 scale 变化
4. **轨迹叠加图**: PID 轨迹 vs Residual RL 轨迹（3D 可视化）
5. **残差激活热力图**: 在地形上标注残差大小（何时 RL 介入修正）
6. **PID 失效案例**: 选 3-5 个 PID 跟踪失败但 Residual RL 成功的典型场景

### 4.4 各实验详细说明

#### E1: 基础性能对比

**目的**: 证明残差 RL 优于纯 PID 且不劣于纯 RL，同时训练更安全。

| 方法 | 训练配置 | 评估 |
|------|---------|------|
| PID | 无训练，固定增益 | 100 episodes × 5 stages |
| PPO | 1M 步 | 同上 |
| Residual-PPO (scale=0.3) | 1M 步 | 同上 |
| Residual-PPO (scale=0.3, 预训练) | 500K offline + 500K online | 同上 |

**预期结论**: Residual-PPO ≥ PPO > PID（性能），Residual-PPO > PPO（训练安全性）

#### E2: 残差幅度消融

**目的**: 找到性能与安全的最优平衡点，绘制 Pareto 前沿。

- 固定 Stage 3 环境
- 5 组 scale：0.1, 0.2, 0.3, 0.5, 1.0
- 每组训练 1M 步，评估 100 episodes
- scale=1.0 等价于纯 RL + PID 偏置（无约束残差）

**预期结论**: scale=0.2~0.3 为最优区间；scale 过大退化为纯 RL，过小无法修正 PID 缺陷。

#### E3: PID 失效场景

**目的**: 展示 RL 残差修正的关键价值——在 PID 无法胜任的场景下拯救任务。

3 个失效场景设计：

| 场景 | 环境设置 | PID 失效原因 |
|------|---------|-------------|
| S1: 陡峭地形 | 坡度 > 40°，频繁地形突变 | PID 反应滞后，跟踪误差放大 |
| S2: 强横流 | 1.5 m/s 侧向洋流 | PID 无流补偿，横漂严重 |
| S3: 涡旋穿越 | 通过集中涡旋区域 | PID 在旋转流中震荡发散 |

#### E4: 训练安全性

**目的**: 证明残差 RL 在训练过程中就比纯 RL 更安全。

- 对比 PPO vs Residual-PPO 的训练曲线
- 关键指标：**每 10K 步的碰撞次数**
- 可视化：碰撞次数的累积曲线

**预期结论**: Residual-PPO 训练碰撞次数减少 50%+ （PID 兜底效应）

#### E5: Offline 预训练效果

**目的**: 验证用 PID 数据预训练是否加速收敛。

| 变体 | 预训练 | Online 训练 |
|------|--------|-----------|
| 冷启动 | 无 | 1M 步 |
| BC 预训练 | 50 epochs BC | 500K 步 |
| Cal-QL 预训练 | 100K 步 CQL | 500K 步 |

**预期结论**: BC 预训练用一半样本达到同等性能；Cal-QL 效果更好但实现复杂。

#### E6: 跨任务迁移

**目的**: 验证残差策略的可迁移性（PID 不变，只迁移残差网络）。

- 在 TerrainFollowing 上训练残差策略
- 零样本迁移到 PathFollowing（替换基线 PID，冻结残差网络）
- 少样本微调 (100K 步) 后的性能

---

## 五、文件结构与开发计划

### 5.1 新增文件清单

```
gym_ocean/envs/wrappers/
├── residual_rl_wrapper.py          # Phase 1: ResidualRLWrapper
└── __init__.py                     # 更新导出

gym_ocean/envs/wrappers/residual/
├── __init__.py
├── baseline_adapters.py            # Phase 1: 基线控制器适配器
└── utils.py                        # 辅助函数

baselines/residual_rl/
├── collect_pid_data.py             # Phase 2: Offline 数据收集
├── pretrain_bc.py                  # Phase 3: 行为克隆预训练
├── train_residual.py               # Phase 4: Online 残差训练
├── evaluate_residual.py            # 评估脚本
└── configs/
    ├── residual_default.yaml       # 默认超参数
    ├── residual_conservative.yaml  # 保守模式 (scale=0.1)
    └── residual_aggressive.yaml    # 激进模式 (scale=0.5)

gym_ocean/config/
├── path_following/residual_rl/
│   └── default.yaml                # PathFollowing 残差 RL 配置
└── terrain_following/residual_rl/
    └── default.yaml                # TerrainFollowing 残差 RL 配置

documents/residual_rl/
├── implementation_plan.md          # 本文档
└── experiment_log.md               # 实验记录（后续创建）
```

### 5.2 开发时间线

```
Week 1 (Phase 1-2)
├── Day 1-2: ResidualRLWrapper + BaselineAdapters
├── Day 3:   单元测试（wrapper 正确组合动作、观测增强）
├── Day 4-5: 集成测试（PID+ResidualWrapper 运行正常）
├── Day 5:   Offline 数据收集脚本 + 收集数据
│
Week 2 (Phase 3-4)
├── Day 1-2: BC 预训练实现
├── Day 3-5: E1 基础性能对比实验 (PID vs PPO vs Residual)
├── Day 5:   E2 残差幅度消融（可并行跑 5 组实验）
│
Week 3 (Phase 4 续 + 实验)
├── Day 1-2: E3 PID 失效场景 + E4 训练安全性
├── Day 3:   E5 Offline 预训练对比
├── Day 4:   E6 跨任务迁移
├── Day 5:   结果整理、可视化、论文写作准备
```

### 5.3 依赖库

| 库 | 用途 | 已安装 |
|----|------|--------|
| stable-baselines3 | PPO/SAC 训练 | ✅ |
| gymnasium | 环境接口 | ✅ |
| numpy | 数值计算 | ✅ |
| d3rlpy | Offline RL (Cal-QL) | ❌ 可选，Phase 3B |
| imitation | 行为克隆 | ❌ 可选，Phase 3A 可手动实现 |

BC 预训练可以不依赖外部库，直接用 PyTorch 手写（约 50 行）。

---

## 六、关键技术决策

### 6.1 thrust_mode 选择

| 模式 | 动作维度 | 基线控制器 | 推荐 |
|------|---------|-----------|------|
| `auto` | 2D [rudder, elevator] | PID 只控方向，推力自动 | ✅ TerrainFollowing |
| `manual` | 3D [thrust, rudder, elevator] | PID 控全部 | PathFollowing |

TerrainFollowing 推荐用 `auto` 模式：推力由 AutoThrustController 管理，PID+RL 只负责方向控制，降低学习难度。

### 6.2 基线控制器的 env 访问

基线控制器需要访问 env 内部状态（`path_follower`, `vehicle`, `clearance` 等）。两种方案：

**方案 A (推荐): env 作为参数传入**
```python
baseline_action = self.baseline.compute_action(self.env)
```
简单直接，`PIDController` 已支持此接口。`LOSPIDController` 需要适配器提取 env 内部状态。

**方案 B: 从 obs 中重建状态**
```python
baseline_action = self.baseline.compute_from_obs(obs)
```
更解耦，但需要逆向解析 obs 向量，脆弱。

### 6.3 奖励函数

**不修改**现有奖励函数。残差 RL 的 reward 与纯 RL 完全相同——唯一的区别是动作空间的语义变了（从"绝对控制"变为"相对 PID 的修正"）。

可选：增加一个**残差正则化项**惩罚过大的残差，鼓励策略在不必要时保持沉默：

```python
residual_penalty = -lambda_reg * np.linalg.norm(residual_action)
reward = env_reward + residual_penalty  # lambda_reg ≈ 0.01
```

这是消融实验的一个维度，不作为默认设置。

### 6.4 与 SafeRLWrapper 的兼容性

Wrapper 叠加顺序：

```python
base_env = TerrainFollowingEnv(env_config=config)
residual_env = ResidualRLWrapper(base_env, baseline=pid, scale=0.3)
safe_env = SafeRLWrapper(residual_env, cost_limit=25.0)  # 可选
```

SafeRLWrapper 在最外层，看到的是组合后的动作效果，cost 计算不受影响。

---

## 七、风险与应对

| 风险 | 可能性 | 影响 | 应对方案 |
|------|--------|------|---------|
| PID 基线太好，残差无显著提升 | 中 | 高 | 专注 PID 失效场景 (E3)，展示互补价值 |
| PID 基线太差，拖累残差 RL | 低 | 中 | 调优 PID 增益；增大 residual_scale |
| Offline 预训练无效 | 中 | 低 | BC 预训练至少不会损害性能，冷启动作为 fallback |
| 残差策略学到忽略基线 | 低 | 中 | residual_scale 约束 + 可选正则化 |
| LOSPIDController 接口适配困难 | 低 | 低 | env 内部状态提取已有先例 (SafeRLWrapper) |

---

## 八、参考文献

| # | 论文 | 发表 | 在本项目中的角色 |
|---|------|------|----------------|
| 1 | Johannink et al., *Residual RL for Robot Control* | ICRA 2019 | 核心方法论 |
| 2 | Silver et al., *Residual Policy Learning* | arXiv 2018 | 理论分析 |
| 3 | Li et al., *Data-Informed Residual RL for High-Dim Robotic Tracking* | IEEE/ASME Trans. Mech. 2025 | 高维残差架构参考 |
| 4 | Ben Hazem et al., *Hybrid TD3+PID for 5-DOF Robotic Arm* | MDPI Automation 2025 | PID+RL 实验设计参考 |
| 5 | Nakamoto et al., *Cal-QL* | NeurIPS 2023 | Offline 预训练方案 B |
| 6 | Zhou et al., *WSRL* | ICLR 2025 | Online 微调策略 |
| 7 | Liu et al., *Offline RL for AUV Obstacle Avoidance* | Robotica 2024 | AUV 领域 Offline RL 基线 |
| 8 | *Model-Based Offline RL for AUV Path-Following* | MDPI Drones 2025 | AUV 领域对比 |
| 9 | Chaffre et al., *Sim-to-real for AUV Stabilisation* | 2025 | RL+经典控制融合参考 |
