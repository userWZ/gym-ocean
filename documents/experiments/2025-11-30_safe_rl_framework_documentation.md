# Safe RL Framework Documentation

**Date**: 2025-11-30
**Project**: gym_ocean
**Module**: experiments/safe_rl

---

## 1. Overview

本文档记录了为 gym_ocean 项目实现的 Safe RL（安全强化学习）实验框架。该框架实现了 PPO-Lagrangian 算法，用于训练能够在满足安全约束的同时完成任务的 AUV（自主水下航行器）控制器。

### 1.1 研究目标

- **主要目标**：Direction 1 - Safe RL for AUV Navigation
- **辅助目标**：轻度结合 Direction 2 - Multi-scale Ocean Disturbance
- **目标期刊**：Ocean Engineering
- **预计周期**：2 个月

### 1.2 核心思想

使用 Lagrangian 松弛方法将约束优化问题转换为无约束问题：

```
原问题: max_π J(π)  s.t.  Jc(π) ≤ d
松弛后: max_π min_λ≥0  L(π, λ) = J(π) - λ(Jc(π) - d)
```

其中：
- `J(π)`: 期望累积奖励
- `Jc(π)`: 期望累积代价（约束违反）
- `d`: 代价限制（每回合 25.0）
- `λ`: Lagrange 乘子（自动学习）

---

## 2. 目录结构

```
experiments/safe_rl/
├── algorithms/
│   ├── __init__.py              # 模块导出
│   ├── ppo_lagrangian.py        # PPO-Lagrangian 算法实现
│   └── buffer.py                # 经验回放缓冲区
├── configs/
│   └── default.yaml             # 默认实验配置
├── analysis/
│   ├── __init__.py              # 分析模块导出
│   ├── plot_results.py          # 训练曲线可视化
│   └── compare_methods.py       # 方法对比分析
├── results/                     # 训练结果（自动生成）
├── train.py                     # 训练脚本
├── evaluate.py                  # 评估脚本
└── README.md                    # 使用说明
```

---

## 3. 核心组件

### 3.1 PPO-Lagrangian 算法 (`algorithms/ppo_lagrangian.py`)

#### ActorCritic 网络

```python
class ActorCritic(nn.Module):
    """
    三头网络架构：
    - policy_net + policy_mean: 策略网络，输出动作分布
    - value_net: 价值网络，预测状态价值 V(s)
    - cost_value_net: 代价价值网络，预测代价价值 Vc(s)
    """
```

**网络结构**：
- 隐藏层：[256, 256]（可配置）
- 激活函数：tanh（可选 relu）
- 策略输出：高斯分布（mean + log_std）

#### PPOLagrangian 类

```python
class PPOLagrangian:
    """
    核心���法：
    - predict(obs): 获取动作和价值估计
    - update(buffer, episode_costs): 更新策略和 Lagrange 乘子
    - save/load: 模型保存和加载
    """
```

**关键特性**：
1. **组合优势函数**：`combined_adv = reward_adv - λ × cost_adv`
2. **Lagrange 乘子更新**：`λ += lr × (mean_cost - cost_limit)`
3. **双 GAE 计算**：分别计算奖励和代价的广义优势估计

### 3.2 经验缓冲区 (`algorithms/buffer.py`)

```python
class RolloutBuffer:
    """
    存储内容：
    - observations, actions: 状态和动作
    - rewards, costs: 奖励和代价信号
    - values, cost_values: 价值估计
    - log_probs: 动作对数概率

    计算内容：
    - advantages, returns: 奖励��� GAE 和回报
    - cost_advantages, cost_returns: 代价的 GAE 和回报
    """
```

### 3.3 代价计算器 (`train.py`)

```python
class CostCalculatorWithEnv(CostCalculator):
    """
    代价来源：
    - collision: 碰撞代价（距离 < 3m）
    - velocity: 速度约束违反（线速度 > 3m/s，角速度 > 1rad/s）
    - attitude: 姿态约束违反（roll > 30°，pitch > 45°）
    - energy: 能量约束违反（功率 > 150W）
    """
```

---

## 4. 配置说明

### 4.1 默认配置 (`configs/default.yaml`)

```yaml
# 环境设置
env:
  task: path_following
  scenario: beginner

# 约束设置
constraints:
  enabled: [collision, velocity, attitude]
  collision:
    safety_distance: 3.0  # meters
  velocity:
    max_linear: 3.0       # m/s
    max_angular: 1.0      # rad/s
  attitude:
    max_roll: 30.0        # degrees
    max_pitch: 45.0       # degrees

# 代价设置
cost:
  cost_limit: 25.0        # 每回合代价预算
  weights:
    collision: 1.0
    velocity: 0.5
    attitude: 0.5
    energy: 0.3

# PPO 超参数
algorithm:
  lr_actor: 3.0e-4
  lr_critic: 3.0e-4
  gamma: 0.99
  gae_lambda: 0.95
  clip_range: 0.2
  entropy_coef: 0.01
  n_epochs: 10
  batch_size: 64
  # Lagrangian 设置
  lagrangian_multiplier_init: 0.001
  lagrangian_multiplier_lr: 0.01
  lagrangian_upper_bound: 100.0

# 训练设置
training:
  total_timesteps: 500000
  n_steps: 2048
  eval_freq: 10000
  save_freq: 50000
  seed: 42
```

### 4.2 约束权重说明

| 约束类型 | 阈值 | 权重 | 说明 |
|---------|------|------|------|
| collision | d < 3m | 1.0 | 最重要的安全约束 |
| velocity | v > 3 m/s | 0.5 | 速度限制 |
| attitude | roll > 30°, pitch > 45° | 0.5 | 姿态稳定性 |
| energy | P > 150W | 0.3 | 能效考虑 |

---

## 5. 使用方法

### 5.1 训练

```bash
# 默认配置训练
python experiments/safe_rl/train.py --config configs/default.yaml

# 自定义种子
python experiments/safe_rl/train.py --config configs/default.yaml --seed 123

# 快速测试（减少步数）
python experiments/safe_rl/train.py --config configs/default.yaml --total_timesteps 50000
```

### 5.2 评估

```bash
# 基本评估
python experiments/safe_rl/evaluate.py --model results/xxx/best_model.pt

# 详细评估（含可视化）
python experiments/safe_rl/evaluate.py --model results/xxx/best_model.pt --render --verbose

# 保存轨迹数据
python experiments/safe_rl/evaluate.py --model results/xxx/best_model.pt --save_trajectories
```

### 5.3 结果分析

```bash
# 绘制训练曲线
python experiments/safe_rl/analysis/plot_results.py --log_dir results/xxx

# 多实验对比
python experiments/safe_rl/analysis/plot_results.py \
    --log_dir results/exp1 results/exp2 \
    --labels "PPO-Lag" "Baseline"

# 方法对比（与 PID 基线）
python experiments/safe_rl/analysis/compare_methods.py \
    --model results/xxx/best_model.pt \
    --baseline pid
```

---

## 6. 输出文件

训练完成后，在 `results/ppo_lag_YYYYMMDD_HHMMSS/` 目录下生成：

```
results/ppo_lag_YYYYMMDD_HHMMSS/
├── config.yaml           # 配置副本
├── progress.csv          # 训练指标（CSV 格式）
├── tensorboard/          # TensorBoard 日志
├── best_model.pt         # 最佳模型（按评估奖励）
├── final_model.pt        # 最终模型
└── checkpoint_*.pt       # 定期检查点
```

### 6.1 训练指标 (progress.csv)

| 指标 | 说明 |
|------|------|
| train/policy_loss | 策略损失 |
| train/value_loss | 价值函数损失 |
| train/cost_value_loss | 代价价值函数损失 |
| train/entropy | 策略熵 |
| train/lagrangian_multiplier | Lagrange 乘子 |
| train/mean_episode_cost | 平均回合代价 |
| train/cost_violation | 代价超限量 |
| eval/mean_reward | 评估平均奖励 |
| eval/mean_cost | 评估平均代价 |
| eval/success_rate | 任务成功率 |
| eval/constraint_satisfaction | 约束满足率 |

---

## 7. 可视化功能

### 7.1 plot_results.py

生成图表：
1. **Training Curves** (`training_curves.png`)
   - 评估奖励曲线
   - 评估代价曲线（含代价限制线）
   - 成功率曲线
   - Lagrange 乘子变化

2. **Cost Analysis** (`cost_analysis.png`)
   - 训练代价时序图
   - 约束违反分析
   - 损失函数对比
   - 策略统计（熵、KL 散度）

3. **Reward-Cost Tradeoff** (`reward_cost_tradeoff.png`)
   - 奖励-代价权衡散点图

### 7.2 compare_methods.py

生成图表：
1. **Trajectory Comparison** (`trajectory_comparison.png`)
   - 3D 轨迹对比
   - XY 平面俯视图
   - 深度剖面
   - 横向误差

2. **Control Comparison** (`control_comparison.png`)
   - 各轴控制输入时序对比

3. **Error Comparison** (`error_comparison.png`)
   - 横向跟踪��差
   - 航向误差
   - 速度曲线
   - 累积奖励

4. **Attitude Comparison** (`attitude_comparison.png`)
   - Roll/Pitch/Yaw 姿态对比（含约束线）

---

## 8. 测试验证

### 8.1 单元测试结果

```
Testing imports...
  Imports OK
Testing environment creation...
  Environment: obs_dim=242, act_dim=3
Testing PPOLagrangian creation...
  Agent created, device=cpu
Testing prediction...
  Action shape: (3,)
  Value: -0.0449, Cost value: -0.0394
Testing RolloutBuffer...
  Buffer size: 64
Testing GAE computation...
  GAE computation OK
Testing agent update...
  Policy loss: 0.5745
  Value loss: 20.6636
  Cost value loss: 0.3750
  Lagrangian multiplier: 0.000000

All tests passed!
```

### 8.2 训练测试结果（5000 步）

```
============================================================
Safe RL Training - PPO-Lagrangian
============================================================
Task: path_following
Observation dim: 242
Action dim: 3
Constraints: ['collision', 'velocity', 'attitude']
Cost limit: 25.0
Total timesteps: 5000
============================================================
[   2048] episodes=34, lambda=0.2688, cost=51.78, fps=1208
[   4096] episodes=62, lambda=0.6547, cost=63.59, fps=1211
[   5000] episodes=77, lambda=0.8806, cost=47.59, fps=1207
```

**观察**：
- Lagrange 乘子正在增加（从 0.27 → 0.88），表明约束机制正常工作
- 代价仍高于限制（25.0），需要更长训练时间
- 训练速度约 1200 FPS（CPU）

---

## 9. 后续工作

### 9.1 实验计划

1. **基线对比实验**
   - PPO（无约束）
   - PPO-Lagrangian（本方法）
   - PID 控制器
   - MPC 控制器

2. **消融实验**
   - 不同约束组合
   - 不同代价权重
   - 不同代价限制

3. **场景泛化实验**
   - beginner → intermediate → expert
   - 不同海流条件

### 9.2 待实现功能

- [ ] 多环境并行训练（提升采样效率）
- [ ] 课程学习（逐步增加难度）
- [ ] 海流扰动鲁棒性实验（Direction 2）
- [ ] 论文图表生成脚本

---

## 10. 参考文献

1. Ray, A., et al. "Benchmarking Safe Exploration in Deep Reinforcement Learning." 2019.
2. Achiam, J., et al. "Constrained Policy Optimization." ICML 2017.
3. Schulman, J., et al. "Proximal Policy Optimization Algorithms." 2017.

---

## 附录 A: 关键代码片段

### A.1 Lagrange 乘子更新

```python
def _update_lagrange_multiplier(self, mean_episode_cost: float):
    """
    Lagrange 乘子更新：λ = max(0, λ + lr × (Jc - d))
    """
    violation = mean_episode_cost - self.cost_limit

    with torch.no_grad():
        lambda_val = torch.exp(self.log_lagrangian_multiplier)
        lambda_update = self.lagrangian_multiplier_lr * violation
        new_lambda = torch.clamp(lambda_val + lambda_update, min=1e-8)

        if self.lagrangian_upper_bound is not None:
            new_lambda = torch.clamp(new_lambda, max=self.lagrangian_upper_bound)

        self.log_lagrangian_multiplier = torch.log(new_lambda)
```

### A.2 组合优势函数

```python
# Policy loss with Lagrangian
ratio = torch.exp(log_probs - old_log_probs)

# Combined advantage: reward advantage - lambda * cost advantage
combined_advantages = advantages - lagrangian * cost_advantages

# Clipped surrogate loss
policy_loss_1 = combined_advantages * ratio
policy_loss_2 = combined_advantages * torch.clamp(
    ratio, 1 - self.clip_range, 1 + self.clip_range
)
policy_loss = -torch.min(policy_loss_1, policy_loss_2).mean()
```

### A.3 代价计算

```python
def _collision_cost(self, info: Dict) -> float:
    """碰撞代价计算"""
    collision_info = info.get('collision', {})
    safety_distance = 3.0

    if collision_info.get('collided', False):
        return 1.0  # 碰撞：最大代价

    closest_dist = collision_info.get('closest_distance', float('inf'))
    if closest_dist < safety_distance:
        return 1.0 - (closest_dist / safety_distance)  # 比例代价

    return 0.0
```

---

*文档结束*
