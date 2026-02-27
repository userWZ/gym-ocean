---
title: PINN-DRL AUV涡流轨迹跟踪实验技术文档
date: 2026-01-18
author: AI Assistant
status: 实验进行中
---

# PINN-DRL AUV涡流轨迹跟踪实验技术文档

## 1. 研究概述

### 1.1 研究目标

利用物理信息神经网络（PINN）预测复杂涡流场，结合深度强化学习（DRL）实现AUV在涡流密集环境中的精确轨迹跟踪。

### 1.2 核心创新点

| 创新点 | 描述 | 对比参考论文 |
|-------|------|-------------|
| **在线自适应PINN** | PINN在AUV运行过程中持续学习，实时适应未知流场 | 参考论文使用静态预训练PINN |
| **涡度感知特征** | 15维状态特征包含涡度信息，对涡流环境特别有效 | 通常仅使用速度3维 |
| **仿生启发** | 类似鱼类侧线感知洋流梯度的机制 | 无仿生设计 |

---

## 2. 环境配置

### 2.1 洋流预设

| 预设名称 | 平均流速 | 涡旋数量 | 涡旋强度 | 涡旋半径 | 湍流强度 | 用途 |
|---------|---------|---------|---------|---------|---------|------|
| `calm` | 0 m/s | 0 | - | - | 0 | 调试 |
| `moderate` | 0.3 m/s | 0 | - | - | 0.05 m/s | 基础训练 |
| `rough` | 0.6 m/s | 3 | 0.15-0.35 m/s | 150-400m | 0.12 m/s | 复杂环境 |
| `eddy_rich` | 0.4 m/s | **6** | 0.2-0.45 m/s | 80-200m | 0.08 m/s | **主实验** |
| `extreme_eddy` | 0.5 m/s | **10** | 0.25-0.5 m/s | 60-150m | 0.15 m/s | 泛化测试 |

### 2.2 涡旋模型

使用 **Lamb-Oseen** 涡旋模型：

```math
V_θ(r) = Γ/(2πr) × (1 - exp(-r²/r_c²))
```

其中：
- `Γ`: 涡旋环量（强度）
- `r_c`: 涡核半径
- `r`: 到涡旋中心的距离

### 2.3 仿真空间

```yaml
bounds:
  x: [0, 200]      # 北向 (m)
  y: [0, 200]      # 东向 (m)
  z: [-50, 0]      # 深度 (NED, m)
time_range: [0, 100]  # 仿真时间 (s)
```

---

## 3. PINN模型架构

### 3.1 网络结构

```
FlowFieldPINN
├── 输入: (x, y, z, t) → 4维
├── 傅里叶特征编码 (可选)
├── 隐藏层: 5层 × 256神经元
├── 激活函数: Tanh
├── 残差连接: 第3层
└── 输出: (u, v, w, p) → 4维 (流速 + 压力)
```

**模型参数量**: ~199,684

### 3.2 物理约束损失

#### Navier-Stokes动量方程

```math
∂u/∂t + u·∇u = -∇p/ρ + ν∇²u
```

#### 连续性方程（不可压缩）

```math
∇·u = ∂u/∂x + ∂v/∂y + ∂w/∂z = 0
```

### 3.3 复合损失函数

```python
L_total = α_ns × L_NS + α_cont × L_continuity + α_bc × L_boundary + α_data × L_data
```

| 损失项 | 权重 | 描述 |
|-------|------|------|
| `L_NS` | 1.0 | Navier-Stokes残差 |
| `L_continuity` | 1.0 | 连续性约束 |
| `L_boundary` | 10.0 | 边界条件 |
| `L_data` | 10.0 | 与仿真数据拟合 |

### 3.4 训练配置

| 参数 | 值 |
|-----|-----|
| Adam轮数 | 5000 |
| L-BFGS轮数 | 50 |
| 初始学习率 | 1e-3 |
| PDE采样点 | 2000 |
| 边界采样点 | 400 |
| 数据采样点 | 1000 |
| Reynolds数 | 100 |

---

## 4. RL训练配置

### 4.1 任务环境

- **环境**: `TrajectoryTrackingEnv`
- **任务**: 跟踪时间参数化的参考轨迹
- **最大步数**: 500步
- **步长**: 0.1s

### 4.2 状态空间

| 组件 | 维度 | 描述 |
|-----|------|------|
| 基础状态 | ~20维 | 位置、速度、姿态、目标误差 |
| PINN流速 | 3维 | u, v, w |
| 流速梯度 | 9维 | ∂u/∂x, ∂u/∂y, ..., ∂w/∂z |
| 涡度 | 3维 | ωx, ωy, ωz |
| **总计** | **~35维** | - |

### 4.3 动作空间

| 动作 | 范围 | 描述 |
|-----|------|------|
| 方向舵 | [-1, 1] | 航向控制 |
| 升降舵 | [-1, 1] | 俯仰控制 |
| 推力 | [0, 1] | 前进推力 |

### 4.4 算法配置

**SAC (Soft Actor-Critic)**

| 参数 | 值 |
|-----|-----|
| 学习率 | 3e-4 |
| 经验池大小 | 100,000 |
| 批量大小 | 256 |
| 折扣因子 γ | 0.99 |
| 软更新系数 τ | 0.005 |
| 网络架构 | [256, 256] |
| 并行环境数 | 8 |
| 训练步数 | 500,000 |

---

## 5. 在线适应机制

### 5.1 模拟传感器

```python
class SimulatedDVL:
    """模拟多普勒流速仪"""
    noise_std: float = 0.05  # 测量噪声标准差
```

### 5.2 适应策略

| 参数 | 值 | 描述 |
|-----|-----|------|
| 适应频率 | 每10步 | 环境step数 |
| 微调步数 | 1步 | 每次适应的梯度更新数 |
| 微调层 | 最后一层 | 仅更新输出层（稳定） |
| 学习率 | 1e-4 | 微调学习率 |

### 5.3 适应流程

```
1. AUV获取当前位置流速测量 (DVL)
2. 添加测量噪声模拟真实传感器
3. 用测量数据微调PINN最后一层
4. 用更新后的PINN预测流场特征
5. RL策略基于更新特征做决策
```

---

## 6. 实验设计

### 6.1 对比实验组

| 实验组 | 状态特征 | 说明 |
|-------|---------|------|
| `baseline` | 原始状态 (~20维) | 无流场信息 |
| `oracle` | +真实流速 (3维) | 性能上界 |
| `pinn_velocity` | +PINN流速 (3维) | 仅速度 |
| `pinn_full` | +PINN完整特征 (15维) | **含涡度** |
| `pinn_adaptive` | +PINN + 在线适应 | **核心创新** |

### 6.2 评估指标

| 指标 | 描述 | 目标 |
|-----|------|------|
| 轨迹RMSE | 位置跟踪误差 (m) | < 2.0m |
| 成功率 | 完成任务的episode比例 | > 80% |
| 能耗效率 | 单位距离能耗 (J/m) | 最小化 |
| 累积奖励 | episode总奖励 | 最大化 |

### 6.3 泛化测试

| 测试场景 | 训练环境 | 测试环境 | 目的 |
|---------|---------|---------|------|
| 涡旋增加 | eddy_rich (6个) | extreme_eddy (10个) | 泛化能力 |
| 跨域迁移 | moderate | eddy_rich | 在线适应价值 |

---

## 7. 文件结构

```
gym_ocean/
├── pinn/                           # PINN核心模块
│   ├── models/
│   │   ├── flow_field_pinn.py      # PINN网络
│   │   └── losses.py               # 物理损失函数
│   ├── data/
│   │   ├── sampler.py              # 采样器
│   │   └── preprocessor.py         # 预处理
│   ├── training/
│   │   └── trainer.py              # 两阶段训练器
│   └── ocean_predictor.py          # 统一预测接口
│
├── envs/wrappers/
│   └── pinn_wrapper.py             # PINN观测Wrapper
│
└── environment/ocean/configs/
    └── presets.py                  # 包含eddy_rich预设

pinn/                               # 实验脚本
├── train_pinn.py                   # PINN训练
├── train_rl_comparison.py          # RL对比实验
└── checkpoints/                    # 模型存储
    └── pinn_eddy_rich.pt           # 涡流PINN模型
```

---

## 8. 运行命令

### 8.1 PINN训练

```bash
python pinn/train_pinn.py \
    --preset eddy_rich \
    --n_epochs_adam 5000 \
    --save_path pinn/checkpoints/pinn_eddy_rich.pt
```

### 8.2 RL对比实验

```bash
# Baseline
python pinn/train_rl_comparison.py \
    --mode baseline \
    --ocean_preset eddy_rich \
    --total_timesteps 500000

# Oracle
python pinn/train_rl_comparison.py \
    --mode oracle \
    --ocean_preset eddy_rich \
    --total_timesteps 500000

# PINN完整特征
python pinn/train_rl_comparison.py \
    --mode pinn_full \
    --pinn_path pinn/checkpoints/pinn_eddy_rich.pt \
    --ocean_preset eddy_rich \
    --total_timesteps 500000

# PINN在线适应（核心创新）
python pinn/train_rl_comparison.py \
    --mode pinn_full \
    --pinn_path pinn/checkpoints/pinn_eddy_rich.pt \
    --ocean_preset eddy_rich \
    --online_adapt \
    --total_timesteps 500000
```

---

## 9. 当前进度

| 阶段 | 状态 | 备注 |
|-----|------|------|
| PINN模块实现 | ✅ 完成 | |
| RL集成框架 | ✅ 完成 | |
| 涡流预设配置 | ✅ 完成 | eddy_rich, extreme_eddy |
| PINN训练 (eddy_rich) | ⏳ 进行中 | 预计5-10分钟 |
| RL对比实验 | ⏳ 待运行 | |
| 结果分析 | ❌ 待完成 | |

---

## 10. 预期结果

```
涡流环境性能排序（预期）:

PINN-Adaptive ≈ Oracle > PINN-Full > PINN-Velocity > Baseline
      ↑                      ↑
   在线适应             涡度特征提升
```

**关键验证点**：
1. 涡度特征比仅速度特征提升10-20%性能
2. 在线适应在环境变化时保持85%以上性能
3. 静态PINN在新环境性能下降30%以上
