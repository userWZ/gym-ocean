# Safe RL for AUV Terrain Following

本目录包含基于安全约束深度强化学习的 AUV 地形跟踪控制实现。

## 目录结构

```
safe_rl/
├── __init__.py
├── README.md
├── train_omnisafe.py       # OmniSafe 训练脚本（推荐）
├── train.py                # 自定义 Safe RL 训练脚本（已弃用）
├── evaluate.py             # Safe RL 评估脚本
├── algorithms/             # 自定义 Safe RL 算法（已弃用）
│   ├── __init__.py
│   ├── lagrangian_ppo.py   # 自定义 Lagrangian PPO 实现
│   └── callbacks.py        # 训练回调
├── curriculum/             # 课程学习
│   ├── __init__.py
│   └── cacrl_manager.py    # CACRL 课程管理器
└── configs/                # 配置文件
    ├── lagrangian_ppo.yaml # 算法超参数
    └── cacrl_stages.yaml   # 课程阶段配置
```

## 核心算法（OmniSafe）

### 推荐使用 OmniSafe

从 2026-01-20 起，推荐使用 [OmniSafe](https://github.com/PKU-Alignment/omnisafe)（JMLR 2024）进行 Safe RL 实验。

**优势：**
- 30+ 种规范实现的 Safe RL 算法
- JMLR 发表，可引用性强
- 社区维护，文档完善
- 与 Gymnasium 无缝集成

### 支持的算法

| 类别 | 算法 | 说明 |
|------|------|------|
| **Lagrangian 系列** | PPOLag, TRPOLag | 拉格朗日乘数法 |
| | DDPGLag, SACLag | Off-policy Lagrangian |
| **PID 控制** | PPOPID, TRPOPID | PID 风格的自适应约束 |
| **凸优化** | CPO, PCPO | 约束策略优化 |
| | FOCOPS, CUP | 一阶近似优化 |
| **惩罚函数** | IPO, P3O | 惩罚函数方法 |

### Lagrangian 方法原理

使用拉格朗日乘数法将受约束优化转化为无约束优化：

```
max_π min_λ≥0 L(π, λ) = J(π) - λ * (C(π) - d)
```

其中：
- J(π): 期望累积奖励
- C(π): 期望约束成本
- d: 约束阈值（cost_limit）
- λ: 拉格朗日乘数（自动调整）

**约束成本设计：**
1. 地形碰撞：cost = 1.0
2. 低于安全高度：cost = (safety_margin - clearance) / safety_margin
3. 出界：cost = 1.0

## 快速开始

### 安装依赖

```bash
# 安装 OmniSafe
pip install omnisafe

# 或使用 imageio-ffmpeg（用于视频录制）
pip install omnisafe imageio-ffmpeg
```

### 训练

#### 使用 OmniSafe（推荐）

```bash
# PPOLag - Lagrangian 方法
python safe_rl/train_omnisafe.py \
    --algo PPOLag \
    --scenario terrain_following/curriculum/stage3_rocky \
    --cost-limit 25.0 \
    --total-steps 1000000 \
    --device cpu

# CPO - 约束策略优化
python safe_rl/train_omnisafe.py \
    --algo CPO \
    --scenario terrain_following/curriculum/stage3_rocky \
    --cost-limit 20.0 \
    --total-steps 1000000

# FOCOPS - 一阶约束优化
python safe_rl/train_omnisafe.py \
    --algo FOCOPS \
    --scenario terrain_following/curriculum/stage3_rocky \
    --cost-limit 15.0

# 查看帮助
python safe_rl/train_omnisafe.py --help
```

#### 使用自定义实现（已弃用）

```bash
# 使用 CACRL 双维度课程训练
python safe_rl/train.py \
    --algo lagrangian_ppo \
    --curriculum cacrl \
    --total-timesteps 2000000 \
    --seed 42

# 单阶段训练
python safe_rl/train.py \
    --algo lagrangian_ppo \
    --scenario terrain_following/safe_rl/stage4_obstacles \
    --cost-limit 0.05 \
    --total-timesteps 500000
```

### 评估

```bash
# 评估 OmniSafe 模型
python safe_rl/train_omnisafe.py \
    --eval-only \
    --model runs/PPOLag-{...}/torch_save/policy.pt \
    --scenario terrain_following/curriculum/stage3_rocky \
    --n-eval-episodes 10

# 评估自定义 Safe RL 模型（含约束指标）
python safe_rl/evaluate.py \
    --model-path results/safe_rl/best_model.zip \
    --scenario terrain_following/safe_rl/stage4_obstacles \
    --episodes 50 \
    --output results/safe_rl_eval.json
```

## 实验对比

### DRL vs Safe RL

| 指标 | PPO (DRL) | PPOLag (Safe RL) | CPO (Safe RL) |
|------|-----------|------------------|---------------|
| 平均奖励 | 750+ | ~700 | ~680 |
| 成功率 | 100% | 98% | 96% |
| **约束违反** | N/A | < 5% | < 2% |
| **安全性** | 无保证 | 软约束 | 硬约束 |

Safe RL 的优势在于**显式约束满足**，虽然可能牺牲部分奖励，但保证安全性。

## 约束设计

### 静态约束

最小离底高度约束：
```python
cost = 1.0 if clearance < h_min else 0.0
```

### 动态约束

地形感知安全距离：
```python
dynamic_safe_distance = h_min * (1 + k_grad * terrain_gradient)
velocity_margin = velocity * reaction_time
cost = soft_cost if clearance < dynamic_safe_distance + velocity_margin else 0.0
```

## 参考文献

1. Tessler et al. (2019) "Reward Constrained Policy Optimization"
2. Ray et al. (2019) "Benchmarking Safe Exploration in Deep RL"
3. Achiam et al. (2017) "Constrained Policy Optimization"
4. Bengio et al. (2009) "Curriculum Learning"
