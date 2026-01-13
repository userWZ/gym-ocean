# Safe RL for AUV Terrain Following

本目录包含基于安全约束深度强化学习的 AUV 地形跟踪控制实现。

## 目录结构

```
safe_rl/
├── __init__.py
├── README.md
├── algorithms/              # Safe RL 算法
│   ├── __init__.py
│   ├── lagrangian_ppo.py   # Lagrangian PPO 实现
│   └── callbacks.py        # 训练回调
├── curriculum/             # 课程学习
│   ├── __init__.py
│   └── cacrl_manager.py    # CACRL 课程管理器
├── configs/                # 配置文件
│   ├── lagrangian_ppo.yaml # 算法超参数
│   └── cacrl_stages.yaml   # 课程阶段配置
├── train.py                # Safe RL 训练脚本
└── evaluate.py             # Safe RL 评估脚本
```

## 核心算法

### Lagrangian PPO

使用拉格朗日乘数法将受约束优化转化为无约束优化：

```
max J(π) - λ * (C(π) - d)
```

其中：
- J(π): 期望累积奖励
- C(π): 期望约束成本
- d: 约束限制
- λ: 拉格朗日乘数（自动调整）

### CACRL (Constraint-Aware Curriculum RL)

双维度课程学习框架：

| 阶段 | 地形难度 | 约束严格度 |
|------|----------|------------|
| Stage 1 | 平坦 | 宽松 (h_min=10m, cost_limit=0.2) |
| Stage 2 | 斜坡 | 中等 (h_min=7m, cost_limit=0.1) |
| Stage 3 | 岩石 | 严格 (h_min=5m, cost_limit=0.05) |
| Stage 4 | 障碍物 | 最严 (h_min=3m, cost_limit=0.01) |

## 快速开始

### 训练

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
    --scenario terrain_following/safe_rl/stage3_strict \
    --cost-limit 0.05 \
    --total-timesteps 500000
```

### 评估

```bash
# 评估 Safe RL 模型（含约束指标）
python safe_rl/evaluate.py \
    --model-path results/safe_rl/best_model.zip \
    --scenario terrain_following/safe_rl/stage3_strict \
    --episodes 50 \
    --output results/safe_rl_eval.json
```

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
