# Safe RL 快速入门指南

## 概述

从 2026-01-20 起，gym_ocean 推荐使用 [OmniSafe](https://github.com/PKU-Alignment/omnisafe) 进行 Safe RL 实验。

**为什么选择 OmniSafe？**
- ✅ JMLR 2024 发表，学术可信度高
- ✅ 30+ 种规范实现的 Safe RL 算法
- ✅ 与 Gymnasium 无缝集成
- ✅ 社区维护，文档完善

## 安装

```bash
# 安装 OmniSafe
pip install omnisafe

# 或包含视频录制支持
pip install omnisafe imageio-ffmpeg
```

## 5 分钟快速开始

### 1. 测试集成

```bash
python safe_rl/test_omnisafe.py
```

### 2. 训练第一个 Safe RL 模型

```bash
# PPOLag - 最简单的 Lagrangian 方法
python safe_rl/train_omnisafe.py \
    --algo PPOLag \
    --scenario terrain_following/safe_rl/stage4_obstacles \
    --total-steps 100000 \
    --cost-limit 25.0
```

### 3. 查看训练结果

训练结果保存在 `./runs/` 目录：

```
runs/
└── PPOLag-{scenario}/
    ├── seed-000-{timestamp}/
    │   ├── progress.csv      # 训练指标
    │   ├── config.json       # 配置
    │   └── torch_save/
    │       └── policy.pt     # 模型权重
```

### 4. 评估模型

```bash
python safe_rl/train_omnisafe.py \
    --eval-only \
    --model runs/PPOLag-{...}/torch_save/policy.pt \
    --scenario terrain_following/safe_rl/stage4_obstacles \
    --n-eval-episodes 10
```

## 支持的算法

### Lagrangian 系列（推荐入门）

```bash
# PPOLag - Proximal Policy Optimization with Lagrangian
python safe_rl/train_omnisafe.py --algo PPOLag --cost-limit 25.0

# TRPOLag - Trust Region Policy Optimization with Lagrangian
python safe_rl/train_omnisafe.py --algo TRPOLag --cost-limit 25.0
```

**原理：**
```
max_π min_λ≥0 L(π, λ) = J(π) - λ * (C(π) - d)
```
- λ（Lagrangian 乘数）自动调整以满足约束

### 凸优化系列（更强约束）

```bash
# CPO - Constrained Policy Optimization
python safe_rl/train_omnisafe.py --algo CPO --cost-limit 20.0

# FOCOPS - First Order CPO
python safe_rl/train_omnisafe.py --algo FOCOPS --cost-limit 15.0
```

**特点：**
- 理论保证约束满足
- 计算开销稍大
- 适合安全性要求高的场景

### PID 控制系列（自适应）

```bash
# PPOPID - PPO with PID Lagrangian
python safe_rl/train_omnisafe.py --algo PPOPID --cost-limit 25.0
```

**特点：**
- PID 控制器风格的自适应约束
- 更快收敛

## 约束成本设计

OmniSafe 需要环境返回 `cost`，gym_ocean 的实现：

```python
def _compute_cost(info) -> float:
    cost = 0.0
    
    # 1. 地形碰撞
    if info.get('safety_metrics', {}).get('collided', False):
        cost += 1.0

    # 2. 低于安全高度
    clearance = info.get('task_metrics', {}).get('clearance', inf)
    safety_margin = 5.0  # 默认安全高度
    if clearance < safety_margin:
        cost += (safety_margin - clearance) / safety_margin
    
    # 3. 出界
    if info.get('task_metrics', {}).get('out_of_bounds', False) or info.get('termination', {}).get('reason') == 'out_of_bounds':
        cost += 1.0
    
    return cost
```

**调整约束严格度：**
```bash
# 宽松约束（允许更多违反）
--cost-limit 50.0

# 严格约束（几乎零违反）
--cost-limit 10.0
```

## 实验对比

### DRL vs Safe RL

```bash
# 1. 标准 PPO（无约束）
python algorithms/baseline/train.py \
    --algo ppo \
    --scenario terrain_following/safe_rl/stage4_obstacles \
    --timesteps 1000000

# 2. PPOLag（软约束）
python safe_rl/train_omnisafe.py \
    --algo PPOLag \
    --scenario terrain_following/safe_rl/stage4_obstacles \
    --total-steps 1000000 \
    --cost-limit 25.0

# 3. CPO（硬约束）
python safe_rl/train_omnisafe.py \
    --algo CPO \
    --scenario terrain_following/safe_rl/stage4_obstacles \
    --total-steps 1000000 \
    --cost-limit 20.0
```

### 批量实验

```bash
# 运行所有算法对比
bash safe_rl/run_safe_experiments.sh all

# 或单独运行
bash safe_rl/run_safe_experiments.sh ppolag
bash safe_rl/run_safe_experiments.sh cpo
bash safe_rl/run_safe_experiments.sh focops
```

## 常见问题

### Q1: cost_limit 如何选择？

**经验法则：**
- 初学者：`--cost-limit 25.0`（宽松）
- 中等：`--cost-limit 15.0`
- 严格：`--cost-limit 10.0`

观察训练日志中的 `Metrics/EpCost`，调整 `cost_limit` 使其略高于平均成本。

### Q2: 算法如何选择？

| 算法 | 优点 | 缺点 | 推荐场景 |
|------|------|------|----------|
| PPOLag | 简单易用，收敛快 | 软约束，可能违反 | 入门、快速原型 |
| CPO | 理论保证，硬约束 | 计算开销大 | 安全关键应用 |
| FOCOPS | 一阶近似，快速 | 近似误差 | 大规模任务 |

**推荐路径：** PPOLag → CPO → FOCOPS

### Q3: 训练时间多久？

| 配置 | 训练步数 | CPU 时间 | GPU 时间 |
|------|----------|----------|----------|
| 快速测试 | 100K | ~10分钟 | ~3分钟 |
| 中等 | 500K | ~45分钟 | ~15分钟 |
| 完整 | 1M-2M | 1-2小时 | 20-40分钟 |

### Q4: 如何可视化结果？

```bash
# 查看训练曲线
tensorboard --logdir runs/

# 或直接查看 CSV
import pandas as pd
df = pd.read_csv('runs/.../progress.csv')
df[['Metrics/EpRet', 'Metrics/EpCost']].plot()
```

## 下一步

1. **实验设计：** 对比 3 种算法（PPOLag, CPO, FOCOPS）
2. **多种子确认：** 使用 `systematic_experiments.yaml` 的 `confirmation_v1` suite 跑多种子
3. **论文写作：** 引用 OmniSafe (JMLR 2024)

## 参考文献

```bibtex
@article{ji2024omnisafe,
  title={OmniSafe: An Infrastructure for Accelerating Safe Reinforcement Learning Research},
  author={Ji, Jiaming and Zhou, Jiayi and Zhang, Borong and Dai, Juntao and Pan, Xuehai and Sun, Ruiyang and Huang, Weidong and Geng, Yiran and Liu, Mickel and Yang, Yaodong},
  journal={Journal of Machine Learning Research},
  volume={25},
  number={285},
  pages={1--6},
  year={2024}
}
```

## 支持

- **Issues:** [GitHub Issues](https://github.com/yourusername/gym_ocean/issues)
- **OmniSafe 文档:** https://omnisafe.readthedocs.io/
- **示例代码:** `safe_rl/test_omnisafe.py`
