---
title: 远程 GPU 服务器评估执行指南
version: 1.0.0
created: 2026-03-03
updated: 2026-03-03
author: Auto
status: published
---

# 远程 GPU 服务器评估执行指南

## 1. 前置条件

确保远程服务器上：
- 项目代码已同步（包含最新的 `residual_rl/evaluate_comprehensive.py`）
- 已有训练好的模型在 `results/residual_rl/multi_task_20260302_001622/`
- 虚拟环境已激活且依赖已安装

```bash
cd /path/to/gym_ocean
source .venv/bin/activate
```

## 2. 同步最新代码

如果远程服务器代码不是最新的，从本地同步：

```bash
# 在本地执行
rsync -avz --exclude='.venv' --exclude='results/' --exclude='__pycache__' \
    --exclude='.git' --exclude='*.egg-info' \
    /Users/wangzihao/Projects/gym_ocean/residual_rl/evaluate_comprehensive.py \
    user@gpu-server:/path/to/gym_ocean/residual_rl/

# 或同步整个项目（排除大文件）
rsync -avz --exclude='.venv' --exclude='results/' --exclude='__pycache__' \
    --exclude='.git' --exclude='*.egg-info' --exclude='evaluation_plots/' \
    /Users/wangzihao/Projects/gym_ocean/ user@gpu-server:/path/to/gym_ocean/
```

## 3. 运行评估

### 3.1 完整评估（推荐）

```bash
# 3 任务 × 3 方法 × 50 episodes，预估 10-20 分钟
python residual_rl/evaluate_comprehensive.py --episodes 50
```

### 3.2 单任务快速检查

```bash
# 先快速看 PathFollowing（最有希望的任务）
python residual_rl/evaluate_comprehensive.py --task path_following --episodes 20
```

### 3.3 大规模评估（更可靠的统计）

```bash
python residual_rl/evaluate_comprehensive.py --episodes 100
```

## 4. 解读输出

### 4.1 关键指标

**PathFollowing**：
- `Success%` > 0 才算"真正完成了任务"
- `CTE_RMSE`: 越小越好，< 2.0m 算好
- `Progress%`: 100% 表示走完了全程
- 如果 Res-PPO `Success%` 接近 PID 且 `CTE_RMSE` 更小 → 方法有效

**Hover**：
- `Success%`: 需要连续稳定步数达到 hold_duration
- `PE_RMSE`: 越小越好，< 1.0m 算好
- `MaxStable`: 越接近 hold_duration（通常 100）越好

**TrajectoryTracking**：
- `Success%`: 如果全是 0%，检查 max_steps vs trajectory_duration
- `PE_RMSE`: 轨迹跟踪误差

### 4.2 Termination Breakdown

最重要的输出部分。期望看到：
- PathFollowing: `success/reached_goal=XX` 而不是全 `resource/max_steps` 或 `collision/xxx`
- Hover: `success/hold_achieved=XX` 而不是 `deviation/position_exceeded`

## 5. 结果回传

评估完成后，将结果拷贝回本地：

```bash
# 在本地执行
rsync -avz user@gpu-server:/path/to/gym_ocean/results/residual_rl/comprehensive_eval_* \
    /Users/wangzihao/Projects/gym_ocean/results/residual_rl/
```

## 6. 根据结果的下一步决策树

```
评估结果
├── PathFollowing Success% > 50% (PID 和 Res-PPO 都有)
│   ├── Res-PPO CTE_RMSE < PID CTE_RMSE
│   │   └── ✅ 核心结论成立：Res-PPO 确实提升了任务性能
│   │       → 继续：多 seed、moderate/rough 条件
│   └── Res-PPO CTE_RMSE ≈ PID CTE_RMSE
│       └── ⚠️ Res-PPO 只是加快了收敛，没有提升精度
│           → 需要调整：scale、训练步数、reward shaping
├── PathFollowing Success% 全是 0%
│   └── ❌ 没有任何方法完成路径
│       → 排查：intermediate 配置太难？max_steps 太短？
│       → 尝试 beginner 配置重新评估
└── Hover/TT Success% 全是 0%
    └── 检查配置：hold_duration vs max_steps / trajectory_duration vs max_steps
```

## 7. 故障排查

### 7.1 ModuleNotFoundError

```bash
pip install -e ".[training]"
pip install scipy
```

### 7.2 找不到模型文件

```bash
# 确认模型存在
ls results/residual_rl/multi_task_20260302_001622/*/best/best_model.zip

# 如果路径不同，指定 --model-base
python residual_rl/evaluate_comprehensive.py \
    --model-base /actual/path/to/multi_task_dir
```

### 7.3 评估中断

脚本按任务顺序执行，可以单独重跑某个任务：

```bash
python residual_rl/evaluate_comprehensive.py --task hover --episodes 50
```
