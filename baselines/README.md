# Baselines for Gym-Ocean

本目录包含用于验证gym-ocean环境可学习性的baseline实现，包括强化学习算法和传统控制方法。

## 目录结构

```
baselines/
├── README.md              # 本文档
├── train.py               # RL训练脚本
├── evaluate.py            # RL评估脚本
├── configs/
│   ├── ppo.yaml           # PPO超参数配置
│   └── sac.yaml           # SAC超参数配置
├── classical/             # 传统控制��法
│   ├── evaluate.py        # 传统控制器评估脚本
│   ├── path_following/
│   │   ├── pid.py         # LOS + PID 控制器
│   │   └── mpc.py         # MPC 控制器
│   └── hover/
│       ├── pid.py         # 位置/姿态 PID 控制器
│       └── lqr.py         # LQR 控制器
└── results/               # 训练结果（自��生成）
```

## 强化学习 Baselines

### 支持的算法

| 算法 | 类型 | 说明 |
|------|------|------|
| PPO | On-policy | 稳定，推荐作为主baseline |
| SAC | Off-policy | 样本效率高 |

### 训练

```bash
# PathFollowing + PPO (默认50万步)
python3 baselines/train.py --task path_following --algo ppo

# Hover + SAC
python3 baselines/train.py --task hover --algo sac

# 自定义参数
python3 baselines/train.py --task path_following --algo ppo \
    --total_timesteps 1000000 \
    --n_envs 8 \
    --seed 42
```

### 评估

```bash
# 评估训练好的模型
python3 baselines/evaluate.py --model baselines/results/xxx/best_model.zip

# 详细输出
python3 baselines/evaluate.py --model baselines/results/xxx/best_model.zip \
    --n_episodes 50 \
    --verbose
```

### TensorBoard

```bash
tensorboard --logdir baselines/results/xxx/logs
```

### 输出文件

训练完成后，`results/` 目录包含：
- `best_model.zip` - 最佳模型（基于eval reward）
- `final_model.zip` - 最终模型
- `checkpoints/` - 定期保存的checkpoint
- `logs/` - TensorBoard日志
- `config.yaml` - 训练配置记录

## 传统控制 Baselines

### 支持的控制器

| 任务 | 控制器 | 说明 |
|------|--------|------|
| path_following | PID | LOS导引 + 三通道PID（航向/俯仰/速度） |
| path_following | MPC | 模型预测控制，滚动优化 |
| hover | PID | 位置PID + 姿态PID |
| hover | LQR | 线性二次调节器 |

### 评估

```bash
# 列出所有可用控制器
python3 baselines/classical/evaluate.py --list

# PathFollowing任务
python3 baselines/classical/evaluate.py --task path_following --controller pid
python3 baselines/classical/evaluate.py --task path_following --controller mpc

# Hover任务
python3 baselines/classical/evaluate.py --task hover --controller pid
python3 baselines/classical/evaluate.py --task hover --controller lqr

# 详细输出并保存结果
python3 baselines/classical/evaluate.py --task path_following --controller pid \
    --n_episodes 50 \
    --verbose \
    --output results/pid_eval.yaml
```

### 自定义控制器参数

可以通过YAML配置文件覆盖默认参数：

```yaml
# my_pid_config.yaml
Kp_heading: 0.8
Ki_heading: 0.02
Kd_heading: 0.15
```

```bash
python3 baselines/classical/evaluate.py --task path_following --controller pid \
    --config my_pid_config.yaml
```

## 任务支持

| 任务 | RL | PID | MPC | LQR |
|------|:--:|:---:|:---:|:---:|
| path_following | ✓ | ✓ | ✓ | - |
| hover | ✓ | ✓ | - | ✓ |
| trajectory_tracking | ✓ | - | - | - |
| docking | ✓ | - | - | - |

## 扩展指南

### 添加新的RL算法

1. 在 `configs/` 下添加配置文件 `{algo}.yaml`
2. 在 `train.py` 的 `ALGORITHMS` 字典中注册

### 添加新的传统控制器

1. 在 `classical/{task}/` 下创建控制器文件，实现：
   - `reset()` 方法
   - `get_action(env)` 方法
   - `get_default_config()` 类方法
   - `from_config(config)` 类方法

2. 在 `classical/evaluate.py` 的 `CONTROLLERS` 字典中注册

## 已知限制

- 传统控制器参数未针对具体环境调优，成功率较低
- MPC使用简化的运动学模型
- LQR基于线性化模型，在大偏差时性能下降

## 依赖

```bash
# RL baselines
pip install stable-baselines3 tensorboard tqdm rich

# 传统控制（已包含在scipy中）
pip install scipy
```
