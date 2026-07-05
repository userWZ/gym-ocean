# Baselines - DRL 训练工具

`algorithms/baseline/` 提供基于 `gym_ocean` 的基准训练、环境验证和评估入口。

## 目录结构

```text
algorithms/baseline/
├── README.md
├── drl/                    # DRL 训练/评估 (PPO/SAC/TD3/DDPG)
│   ├── train.py
│   ├── evaluate.py
│   ├── run_drl_benchmark.py
│   ├── task_trainability_sweep.py
│   └── configs/
│       ├── ppo.yaml
│       └── sac.yaml
├── classical/              # 经典控制器 baseline (PID/LQR/MPC/SMC)
│   ├── hover/
│   ├── path_following/
│   └── terrain_following/
├── validate_env.py         # 环境验证工具（算法无关）
├── profile_env.py          # 环境性能 profile（算法无关）
├── output/                 # 训练产物（checkpoint/日志/快照）
└── result/                 # 评估结果（图表/轨迹/视频）
```

> DRL 训练代码集中在 `drl/`，与 `classical/` 对称；`output/`、`result/` 仍位于
> `algorithms/baseline/` 下，与 AGENTS.md 的 `algorithms/<method>/output` 约定一致。

训练产物遵循仓库统一约定：
- `algorithms/baseline/output/`: 训练检查点、日志、配置快照
- `algorithms/baseline/result/`: 评估结果、图表、轨迹、视频等

## 环境创建方式

本项目使用 `gym_ocean.make()` 统一工厂函数创建环境：

```python
import gym_ocean

# 从 YAML 配置创建（会自动选择正确的环境类）
env = gym_ocean.make('terrain_following/default')
env = gym_ocean.make('hover/default', render_mode='human')

# 带配置覆盖
env = gym_ocean.make('path_following/default', max_steps=1000)
```

## 快速开始

### 1. 验证环境配置

在训练前，先验证环境配置是否正确：

```bash
# 验证单个环境
python algorithms/baseline/validate_env.py --config terrain_following/default

# 详细分析（运行更多 episode）
python algorithms/baseline/validate_env.py --config terrain_following/default --episodes 10

# 可视化渲染
python algorithms/baseline/validate_env.py --config terrain_following/default --render

# 导出验证报告
python algorithms/baseline/validate_env.py --config terrain_following/default \
    --export-report validation_report.yaml

# 列出所有可用配置
python algorithms/baseline/validate_env.py --list-configs
```

验证工具会检查：
- **环境初始化**：载具位置、姿态、速度是否合理
- **奖励信号**：奖励分布是否适合学习
- **状态空间**：观测值是否有异常（NaN、Inf、越界）
- **任务配置**：路径、障碍物、地形等是否正确

### 2. 训练模型

```bash
# 训练单个场景
python algorithms/baseline/drl/train.py --scenario terrain_following/default

# 训练场景组
python algorithms/baseline/drl/train.py --scenario-group core
python algorithms/baseline/drl/train.py --scenario-group docking
python algorithms/baseline/drl/train.py --scenario-group terrain_following \
    --use-recommended-timesteps

# 使用自定义配置
python algorithms/baseline/drl/train.py --scenario-group core --config algorithms/baseline/drl/configs/ppo.yaml

# 从预训练模型继续
python algorithms/baseline/drl/train.py --scenario docking/benchmarks/sac_terminal_v2 \
    --pretrained algorithms/baseline/output/.../best_model.zip

# 快速测试（少量步数）
python algorithms/baseline/drl/train.py --scenario terrain_following/default \
    --timesteps 10000 --n-envs 2

# 列出所有场景组
python algorithms/baseline/drl/train.py --list-scenarios
```

### 3. 评估模型

```bash
# 评估单个场景
python algorithms/baseline/drl/evaluate.py --model algorithms/baseline/output/.../best_model.zip \
    --scenario terrain_following/default

# 评估场景组
python algorithms/baseline/drl/evaluate.py --model algorithms/baseline/output/.../best_model.zip \
    --scenario-group terrain_following

# 启用可视化
python algorithms/baseline/drl/evaluate.py --model algorithms/baseline/output/.../best_model.zip \
    --render pyvista  # 或 matplotlib

# 保存轨迹图和视频
python algorithms/baseline/drl/evaluate.py --model algorithms/baseline/output/.../best_model.zip \
    --scenario terrain_following/default \
    --save-plots --save-video \
    --run-dir algorithms/baseline/result/<run_id> \
    --media-dir algorithms/baseline/result/<run_id>/evaluations/media
```

## 场景组说明

| 场景组 | 说明 | 场景数 |
|--------|------|--------|
| `core` | 当前保留的核心任务预设；WaypointNav 使用 3-waypoint `trainability/medium` | 9 |
| `docking` | Docking SAC smoke / terminal benchmark 预设 | 3 |
| `terrain_following` | Terrain-following v2 main benchmark 预设 | 3 |

## 推荐训练步数

| 场景 | 推荐步数 | 说明 |
|------|----------|------|
| `terrain_following/default` | 500,000 | 默认地形跟踪任务 |
| `terrain_following/benchmarks/complex_no_obstacles` | 800,000 | 复杂地形无独立障碍 benchmark |
| `terrain_following/benchmarks/stress_rough_clearance` | 1,200,000 | 高扰动 clearance stress benchmark |
| `docking/benchmarks/sac_easy_v1` | 200,000 | Docking SAC easy smoke |
| `docking/benchmarks/sac_terminal_v1` | 150,000 | Docking terminal benchmark v1 |
| `docking/benchmarks/sac_terminal_v2` | 150,000 | Docking terminal benchmark v2 |

## 超参数配置

可以通过 YAML 配置文件自定义超参数：

实验配置的分层、命名、CLI 覆盖记录和 run 级快照规则见
`documents/guides/12_experiment_configuration_standard.md`。

```yaml
# algorithms/baseline/drl/configs/ppo.yaml
algorithm: PPO
total_timesteps: 200000
n_envs: 8

learning_rate: 0.0003
n_steps: 2048
batch_size: 128
n_epochs: 10
gamma: 0.99
gae_lambda: 0.95
clip_range: 0.2
ent_coef: 0.01
vf_coef: 0.5
max_grad_norm: 0.5

policy_kwargs:
  net_arch:
    pi: [256, 256]
    vf: [256, 256]

save_freq: 20000
eval_freq: 5000
n_eval_episodes: 5
```

## 经典控制器

`classical/` 目录包含经典控制器的实现，可作为 DRL 的对比基准：

```bash
# 评估 PID 控制器
python algorithms/baseline/classical/evaluate.py --controller pid \
    --task path_following --config path_following/tests/test_path
```

## 常见问题

### Q: 奖励信号看起来不合理怎么办？

使用验证工具诊断：

```bash
python algorithms/baseline/validate_env.py --config <your_config> --episodes 20 --verbose
```

查看诊断结果和建议。

### Q: 训练不稳定怎么办？

1. 减小学习率：`--config` 中设置 `learning_rate: 1e-4`
2. 增加 batch size
3. 减小 `clip_range`
4. 检查奖励是否需要归一化

### Q: 如何使用 TensorBoard 查看训练曲线？

```bash
tensorboard --logdir algorithms/baseline/output
```

```bash
# 快捷训练
./_run_train.sh

# 查看日志
tail -f /tmp/wpnav_train2.log

# 快捷评估
./_run_eval.sh
```

## 依赖

```bash
pip install stable-baselines3
pip install tensorboard
pip install pyvista  # 可选，用于 3D 可视化
```
