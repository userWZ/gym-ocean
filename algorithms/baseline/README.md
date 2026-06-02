# Baselines - DRL 训练工具

`algorithms/baseline/` 提供基于 `gym_ocean` 的基准训练、环境验证和评估入口。

## 目录结构

```text
algorithms/baseline/
├── README.md
├── train.py
├── validate_env.py
├── evaluate.py
├── profile_env.py
├── configs/
│   ├── ppo.yaml
│   └── sac.yaml
└── classical/
    ├── hover/
    ├── path_following/
    └── terrain_following/
```

训练产物遵循仓库统一约定：
- `algorithms/baseline/output/`: 训练检查点、日志、配置快照
- `algorithms/baseline/result/`: 评估结果、图表、轨迹、视频等

## 环境创建方式

本项目使用 `gym_ocean.make()` 统一工厂函数创建环境：

```python
import gym_ocean

# 从 YAML 配置创建（会自动选择正确的环境类）
env = gym_ocean.make('path_following/default')
env = gym_ocean.make('hover/default', render_mode='human')

# 带配置覆盖
env = gym_ocean.make('path_following/default', max_steps=1000)
```

## 快速开始

### 1. 验证环境配置

在训练前，先验证环境配置是否正确：

```bash
# 验证单个环境
python algorithms/baseline/validate_env.py --config path_following/default

# 详细分析（运行更多 episode）
python algorithms/baseline/validate_env.py --config path_following/default --episodes 10

# 可视化渲染
python algorithms/baseline/validate_env.py --config path_following/default --render

# 导出验证报告
python algorithms/baseline/validate_env.py --config path_following/default \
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
python algorithms/baseline/train.py --scenario path_following/tests/test_path

# 使用自定义超参数
python algorithms/baseline/train.py --scenario path_following/default \
    --config algorithms/baseline/configs/ppo.yaml

# 从预训练模型继续（fine-tune 学习率）
python algorithms/baseline/train.py --scenario path_following/default \
    --pretrained algorithms/baseline/output/.../best_model.zip \
    --transfer-lr 1e-4

# 快速测试（少量步数）
python algorithms/baseline/train.py --scenario path_following/tests/test_path \
    --timesteps 10000 --n-envs 2
```

需要在多场景上批量训练时，请直接在外层 shell 脚本里循环 `--scenario`；`train.py` 本身只处理单一场景。

### 3. 评估模型

```bash
# 评估单个场景
python algorithms/baseline/evaluate.py --model algorithms/baseline/output/.../best_model.zip \
    --scenario path_following/default

# 启用可视化
python algorithms/baseline/evaluate.py --model algorithms/baseline/output/.../best_model.zip \
    --scenario path_following/default --render pyvista  # 或 matplotlib

# 保存轨迹图和视频
python algorithms/baseline/evaluate.py --model algorithms/baseline/output/.../best_model.zip \
    --scenario path_following/default --save-plots --save-video --output-dir evaluation_output
```

## 超参数配置

可以通过 YAML 配置文件自定义超参数：

```yaml
# algorithms/baseline/configs/ppo.yaml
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
