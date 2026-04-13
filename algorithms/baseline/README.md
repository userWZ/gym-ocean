# Baselines - DRL 训练工具

`algorithms/baseline/` 提供基于 `gym_ocean` 的基准训练、环境验证和评估入口。

## 目录结构

```text
algorithms/baseline/
├── README.md
├── train.py
├── validate_env.py
├── validate_curriculum.py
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
env = gym_ocean.make('path_following/curriculum/beginner')
env = gym_ocean.make('hover/default', render_mode='human')

# 带配置覆盖
env = gym_ocean.make('path_following/default', max_steps=1000)
```

## 快速开始

### 1. 验证环境配置

在训练前，先验证环境配置是否正确：

```bash
# 验证单个环境
python algorithms/baseline/validate_env.py --config path_following/curriculum/beginner

# 详细分析（运行更多 episode）
python algorithms/baseline/validate_env.py --config path_following/curriculum/beginner --episodes 10

# 可视化渲染
python algorithms/baseline/validate_env.py --config path_following/curriculum/beginner --render

# 导出验证报告
python algorithms/baseline/validate_env.py --config path_following/curriculum/beginner \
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

# 训练场景组
python algorithms/baseline/train.py --scenario-group tests
python algorithms/baseline/train.py --scenario-group curriculum

# 课程学习（带模型迁移）
python algorithms/baseline/train.py --scenario-group curriculum \
    --curriculum-transfer --use-recommended-timesteps

# 地形跟踪课程
python algorithms/baseline/train.py --scenario-group terrain_following \
    --curriculum-transfer --use-recommended-timesteps

# 使用自定义配置
python algorithms/baseline/train.py --scenario-group curriculum --config algorithms/baseline/configs/ppo.yaml

# 从预训练模型继续
python algorithms/baseline/train.py --scenario path_following/curriculum/intermediate \
    --pretrained algorithms/baseline/output/.../best_model.zip

# 快速测试（少量步数）
python algorithms/baseline/train.py --scenario path_following/tests/test_path \
    --timesteps 10000 --n-envs 2

# 列出所有场景组
python algorithms/baseline/train.py --list-scenarios
```

### 3. 评估模型

```bash
# 评估单个场景
python algorithms/baseline/evaluate.py --model algorithms/baseline/output/.../best_model.zip \
    --scenario path_following/curriculum/beginner

# 评估场景组
python algorithms/baseline/evaluate.py --model algorithms/baseline/output/.../best_model.zip \
    --scenario-group curriculum

# 启用可视化
python algorithms/baseline/evaluate.py --model algorithms/baseline/output/.../best_model.zip \
    --render pyvista  # 或 matplotlib

# 保存轨迹图和视频
python algorithms/baseline/evaluate.py --model algorithms/baseline/output/.../best_model.zip \
    --save-plots --save-video --output-dir evaluation_output
```

## 场景组说明

| 场景组 | 说明 | 场景数 |
|--------|------|--------|
| `tests` | 基础测试场景 | 5 |
| `curriculum` | 标准课程学习（简单→复杂） | 5 |
| `curriculum_simple` | 简化课程（无移动障碍物） | 4 |
| `terrain_following` | 海底地形跟踪课程 | 5 |

## 推荐训练步数

### 标准课程 (curriculum)

| 级别 | 难度 | 推荐步数 | 说明 |
|------|------|----------|------|
| beginner | ★ | 1,000,000 | 纯路径跟踪 |
| intermediate | ★★ | 2,000,000 | 4 个障碍物 |
| proficient | ★★★ | 3,000,000 | 8 个障碍物 |
| advanced | ★★★★ | 5,000,000 | 12 个随机障碍物 |
| expert | ★★★★★ | 8,000,000 | 障碍物 + 海流 |

### 地形跟踪课程 (terrain_following)

| 阶段 | 推荐步数 | 说明 |
|------|----------|------|
| stage1_basic | 150,000 | 基础平坦地形 |
| stage2_slope | 200,000 | 斜坡地形 |
| stage3_rocky | 250,000 | 岩石地形 |
| stage4_obstacles | 300,000 | 地形 + 障碍物 |
| stage5_full | 400,000 | 完整场景 |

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
# 启动后台训练
./algorithms/baseline/start_training.sh

# 查看日志
tail -f algorithms/baseline/output/train_main_*.log

# 停止训练
./algorithms/baseline/stop_training.sh
```

## 依赖

```bash
pip install stable-baselines3
pip install tensorboard
pip install pyvista  # 可选，用于 3D 可视化
```
