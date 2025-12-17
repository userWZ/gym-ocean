# PPO训练和测试指南

---

## 快速开始

### 1. 训练单个测试场景

```bash
# 训练test_path场景
python baselines/train_v2.py --scenario path_following/tests/test_path

# 训练带海流的场景
python baselines/train_v2.py --scenario path_following/tests/test_path_current

# 训练障碍物场景
python baselines/train_v2.py --scenario path_following/tests/test_with_obstacle
```

### 2. 批量训练所有测试场景

```bash
# 训练所有test场景（推荐）
python baselines/train_v2.py --scenario-group tests

# 训练所有curriculum场景
python baselines/train_v2.py --scenario-group curriculum --total_timesteps 500000
```

### 3. 评估训练好的模型

```bash
# 评估单个模型
python baselines/evaluate_scenarios.py \
    --model results/path_following_tests_test_path_ppo_20231202_120000/best_model.zip \
    --scenario-group tests

# 自动查找best_model.zip
python baselines/evaluate_scenarios.py \
    --model-dir results/path_following_tests_test_path_ppo_20231202_120000/ \
    --scenario-group tests \
    --save-results evaluation_results.yaml
```

---

## 可用场景

### Test场景（快速验证）

| 场景 | 说明 | 难度 | 推荐训练步数 |
|------|------|------|-------------|
| `tests/test_path` | 固定路径测试 | ⭐ | 100k |
| `tests/test_path_current` | 固定海流测试 | ⭐⭐ | 150k |
| `tests/test_with_obstacle` | 单障碍物测试 | ⭐⭐ | 150k |
| `tests/horizontal_wall` | 水平障碍墙 | ⭐⭐⭐ | 200k |
| `tests/vertical_wall` | 垂直障碍墙 | ⭐⭐⭐ | 200k |

### Curriculum场景（渐进训练）

| 场景 | 说明 | 难度 | 推荐训练步数 |
|------|------|------|-------------|
| `curriculum/beginner` | 初学者：纯路径跟踪 | ⭐ | 100k |
| `curriculum/intermediate` | 中级：4个障碍物 | ⭐⭐ | 200k |
| `curriculum/proficient` | 熟练：8个障碍物 | ⭐⭐⭐ | 300k |
| `curriculum/advanced` | 高级：12个随机障碍物 | ⭐⭐⭐⭐ | 500k |
| `curriculum/expert` | 专家：障碍物+海流 | ⭐⭐⭐⭐⭐ | 800k |

---

## 参数说明

### train_v2.py

```bash
python baselines/train_v2.py [OPTIONS]

必选参数（二选一）:
  --scenario SCENARIO        单个场景路径
  --scenario-group GROUP     场景组 (tests | curriculum)

可选参数:
  --algo ALGO               算法 (ppo | sac) [默认: ppo]
  --total_timesteps N       训练步数 [默认: 200000]
  --n_envs N               并行环境数 [默认: 4]
  --seed N                 随机种子 [默认: 42]
  --continue-on-error      批量训练时遇错继续
```

### evaluate_scenarios.py

```bash
python baselines/evaluate_scenarios.py [OPTIONS]

必选参数（二选一）:
  --model PATH             模型文件路径 (.zip)
  --model-dir DIR          模型目录（自动查找best_model.zip）

可选参数:
  --scenario SCENARIO      评估单个场景
  --scenario-group GROUP   评估场景组
  --n-episodes N          每个场景的episode数 [默认: 10]
  --seed N                随机种子 [默认: 42]
  --save-results PATH     保存结果到YAML文件
  --render MODE           渲染模式: pyvista (3D) | matplotlib (2D) | none
  --save-plots            保存 2D 轨迹图像
  --save-screenshot       保存 3D 截图（需要 --render pyvista）
  --output-dir DIR        图像保存目录 [默认: evaluation_plots]
```

#### 可视化评估示例

```bash
# 使用 PyVista 3D 可视化评估
python baselines/evaluate_scenarios.py \\
    --model results/.../best_model.zip \\
    --scenario path_following/curriculum/beginner \\
    --render pyvista

# 保存 3D 截图和 2D 轨迹图
python baselines/evaluate_scenarios.py \\
    --model results/.../best_model.zip \\
    --render pyvista \\
    --save-plots \\
    --save-screenshot
```

---

## 使用示例

### 示例1: 快速验证PPO有效性

训练5个test场景，每个20万步（约1-2小时）：

```bash
python baselines/train_v2.py \
    --scenario-group tests \
    --total_timesteps 200000 \
    --n_envs 4
```

然后评估所有模型：

```bash
# 假设训练生成了5个结果目录
for dir in results/path_following_tests_*; do
    echo "评估: $dir"
    python baselines/evaluate_scenarios.py \
        --model-dir "$dir" \
        --scenario-group tests \
        --save-results "${dir}/evaluation.yaml"
done
```

### 示例2: Curriculum Learning

逐步训练从简单到困难：

```bash
# 从beginner开始
python baselines/train_v2.py \
    --scenario path_following/curriculum/beginner \
    --total_timesteps 100000

# 使用beginner的模型继续训练intermediate
python baselines/train_v2.py \
    --scenario path_following/curriculum/intermediate \
    --total_timesteps 200000 \
    --load-model results/path_following_curriculum_beginner_*/best_model.zip

# 继续...
```

### 示例3: 对比不同超参数

```bash
# 训练1: 默认参数
python baselines/train_v2.py \
    --scenario path_following/tests/test_path \
    --total_timesteps 200000

# 训练2: 更多并行环境
python baselines/train_v2.py \
    --scenario path_following/tests/test_path \
    --total_timesteps 200000 \
    --n_envs 8

# 训练3: 不同种子
python baselines/train_v2.py \
    --scenario path_following/tests/test_path \
    --total_timesteps 200000 \
    --seed 123
```

---

## 结果分析

### 训练结果目录结构

```
results/
└── path_following_tests_test_path_ppo_20231202_120000/
    ├── config.yaml              # 训练配置
    ├── best_model.zip           # 最佳模型
    ├── final_model.zip          # 最终模型
    ├── checkpoints/             # 检查点
    │   ├── ppo_checkpoint_50000_steps.zip
    │   └── ppo_checkpoint_100000_steps.zip
    └── logs/                    # Tensorboard日志
        └── PPO_1/
```

### 查看训练曲线

```bash
tensorboard --logdir results/path_following_tests_test_path_ppo_*/logs
```

### 评估结果示例

```yaml
# evaluation.yaml
model: results/.../best_model.zip
algorithm: PPO
n_episodes: 10
results:
  path_following/tests/test_path:
    mean_reward: 125.34
    std_reward: 15.67
    success_rate: 0.9
  path_following/tests/test_path_current:
    mean_reward: 98.45
    std_reward: 23.12
    success_rate: 0.7
summary:
  mean_reward: 111.89
  mean_success_rate: 0.8
```

---

## 预期表现

### Test场景（20万步训练后）

| 场景 | 预期平均奖励 | 预期成功率 |
|------|-------------|-----------|
| test_path | > 100 | > 80% |
| test_path_current | > 80 | > 70% |
| test_with_obstacle | > 90 | > 75% |
| horizontal_wall | > 70 | > 60% |
| vertical_wall | > 70 | > 60% |

### 判断标准

- ✅ **成功**: 成功率 > 80%，平均奖励稳定
- ⚠️ **部分成功**: 成功率 50-80%，需要更多训练或调参
- ❌ **失败**: 成功率 < 50%，需要检查环境或算法配置

---

## 故障排除

### 问题1: 训练不收敛

**症状**: 奖励一直很低，不增长

**解决方案**:
- 增加训练步数 `--total_timesteps 500000`
- 增加并行环境 `--n_envs 8`
- 尝试不同种子 `--seed 123`
- 检查场景是否太难，先训练简单场景

### 问题2: 评估时找不到模型

**症状**: `FileNotFoundError: best_model.zip`

**解决方案**:
```bash
# 检查results目录
ls -la results/

# 使用完整路径
python baselines/evaluate_scenarios.py \
    --model results/具体目录/best_model.zip
```

### 问题3: GPU内存不足

**症状**: `CUDA out of memory`

**解决方案**:
- 减少并行环境 `--n_envs 2`
- 使用CPU训练（自动检测）

---

## 高级用法

### 自定义评估脚本

```python
from stable_baselines3 import PPO
from gym_ocean.config import Config
from gym_ocean import PathFollowingEnv

# 加载模型
model = PPO.load('results/.../best_model.zip')

# 创建环境
config = Config.from_yaml('path_following/tests/test_path')
env = PathFollowingEnv(env_config=config)

# 测试
obs, _ = env.reset()
for _ in range(1000):
    action, _ = model.predict(obs, deterministic=True)
    obs, reward, terminated, truncated, info = env.step(action)
    if terminated or truncated:
        break

print(f"Episode reward: {info.get('episode_reward', 0)}")
```

### 可视化轨迹

```python
import matplotlib.pyplot as plt

# 收集轨迹
positions = []
obs, _ = env.reset()
for _ in range(1000):
    action, _ = model.predict(obs, deterministic=True)
    obs, reward, terminated, truncated, info = env.step(action)
    positions.append(env.vehicle.position.copy())
    if terminated or truncated:
        break

# 绘制
positions = np.array(positions)
plt.plot(positions[:, 0], positions[:, 1])
plt.xlabel('North (m)')
plt.ylabel('East (m)')
plt.title('AUV Trajectory')
plt.axis('equal')
plt.grid(True)
plt.show()
```

---

## 下一步

1. ✅ 运行快速测试验证PPO有效性
2. ✅ 分析训练曲线和评估结果
3. ✅ 如果效果好，开始curriculum learning
4. ✅ 调整超参数优化性能
5. ✅ 在更复杂场景上测试泛化能力

**开始训练吧！** 🚀

