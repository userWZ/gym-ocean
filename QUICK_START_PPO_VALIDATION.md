# PPO有效性验证 - 快速开始

---

## 🎯 目标

验证PPO算法在gym_ocean环境中的有效性，通过5个测试场景的训练和评估。

---

## 🚀 一键开始

### 方式1: 使用快速测试脚本（推荐）

```bash
# 训练所有test场景（约1.5-2.5小时）
./baselines/quick_test.sh
```

这将自动：
1. ✅ 训练5个test场景（每个20万步）
2. ✅ 评估所有训练好的模型
3. ✅ 生成评估报告

### 方式2: 手动训练和评估

```bash
# 步骤1: 训练所有test场景
python baselines/train_v2.py \
    --scenario-group tests \
    --total_timesteps 200000 \
    --n_envs 4

# 步骤2: 评估（在训练完成后）
for dir in results/path_following_tests_*ppo*/; do
    python baselines/evaluate_scenarios.py \
        --model-dir "$dir" \
        --scenario-group tests \
        --save-results "$dir/evaluation.yaml"
done
```

---

## 📊 测试场景

| 场景 | 说明 | 难度 | 预期成功率 |
|------|------|------|-----------|
| **test_path** | 固定路径，无干扰 | ⭐ | > 80% |
| **test_path_current** | 固定海流影响 | ⭐⭐ | > 70% |
| **test_with_obstacle** | 单个障碍物 | ⭐⭐ | > 75% |
| **horizontal_wall** | 水平障碍墙 | ⭐⭐⭐ | > 60% |
| **vertical_wall** | 垂直障碍墙 | ⭐⭐⭐ | > 60% |

---

## ✅ 成功标准

PPO被认为**有效**，如果满足以下条件之一：

### 方案A: 整体表现（推荐）
- ✅ **至少3/5场景**成功率 > 70%
- ✅ **平均成功率** > 65%
- ✅ **test_path场景**成功率 > 80%（最简单场景必须成功）

### 方案B: 最佳表现
- ✅ **至少1个场景**成功率 > 85%
- ✅ **test_path + test_path_current**两个场景平均成功率 > 75%

### 方案C: 学习能力
- ✅ Tensorboard曲线显示**明确的上升趋势**
- ✅ **最终100个episode**的平均奖励 > **前100个episode**的2倍

---

## 📈 查看结果

### 1. 训练过程（实时）

```bash
# 启动Tensorboard
tensorboard --logdir results/

# 在浏览器打开 http://localhost:6006
# 查看:
#  - rollout/ep_rew_mean (episode平均奖励)
#  - rollout/ep_len_mean (episode平均长度)
#  - train/loss (训练loss)
```

### 2. 评估报告

```bash
# 查看单个场景的评估
cat results/path_following_tests_test_path_ppo_*/evaluation.yaml

# 快速查看所有成功率
grep "success_rate" results/*/evaluation.yaml
```

评估报告示例：
```yaml
results:
  path_following/tests/test_path:
    mean_reward: 125.34
    success_rate: 0.9  # 90% 成功率
  path_following/tests/test_path_current:
    mean_reward: 98.45
    success_rate: 0.7  # 70% 成功率
```

---

## 🔧 如果结果不理想

### 情况1: 成功率 < 50% (大部分场景失败)

**可能原因**:
- 训练步数不够
- 环境/奖励函数有问题
- 超参数不合适

**解决方案**:
```bash
# 增加训练步数到50万
python baselines/train_v2.py \
    --scenario path_following/tests/test_path \
    --total_timesteps 500000 \
    --n_envs 8
```

### 情况2: 成功率 50-70% (接近但未达标)

**可能原因**:
- 需要更多训练
- 环境随机性较大

**解决方案**:
```bash
# 1. 继续训练更长时间
python baselines/train_v2.py \
    --scenario-group tests \
    --total_timesteps 300000

# 2. 增加评估episode数以获得更稳定的统计
python baselines/evaluate_scenarios.py \
    --model-dir results/path_following_tests_*/ \
    --scenario-group tests \
    --n-episodes 20  # 从10增加到20
```

### 情况3: 训练曲线不收敛

**检查清单**:
1. ✅ 确认环境能正常运行（见下方测试命令）
2. ✅ 检查奖励是否有合理的范围（不是NaN或inf）
3. ✅ 尝试不同的random seed
4. ✅ 减小learning rate或调整其他超参数

---

## 🧪 环境健康检查

在开始训练前，确保环境正常：

```bash
# 测试场景加载
python -c "
from gym_ocean.config import create_env_from_config

env = create_env_from_config('path_following/tests/test_path')
obs, info = env.reset()
print(f'Observation shape: {obs.shape}')
print(f'Action space: {env.action_space}')

# 运行几步
for i in range(10):
    action = env.action_space.sample()
    obs, reward, terminated, truncated, info = env.step(action)
    print(f'Step {i}: reward={reward:.2f}')
    if terminated or truncated:
        break

env.close()
print('✅ 环境正常！')
"
```

---

## 📁 结果文件说明

训练后会生成以下文件：

```
results/
└── path_following_tests_test_path_ppo_20231202_120000/
    ├── config.yaml                 # 训练配置
    ├── best_model.zip              # 🌟 最佳模型（用于评估）
    ├── final_model.zip             # 最终模型（训练结束时）
    ├── evaluation.yaml             # 📊 评估结果
    ├── checkpoints/                # 中间检查点
    │   ├── ppo_checkpoint_50000_steps.zip
    │   ├── ppo_checkpoint_100000_steps.zip
    │   └── ppo_checkpoint_150000_steps.zip
    └── logs/                       # Tensorboard日志
        └── PPO_1/
```

---

## 🎓 进阶：Curriculum Learning

如果基础测试成功，可以尝试渐进式训练：

```bash
# 从简单到困难逐步训练
python baselines/train_v2.py --scenario-group curriculum

# 这将训练:
# 1. beginner (无障碍)
# 2. intermediate (4个障碍物)
# 3. proficient (8个障碍物)
# 4. advanced (12个障碍物+海流)
# 5. expert (复杂环境)
```

---

## 💡 关键提示

### 训练时间估算

| 配置 | 单场景时间 | 5个场景总时间 |
|------|-----------|-------------|
| `--n_envs 2` | 40-50分钟 | 3-4小时 |
| `--n_envs 4` (默认) | 20-30分钟 | 1.5-2.5小时 |
| `--n_envs 8` | 15-20分钟 | 1-1.5小时 |

**推荐配置**: `--n_envs 4`（平衡速度和稳定性）

### 资源要求

- **CPU**: 至少4核（推荐8核+）
- **内存**: 8GB+
- **磁盘**: 每个训练约200MB

### 并行技巧

```bash
# 如果有多核CPU，可以并行训练不同场景（在不同terminal中）
terminal1: python baselines/train_v2.py --scenario path_following/tests/test_path
terminal2: python baselines/train_v2.py --scenario path_following/tests/test_path_current
terminal3: python baselines/train_v2.py --scenario path_following/tests/test_with_obstacle
```

---

## 📚 详细文档

- **完整训练指南**: `baselines/README_TRAINING.md`
- **场景配置说明**: `gym_ocean/config/path_following/tests/README.md`
- **更新日志**: `documents/changelog/2025-12-02_training_system_upgrade.md`

---

## 🆘 常见问题

### Q: 训练很慢怎么办？
A: 增加 `--n_envs` 参数，例如 `--n_envs 8`

### Q: 如何暂停和恢复训练？
A: 使用 `Ctrl+C` 暂停，模型会保存为 `final_model.zip`。目前不支持直接恢复，但可以从checkpoint加载。

### Q: 成功率怎么定义的？
A: 基于environment的task status，通常是到达目标点且无碰撞。

### Q: 为什么best_model比final_model好？
A: `best_model`是评估期间表现最好的模型，`final_model`是训练结束时的模型（可能过拟合）。

---

## ✨ 预期结果示例

**成功的训练应该看到**:

```
评估总结
======================================================================

整体表现:
  平均奖励: 105.67 ± 23.45
  平均成功率: 75.5%  ✅

各场景排名:
  1. ✅ test_path                  125.34 (90%)  <- 优秀
  2. ✅ test_path_current           98.45 (75%)  <- 良好
  3. ✅ test_with_obstacle          92.12 (72%)  <- 良好
  4. ⚠️ horizontal_wall             78.23 (58%)  <- 可接受
  5. ⚠️ vertical_wall               74.22 (52%)  <- 可接受

🎉 PPO在gym_ocean环境中是有效的！
```

---

## 🏁 开始验证

```bash
# 一键启动
./baselines/quick_test.sh

# 或者手动训练
python baselines/train_v2.py --scenario-group tests
```

**祝你训练顺利！** 🚀

如有问题，请查看详细文档或在issue中提问。

