# 奖励测试配置系统

日期：2025-12-02

## 概述

为了验证奖励函数的合理性，创建了一套简单的测试配置和工具，用于快速测试AUV能否在基础环境下完成路径跟踪任务。

## 创建的文件

### 1. 测试配置文件

**文件**: `gym_ocean/config/path_following/tests/reward_test.yaml`

```yaml
task: path_following

rewards:
  - tracking

reward_weights:
  tracking: 1.0

world:
  path:
    type: curved
    n_waypoints: 5
  ocean:
    preset: calm
  obstacles:
    preset: none
  terrain:
    preset: flat
```

**特点**:
- 5个路径点的曲线路径
- 无洋流、无障碍物、平坦地形
- 只使用tracking奖励
- 用于验证基础奖励是否足够让agent学会路径跟踪

### 2. 增强的训练脚本

**文件**: `baselines/train.py`

**新增功能**:
- 添加 `--config` 参数支持使用配置预设
- 添加 `--list-configs` 列出所有可用配置
- 保持向后兼容，仍可使用 `--task` 参数

**使用方式**:
```bash
# 使用配置预设
python baselines/train.py --config path_following/tests/reward_test --algo ppo

# 查看所有可用配置
python baselines/train.py --list-configs

# 传统方式仍然可用
python baselines/train.py --task path_following --algo ppo
```

### 3. 快速测试脚本

**文件**: `baselines/quick_test.py`

**功能**:
- 快速验证配置是否正确
- 运行随机策略测试reward信号
- 分析reward的统计特性

**使用方式**:
```bash
# 快速测试配置
python baselines/quick_test.py --config path_following/tests/reward_test

# 运行更多episode
python baselines/quick_test.py --config path_following/tests/reward_test --episodes 10

# 带渲染
python baselines/quick_test.py --config path_following/tests/reward_test --render
```

**输出信息**:
- 环境观测空间和动作空间
- 每个episode的reward和长度
- 统计摘要（均值、标准差、范围）
- 奖励信号分析（是否合理）

### 4. 文档

**文件**: `gym_ocean/config/path_following/tests/README.md`

包含：
- 测试配置说明
- 使用方法
- 预期行为
- 添加新测试配置的模板

## 使用流程

### 第一步：快速验证配置

```bash
python baselines/quick_test.py --config path_following/tests/reward_test --episodes 5
```

这将运行5个随机策略的episode，验证：
- 环境能否正常创建
- Reward信号是否合理
- 没有明显的配置错误

### 第二步：短时间训练测试

```bash
python baselines/train.py \
    --config path_following/tests/reward_test \
    --algo ppo \
    --total_timesteps 50000 \
    --n_envs 4
```

快速训练50k步，观察：
- Agent是否开始学习
- Reward是否增长
- 训练过程是否稳定

### 第三步：完整训练

```bash
python baselines/train.py \
    --config path_following/tests/reward_test \
    --algo ppo \
    --total_timesteps 500000 \
    --n_envs 8
```

### 第四步：评估

```bash
python baselines/evaluate.py \
    --model results/path_following_tests_reward_test_ppo_*/best_model.zip \
    --n_episodes 10
```

## 配置修改指南

如果发现奖励不合理，可以快速创建新的测试配置：

```yaml
# gym_ocean/config/path_following/tests/my_test.yaml
task: path_following

rewards:
  - tracking
  - smoothness  # 添加平滑性奖励

reward_weights:
  tracking: 1.0
  smoothness: 0.1  # 调整权重

world:
  path:
    type: curved
    n_waypoints: 5
  ocean:
    preset: calm
  obstacles:
    preset: none
  terrain:
    preset: flat
```

然后运行：
```bash
python baselines/quick_test.py --config path_following/tests/my_test
```

## 与原有系统的兼容性

- **向后兼容**: 原有的 `--task` 参数仍然可用
- **配置系统**: 使用 `gym_ocean.config` 模块的标准API
- **不影响其他功能**: 只是添加了新的使用方式

## 优势

1. **快速迭代**: 修改配置文件比修改代码快得多
2. **易于比较**: 可以创建多个配置进行对比实验
3. **标准化**: 所有配置使用统一的格式
4. **可追溯**: 配置文件保存在版本控制中
5. **易于分享**: 配置文件可以直接分享给其他人

## 建议的测试流程

### 测试reward_test配置

```bash
# 1. 快速验证
python baselines/quick_test.py --config path_following/tests/reward_test

# 2. 短时间训练（约5-10分钟）
python baselines/train.py \
    --config path_following/tests/reward_test \
    --algo ppo \
    --total_timesteps 50000 \
    --n_envs 4

# 3. 观察tensorboard
tensorboard --logdir baselines/results/

# 4. 如果reward合理，进行完整训练
python baselines/train.py \
    --config path_following/tests/reward_test \
    --algo ppo \
    --total_timesteps 500000 \
    --n_envs 8
```

### 预期结果

在 `reward_test` 配置下（只有tracking reward，无干扰）：

- **随机策略** (quick_test): 平均reward应该在 -5 到 5 之间
- **短时间训练** (50k steps): reward应该开始上升
- **完整训练** (500k steps): agent应该能够较好地跟踪曲线路径

如果结果不符合预期，说明基础奖励函数可能需要调整。

## 下一步

根据测试结果：

1. **如果tracking reward足够**: 可以添加其他奖励组件（energy, smoothness等）
2. **如果tracking reward不够**: 需要调整tracking reward的计算方式或权重
3. **如果agent学不会**: 检查观测空间是否包含足够信息
4. **如果训练不稳定**: 可能需要调整超参数或网络结构

## 附录：所有可用配置

运行以下命令查看：
```bash
python baselines/train.py --list-configs
```

或在Python中：
```python
from gym_ocean.config import list_configs
print(list_configs())
```

