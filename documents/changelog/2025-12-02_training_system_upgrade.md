---
title: 训练系统升级 - 场景配置支持
version: 1.0.0
created: 2025-12-02
updated: 2026-07-04
author: Codex AI
status: deprecated
---

# 训练系统升级 - 场景配置支持

生成时间：2025-12-02

---

## 概述

升级了训练脚本，现在支持使用场景配置文件进行训练和评估，方便批量验证PPO在不同场景上的有效性。

---

## 主要改进

### 1. 场景配置支持 ✅

**之前**:
```python
# train_v2.py 使用硬编码的环境参数
env = AUVEnvV2(reward_heading_error=-1.0, ...)
```

**现在**:
```python
# 使用场景配置文件
env = create_env_from_config('path_following/tests/test_path')
```

### 2. 批量训练功能 ✅

**单个场景**:
```bash
python baselines/train_v2.py --scenario path_following/tests/test_path
```

**场景组**:
```bash
# 训练所有test场景
python baselines/train_v2.py --scenario-group tests

# 训练curriculum场景
python baselines/train_v2.py --scenario-group curriculum
```

### 3. 评估脚本 ✅

新增 `evaluate_scenarios.py`：
- 加载训练好的模型
- 在多个场景上评估
- 计算成功率和平均奖励
- 生成评估报告（YAML格式）

```bash
python algorithms/baseline/drl/evaluate.py \
    --model-dir algorithms/baseline/output/<output_run_dir> \
    --scenario-group core \
    --run-dir algorithms/baseline/result/<run_id>
```

---

## 新增文件

### 1. `baselines/train_v2.py` (修改)

**主要修改**:
- ✅ 移除硬编码的环境参数
- ✅ 使用 `create_env_from_config(scenario)` 创建环境
- ✅ 添加 `--scenario` 和 `--scenario-group` 参数
- ✅ 支持批量训练多个场景
- ✅ 添加 `--continue-on-error` 选项

**新的参数**:
```
--scenario SCENARIO              单个场景路径
--scenario-group {tests,curriculum}  场景组
--continue-on-error             批量训练时遇错继续
```

### 2. `baselines/evaluate_scenarios.py` (新增)

**功能**:
- ✅ 加载PPO/SAC模型
- ✅ 在指定场景上评估
- ✅ 计算统计指标（平均奖励、成功率等）
- ✅ 生成YAML格式的评估报告
- ✅ 打印排名和总结

**输出示例**:
```
评估总结
======================================================================

整体表现:
  平均奖励: 105.67 ± 23.45
  平均成功率: 75.5%

各场景排名（按平均奖励）:
  1. ✅ path_following/tests/test_path              125.34 (90%)
  2. ✅ path_following/tests/test_path_current       98.45 (70%)
  3. ⚠️ path_following/tests/test_with_obstacle      92.12 (65%)
  4. ⚠️ path_following/tests/horizontal_wall         78.23 (55%)
  5. ❌ path_following/tests/vertical_wall           74.22 (45%)
```

### 3. `baselines/quick_test.sh` (新增)

**功能**:
- ✅ 一键运行所有test场景训练
- ✅ 自动评估所有训练结果
- ✅ 生成完整的评估报告

**使用**:
```bash
# 运行快速测试（约1.5-2.5小时）
./baselines/quick_test.sh
```

### 4. `baselines/README_TRAINING.md` (新增)

完整的训练和评估指南，包含：
- ✅ 快速开始教程
- ✅ 所有场景说明和难度评级
- ✅ 参数详细说明
- ✅ 使用示例
- ✅ 结果分析方法
- ✅ 预期表现指标
- ✅ 故障排除
- ✅ 高级用法

---

## 场景组定义

### Tests场景组（快速验证）

```python
SCENARIO_GROUPS['tests'] = [
    'path_following/tests/test_path',           # ⭐ 固定路径
    'path_following/tests/test_path_current',   # ⭐⭐ 固定海流
    'path_following/tests/test_with_obstacle',  # ⭐⭐ 单障碍物
    'path_following/tests/horizontal_wall',     # ⭐⭐⭐ 水平障碍墙
    'path_following/tests/vertical_wall',       # ⭐⭐⭐ 垂直障碍墙
]
```

### Curriculum场景组（渐进训练）

```python
SCENARIO_GROUPS['curriculum'] = [
    'path_following/curriculum/beginner',       # ⭐ 无障碍
    'path_following/curriculum/intermediate',   # ⭐⭐ 4个障碍物
    'path_following/curriculum/proficient',     # ⭐⭐⭐ 8个障碍物
    'path_following/curriculum/advanced',       # ⭐⭐⭐⭐ 12个障碍物
    'path_following/curriculum/expert',         # ⭐⭐⭐⭐⭐ 障碍物+海流
]
```

---

## 使用示例

### 示例1: 快速验证PPO

```bash
# 方式1: 使用快速测试脚本（推荐）
./baselines/quick_test.sh

# 方式2: 手动训练
python baselines/train_v2.py \
    --scenario-group tests \
    --total_timesteps 200000 \
    --n_envs 4
```

### 示例2: 训练单个场景

```bash
# 训练test_path场景
python baselines/train_v2.py \
    --scenario path_following/tests/test_path \
    --total_timesteps 200000

# 评估
python baselines/evaluate_scenarios.py \
    --model-dir results/path_following_tests_test_path_ppo_*/ \
    --scenario path_following/tests/test_path \
    --n-episodes 20
```

### 示例3: Curriculum Learning

```bash
# 按难度递增训练
for scenario in beginner intermediate proficient advanced expert; do
    python baselines/train_v2.py \
        --scenario path_following/curriculum/$scenario \
        --total_timesteps 300000
done

# 评估所有curriculum场景
python algorithms/baseline/drl/evaluate.py \
    --model-dir algorithms/baseline/output/<output_run_dir> \
    --scenario terrain_following/default \
    --run-dir algorithms/baseline/result/<run_id>
```

---

## 训练配置

### 默认参数（针对test场景优化）

```python
algo_kwargs = {
    'learning_rate': 3e-4,
    'n_steps': 2048,
    'batch_size': 64,
    'n_epochs': 10,
    'gamma': 0.99,
    'gae_lambda': 0.95,
    'clip_range': 0.2,
    'ent_coef': 0.0,
    'vf_coef': 0.5,
    'max_grad_norm': 0.5,
    'policy_kwargs': {
        'net_arch': {'pi': [256, 256], 'vf': [256, 256]}
    },
}
```

### 推荐训练步数

| 场景类型 | 推荐步数 | 并行环境 | 预计时间 |
|---------|---------|---------|---------|
| Test | 200k | 4 | 20-30分钟 |
| Curriculum (beginner-proficient) | 300k | 4 | 30-45分钟 |
| Curriculum (advanced-expert) | 500k-800k | 8 | 1-2小时 |

---

## 评估指标

### 输出指标

1. **mean_reward**: 平均episode奖励
2. **std_reward**: 奖励标准差
3. **min_reward / max_reward**: 奖励范围
4. **mean_length**: 平均episode长度
5. **success_rate**: 成功率（基于task status）

### 判断标准

| 指标 | ✅ 优秀 | ⚠️ 可接受 | ❌ 需改进 |
|-----|--------|----------|---------|
| 成功率 | > 80% | 50-80% | < 50% |
| 平均奖励（test） | > 100 | 50-100 | < 50 |
| 奖励标准差 | < 20 | 20-40 | > 40 |

---

## 结果目录结构

```
baselines/results/
├── path_following_tests_test_path_ppo_20231202_120000/
│   ├── config.yaml                 # 训练配置
│   ├── best_model.zip              # 最佳模型（按eval reward）
│   ├── final_model.zip             # 最终模型
│   ├── evaluation.yaml             # 评估结果（如果运行了评估）
│   ├── checkpoints/                # 训练检查点
│   │   ├── ppo_checkpoint_50000_steps.zip
│   │   ├── ppo_checkpoint_100000_steps.zip
│   │   └── ppo_checkpoint_150000_steps.zip
│   └── logs/                       # Tensorboard日志
│       └── PPO_1/
│           └── events.out.tfevents.*
└── ...
```

---

## 工作流程

### 完整的训练-评估流程

```bash
# 1. 训练
python baselines/train_v2.py \
    --scenario-group tests \
    --total_timesteps 200000

# 2. 查看训练曲线
tensorboard --logdir results/

# 3. 评估
for dir in results/path_following_tests_*ppo*; do
    run_id="$(basename "$dir")"
    python algorithms/baseline/drl/evaluate.py \
        --model-dir "algorithms/baseline/output/$run_id" \
        --scenario-group core \
        --run-dir "algorithms/baseline/result/$run_id"
done

# 4. 分析结果
cat results/*/evaluation.yaml
```

---

## 验证PPO有效性的建议

### 方案1: 快速验证（推荐）

1. ✅ 运行 `quick_test.sh`（约2小时）
2. ✅ 查看evaluation.yaml中的success_rate
3. ✅ 如果至少3/5场景成功率>70%，则PPO有效

### 方案2: 渐进验证

1. ✅ 先训练 `beginner`（最简单）
2. ✅ 如果成功率>80%，继续 `intermediate`
3. ✅ 逐步增加难度，记录性能曲线

### 方案3: 对比验证

1. ✅ 训练同一场景，不同种子（3-5次）
2. ✅ 计算平均成功率和置信区间
3. ✅ 与随机策略对比（baseline）

---

## 故障排除

### 问题1: `ImportError: cannot import name 'create_env_from_config'`

**解决**:
```python
# 确保gym_ocean/__init__.py中有:
from .config import create_env_from_config
```

### 问题2: 训练卡住不动

**可能原因**:
- 环境创建失败
- 场景配置错误

**调试**:
```python
# 单独测试环境创建
from gym_ocean.config import create_env_from_config
env = create_env_from_config('path_following/tests/test_path')
obs, _ = env.reset()
print(f"Observation shape: {obs.shape}")
```

### 问题3: 评估时模型表现差

**检查清单**:
- ✅ 确认使用 `best_model.zip` 而非 `final_model.zip`
- ✅ 确认评估时 `deterministic=True`
- ✅ 检查是否需要更多训练步数
- ✅ 尝试不同的random seed

---

## 下一步

1. ✅ 运行 `quick_test.sh` 验证PPO基本有效性
2. ✅ 分析Tensorboard曲线，了解学习过程
3. ✅ 根据评估结果调整训练步数或超参数
4. ✅ 尝试curriculum learning提升复杂场景表现
5. ✅ 在实际任务中部署最佳模型

---

## 总结

### ✅ 新增功能

- ✅ 场景配置系统集成
- ✅ 批量训练功能
- ✅ 自动评估脚本
- ✅ 完整的训练工作流

### 🎯 核心优势

- **灵活**: 轻松切换和组合场景
- **高效**: 批量训练和评估
- **可追踪**: 完整的配置和结果记录
- **易用**: 一键脚本和详细文档

### 📊 验证PPO有效性

现在你可以：
1. 快速训练多个test场景
2. 系统评估模型表现
3. 量化分析成功率和奖励
4. 对比不同场景和超参数

**开始验证吧！** 🚀
