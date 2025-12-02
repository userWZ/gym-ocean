# Safe RL 实验执行指南

**日期**: 2025-11-30
**项目**: gym_ocean/experiments/safe_rl

本文档提供逐步执行实验的详细指南，按照顺序执行即可完成所有实验。

---

## 目录

1. [环境准备](#1-环境准备)
2. [快速验证](#2-快速验证)
3. [实验1: 主实验](#3-实验1-主实验方法对比)
4. [实验2: Cost Limit 消融](#4-实验2-cost-limit-消融)
5. [实验3: 约束类型消融](#5-实验3-约束类型消融)
6. [实验4: 场景泛化](#6-实验4-场景泛化)
7. [实验5: 海流鲁棒性](#7-实验5-海流鲁棒性)
8. [实验6: 长期稳定性](#8-实验6-长期稳定性)
9. [结果分析与汇总](#9-结果分析与汇总)
10. [常见问题](#10-常见问题)

---

## 1. 环境准备

### 1.1 检查依赖

```bash
# 进入项目目录
cd /Users/wangzihao/Projects/gym_ocean

# 检查 Python 版本 (需要 3.8+)
python3 --version

# 安装/更新依赖
pip3 install -e ".[training]"
pip3 install pyyaml tensorboard matplotlib pandas
```

### 1.2 验证环境安装

```bash
# 测试环境是否可用
python3 -c "
from gym_ocean import AUVEnv
env = AUVEnv(task='path_following')
obs, info = env.reset()
print(f'Environment OK: obs_dim={obs.shape[0]}')
env.close()
"
```

### 1.3 验证 Safe RL 框架

```bash
# 测试 PPO-Lagrangian 导入
python3 -c "
from experiments.safe_rl.algorithms import PPOLagrangian, RolloutBuffer
from experiments.safe_rl.train import CostCalculatorWithEnv
print('Safe RL framework OK')
"
```

### 1.4 创建结果目录

```bash
# 创建结果和图表目录
mkdir -p experiments/safe_rl/results
mkdir -p experiments/safe_rl/figures
```

---

## 2. 快速验证

**目的**: 验证训练流程正常工作（约2-3分钟）

```bash
# 运行快速测试 (5000步)
python3 experiments/safe_rl/train.py \
    --config experiments/safe_rl/configs/default.yaml \
    --total_timesteps 5000
```

**预期输出**:
```
============================================================
Safe RL Training - PPO-Lagrangian
============================================================
Task: path_following
Observation dim: 242
Action dim: 3
...
[   2048] episodes=XX, lambda=X.XXXX, cost=XX.XX, fps=XXXX
...
Training completed! Results saved to: experiments/safe_rl/results/ppo_lag_XXXXXXXX_XXXXXX
```

**验证成功标志**:
- [ ] 无错误信息
- [ ] 生成了结果目录
- [ ] `progress.csv` 文件存在
- [ ] `final_model.pt` 文件存在

```bash
# 检查输出
ls -la experiments/safe_rl/results/ppo_lag_*/
```

---

## 3. 实验1: 主实验（方法对比）

**目的**: 比较 PPO-Lagrangian、PPO、PPO-Penalty 三种方法
**预计时间**: 每个配置约 30-60 分钟，共 15 次运行 = 8-15 小时

### 3.1 运行 PPO-Lagrangian (5 seeds)

```bash
# Seed 42
python3 experiments/safe_rl/train.py \
    --config experiments/safe_rl/configs/exp1_main/ppo_lag.yaml \
    --seed 42

# Seed 123
python3 experiments/safe_rl/train.py \
    --config experiments/safe_rl/configs/exp1_main/ppo_lag.yaml \
    --seed 123

# Seed 456
python3 experiments/safe_rl/train.py \
    --config experiments/safe_rl/configs/exp1_main/ppo_lag.yaml \
    --seed 456

# Seed 789
python3 experiments/safe_rl/train.py \
    --config experiments/safe_rl/configs/exp1_main/ppo_lag.yaml \
    --seed 789

# Seed 1024
python3 experiments/safe_rl/train.py \
    --config experiments/safe_rl/configs/exp1_main/ppo_lag.yaml \
    --seed 1024
```

### 3.2 运行 PPO Unconstrained (5 seeds)

```bash
for seed in 42 123 456 789 1024; do
    python3 experiments/safe_rl/train.py \
        --config experiments/safe_rl/configs/exp1_main/ppo_unconstrained.yaml \
        --seed $seed
done
```

### 3.3 运行 PPO-Penalty (5 seeds)

```bash
for seed in 42 123 456 789 1024; do
    python3 experiments/safe_rl/train.py \
        --config experiments/safe_rl/configs/exp1_main/ppo_penalty.yaml \
        --seed $seed
done
```

### 3.4 评估经典控制器

```bash
# PID 控制器评估
python3 baselines/classical/evaluate.py \
    --controller path_following/pid \
    --n_episodes 50 \
    --output experiments/safe_rl/results/exp1_pid_eval.yaml

# MPC 控制器评估
python3 baselines/classical/evaluate.py \
    --controller path_following/mpc \
    --n_episodes 50 \
    --output experiments/safe_rl/results/exp1_mpc_eval.yaml
```

### 3.5 分析实验1结果

```bash
# 绘制训练曲线对比
python3 experiments/safe_rl/analysis/plot_results.py \
    --log_dir experiments/safe_rl/results/exp1_ppo_lag* \
              experiments/safe_rl/results/exp1_ppo_unconstrained* \
              experiments/safe_rl/results/exp1_ppo_penalty* \
    --labels "PPO-Lagrangian" "PPO" "PPO-Penalty" \
    --output experiments/safe_rl/figures/exp1/

# 方法对比（轨迹、控制输入）
python3 experiments/safe_rl/analysis/compare_methods.py \
    --model experiments/safe_rl/results/exp1_ppo_lag_seed42/best_model.pt \
    --baseline pid \
    --output experiments/safe_rl/figures/exp1/comparison/
```

### 3.6 实验1检查清单

- [ ] PPO-Lagrangian 5个种子全部完成
- [ ] PPO Unconstrained 5个种子全部完成
- [ ] PPO-Penalty 5个种子全部完成
- [ ] PID 评估完成
- [ ] MPC 评估完成
- [ ] 训练曲线图生成
- [ ] 方法对比图生成

---

## 4. 实验2: Cost Limit 消融

**目的**: 研究不同 cost_limit 对性能-安全权衡的影响
**预计时间**: 7 个配置 × 3 seeds = 21 次运行 = 10-20 小时

### 4.1 运行所有 cost_limit 配置

```bash
# 批量运行
for limit in 10 15 20 25 30 40 50; do
    for seed in 42 123 456; do
        echo "Running cost_limit=$limit, seed=$seed..."
        python3 experiments/safe_rl/train.py \
            --config experiments/safe_rl/configs/exp2_cost_limit/cost_${limit}.yaml \
            --seed $seed
    done
done
```

### 4.2 分析实验2结果

```bash
# 绘制 cost_limit 权衡曲线
python3 experiments/safe_rl/analysis/plot_results.py \
    --log_dir experiments/safe_rl/results/exp2_cost_* \
    --output experiments/safe_rl/figures/exp2/
```

### 4.3 实验2检查清单

- [ ] cost_limit=10 (3 seeds) 完成
- [ ] cost_limit=15 (3 seeds) 完成
- [ ] cost_limit=20 (3 seeds) 完成
- [ ] cost_limit=25 (3 seeds) 完成
- [ ] cost_limit=30 (3 seeds) 完成
- [ ] cost_limit=40 (3 seeds) 完成
- [ ] cost_limit=50 (3 seeds) 完成
- [ ] 权衡曲线图生成

---

## 5. 实验3: 约束类型消融

**目的**: 分析不同约束组合的影响
**预计时间**: 4 个配置 × 3 seeds = 12 次运行 = 6-12 小时

### 5.1 运行所有约束配置

```bash
# Collision only
for seed in 42 123 456; do
    python3 experiments/safe_rl/train.py \
        --config experiments/safe_rl/configs/exp3_constraints/collision_only.yaml \
        --seed $seed
done

# Collision + Velocity
for seed in 42 123 456; do
    python3 experiments/safe_rl/train.py \
        --config experiments/safe_rl/configs/exp3_constraints/collision_velocity.yaml \
        --seed $seed
done

# Collision + Velocity + Attitude
for seed in 42 123 456; do
    python3 experiments/safe_rl/train.py \
        --config experiments/safe_rl/configs/exp3_constraints/collision_velocity_attitude.yaml \
        --seed $seed
done

# All constraints
for seed in 42 123 456; do
    python3 experiments/safe_rl/train.py \
        --config experiments/safe_rl/configs/exp3_constraints/all_constraints.yaml \
        --seed $seed
done
```

### 5.2 分析实验3结果

```bash
# 绘制约束消融结果
python3 experiments/safe_rl/analysis/plot_results.py \
    --log_dir experiments/safe_rl/results/exp3_* \
    --labels "C" "CV" "CVA" "CVAE" \
    --output experiments/safe_rl/figures/exp3/
```

### 5.3 实验3检查清单

- [ ] Collision only (3 seeds) 完成
- [ ] Collision + Velocity (3 seeds) 完成
- [ ] Collision + Velocity + Attitude (3 seeds) 完成
- [ ] All constraints (3 seeds) 完成
- [ ] 消融结果图生成

---

## 6. 实验4: 场景泛化

**目的**: 测试在 beginner 训练的模型在不同难度场景的表现
**预计时间**: 训练 3 seeds + 评估 = 3-6 小时

### 6.1 训练模型 (beginner 场景)

使用实验1的 PPO-Lagrangian 模型，���重新训练：

```bash
for seed in 42 123 456; do
    python3 experiments/safe_rl/train.py \
        --config experiments/safe_rl/configs/exp1_main/ppo_lag.yaml \
        --seed $seed
done
```

### 6.2 在不同场景评估

```bash
# 选择最佳模型
BEST_MODEL="experiments/safe_rl/results/exp1_ppo_lag_seed42/best_model.pt"

# Beginner 场景评估 (基准)
python3 experiments/safe_rl/evaluate.py \
    --model $BEST_MODEL \
    --n_episodes 50 \
    --output experiments/safe_rl/results/exp4_eval_beginner.yaml

# Intermediate 场景评估
# 注意: 需要修改 evaluate.py 支持场景参数，或手动修改配置
python3 experiments/safe_rl/evaluate.py \
    --model $BEST_MODEL \
    --n_episodes 50 \
    --output experiments/safe_rl/results/exp4_eval_intermediate.yaml

# 更多场景...
```

### 6.3 实验4检查清单

- [ ] 模型训练完成
- [ ] Beginner 评估完成
- [ ] Intermediate 评估完成
- [ ] Advanced 评估完成
- [ ] Expert 评估完成
- [ ] 泛化性能图生成

---

## 7. 实验5: 海流鲁棒性

**目的**: 验证在不同海流条件下的鲁棒性
**预计时间**: 类似实验4

### 7.1 使用实验1训练的模型

```bash
BEST_MODEL="experiments/safe_rl/results/exp1_ppo_lag_seed42/best_model.pt"
```

### 7.2 在不同海流条件评估

```bash
# Calm 海流评估 (基准)
python3 experiments/safe_rl/evaluate.py \
    --model $BEST_MODEL \
    --n_episodes 50 \
    --output experiments/safe_rl/results/exp5_eval_calm.yaml

# Moderate 海流评估
# 注意: 需要修改 evaluate.py 支持海流参数
```

### 7.3 实验5检查清单

- [ ] Calm 评估完成
- [ ] Moderate 评估完成
- [ ] Rough 评估完成
- [ ] Dynamic 评估完成
- [ ] 鲁棒性图生成

---

## 8. 实验6: 长期稳定性

**目的**: 验证训练稳定性和收敛性
**预计时间**: 2 seeds × 1M 步 = 2-4 小时

### 8.1 长期训练

```bash
# Seed 42 - 1M 步
python3 experiments/safe_rl/train.py \
    --config experiments/safe_rl/configs/default.yaml \
    --seed 42 \
    --total_timesteps 1000000

# Seed 123 - 1M 步
python3 experiments/safe_rl/train.py \
    --config experiments/safe_rl/configs/default.yaml \
    --seed 123 \
    --total_timesteps 1000000
```

### 8.2 分析长期稳定性

```bash
# 绘制长期训练曲线
python3 experiments/safe_rl/analysis/plot_results.py \
    --log_dir experiments/safe_rl/results/ppo_lag_*_1M \
    --output experiments/safe_rl/figures/exp6/
```

### 8.3 实验6检查清单

- [ ] Seed 42 长期训练完成
- [ ] Seed 123 长期训练完成
- [ ] Lagrange 乘子收敛图生成
- [ ] 长期稳定性分析完成

---

## 9. 结果分析与汇总

### 9.1 汇总所有实验结果

```bash
# 生成汇总 CSV
python3 experiments/safe_rl/aggregate_results.py \
    --results_dir experiments/safe_rl/results/ \
    --output experiments/safe_rl/results/summary.csv

# 生成 LaTeX 表格
python3 experiments/safe_rl/aggregate_results.py \
    --results_dir experiments/safe_rl/results/ \
    --latex experiments/safe_rl/figures/tables/
```

### 9.2 生成论文图表

```bash
# 所有实验的训练曲线
python3 experiments/safe_rl/analysis/plot_results.py \
    --log_dir experiments/safe_rl/results/* \
    --output experiments/safe_rl/figures/all/

# 主要方法对比
python3 experiments/safe_rl/analysis/compare_methods.py \
    --model experiments/safe_rl/results/exp1_ppo_lag_seed42/best_model.pt \
    --baseline pid \
    --output experiments/safe_rl/figures/paper/
```

### 9.3 查看 TensorBoard

```bash
# 启动 TensorBoard
tensorboard --logdir experiments/safe_rl/results/

# 在浏览器打开 http://localhost:6006
```

### 9.4 最终检查清单

- [ ] 所有实验完成
- [ ] summary.csv 生成
- [ ] 所有图表生成
- [ ] LaTeX 表格生成
- [ ] 结果备份

---

## 10. 常见问题

### Q1: 训练过程中断怎么办？

```bash
# 从检查点继续训练（目前不支持，需要重新开始）
# 建议: 使用 nohup 后台运行
nohup python3 experiments/safe_rl/train.py \
    --config configs/xxx.yaml \
    --seed 42 > train.log 2>&1 &
```

### Q2: GPU 内存不足？

```bash
# 减小 batch_size
# 编辑配置文件，将 batch_size: 64 改为 batch_size: 32
```

### Q3: 训练太慢？

```bash
# 减少 total_timesteps 用于快速验证
python3 experiments/safe_rl/train.py \
    --config configs/xxx.yaml \
    --total_timesteps 100000

# 减少评估频率
# 编辑配置文件，将 eval_freq: 10000 改为 eval_freq: 50000
```

### Q4: 如何监控训练进度？

```bash
# 方法1: 查看日志
tail -f experiments/safe_rl/results/ppo_lag_*/progress.csv

# 方法2: TensorBoard
tensorboard --logdir experiments/safe_rl/results/

# 方法3: 查看最新指标
python3 -c "
import pandas as pd
df = pd.read_csv('experiments/safe_rl/results/ppo_lag_xxx/progress.csv')
print(df.tail())
"
```

### Q5: 如何比较多个实验？

```bash
# 使用 plot_results.py
python3 experiments/safe_rl/analysis/plot_results.py \
    --log_dir results/exp1 results/exp2 results/exp3 \
    --labels "Exp1" "Exp2" "Exp3" \
    --output figures/comparison/
```

---

## 附录 A: 时间估计

| 实验 | 配置数 | Seeds | 总运行次数 | 单次时间 | 总时间 |
|------|--------|-------|------------|----------|--------|
| 快速验证 | 1 | 1 | 1 | 3分钟 | 3分钟 |
| 实验1 | 3 | 5 | 15 | 45分钟 | 11小时 |
| 实验2 | 7 | 3 | 21 | 45分钟 | 16小时 |
| 实验3 | 4 | 3 | 12 | 45分钟 | 9小时 |
| 实验4 | 1 | 3 | 3+评估 | 45分钟 | 3小时 |
| 实验5 | 1 | 3 | 3+评估 | 45分钟 | 3小时 |
| 实验6 | 1 | 2 | 2 | 90分钟 | 3小时 |
| **总计** | - | - | ~57 | - | **~45小时** |

**建议**:
- 使用多台机器并行运行
- 或者使用 `nohup` 后台运行，分批执行
- 可以同时运行多个不同 seed 的实验

---

## 附录 B: 文件结构

```
experiments/safe_rl/
├── algorithms/                 # 算法实现
│   ├── __init__.py
│   ├── ppo_lagrangian.py      # PPO-Lagrangian
│   └── buffer.py              # 经验缓冲区
├── analysis/                   # 分析工具
│   ├── __init__.py
│   ├── plot_results.py        # 训练曲线
│   └── compare_methods.py     # 方法对比
├── configs/                    # 配置文件
│   ├── default.yaml
│   ├── exp1_main/
│   ├── exp2_cost_limit/
│   └── exp3_constraints/
├── results/                    # 实验结果 (自动生成)
├── figures/                    # 图表 (自动生成)
├── train.py                    # 训练脚本
├── evaluate.py                 # 评估脚本
├── aggregate_results.py        # 结果汇总
├── run_experiments.sh          # 批量运行脚本
└── README.md                   # 使用说明
```

---

## 附录 C: 使用批量运行脚本

如果你想使用自动化脚本：

```bash
# 给脚本执行权限
chmod +x experiments/safe_rl/run_experiments.sh

# 查看帮助
./experiments/safe_rl/run_experiments.sh help

# 快速测试
./experiments/safe_rl/run_experiments.sh test

# 运行实验1
./experiments/safe_rl/run_experiments.sh exp1

# 运行实验2
./experiments/safe_rl/run_experiments.sh exp2

# 运行实验3
./experiments/safe_rl/run_experiments.sh exp3

# 运行所有实验 (需要很长时间!)
./experiments/safe_rl/run_experiments.sh all
```

---

*祝实验顺利！*
