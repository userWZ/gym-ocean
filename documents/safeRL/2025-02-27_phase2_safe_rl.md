---
title: Phase 2 Safe RL 实验记录
version: 1.0.0
created: 2025-02-27
updated: 2025-02-27
author: Wang Zihao
status: draft
---

# Phase 2: Safe RL 实验记录

## 实验概述

基于 Phase 1（PPO 3级课程学习，SR=85%，0碰撞）的结果，开始 Safe RL 实验。

### 实验矩阵

| 编号 | 实验名称 | 算法 | 课程 | 预训练 | 状态 |
|------|---------|------|------|--------|------|
| E4 | Lagrangian PPO (baseline) | LagrangianPPO | 无 | Phase1 L3 | ✅ 完成 |
| E5 | CACRL 课程训练 | LagrangianPPO | 3级CACRL | 无 | 🔄 运行中 |
| E6 | 消融: 无动态约束 | - | - | - | 待定 |
| E7 | 消融: 无课程 | - | - | - | 待定 |
| E8 | 泛化: GEBCO 真实地形 | - | - | - | 待定 |

## E4: Lagrangian PPO (无课程学习)

### 配置
- **场景**: terrain_following/curriculum_v2/level3_hard
- **预训练**: Phase 1 L3 best model
- **算法**: LagrangianPPO, cost_limit=5.0, λ_lr=0.005, λ_init=0.1
- **PPO**: lr=3e-4, n_steps=4096, batch=256, epochs=5, γ=0.995
- **训练步数**: 2,000,000
- **耗时**: ~19 分钟

### 结果
| 指标 | 值 |
|------|-----|
| 最终 λ | 0.0000 |
| 最终 avg_cost | 0.0132 |
| ep_rew_mean (最终) | ~5,250 |
| CSR | ~86% |
| collision_rate | ~0.32 |
| 约束满足 | ✅ (cost << limit) |

### 关键发现
1. **cost_limit=5.0 过于宽松**: 实际 avg_cost=0.013，远低于限制，导致 λ 始终为 0
2. **Lagrangian 机制未激活**: 由于 λ=0，LagrangianPPO 退化为标准 PPO
3. **作为论文基线有价值**: 说明单纯添加 Lagrangian 约束但不调优约束阈值是无效的
4. **建议**: 在 CACRL 中通过渐进收紧 cost_limit 来使 Lagrangian 机制真正发挥作用

## E5: CACRL 双维度课程训练

### 配置
- **课程**: 3阶段 (cacrl_v2_stages.yaml)
  - Stage 1: L1 basic, min_clearance=8m, cost_limit=25.0, 1M 步
  - Stage 2: L2 moderate, min_clearance=6m, cost_limit=10.0, 1.5M 步
  - Stage 3: L3 hard, min_clearance=5m, cost_limit=5.0, 2M 步
- **预训练**: 无 (从零开始)
- **算法**: LagrangianPPO, λ_lr=0.005
- **总训练步数**: 4,500,000
- **预计耗时**: ~40 分钟

### 状态
- Stage 1: 🔄 运行中

## 代码修改记录

### safe_rl/train.py 主要改动
1. 新增 `--algo-config` 参数，支持从 YAML 加载 PPO 超参数
2. 新增 `--stages-config` 参数，支持从 YAML 加载 CACRL 阶段
3. `create_vec_env()` 支持可选的 VecNormalize（默认关闭，与 Phase 1 一致）
4. `train_single_scenario()` 加载预训练模型后重设 PPO 超参数（lr_schedule, clip_range 等）
5. `train_cacrl()` 支持 algo_config 和 stages_config_path
6. 模型保存路径统一加 .zip 后缀

### safe_rl/algorithms/lagrangian_ppo.py 修复
1. `load()`: 修复参数覆盖 bug（setdefault 改为 pop + 手动设置）
2. `save()/load()`: 修复 lagrangian pkl 路径构造（handle 无 .zip 后缀的情况）

### gym_ocean/envs/wrappers/__init__.py 修复
1. omnisafe 导入改为可选（try/except），解决未安装 omnisafe 时的 ImportError
