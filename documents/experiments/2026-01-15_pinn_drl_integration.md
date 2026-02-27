---
title: PINN-DRL AUV轨迹跟踪集成方案
date: 2026-01-15
author: AI Assistant
status: 框架完成
---

# PINN-DRL AUV轨迹跟踪集成方案

## 概述

本文档记录基于物理信息神经网络（PINN）与深度强化学习（DRL）的AUV复杂洋流轨迹跟踪研究实施过程。

## 研究目标

利用PINN预测洋流场，结合DRL完成AUV在复杂洋流环境下的轨迹跟踪任务。

**核心创新点**：PINN边飞边学（在线适应），区别于参考论文的静态PINN。

---

## 已完成工作

### 1. PINN基础模块 ✅

创建了完整的PINN模块 `gym_ocean/pinn/`：

| 文件 | 功能 |
|-----|------|
| `models/flow_field_pinn.py` | 3D流场PINN网络（Navier-Stokes约束） |
| `models/losses.py` | PDE损失函数 |
| `data/sampler.py` | 训练采样点生成 |
| `data/preprocessor.py` | 数据预处理 |
| `training/trainer.py` | Adam+L-BFGS训练器 |
| `ocean_predictor.py` | 统一预测接口 |

### 2. PINN-DRL集成框架 ✅

| 文件 | 功能 |
|-----|------|
| `pinn/train_pinn.py` | PINN训练脚本 |
| `pinn/train_rl_comparison.py` | RL对比实验脚本 |
| `gym_ocean/envs/wrappers/pinn_wrapper.py` | PINN观测Wrapper |

### 3. 实验设计 ✅

| 实验组 | 描述 | 状态空间 |
|-------|------|---------|
| `baseline` | 无流场信息 | 原始~20维 |
| `oracle` | 真实流速（上界） | +3维 |
| `pinn_full` | PINN完整特征 | +15维 |

---

## 使用方法

### 步骤1: 训练PINN

```bash
cd /Users/wangzihao/Projects/gym_ocean
conda activate auv-sb3
python pinn/train_pinn.py --preset moderate --n_epochs_adam 3000
```

### 步骤2: 运行对比实验

```bash
# 基线
python pinn/train_rl_comparison.py --mode baseline

# Oracle上界
python pinn/train_rl_comparison.py --mode oracle

# PINN特征
python pinn/train_rl_comparison.py --mode pinn_full \
    --pinn_path pinn/checkpoints/pinn_model.pt
```

### 步骤3: 在线适应（核心创新）

```bash
python pinn/train_rl_comparison.py --mode pinn_full \
    --pinn_path pinn/checkpoints/pinn_model.pt \
    --online_adapt
```

---

## 技术架构

```
┌─────────────────────────────────────────────────────────┐
│                    RL训练/部署                          │
├─────────────────────────────────────────────────────────┤
│  TrajectoryTrackingEnv                                  │
│       ↓                                                 │
│  PINNObservationWrapper                                 │
│       │                                                 │
│       ├── mode="none" → 原始观测                        │
│       ├── mode="oracle" → +真实流速3维                  │
│       ├── mode="pinn_velocity" → +PINN流速3维           │
│       └── mode="pinn_full" → +PINN特征15维              │
│                                                         │
│  在线适应（可选）                                        │
│       └── 每10步用模拟传感器数据微调PINN                 │
└─────────────────────────────────────────────────────────┘
```

---

## Git提交记录

```
分支: pinn

提交1: feat(pinn): 添加PINN洋流预测模块
  - 10个文件, 2008行代码

提交2: feat(pinn): 添加PINN-DRL集成框架
  - 5个文件, 925行代码
```

## 初步实验结果 (2026-01-24)

### PINN训练结果

```
Preset: moderate
最佳损失: 1.5383e-01
MAE: u=0.0263, v=0.0181, w=0.0045
Rel L2: u=21.17%, v=17.86%
```

### RL对比实验 (100K步)

| 模式 | 观测维度 | 评估奖励 | 评估步长 |
|------|---------|---------|---------|
| baseline | 240 | 277 ± 128 | 340 ± 137 |
| **oracle** | 243 (+3) | **503 ± 1** | **500 ± 0** |
| pinn_full | 255 (+15) | 193 ± 127 | 196 ± 128 |

### 关键发现

1. **Oracle性能显著优于baseline**：验证了海流信息对AUV控制的重要性
2. **PINN模式表现不佳**：可能原因：
   - PINN预测误差较大（17-21%相对误差）
   - 15维特征增加了学习难度
   - 训练步数不足（需要更多步数）

### Bug修复

- 修复了 `termination_tracker` 在 `reset()` 时未重置的问题
- 该bug导致第二个episode开始时立即truncated

---

## 下一步

1. [x] 运行PINN训练并验证预测精度
2. [x] 运行三组RL对比实验
3. [x] 分析实验结果，验证PINN特征有效性
4. [ ] **改进PINN精度**：增加训练数据、调整网络结构
5. [ ] **延长RL训练**：500K-1M步以充分收敛
6. [ ] **测试在线适应**：验证核心创新点
7. [ ] **简化PINN特征**：尝试只用PINN预测的3维流速

---

## 参考文档

- [可行性分析](file:///Users/wangzihao/.gemini/antigravity/brain/9e2fcd9f-5085-42cc-a30b-28d5bf0cdf02/PINN_DRL_AUV_Feasibility_Analysis.md)
- [实施方案](file:///Users/wangzihao/.gemini/antigravity/brain/9e2fcd9f-5085-42cc-a30b-28d5bf0cdf02/implementation_plan.md)
- [创新方向文档](file:///Users/wangzihao/Projects/gym_ocean/documents/paper/Innovation_Directions_PINN_RL_AUV.md)

