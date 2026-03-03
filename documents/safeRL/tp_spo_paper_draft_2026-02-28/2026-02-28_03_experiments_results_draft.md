---
title: TP-SPO 实验与结果草稿
version: 1.0.0
created: 2026-02-28
updated: 2026-02-28
author: Wang Zihao
status: draft
---

# 4. Experiments and Results（草稿）

## 4.1 实验设置

### 环境与任务

- 仿真平台：Gym-Ocean
- 任务：AUV 地形跟踪
- 场景：`terrain_following/curriculum_v2/level1_basic`、`level2_moderate`、`level3_hard`、`terrain_following/safe_rl/stage4_obstacles`

### 对比方法

- PPO（无显式安全约束）
- LagrangianPPO（安全 RL 基线）
- CurriculumRL（课程强化学习代表路线）
- TP-SPO（本文方法）

### 评测协议

- 鲁棒性评测：4 模型 × 4 场景 × 20 episodes × 5 seeds
- 统计单元：`(scenario, seed)` 配对
- 显著性分析：配对置换检验 + 单侧符号检验 + 95% bootstrap CI

## 4.2 主结果

在跨环境评测中，TP-SPO 在 4 个场景的 Reward 均取得最高值；跨场景平均 Reward 排名为：

\[
\text{TP-SPO} > \text{LagrangianPPO} > \text{PPO} > \text{CurriculumRL}.
\]

其中鲁棒性汇总结果见：

- `safe_rl/results/robustness/20260228_160321/robustness_summary.csv`
- `safe_rl/results/robustness/20260228_160321/robustness_model_aggregate.csv`

## 4.3 显著性结果

显著性检验结果表明：

- TP-SPO 相对三类基线在 Reward 上均显著更优（配对置换检验 \(p<10^{-6}\)）。
- Reward 的配对胜负统计为 `wins=20, ties=0, losses=0`（三组对比一致）。
- CSR 指标上 TP-SPO 不呈现单侧优势（对部分基线出现负差），说明性能提升并非来自单纯压低约束违规。

显著性结果文件：

- `safe_rl/results/robustness/20260228_160321/significance_summary.csv`
- `safe_rl/results/robustness/20260228_160321/significance_summary.md`

## 4.4 消融结果

消融实验验证了 TP-SPO 各组成模块的必要性：

- 去除预测成本项导致最大 Reward 退化；
- 去除双评论家与自适应余度均导致性能下降；
- 去除梯度感知同样带来稳定退化。

相关文件：

- `evaluation_plots/terrain_following/ablation/ablation_summary.csv`
- `evaluation_plots/terrain_following/ablation/pareto_reward_safety.png`
- `evaluation_plots/terrain_following/ablation/ablation_reward_delta.png`

## 4.5 机制分析对照

机制曲线显示 \(\lambda\)、成本价值与预测成本在训练过程中形成可解释联动，支持“前瞻风险建模 + 约束价值分离”的设计动机。对应图像：

- `evaluation_plots/terrain_following/ablation/mechanism_lambda_vc_cost.png`
- `evaluation_plots/terrain_following/robustness/robustness_reward_csr.png`
