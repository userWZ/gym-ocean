---
title: CA-MT-SafePPO 研究设计
version: 1.0.0
created: 2026-04-19
updated: 2026-04-19
author: Wang Zihao
status: draft
---

# CA-MT-SafePPO：多任务通用安全强化学习方案

## 研究问题

本分支的首篇论文目标是验证一套可复用的 AUV Safe-RL 方法能否跨任务稳定降低安全违反，同时保持任务性能。通用性定义为：

- 同一套 CMDP 约束建模接口：环境统一输出 `info["cost_terms"]`。
- 同一套约束调度与 Lagrangian 更新：多约束 λ 使用 PID 更新。
- 同一套评估协议：五类任务使用相同安全指标和结果字段。

首轮覆盖任务为 `terrain_following`、`path_following`、`hover`、`docking`、`depth_tracking`。首篇论文不要求训练一个单一万能策略，默认按任务独立训练共享方法。

## CMDP 定义

每个任务建模为 CMDP：

- 状态 `s_t`：由 Gym-Ocean 各任务观测给出。
- 动作 `a_t`：AUV 推力/控制输入。
- 奖励 `r_t`：只表达任务目标，例如路径跟踪、悬停、对接、深度跟踪。
- 成本向量 `c_t = [c_1, ..., c_K]`：只表达安全约束。
- 约束预算 `d_i`：来自 `Config.constraints.limits`。

环境统一返回：

```python
info["cost_terms"] = {
    "components": {...},
    "normalized_components": {...},
    "total": float,
    "violations": {...},
    "values": {...},
    "thresholds": {...},
    "limits": {...},
    "priorities": {...},
    "hard_violation": bool,
    "soft_violation": bool,
}
```

当前约束集合包括 collision、seafloor、surface、depth envelope、velocity、attitude、energy、out_of_bounds 和 docking_contact_velocity。

## 方法

CA-MT-SafePPO 在 PPO 的 rollout 采样阶段读取多维 normalized cost，并使用约束感知奖励：

```text
A_policy ≈ A_reward - Σ_i λ_i * priority_i * A_cost_i
```

当前实现中，rollout buffer 已存储多维 cost 和多维折扣 cost return；PPO 主更新路径使用 adjusted reward 与 SB3 PPO 兼容。每个约束维护独立 λ：

- `λ_i >= 0`
- 使用 PID-Lagrangian 更新
- 对积分项做 anti-windup 裁剪
- 对 λ 做上限裁剪
- 记录 per-constraint cost、limit、priority、λ 和 λ stability

## 主线训练场景

当前 worktree 已放弃课程学习，所有 Safe-RL 训练 / 评估直接在以下场景上单轮进行：

| 场景 | 用途 |
| --- | --- |
| `terrain_following/safe_rl/stage4_obstacles` | Safe-RL 主线训练 / 评测场景（障碍物 + 严格安全约束） |
| `terrain_following/safe_rl/stress_constraints` | Stress 评测场景（用于约束激活与对比） |
| `path_following/safe_rl/constrained_navigation` | 路径任务 Safe-RL 主线场景 |
| `path_following/safe_rl/stress_constraints` | 路径任务 stress 评测场景 |

判定条件保持四项：success rate、CSR、collision rate、λ stability。如需难度递进，应在外层 shell 编排里串联多次单场景训练，并显式管理 checkpoint 迁移。

## 实验协议

默认五任务分别训练，5 seeds。每个任务至少设置 easy、medium、hard 三类场景；首轮代码提供每个任务一个 safe_rl 主场景，后续实验扩展多难度场景。

Baseline：

- PPO / SAC
- PPO with reward penalty
- OmniSafe PPOLag
- CPO
- FOCOPS
- CA-MT-SafePPO
- 去 PID、标量 cost 两个 ablation

主指标：

- `csr`
- `collision_rate`
- `per_constraint_violation_rate`
- `per_constraint_severity`
- `success_rate`
- `avg_reward`
- `episode_cost`
- `energy_per_meter`
- 任务特定误差与完成时间

论文成功标准：

- CA-MT-SafePPO 至少在 4/5 个任务上显著降低安全违反。
- 任务成功率不低于 PPO 主要基线 5 个百分点以上。
- 相比 PPOLag/FOCOPS，在多约束场景中表现出更稳定 λ、更低 violation 或更好 reward-safety tradeoff。

## 参考文献

- IJCAI 2024 Safe-RL constraint survey: <https://www.ijcai.org/proceedings/2024/0913>
- CPO: <https://proceedings.mlr.press/v70/achiam17a>
- FOCOPS: <https://proceedings.neurips.cc/paper/2020/file/af5d5ef24881f3c3049a7b9bfe74d58b-Paper.pdf>
- PID Lagrangian: <https://arxiv.org/abs/2007.03964>
- OmniSafe JMLR 2024: <https://jmlr.org/papers/v25/23-0681.html>
- GradS 2024: <https://proceedings.mlr.press/v242/yao24a.html>
- Safety-Prioritizing Curricula ICLR 2025: <https://proceedings.iclr.cc/paper_files/paper/2025/hash/120ed726cf129dbeb8375b6f8a0686f8-Abstract-Conference.html>
- Robust Safe Transfer ICLR 2025: <https://proceedings.iclr.cc/paper_files/paper/2025/hash/e59bf9a9077c361ed57180fc79c5b8d8-Abstract-Conference.html>
- RL-CBF-CLF-QP AUV 2025: <https://www.mdpi.com/2504-446X/9/1/65>
