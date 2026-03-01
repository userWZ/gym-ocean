---
title: 实验环境与设计
version: 1.0.0
created: 2026-03-01
updated: 2026-03-01
author: Wang Zihao
status: draft
---

# 实验环境与设计

## 一、实验总体目标

通过六组实验系统性回答以下研究问题：

| RQ | 研究问题 | 对应实验 |
|----|---------|---------|
| RQ1 | 残差 RL 能否在性能上超越纯 PID、同时不劣于纯 RL？ | E1 |
| RQ2 | 残差幅度系数 α 如何影响性能-安全 trade-off？最优值在什么范围？ | E2 |
| RQ3 | 在 PID 明确失效的极端场景中，残差修正的价值有多大？ | E3 |
| RQ4 | 残差 RL 在训练过程中是否比纯 RL 更安全？ | E4 |
| RQ5 | PID 数据的 offline 预训练能否加速收敛？ | E5 |
| RQ6 | 残差策略能否跨任务迁移？ | E6 |

---

## 二、对比方法

所有实验中使用以下对比方法（按需选取子集）：

| 方法 | 代号 | 架构 | 描述 |
|------|------|------|------|
| PID/LOS 基线 | **PID** | $u = \pi_{\text{PID}}(s)$ | LOS 导引 + PID 跟踪，固定增益，无训练 |
| 纯 PPO | **PPO** | $u = \pi_\theta(s)$ | 标准 PPO，从零学习完整策略 |
| 残差 PPO | **Res-PPO** | $u = \pi_{\text{PID}} + 0.3\Delta\pi_\theta$ | PPO 训练残差策略，α=0.3 |
| 残差 PPO + BC | **Res-PPO-BC** | 同上，BC 预训练 | BC 预训练 + online PPO 训练 |
| 残差 SAC | **Res-SAC** | $u = \pi_{\text{PID}} + 0.3\Delta\pi_\theta$ | SAC 训练残差策略 |

---

## 三、评估指标体系

### 3.1 性能指标

| 指标 | 符号 | 计算方式 | 单位 |
|------|------|---------|------|
| 平均跟踪误差 | MACTE | $\frac{1}{T}\sum_{t=1}^T |e_t|$，$e_t$ 为横向误差 | m |
| 平均离底高度偏差 | MCE | $\frac{1}{T}\sum_{t=1}^T |h_t - h_{\text{target}}|$ | m |
| 路径完成率 | PCR | 到达终点的 episode 占比 | % |
| 平均回报 | $\bar{R}$ | episode 总 reward 的均值 ± 标准差 | — |

### 3.2 安全指标

| 指标 | 符号 | 计算方式 | 单位 |
|------|------|---------|------|
| 碰撞率 | CR | 发生碰撞的 episode 占比 | % |
| 训练碰撞次数 | TC | 训练过程中累计碰撞步数 | 次 |
| 最小离底高度 | MinCl | 所有步中最小的 clearance | m |
| 最大姿态偏差 | MaxAtt | $\max(|\phi_t|, |\theta_t|)$ 的最大值 | deg |

### 3.3 效率指标

| 指标 | 符号 | 计算方式 | 单位 |
|------|------|---------|------|
| 收敛步数 | STC | 达到 PID 基线 90% 性能所需步数 | 步 |
| 总能耗 | TE | episode 内累计能量消耗 | J |
| 动作平滑度 | AS | $\frac{1}{T}\sum_{t=2}^T \|a_t - a_{t-1}\|$ | — |

### 3.4 残差分析指标（本文独有）

| 指标 | 符号 | 计算方式 | 说明 |
|------|------|---------|------|
| 残差激活比例 | RAR | $\frac{1}{T}\sum_{t=1}^T \mathbb{1}[\|\Delta u_t\| > 0.05]$ | RL 实际在多大比例的时间步介入修正 |
| 平均残差范数 | MRN | $\frac{1}{T}\sum_{t=1}^T \|\Delta u_t\|$ | 残差的平均强度 |
| 最大残差范数 | MaxRN | $\max_t \|\Delta u_t\|$ | 残差的峰值强度 |
| 残差-误差相关性 | REC | $\text{corr}(\|\Delta u_t\|, |e_t|)$ | 残差是否在跟踪误差大时激活 |

---

## 四、实验详细设计

### E1: 基础性能对比

**目的**：回答 RQ1 — 残差 RL 的基础性能定位。

**实验配置**：

| 方法 | 训练 | 评估 |
|------|------|------|
| PID | 无训练 | 100 episodes × 5 stages |
| PPO | 1M steps，4 并行环境 | 同上 |
| Res-PPO (α=0.3) | 1M steps，4 并行 | 同上 |
| Res-PPO-BC (α=0.3) | 100 epochs BC + 500K online | 同上 |

**评估环境**：stage1_basic → stage5_full 全部 5 阶段，每阶段 100 评估 episodes。

**展示方式**：
- 表格：5 stages × 4 methods 的 MACTE / MCE / PCR / CR 矩阵
- 柱状图：各方法在 Stage 3 和 Stage 5 上的性能对比
- 学习曲线：Return vs 训练步数（4 方法对比）

**预期结论**：
- Stage 1–2（简单环境）：PID ≈ Res-PPO > PPO（PID 足够好，残差无害）
- Stage 3–5（困难环境）：Res-PPO > PPO > PID（残差 RL 的优势在困难环境中显现）
- 训练安全性：Res-PPO >> PPO（碰撞次数显著减少）

---

### E2: 残差幅度消融

**目的**：回答 RQ2 — 找到最优 α 值和 Pareto 前沿。

**实验配置**：

| α | 含义 | 训练 |
|---|------|------|
| 0.1 | 微调，RL 只做极小修正 | 1M steps |
| 0.2 | 保守模式 | 1M steps |
| **0.3** | **标准模式** | **1M steps** |
| 0.5 | 激进模式 | 1M steps |
| 1.0 | 全范围残差（≈ PID + 纯 RL） | 1M steps |

**评估环境**：固定 Stage 3（复杂岩石地形），100 评估 episodes。

**展示方式**：
- **Pareto 前沿图**：X 轴 = 碰撞率 (CR)，Y 轴 = 完成率 (PCR)，每个 α 一个点
- 折线图：各指标随 α 的变化趋势
- 残差分析：不同 α 下的 RAR 和 MRN 分布

**预期结论**：
- α=0.2–0.3 为最优区间（Pareto 前沿拐点）
- α < 0.1：性能受限，接近纯 PID
- α > 0.5：安全性下降，接近纯 RL
- α=1.0 的表现是否与纯 PPO 相近（验证退化假设）

---

### E3: PID 失效场景

**目的**：回答 RQ3 — 残差修正在极端工况中的关键价值。

设计三个 PID 明确失败的场景：

#### S1: 陡峭地形突变

```yaml
terrain:
  preset: rocky
  rock_features:
    count: 30
    height_range: [12, 25]     # 非常高的岩石
    radius_range: [5, 15]      # 但较窄，形成陡峭突变
  noise_amplitude: 8.0
```

PID 失效原因：纯反馈控制，面对突然的地形上升时反应滞后，导致俯仰角过冲和碰撞风险。

#### S2: 强侧向海流

```yaml
env:
  ocean:
    preset: strong               # 1.5 m/s 侧向海流
    current_direction: [0, 1, 0] # 纯侧向
```

PID 失效原因：LOS 导引假设无侧滑，强横流导致路径偏移累积，cross-track error 持续增大。

#### S3: 涡旋穿越

```yaml
env:
  ocean:
    preset: vortex               # 集中涡旋场
    vortex_center: [100, 0, -30]
    vortex_radius: 50
    vortex_strength: 2.0
```

PID 失效原因：涡旋中的旋转流场使 PID 的线性反馈产生震荡或发散。

**评估**：每个场景 50 episodes，对比 PID vs Res-PPO (α=0.3)。

**展示方式**：
- 表格：3 场景 × 2 方法的性能/安全指标
- **轨迹叠加图**：PID 轨迹（红色）vs Res-PPO 轨迹（蓝色）在 3D 地形上的对比
- **残差激活热力图**：在路径上标注残差范数，展示 RL 在哪些位置做了大幅修正

---

### E4: 训练安全性

**目的**：回答 RQ4 — 残差 RL 的训练过程安全优势。

**实验配置**：

| 方法 | 训练步数 | 环境 |
|------|---------|------|
| PPO | 500K | Stage 3 |
| Res-PPO (α=0.3) | 500K | Stage 3 |

**关键指标**：训练过程中的碰撞统计。

**数据收集**：在训练的 Monitor wrapper 中记录每个 episode 的碰撞次数，按每 10K 步为窗口聚合。

**展示方式**：
- **累积碰撞曲线**：X 轴 = 训练步数，Y 轴 = 累计碰撞次数（2 方法对比）
- **碰撞密度图**：每 10K 步的碰撞次数随训练进度的变化
- 训练初期（前 50K 步）的碰撞对比——验证 PID 兜底效应

**预期结论**：
- Res-PPO 训练碰撞次数减少 50%+
- 训练前期（RL 策略未收敛时）差异最大
- 收敛后两者碰撞率趋近

---

### E5: Offline 预训练效果

**目的**：回答 RQ5 — PID 数据预训练的价值。

**实验配置**：

| 变体 | 预训练 | Online 训练 | 总样本 |
|------|--------|-----------|--------|
| 冷启动 | 无 | 1M 步 | 1M |
| BC 预训练 | 100 epochs BC (从 500 ep PID 数据) | 500K 步 | ~1.5M |
| BC 预训练 + 少量 online | 同上 | 200K 步 | ~1.2M |

**评估环境**：Stage 3，100 评估 episodes。

**展示方式**：
- **学习曲线对比**：Return vs online 训练步数（3 变体对比）
- 表格：样本效率对比（达到特定性能阈值所需的 online 步数）
- BC 预训练后、online 训练前的"零残差"性能（应接近 PID 基线）

**预期结论**：
- BC 预训练让策略从 PID 性能起步，避免了冷启动的性能陷阱
- BC + 500K online ≈ 冷启动 1M online（样本效率提升 ~2×）
- BC 预训练不损害最终性能（不会限制 RL 的学习上限）

---

### E6: 跨任务迁移

**目的**：回答 RQ6 — 残差策略的可迁移性。

**实验设计**：

1. 在 TerrainFollowing Stage 3 上训练 Res-PPO (α=0.3)
2. 将残差网络权重迁移到 PathFollowing 任务
3. 替换基线控制器为 PathFollowing PID
4. 评估：
   - 零样本性能（直接使用迁移后的残差网络）
   - 少样本微调后的性能（100K 步 fine-tune）
   - 从零训练的 Res-PPO 作为对比

**评估环境**：PathFollowing/curriculum/advanced，100 评估 episodes。

**展示方式**：
- 表格：零样本 / 少样本 / 从零训练的性能对比
- 学习曲线：迁移 + fine-tune vs 从零训练

**预期结论**：
- 零样本迁移性能有限（任务差异大）
- 少样本微调 (100K 步) 显著优于从零训练同等步数
- 残差网络学到的"修正模式"具有跨任务的通用性

---

## 五、关键可视化列表

| 编号 | 可视化 | 对应实验 | 说明 |
|------|--------|---------|------|
| V1 | 学习曲线对比图 | E1, E5 | Return vs 训练步数，多方法对比 |
| V2 | 性能-安全 Pareto 前沿 | E2 | CR vs PCR，α 为参数 |
| V3 | 各 stage 性能柱状图 | E1 | 5 stages × 4 methods |
| V4 | 训练碰撞累积曲线 | E4 | PPO vs Res-PPO |
| V5 | 3D 轨迹叠加图 | E3 | PID vs Res-PPO 在地形上的轨迹对比 |
| V6 | 残差激活热力图 | E3 | 路径上的残差范数分布 |
| V7 | α 消融折线图 | E2 | 各指标随 α 变化 |
| V8 | BC 预训练效果曲线 | E5 | 冷启动 vs BC 预训练 |
| V9 | 残差时序分析图 | E1 | 单 episode 中残差范数、误差、动作的时序 |
| V10 | PID 失效案例集 | E3 | 3-5 个典型案例的详细分析 |

---

## 六、实验执行

### 6.1 计算资源

| 资源 | 配置 |
|------|------|
| GPU | 单卡（RL 训练不需要 GPU，仅 BC 预训练可选用） |
| CPU 并行 | 4-8 个环境并行（SubprocVecEnv） |
| 单实验耗时 | 1M 步 ≈ 2-4 小时（取决于环境复杂度） |
| 全部实验估时 | ~50 GPU/CPU 小时 |

### 6.2 可复现性

- 所有实验使用固定随机种子 (seed=42)
- 评估使用独立种子 (seed=0, 1, 2, ...)
- 配置文件版本化存储在 `residual_rl/configs/`
- 实验脚本：`residual_rl/run_experiments.sh`

### 6.3 执行命令

```bash
# 全流程执行
./residual_rl/run_experiments.sh all

# 分步执行
./residual_rl/run_experiments.sh collect     # Stage I: 数据收集
./residual_rl/run_experiments.sh pretrain     # Stage II: BC 预训练
./residual_rl/run_experiments.sh e1           # E1: 基础性能对比
./residual_rl/run_experiments.sh e2           # E2: α 消融
./residual_rl/run_experiments.sh e3           # E3: PID 失效场景
./residual_rl/run_experiments.sh e4           # E4: 训练安全性
./residual_rl/run_experiments.sh curriculum   # 课程学习全阶段
```

### 6.4 实验进度追踪

| 实验 | 状态 | 预计耗时 | 备注 |
|------|------|---------|------|
| 数据收集 | 待执行 | 1h | 3 stages × 500 episodes |
| BC 预训练 | 待执行 | 10min | 100 epochs |
| E1 基础对比 | 待执行 | 8h | 2 方法 × 1M 步 + 评估 |
| E2 α 消融 | 待执行 | 10h | 5 组 × 1M 步 |
| E3 PID 失效 | 待执行 | 6h | 2 stages × 1.5M 步 |
| E4 训练安全 | 待执行 | 4h | 2 方法 × 500K 步 |
| E5 预训练效果 | 待执行 | 6h | 3 变体训练 + 评估 |
| E6 跨任务迁移 | 待执行 | 4h | 迁移 + fine-tune |

---

## 七、论文图表规划

### 7.1 建议论文结构

| 章节 | 对应文档 | 核心图表 |
|------|---------|---------|
| Introduction | 01_background.md §1 | — |
| Related Work | 01_background.md §3 | — |
| Method | 02_method.md | 系统架构图, 动作组合公式 |
| Task Environment | 03_task_environment.md | 环境示意图, 课程阶段表 |
| Experiments | 04_experiment_design.md | V1-V10 |
| Results & Discussion | （待实验后填充） | E1-E6 结果表/图 |
| Conclusion | — | — |

### 7.2 核心图表优先级

| 优先级 | 图表 | 说明 |
|--------|------|------|
| P0（必须） | V1 学习曲线 | 最基础的性能证据 |
| P0 | V3 各 stage 柱状图 | 多环境下的系统性对比 |
| P0 | V5 轨迹叠加图 | 最直观的效果展示 |
| P1（重要） | V2 Pareto 前沿 | α 的影响分析 |
| P1 | V4 训练碰撞曲线 | 安全性核心证据 |
| P1 | V6 残差激活热力图 | 本文独有的分析 |
| P2（补充） | V8 BC 效果 | 预训练价值 |
| P2 | V9 时序分析 | 微观理解 |
| P2 | V10 失效案例 | 定性分析 |
