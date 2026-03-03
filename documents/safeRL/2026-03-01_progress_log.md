---
title: SafeRL 最近进展日志
version: 1.1.0
created: 2026-03-01
updated: 2026-03-01
author: Copilot
status: published
---

# 2026-03-01 进展总结（SafeRL）

## 一、近期完成事项

1. **实验分支与文档整理**
   - 已创建并切换分支：`safeRL`
   - 已将最近新增文档集中迁移至：`documents/safeRL/`

2. **压力场景与可分离场景评估闭环**
   - 完成 `stage5_stress` 多模型评估与汇总。
   - 完成 `stage5_separable_v1` 多模型评估与汇总（含 E6d/E7/E8/E9）。

3. **零碰撞导向训练迭代**
   - 已完成 E8（zero-collision 配置）训练与评估。
   - 已完成 E9（更严格 zero-collision 配置）训练与评估。
   - 已生成汇总表：`safe_rl/results/stress_eval/stage5_separable_v1/summary_with_e9.csv`

---

## 二、关键结果快照

### 1) `stage5_separable_v1`（当前主对比）

- 最佳 reward：`TP-SPO(old_E6d)` = **536.15**
- `LagrangianPPO`：reward **493.06**，collision **85%**（当前最低碰撞率）
- `TP-SPO(E8_zero_collision)`：reward **464.32**，collision **100%**
- `TP-SPO(E9_stricter)`：reward **368.04**，collision **100%**

结论：
- E8/E9 在更强约束下未把 collision 从 100% 拉下来，且 reward/progress 下降明显。

### 2) `stage5_stress`

- 全模型 collision 均接近或达到 **100%**，呈现明显饱和。
- `CurriculumRL` 在该场景 reward 最高（466.82），但同样 collision=100%。

结论：
- 该场景更像压力上限测试，不适合作为“零碰撞可分辨主结论”场景。

---

## 三、参数演化（E7 → E8 → E9）

- **E7（transfer）**：`cost_limit=0.35`, `predictive_beta=0.20`, `base_safety_clearance=6.0`
- **E8（zero-collision）**：`cost_limit=0.05`, `predictive_beta=0.80`, `base_safety_clearance=12.0`
- **E9（stricter）**：`cost_limit=0.02`, `predictive_beta=1.00`, `base_safety_clearance=14.0`

观察：
- 约束持续收紧后，策略显著变保守，但 collision 无改善，说明仅靠加严超参数不能解决核心问题。

---

## 四、问题诊断（当前共识）

1. **方法层问题**
   - 拉格朗日惩罚被激活，但“代价下降”未有效映射到“碰撞率下降”。
   - 目标信号与实际失败模式存在错配。

2. **环境与口径耦合问题**
   - 当前 collision 统计中存在“聚合信号”风险，容易导致饱和后区分度不足。
   - 近期讨论已达成方向：
     - 主任务应回归**纯地形跟踪**（默认无独立障碍物）。
     - 地形本身即主要风险源。

---

## 五、下一步计划（主任务优先）

1. 固定主任务定义：无独立障碍物（terrain-following only）。
2. 在主任务口径下重跑一版对照（至少 E6d / E4 / PPO）。
3. 拆分并核对碰撞统计口径，保证结论可解释。
4. 若主任务下仍不收敛，再进行方法结构级调整（而非继续单纯加严超参数）。

---

## 六、关联产物

- 结果汇总：
  - `safe_rl/results/stress_eval/stage5_separable_v1/summary_with_e9.csv`
  - `safe_rl/results/stress_eval/stage5_stress/summary.csv`
- 核心评估文件：
  - `safe_rl/results/stress_eval/stage5_separable_v1/tp_spo_old_e6d.json`
  - `safe_rl/results/stress_eval/stage5_separable_v1/tp_spo_e7_transfer.json`
  - `safe_rl/results/stress_eval/stage5_separable_v1/tp_spo_e8_zero_collision.json`
  - `safe_rl/results/stress_eval/stage5_separable_v1/tp_spo_e9_zero_collision.json`

---

## 七、最新进展（E10：纯地形主任务）

### 1) 场景口径调整（已落地）

- 新增纯地形评估场景：`terrain_following/safe_rl/stage5_separable_v1_terrain_only`
- 新增纯地形训练场景：`terrain_following/safe_rl/stage5_separable_safe_train_terrain_only`
- 核心原则：`obstacles.preset: none`（不引入独立障碍物）

### 2) 纯地形基线对照结果

`safe_rl/results/stress_eval/stage5_separable_v1_terrain_only/summary.csv`

- PPO: reward 1121.90, collision 0.0%
- TP-SPO(old_E6d): reward 1087.27, collision 10.0%
- LagrangianPPO: reward 864.81, collision 0.0%
- CurriculumRL: reward 515.48, collision 0.0%

结论：
- 在纯地形口径下，碰撞饱和问题明显缓解，任务可分辨性显著提升。

### 3) E10 训练与评估结果

`safe_rl/results/stress_eval/stage5_separable_v1_terrain_only/summary_with_e10.csv`

- TP-SPO(E10_terrain_only):
   - reward: 1049.10
   - collision: 0.0%
   - csr: 98.53%
   - avg_cost: 0.00138

对比观察：
- E10 相比 E6d，在纯地形场景将碰撞率从 10% 降至 0%，安全性改善明确。
- 代价是 reward 较 E6d 下降（1087.27 → 1049.10），呈现典型安全-性能折中。

阶段性结论：
- “主任务=纯地形”路径有效，后续应在该口径下继续优化 TP-SPO 的性能回收（在保持 0% collision 前提下提升 reward/progress）。

