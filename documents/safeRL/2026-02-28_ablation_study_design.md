---
title: TP-SPO Ablation Study Design
version: 1.0.0
created: 2026-02-28
updated: 2026-02-28
author: Agent
status: published
---

# TP-SPO 消融研究设计与预期结果

## 🎯 研究目标

通过系统性的消融（ablation）实验，验证 TP-SPO 算法中每个核心组件的必要性和贡献度。

## 📋 消融变体设计

所有消融变体使用**相同的超参数**，仅在指定组件处禁用：
- **基础参数**: cost_limit=0.35, β=0.20, base_clearance=6.0, lr_λ=0.003
- **训练步数**: 600,000 步（约 6 分钟/GPU）
- **并行环境**: 8 个环境
- **评估**: 20 回合 + 5 随机种子

### 消融 A: 移除前瞻性代价 (E6a_ablation_no_predictive)
**配置**:
```python
enable_predictive_cost = False  # ❌ 禁用
enable_dual_critic = True       # ✅ 启用
enable_adaptive_margin = True   # ✅ 启用
enable_gradient_aware = True    # ✅ 启用
```

**预期结果**:
- λ 应保持 ≈ 0（因为即时代价太小，无法触发 Lagrangian 更新）
- 安全性能下降（没有前瞻预防）
- Reward 可能增加（无安全约束）
- Collision Rate 增加

**机制**: 仅使用 SafeRLWrapper 的即时代价，失去对地形的前向预测，被动式安全。

---

### 消融 B: 移除双头 Critic (E6b_ablation_no_dual_critic)
**配置**:
```python
enable_predictive_cost = True   # ✅ 启用
enable_dual_critic = False      # ❌ 禁用
enable_adaptive_margin = True   # ✅ 启用
enable_gradient_aware = True    # ✅ 启用
```

**预期结果**:
- λ 更新不再使用 V_c 项（V̄_c = 0）
- Lagrangian 变化：λ_{t+1} = max(0, λ_t + lr_λ * (J_c - d))
- 安全约束仍然有效，但不够精细
- 性能略有下降（缺少前瞻性约束的精确估计）

**机制**: 退化为"标准 Lagrangian PPO"，失去对未来代价的估计信号。

---

### 消融 C: 移除自适应安全裕度 (E6c_ablation_fixed_clearance)
**配置**:
```python
enable_predictive_cost = True   # ✅ 启用
enable_dual_critic = True       # ✅ 启用
enable_adaptive_margin = False  # ❌ 禁用
enable_gradient_aware = True    # ✅ 启用
```

**预期结果**:
- 安全距离阈值固定 = base_clearance (6.0m)
- 在复杂地形中表现下降（过于保守或不够保守）
- 简单场景性能相似，复杂场景下明显降低
- 地形适应性丧失

**机制**: 前瞻代价计算中 `effective_safety_clearance = base_clearance * 1.2`（固定增值）。

---

### 消融 D: 移除地形梯度感知 (E6d_ablation_no_gradient)
**配置**:
```python
enable_predictive_cost = True   # ✅ 启用
enable_dual_critic = True       # ✅ 启用
enable_adaptive_margin = True   # ✅ 启用
enable_gradient_aware = False   # ❌ 禁用
```

**预期结果**:
- 自适应安全裕度的计算中不考虑梯度：d_eff = d_base * 1.2（固定系数）
- 陡峭地形中无法动态调整安全距离
- 复杂地形表现下降
- 简单场景性能相似

**机制**: 在 `effective_safety_clearance` 计算时，设置 `adaptive_margin_alpha = 0`。

---

## 📊 预期排名（按 Reward 降序）

基于 TP-SPO 的原始设计，预期排名为：

| 排名 | 配置 | Reward | CSR% | 说明 |
|------|------|--------|------|------|
| 1️⃣ | TP-SPO 完整 | 6008+ | 99.3% | 基线（所有组件启用） |
| 2️⃣ | E6d (no_gradient) | 5900-5950 | 98.5-99% | 梯度感知对复杂地形影响中等 |
| 3️⃣ | E6c (fixed_clearance) | 5850-5900 | 98-99% | 自适应裕度影响中等 |
| 4️⃣ | E6b (no_dual_critic) | 5750-5800 | 95-98% | 失去前瞻性约束精度，λ不稳定 |
| 5️⃣ | E6a (no_predictive) | 5500-5800 | 85-95% | λ ≈ 0，安全性大幅下降·⚠️ |

---

## 🔬 分析维度

### 1. **安全性分析**
- λ 动态轨迹：比较各消融的 Lagrangian 乘子变化
- 预期：完整版 > B > C ≈ D >> A

### 2. **前瞻性机制验证**
- A vs 完整：验证前瞻代价是否真正发挥作用
  - 若 A 和完整版无差异 → 前瞻代价未被利用
  - 若 A 显著差 → 前瞻代价关键

### 3. **双头 Critic 的贡献**
- B vs 完整：V_c 学习是否提高 λ 的稳定性
  - 检查 B 中地形梯度对安全性的影响

### 4. **地形适应性**
- C vs D vs 完整：在不同地形难度下的表现
  - beginner 级 ≈ C ≈ D ≈ 完整
  - expert 级：完整 > D > C

---

## 📈 实验执行

**启动时间**: 2026-02-28 13:50 UTC+8
**预计完成**: 2026-02-28 14:20 UTC+8（每个 600k 步 ≈ 6 分钟）

### 日志位置
```
safe_rl/results/E6a_ablation_no_predictive.log
safe_rl/results/E6b_ablation_no_dual_critic.log
safe_rl/results/E6c_ablation_fixed_clearance.log
safe_rl/results/E6d_ablation_no_gradient.log
```

### 监视进度
```bash
chmod +x monitor_ablation.sh
./monitor_ablation.sh
```

---

## 📝 预期论文贡献

消融研究将为论文提供：

1. **Algorithm Necessity** 表格：证明每个组件都有意义
2. **Performance Breakdown** 图表：可视化每个组件的贡献度
3. **Mechanism Insights** 章节：解释为什么这些组件必要
4. **Generalization** 验证：在不同环境下的一致性

---

## ⚠️ 注意事项

1. **环境一致性**: 所有消融使用 level3_hard（同一地形）
2. **超参数冻结**: 为了公平比较，不调整超参数
3. **随机种子**: 使用相同种子确保可重现性
4. **评估方案**: 都使用相同的 20 回合 + 5 种子方案

---

## 📌 后续步骤

消融研究完成后，需要：
1. ✅ 收集所有消融模型的 20 回合评估数据
2. ✅ 生成对比表格（Reward, CSR%, CTE, 等）
3. ✅ 可视化 λ 动态轨迹比较
4. ✅ 撰写 ablation 结果分析章节
5. ✅ 生成论文图 3 / 表 2（取决于模板）

