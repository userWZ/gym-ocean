---
title: SWE-PINN 结合最优规划的 AUV 潮流领航：学术论文大纲
version: 2.2.0
created: 2026-03-01
updated: 2026-04-08
author: Codex
status: review
---

# 论文拟定标题
**Energy-Efficient AUV Navigation in Dynamic Tidal Environments: A Framework Integrating Shallow Water Equation-Constrained PINN and Time-Expanded A***
（动态潮流环境下的 AUV 节能导航：结合浅水方程约束 PINN 与最优路径规划的框架）

**目标期刊**：*Ocean Engineering* (或 *IEEE Journal of Oceanic Engineering*)

---

## Abstract (摘要)
1. **背景**：AUV 在强潮流（Tidal Currents）环境中的安全与节能导航严重依赖于高分辨率的区域未来流场信息。
2. **痛点**：传统的海洋数值模型计算昂贵且难以在轻量级机载端实时部署；现实中仅能获取稀疏的浮标或当前位置的 DVL 数据，导致导航算法往往是短视和反应式（Reactive）的，无法进行宏观的全局能量最优化。
3. **方法**：提出一种全新的感知-规划闭环框架：
   - **感知端 (SWE-PINN)**：构建基于二维浅水方程（2D SWE）约束的时空 PINN。仅需极稀疏的观测数据（如 5 个浮标的历史采样），通过引入分潮调和常数的傅里叶时间编码，精准且轻量化地完成流场时序预报与时间外推。
  - **决策端 (Time-Expanded A*)**：将 PINN 的连续时空预报场解析为具有物理一致性的能量代价地图（Cost Map），并提出加入了时间维度的时扩 A* 算法（Time-Expanded A*），在三维状态空间 $(x, y, t)$ 中求解严谨的全局能量最低航行轨迹。
4. **验证与贡献**：
   - 证明了 SWE-PINN 在远期时间段外推能力上相比 `Harmonic Fitting`、`GP/Kriging` 与 `Pure NN` 基线具有更低重构误差。
   - 相比于经典直线目标导航、局部抗流算法以及基于传统重建场的规划基线，拥有高精度流场前瞻力的 Time-Expanded A* 能够实现“遇强避缝、顺流借势”的宏观智慧航行策略，显著降低 AUV 长距离任务中的推进能耗。

---

## 1. Introduction (引言)
- **1.1 AUV 导航在沿海及海峡水体中的挑战**：能量受限、水动力扰动强烈（强潮汐）。如果能准确预测潮流场，可以极大提升安全性与续航。
- **1.2 现有技术的局限性**：
  - 数值海图（如 FVCOM）网格大、算力高。
  - 纯数据插值无法遵循流体动力学规律，时间外推极差。
  - 标准 DRL 或反应式路径规划（如纯 LOS 视距跟踪）在应对高度确定性的长周期潮流环境时，由于缺乏对未来几十小时流场演变的全局掌控，往往陷入局部高耗能困境（如在流速最强时强行逆流）。
  - **1.3 本文的贡献**：
  - 提出基于 SWE 损失引导的少样本（Few-shot）潮流外推预测网络。
  - 弃用黑盒探索，提出完全白盒的 Model-Based Time-Expanded A* 算法。
  - 打造带有重建基线、规划基线和消融实验的高保真物理仿真验证机制，验证上述感知与规划系统的能耗优越性。

---

## 2. Related Work (相关工作)
- **2.1 Physics-Informed Neural Networks in Oceanography**：PINN 在解决浅水方程以及流场重建中的演进（强调本文的创新：强制 PINN 执行带有现实海峡边界条件的时间外推预测）。
- **2.2 Energy-optimal Path Planning for AUVs**：基于图搜索、水平集（Level Set）、非线性规划模型等的寻优算法在流场中的发展（强调由于以往缺乏高精度的实时环境时空预测模型，往往停留在理论仿真；本文用 PINN 补足了环境先验这一环）。

---

## 3. Methodology (方法论)

### 3.1 浅水方程约束的潮流预测模型 (SWE-PINN)
- **问题形式化**：定义观测数据与待求解的连续函数 $V(x,y,t)$。
- **带参量归一化**：时间 $T$、空间 $L$ 的无量纲化处理。
- **复合损失函数架构**：
  - 数据拟合损失 ($\mathcal{L}_{data}$)：稀疏浮标历元数据。
  - 物理控制方程损失 ($\mathcal{L}_{pde}$)：二维无黏浅水方程的质量与动量守恒。
- **先验特征注入（Time-Encoding）**：基于海洋潮汐理论（M2, S2 等分潮）的频域傅里叶映射输入层。

### 3.2 基于时变流场预报的全局最优规划 (Optimal Planning)
- **状态空间扩展**：将经典的 2D 网格扩展为 $(x, y, t)$ 的扩展图。
- **代价函数建模 (Cost Function)**：定义 AUV 自带名义航速（Nominal Speed）在复合速度矢量下的单步时间与能量损耗积分。
- **启发函数设计 (Admissible Heuristic)**：考虑最大可能的顺流助力，设定保证不超估的 $h(x,y,t)$ 保障 A* 算法的全局最优性下界。
- **控制解耦执行 (Path Following)**：将规划得出的带时间戳宏观 Waypoints 输入底层的 LOS + PID 跟踪控制器。

---

## 4. Experiments and Results (实验与结果)

### 4.1 SWE-PINN 的重建与外推验证
- **实验场景设计**：20km×10km 宏观强洋流海峡，设 5 个固定传感器探头。
- **时间外推能力考量**：
  - 训练集（如第 0~40 小时数据），测试集（第 40~50 小时外推）。
  - 对比 `Harmonic Fitting`、`时空 GP/Kriging`、`Pure NN` 基线。
  - **核心结论**：PINN 的 RMSE 误差随外推时间增加增长缓慢，且流场场域严格吻合物理连续性。

### 4.2 PINN 机制消融实验
- `PINN w/o PDE`
- `PINN w/o Fourier`
- `PINN w/o Open Boundary`
- `PINN w/o Coast Boundary`
- **核心结论**：物理约束、潮汐先验与边界条件分别贡献了重建精度与时间外推能力。

### 4.3 长航程最优领航性能对比评估 (Macro-Scale Navigation Test)
- **基线对照组设定**：
  1. **Baseline-Straight**：假设无流的直线寻路（对应贪婪航线）。
  2. **DVL-Reactive**：仅依靠当前坐标实测流速进行底层偏航抵抗（无全局前瞻预估）。
  3. **Harmonic + A***：基于调和拟合重建场的规划基线。
  4. **GP/Kriging + A***：基于统计重建场的规划基线。
  5. **SWE-PINN + A***（本文方法）：基于 PINN 输出预报图的全局最省电路线。
  6. **Oracle + A***（理论上界）：基于 Ground Truth 流场的 A*（代表 PINN 预测误差带来的规划损耗）。
- **核心数据分析**：
  - **路径形态分析 (Fig: Trajectories overlay on flow fields)**：展示 PINN+A* 如何精妙地在强逆流区靠岸躲避（或减速悬停），并在顺风区域强势切入主航道。
  - **总能耗比较 (Energy Consumption Bar Chart)**：展示借力航行对比盲飞/直线航行节省的客观推力焦耳数（目标节约 20%~40%）。

### 4.4 鲁棒性与在线同化实验
- 稀疏度扫描：3 / 5 / 8 站
- 噪声扫描：低 / 中 / 高
- 时间外推长度：12h / 24h / 48h
- 在线同化：`offline only` vs `offline + online assimilation`
- **核心结论**：SWE-PINN 在稀疏和带噪观测下仍保持优势，在线同化可进一步降低沿航程误差和累计能耗。

---

## 5. Discussion (讨论)
- **Model-Based vs. Model-Free 的哲学探讨**：解释为何在确定性的潮汐模型预测上，白盒最优规划（A*）远远切中要害、且具有严格数学证明优于黑盒强化学习（DRL）方法。
- **算法的实时性瓶颈与解决路线**：时扩 A* 的内存与计算开销，以及未来向 FMM（Fast Marching）或稀疏图结构升级的可能。
- **工程现实说明**：当前仓库的实现主目录已经迁移到 `algorithms/swe_pinn/`，训练与公平评估链路已可运行；但 `Harmonic / GP / Pure NN` 基线、真实 `SWE-PINN + A*` 直连以及能量代价版本规划器仍需补齐。因此论文写作应区分“已实现结果”与“目标实验矩阵”。

---

## 6. Conclusion and Future Work (结论与未来工作)
- 总结从"稀疏感知"到"连续物理场"再到"能量最优化"的闭环工程。
- 展望未来：水下声学通信网络接入、三维复杂地形考量、动态多目标（如受浮游生物影响的生物追踪任务）。
