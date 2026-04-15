---
title: 实验设计方案 (PINN + Optimal Planning)
version: 2.2
created: 2026-03-01
updated: 2026-04-08
author: Codex
status: review
---

# 实验设计方案：基于 SWE-PINN 的时变潮流最优导航

与早期的强化学习（DRL）黑盒方案不同，本方案确立了**“流场物理预测 (SWE-PINN) + 数学严格最优寻路 (Time-Expanded A*)”**的白盒技术路线。

## 1. 仿真环境设置

### 1.1 真正的宏观尺度设定
必须使用大尺度连续航行任务才能体现“预知潮水涨退”以“借力借时”的策略优势：

```yaml
仿真区域:
  x: [0, 20000]  # 20 km 宽（横向跨度）
  y: [0, 10000]  # 10 km 长（海岸线海峡地形）
  水深 H: 30 ~ 80 m
  海峡中心流速更强、海岸两侧流速变弱（符合抛物线流速分布常理）

时间参数:
  仿真的推进必须以“小时”为尺度（Time-step在 A* 搜索中设为 0.1小时），覆盖完整的 M2 分潮周期（约 12.4 小时）。
  AUV Nominal Speed: 1.5 m/s

物理流场生成（Ground Truth 提供给 Oracle 和仿真评估用）:
  使用真实的 TidalCurrentGenerator 解析潮汐场（纯调和 M2, S2, K1 叠加）。
  最大流速: 可达 1.5 m/s 甚至局部 2.0 m/s（制造出逆流时 AUV 难以强行通过的地带，倒逼其选择“等待”或“绕路”策略）。
```

第一阶段的 Ground Truth 仅用于两类用途：
- 作为稀疏观测的生成母场（浮标/DVL 观测均从中采样并加噪）
- 作为评估时的隐藏真值，用于计算重建误差和 Oracle 规划上界

严格约束：
- PINN、GP/Kriging、调和拟合、Pure NN 在训练时都只能访问稀疏观测点，不能访问全域解析场
- 第一阶段先不引入 HF 雷达、ADCP 剖面和 TPXO/FES 接入问题，保证问题闭环清晰

### 1.2 稀疏观测系统站位
```text
浮标位置（5个，极度稀疏，提供带噪声的历史时序观测）:
  B1: (5km, 2km)    B2: (15km, 2km)
  B3: (10km, 5km)   ← 中心节点
  B4: (5km, 8km)    B5: (15km, 8km)
```

建议同时设计稀疏度消融：
- 极稀疏：3 个站
- 标准：5 个站
- 稠密：8 个站

### 1.3 实验公平性约束

为避免“控制器差异”掩盖“流场预测差异”，所有规划层对比应尽量遵循以下统一约束：

- 共用同一个高层规划框架：Time-Expanded A*
- 共用同一个低层运动学/执行模型
- 共用同一解析 Ground Truth 场和同一批起止点任务
- 仅改变流场信息来源和是否具备前瞻能力
- 所有学习类方法使用同一批稀疏观测点和同等级噪声设置

### 1.4 当前代码实现状态

结合 `algorithms/swe_pinn/` 的当前代码，实验设计需区分“已经实现”和“目标实验”：

- **已实现**：
  - `SWE-PINN` 训练脚本：`train_tidal_pinn.py`
  - 公平时序分割评估：`evaluate_pinn.py`
  - 当前重建基线：`Zero`、`Climatology`、`fair Linear Interp`
  - 规划器：`planner_astar.py`
  - 规划对比脚本：`run_optimal_planning_comparison.py`
- **部分实现**：
  - `run_optimal_planning_comparison.py` 中的 `PINN + A*` 当前仍由 `mock PINN flow` 代替，尚未直接接入真实 `TidalPredictor`
  - 规划器当前默认优化目标是**时间**，不是能量
- **尚未实现**：
  - `Harmonic Fitting`
  - `GP/Kriging`
  - `Pure NN`
  - `DVL-Reactive`
  - 开边界损失与激活后的海岸线边界损失

---

## 2. 对比实验矩阵

为完整回答“为什么要用 SWE-PINN”，对比实验必须覆盖三层：流场重建基线、规划层基线、PINN 自身消融。

### 2.1 流场重建基线

| 方法 | 类型 | 输入 | 角色 |
|------|------|------|------|
| **Zero Baseline** | 朴素基线 | 无 | 当前已实现，下界参考 |
| **Climatology** | 历史均值基线 | 训练窗口历史 | 当前已实现，时间平均参考 |
| **fair Linear Interp** | 公平插值基线 | 训练窗口末端或最近浮标观测 | 当前已实现，第一阶段可直接对比 |
| **Harmonic Fitting + Spatial Interpolation** | 传统潮流方法 | 稀疏浮标时序 | 计划中，回答“简单调和拟合是否已经足够” |
| **时空 GP / Kriging** | 纯统计方法 | 稀疏浮标时序 | 计划中，回答“普通统计插值是否已经足够” |
| **Pure NN（无 PDE）** | 神经网络消融 | 稀疏浮标时序 | 计划中，回答“提升是否真的来自物理约束” |
| **SWE-PINN（本文）** | 物理约束方法 | 稀疏浮标时序 + SWE 残差 | 主方法 |

实现约束：
- `Harmonic Fitting` 在每个浮标点独立拟合 `M2/S2/K1/...` 分潮，再做空间插值
- `GP/Kriging` 优先实现为时空模型，而非静态空间插值
- `Pure NN` 与 `SWE-PINN` 必须共用网络规模、输入特征和训练数据，只移除 PDE/边界损失

### 2.2 规划层基线

| 实验组别 | 核心策略原理 | 预知能力 | 说明 |
|----------|------------|--------|------|
| **Baseline-Straight** | 基于欧式距离的最短直线。 | 无 | 无视水流，油门全开走直线，作为最原始比较基准。 |
| **DVL-Reactive** | 视距跟踪（LOS），并根据当前位置局部测量补偿侧滑角。 | 仅当前位置实时感知 | 计划中，被动应对方案，依然是短视的。 |
| **Harmonic + A*** | 将调和拟合重建场喂给同一个 Time-Expanded A*。 | 高 | 计划中，传统潮流建模的规划收益基线。 |
| **GP/Kriging + A*** | 将统计重建场喂给同一个 Time-Expanded A*。 | 高 | 计划中，纯数据驱动重建的规划收益基线。 |
| **mock PINN + A*** | 用带噪 Oracle 流场模拟 PINN 预测误差后喂给 A*。 | 高 | 当前已实现的过渡性规划基线，用于先验证规划框架。 |
| **SWE-PINN + A*** *(本文)* | 将 SWE-PINN 生成的时空预报图喂入同一个扩展时变 A*。 | 高（PINN预报） | 主目标，当前尚未与真实 `TidalPredictor` 直接接通。 |
| **Oracle + A*** | 开放上帝视角，将真实的仿真潮汐解析场直接喂入 A* 规划器。 | 极高（真值完美预报） | 算法能量节约效果的理论完美上限。 |

当前可执行最小规划组合：
- `Baseline-Straight`
- `mock PINN + A*`
- `Oracle + A*`

目标最小可发表规划组合：
- `Baseline-Straight`
- `DVL-Reactive`
- `SWE-PINN + A*`
- `Oracle + A*`

若要支撑“PINN 比传统重建方法更适合规划”的结论，则必须补：
- `Harmonic + A*`
- `GP/Kriging + A*`

### 2.3 PINN 自身消融

| 消融项 | 目的 | 优先级 |
|--------|------|--------|
| **PINN w/o PDE（即 Pure NN）** | 证明物理约束的价值 | 必做 |
| **PINN w/o Fourier / Tidal Encoding** | 证明分潮先验是否有效 | 必做 |
| **PINN w/o Open Boundary Loss** | 证明开边界约束的重要性 | 建议做 |
| **PINN w/o Coast Boundary Loss** | 证明岸线约束的重要性 | 建议做 |
| **PINN offline only vs offline + online assimilation** | 证明在线同化的收益 | 第三阶段必做 |

### 2.4 规划器 (Time-Expanded A*) 计算逻辑
状态节点（Node）：$(x, y, t)$
边代价积分（Edge Cost）：两点间所消耗的推进器能量 $E = P(v_r) \cdot dt \approx (v_r)^3 \cdot dt$ 
（如果是追求时间最优目标，则边代价 $Cost = dt$）。
转移规则：AUV 在水包（Water Parcel）中以额定航速 $v_r$ 向周围各个方位航行，加上当时当地的潮流向量 $V_c(x,y,t)$ 算出大地合速 $V_g$，进而计算前往下一个网格点的航程、时间和代价。

实现约束：
- 文档中的**目标形式**是能量代价版本。
- `algorithms/swe_pinn/planner_astar.py` 当前实现实际采用的是**时间代价** `Cost = dt`。
- 因此第一阶段应先把时间代价版本跑通，再扩展到能量代价版本。
- 当前脚本中第一阶段优先对比 `Baseline-Straight`、`mock PINN + A*`、`Oracle + A*`；`DVL-Reactive` 与真实 `SWE-PINN + A*` 仍待补。

---

## 3. 评估指标 (Evaluation Metrics)

重点考核两类问题：
- 流场是否被重建得足够准确
- 更好的流场预测是否真的转化成更优导航结果

### 3.1 流场重建指标

| 指标 | 计算方式 | 含义 |
|------|---------|------|
| **Velocity RMSE** | `√mean((u_pred-u_true)^2 + (v_pred-v_true)^2)` | 最核心的流速重建误差 |
| **Velocity MAE** | `mean(|u_pred-u_true| + |v_pred-v_true|)` | 对异常点不那么敏感的误差指标 |
| **Phase Error** | 主分潮相位差 | 检验潮汐时序是否学对了 |
| **Peak Speed Error** | 峰值流速误差 | 检验强流区是否被低估/高估 |
| **Boundary Region Error** | 边界附近局部 RMSE | 检验开边界与岸线约束是否有效 |

### 3.2 规划层指标

| 指标 | 计算方式 | 含义 |
|------|---------|------|
| **Total Energy (总能耗比)** | $\int P(t) dt$ 对比 Baseline | AUV 需要克服水流花费的总电能（目标节约 20%~40%） |
| **Task Time (过境时间)** | 从出发时刻 $T_0$ 到目标点的总旅行时长 | 看最优航线是为了省电而多走绕弯，还是恰巧也节约了时间 |
| **Path Length (路径长度)** | 航迹累计长度 | 区分“省电”来自借流还是单纯绕远 |
| **Arrival Rate (到达率)** | 成功到达目标的比例 | 强逆流场景下的任务完成能力 |
| **Regret to Oracle** | 相对 Oracle 的能耗/时间差 | 衡量方法离理论上限还有多远 |

### 3.3 在线同化指标

| 指标 | 计算方式 | 含义 |
|------|---------|------|
| **Error Decay Along Voyage** | 随时间统计局部预测误差 | 检验在线更新是否逐步修正流场 |
| **Cumulative Energy Reduction** | 在线更新前后累计能耗差 | 检验在线同化是否带来下游收益 |

---

## 4. 预期实验展示形态与产出图表 (Target Figures)

一旦框架跑通，我们直接能输出极其具备发表价值和视觉冲击力的图型。

| 图号 | 视觉内容 | 想要证明的核心论点（Argument） |
|------|---------|------------------------------|
| **Fig.1** | 算法闭环系统流图：Sparse Buoys -> SWE-PINN -> ($V_c$ tensor) -> Time-Expanded A* -> Waypoints | 文章全貌与框架。 |
| **Fig.2** | 当前已实现基线（Zero / Climatology / fair Linear Interp / SWE-PINN）的误差曲线和快照热图。 | 先证明第一阶段重建链路有效。 |
| **Fig.3** | 规划对比航迹图：`Baseline-Straight`、`mock PINN + A*`、`Oracle + A*`。 | 先证明规划框架本身成立，并为真实 `SWE-PINN + A*` 接入留出接口。 |
| **Fig.4** | 图表：不同规划策略的总能耗 $E_{total}$、总时间 $T_{total}$、相对 Oracle 的 regret。 | 定量证明规划收益，并说明离理论上限的差距。 |
| **Fig.5** | 消融实验柱状图或折线图：`w/o PDE`、`w/o Fourier`、`w/o BC`。 | 证明物理约束、分潮先验和边界条件分别贡献了什么。 |
| **Fig.6** | 在线同化前后误差下降曲线 / 能耗下降曲线。 | 证明在线更新不是概念包装，而是有实际收益。 |

## 5. 推荐实验执行顺序

### 5.1 第一阶段最小可发表组合

- 当前可直接运行：
  - 流场重建：`Zero`、`Climatology`、`fair Linear Interp`、`SWE-PINN`
  - 路径规划：`Baseline-Straight`、`mock PINN + A*`、`Oracle + A*`
- 第一阶段应优先补齐：
  - 流场重建：`Pure NN`
  - 规划：真实 `SWE-PINN + A*`
  - 消融：`PINN w/o Fourier`

### 5.4 第一阶段验收阈值（建议）

为避免“实验已跑通但不可判定是否达标”，第一阶段建议采用统一通过线：

- 流场重建：`SWE-PINN` 的 `Velocity RMSE` 相对 `Pure NN` 降低至少 15%。
- 边界一致性：边界附近 `Boundary Region Error` 相对 `Pure NN` 降低至少 20%。
- 规划收益：`SWE-PINN + A*` 相对 `Baseline-Straight` 的总能耗下降至少 15%。
- 上界差距：`SWE-PINN + A*` 相对 `Oracle + A*` 的 `Regret to Oracle` 不高于 20%。
- 稳定性：三种随机种子下以上四项中至少三项同时满足。

### 5.2 第二阶段增强组合

- 规划层补充：`Harmonic + A*`、`GP/Kriging + A*`
- 边界消融：`PINN w/o Open Boundary Loss`、`PINN w/o Coast Boundary Loss`
- 真实数据验证：`Leave-one-station-out`、`TPXO/FES 外部参考`、`HF 雷达辅助验证`

### 5.3 建议扫描维度

| 维度 | 建议取值 |
|------|---------|
| 观测稀疏度 | 3 / 5 / 8 站 |
| 噪声水平 | 低 / 中 / 高 |
| 时间外推长度 | 12 h / 24 h / 48 h |
| 潮流复杂度 | M2；M2+S2；M2+S2+K1 |
| 在线更新频率 | 无更新 / 10 min / 5 min |
