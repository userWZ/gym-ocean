---
title: SWE-PINN 执行路线图
version: 1.0.0
created: 2026-03-30
updated: 2026-04-09
author: Codex
status: review
---

# SWE-PINN 执行路线图

> 本文档是 `SWE-PINN` 当前阶段的执行层路线图，用于任务拆解、缺口跟踪和实施排序。
>
> 若与 [07_final_execution_plan.md](07_final_execution_plan.md) 冲突，以后者为准。
> `07_final_execution_plan.md` 负责固定“做什么/不做什么”，本文档负责细化“怎么做”。

---

## 一、当前状态诊断

**已完成 ✅**
- 方案决策：放弃 N-S，确认 SWE-PINN 潮流重建 + 路径规划白盒路线
- 架构设计文档 ([documents/swe_pinn/02_pinn_architecture.md](documents/swe_pinn/02_pinn_architecture.md))：网络结构、损失函数、傅里叶编码
- 实验设计文档 ([documents/swe_pinn/03_experiment_design.md](documents/swe_pinn/03_experiment_design.md))：仿真环境尺度、对比实验组、评估指标
- 导师沟通文档 ([documents/swe_pinn/06_pinn_data_strategy_discussion.md](documents/swe_pinn/06_pinn_data_strategy_discussion.md))：近体/环境流场分析、数据策略
- 总览与论文框架文档已切到 SWE-PINN + Time-Expanded A* 主线
- 路线约束补充：后续训练、评估与实验代码统一放在 `algorithms/` 目录，不在 `gym_ocean/` 下新增 PINN 算法实现

**当前代码现实（必须正视）**
- `algorithms/swe_pinn/` 目录已经完成可维护源码重构，当前包含：
  - `TidalCurrentGenerator` / `SparseBuoySampler`
  - `TidalPINN` / `SWECompositeLoss` / `TidalPINNTrainer` / `TidalPredictor`
  - `PINNCurrentObserver`
  - `TimeExpandedAStar`
  - 训练、评估和对比入口脚本
- 当前已跑通的重建评估基线是 `Zero`、`Climatology`、`fair Linear Interp`、`Harmonic + Spatial Interp` 和 `GP (spatiotemp)`
- 当前规划对比脚本已经能直接运行 `Baseline-Straight`、`SWE-PINN + A*` 和 `Oracle + A*`
- `TimeExpandedAStar` 已支持 `time/energy` 双代价模式；在 `energy` 模式下可通过 `speed_levels` 产生真实的能量-时间权衡
- 因此当前的真实任务不再是“恢复最小实现”，而是把**已重构的 `algorithms/swe_pinn/` 从部分闭环推进到完整第一阶段闭环**

**核心缺口 ❌（结合当前代码重新整理）**

| 缺口 | 问题 | 风险等级 |
|------|------|---------|
| 1. 边界条件未真正启用 | 当前训练脚本 `alpha_bc=0.0`，开边界损失尚未接入 | 🔴 物理约束不完整 |
| 2. 基线矩阵仍需做强 | 虽已补 `Harmonic / GP / Pure NN`，但仍缺多 seed 主表和更强统计基线 | 🟡 结论稳健性仍需补强 |
| 3. 规划闭环已打通但主表任务仍需筛选 | 当前已接通真实 `SWE-PINN + A*`、`time/energy` 双模式与 `DVL-Reactive`；强流 `centerline / south_lane / north_lane` 已比默认 `diagonal` 更适合作主表，但仍需多 seed 固化 | 🟡 论文主表仍在收敛 |
| 4. 能量规划统计尚未做稳 | 当前已找到能明显拉开 `DVL-Reactive` 的强流任务集，但正式多 seed 仍缺“每个 generator seed 对应重训 checkpoint”的成套流水线与 regret 分析 | 🟡 论文叙事仍需更多证据 |
| 5. 观测算子统一 | HF 雷达（表层）、ADCP（剖面）、DVL（局部相对）测量的物理量不同 | 🟡 第二阶段仍需解决 |
| 6. 线性 SWE 局限性 | 强潮流海峡有非线性项、底摩擦、变水深 | 🟡 需明确适用范围或扩展 |

---

## 二、三阶段行动计划

### 第一阶段：可发表的最小闭环（建议 4~6 周）

**目标**：用解析潮流场 → 稀疏采样 → SWE-PINN 重建 → A* 路径规划 → 能耗对比，完成论文的核心实验。

**阶段边界（必须控制）**：
- 第一阶段只解决“合成深度平均潮流场上的最小闭环”，不提前引入 HF 雷达、ADCP 剖面、DVL 真机测量的观测融合问题
- 第一阶段的边界条件直接来自解析潮流生成器，不强行把 TPXO/FES 接入进来
- 第一阶段所有核心代码落在 `algorithms/swe_pinn/` 或其子目录，避免与 `gym_ocean/` 的环境职责混淆
- 第一阶段先不追求“大而全”的算法包结构，只追求**最小可运行闭环**：能训练、能评估、能和基线对比、能喂给 A* 规划器
- 第一阶段必须区分“当前已实现可运行项”和“论文目标实验项”，避免文档先于代码

#### 1.1 补全 SWE-PINN 的数学严密性

**边界条件（最优先修复）：**

```
损失函数应扩展为：
L_total = α_swe · L_SWE      （配置点 PDE 残差）
        + α_data · L_data     （浮标/DVL 稀疏数据）
        + α_coast · L_coast   （岸线无穿透：v·n = 0）
        + α_open · L_open     （开边界：η 或 u 来自 TPXO 先验）
        + α_ic · L_IC         （初始条件，可选）
```

- **岸线边界**：定义海峡两侧的岸线几何，在岸线采样点上强制法向速度为零
- **开边界（第一阶段）**：海峡两端（入口/出口）的水位 η 或法向通量，直接由解析潮流生成器提供；这样可以先验证模型闭环，而不把外部潮汐产品接入问题提前引入
- **开边界（第二阶段）**：再考虑把 TPXO/FES 的调和常数作为外部先验或弱监督，而不是第一阶段的前置依赖
- 有了岸线、开边界与 SWE 约束后，PDE 问题的**可辨识性会显著改善**，并为适定性提供必要条件；但最终是否严格 well-posed，仍取决于采用的 SWE 形式、边界变量选择、初始条件与地形假设，文中不宜下过满结论

**观测算子（第一阶段可简化）：**

在第一阶段使用解析场做 Ground Truth 时，所有数据都是"深度平均流速"，不存在垂向不一致问题。因此第一阶段**跳过**观测算子设计，但在论文中需要写明：

> "本阶段验证使用深度平均的解析潮流场，所有观测点直接提供深度平均的 (u, v)。真实观测场景下的垂向映射问题将在第二阶段处理。"

#### 1.2 实现流场重建基线对照

| 基线方法 | 原理 | 实现难度 | 论文中的角色 |
|---------|------|---------|------------|
| **Zero** | 全零预测 | 已实现 | 当前下界参考 |
| **Climatology** | 训练窗口时间均值 | 已实现 | 当前朴素历史基线 |
| **fair Linear Interp** | 仅使用训练窗口末端或最近时刻的浮标测量做插值 | 已实现 | 当前公平插值基线 |
| **Kriging/GP 空间插值** | 以稀疏浮标数据做高斯过程回归，按空间相关性插值 | 低（sklearn/GPy） | 证明 PINN 的空间外推能力优于纯数据驱动插值 |
| **调和拟合（Harmonic Fitting）** | 在每个浮标独立做 M2+S2 调和分析，空间上线性插值 | 低（scipy.optimize） | 证明 PINN 的 PDE 约束比简单调和回归更好 |
| **纯神经网络（无 PDE）** | 同样的网络结构，去掉 L_SWE，只靠 L_data | 极低（改一行代码） | 证明物理约束的价值（消融实验） |

补充约束：
- `Kriging/GP` 优先实现为**时空基线**，而不是只做静态空间插值；否则对 PINN 不公平
- 四组规划实验尽量复用同一低层运动学/控制执行器，只比较“流场信息来源 + 上层规划策略”，避免把控制器差异混入结论
- 规划层当前默认使用 Time-Expanded A*，不把 DRL 作为第一阶段主线

#### 1.3 A* 路径规划闭环

这部分已在 [documents/swe_pinn/03_experiment_design.md](documents/swe_pinn/03_experiment_design.md) 中定义清楚，核心是搭建 Time-Expanded A*：
- 状态节点 (x, y, t)
- **当前实现**：已支持边代价 `Cost = dt` 与推进能量代理 $E = v_r^3 \cdot dt$
- **关键补充**：若动作空间只有单一对水速度，则能量代价与时间代价同构；因此当前实现已同步加入 `speed_levels`
- 当前可跑对比：Baseline-Straight / SWE-PINN+A* / Oracle+A*
- 目标对比：Baseline-Straight / DVL-Reactive / SWE-PINN+A* / Oracle+A*
- 产出：能耗柱状图 + 航迹叠加图 + PINN 重建误差热力图

`2026-04-09` 第二轮 smoke 已得到首批结果：

| 方法 | 模式 | 航行时间 (h) | Energy proxy |
|------|------|-------------|--------------|
| `Baseline-Straight` | `time` | `24.0000` | `291600.0` |
| `SWE-PINN + A*` | `time` | `3.9869` | `48440.8` |
| `Oracle + A*` | `time` | `4.0000` | `48600.0` |
| `SWE-PINN + A*` | `energy` | `5.3486` | `19254.9` |
| `Oracle + A*` | `energy` | `5.2801` | `19008.3` |

这说明：

- 时间模式会维持约 `4h` 的最短过境策略
- 能量模式会主动降速，接受约 `+34%` 的时间增加，换取约 `60%` 的能量代理下降
- `SWE-PINN` 与 `Oracle` 在两个模式下都已经接近
- 新增的 `DVL-Reactive` 相位 sweep 表明：默认对角穿越任务里，局部反应式基线已经很强
- 中心线穿越任务则开始稳定拉开 `DVL-Reactive` 与 `SWE-PINN + A*`
- 强流多任务统计进一步表明：`centerline / south_lane / north_lane` 在 `energy` 模式下都比 `diagonal` 更有区分度
- 其中 `centerline + max_velocity=1.8` 的聚合结果最干净：`SWE-PINN + A*` 相比 `DVL-Reactive` 的能量代理下降约 `42.9%`，与 `Oracle` 的差距约 `7.9%`
- 当前 `wait` 机制已完成实现和 toy 验证，但在真实默认任务中尚未自然激活

#### 1.4 第一阶段产出清单

- [x] `algorithms/swe_pinn/` 下最小可运行 SWE-PINN 源码重构
- [x] 训练、推理、公平评估基本链路
- [x] 当前规划脚本框架（直线 / `DVL-Reactive` / 真实 `SWE-PINN + A*` / `Oracle + A*`）
- [ ] 激活海岸线边界损失，并接入开边界损失
- [x] 3 个缺失基线方法实现（Kriging/GP 风格、调和拟合、纯 NN）
- [x] 将真实 `TidalPredictor` 接入 `TimeExpandedAStar`
- [x] Time-Expanded A* 规划器（含 `time/energy` 双模式与多档速度）
- [ ] 重建精度评估（RMSE 热力图，不同稀疏度的消融实验）
- [ ] 路径规划收益评估（已补齐强流多任务点；下一步固化多 seed 统计表）
- [ ] 论文 Fig.1-Fig.4（系统流图、误差热力图、航迹对比、能耗柱状图）

---

### 第二阶段：真实观测数据验证（4~6 周）

**目标**：从合成数据过渡到真实观测数据，证明方法的实际有效性。

**风险提示**：
- 该阶段高度依赖数据可得性与数据清洗成本；若 ADCP/HF 雷达数据短期内无法获得，则该阶段时间会显著拉长
- 因此需要保留 fallback：先用公开潮汐产品 + 多站留一验证完成“弱真实”验证，再逐步补充更强观测证据

#### 2.1 数据获取（与第一阶段并行推进）

优先级：
1. 下载 TPXO9/FES2014 目标海域的调和常数（免费，可立即获取）
2. 联系课题组获取多站 ADCP 数据（如有）
3. 尝试获取 HF 雷达数据作为辅助参考

#### 2.2 观测算子设计（此阶段必须解决）

```
ADCP 剖面数据 → 垂向加权平均 → 深度平均 (ū, v̄)
    权重方案：均匀平均 / 基于有效层厚的加权平均 / 结合共址剖面做经验修正

HF 雷达表面流 → 表层流速 (u_s, v_s)
    不默认直接等价为深度平均流
    方案 A：先仅作空间辅助验证，不直接进入主训练损失
    方案 B：若存在共址 ADCP，再标定表层到深度平均的经验映射

DVL 相对流速 → 绝对流速 = DVL_reading + AUV_ground_velocity
    需区分 bottom-track / water-track 模式
    需进行机体系 → ENU 坐标变换，并结合 INS/GPS/航位推算解算环境流速
```

在 PINN 的数据损失中，每种观测源使用不同的观测算子：

$$\mathcal{L}_{data} = \sum_{ADCP} \|H_{adcp}(\hat{u}) - u_{adcp}\|^2 + \sum_{HFR} \|H_{hfr}(\hat{u}) - u_{hfr}\|^2$$

补充说明：
- HF 雷达在没有可靠垂向映射之前，不作为“绝对真值”
- DVL 若无法稳定恢复 ENU 下的环境流速，则只作为在线局部修正信号，不直接参与全域重建精度结论

#### 2.3 验证策略

- **Leave-one-station-out**：从 N 个 ADCP 站中留出 1 个不参与训练，用于独立验证
- TPXO/FES 作为大尺度参考而非绝对真值
- HF 雷达（如有）作为空间覆盖的辅助参考

---

### 第三阶段：在线同化与机载验证（4~6 周）

**目标**：验证 AUV 航行过程中 PINN 在线微调的有效性。

#### 3.1 仿真中的在线同化实验

在 Gym-Ocean 环境中模拟：
1. AUV 启航，PINN 仅有预训练权重（基于历史浮标数据）
2. 每 5 分钟，AUV 的 DVL 提供一个新的 (x, y, t, u, v) 数据点
3. PINN 在线微调 10~20 步
4. A* 规划器用更新后的 PINN 流场重新规划
5. 记录"路径代价随在线更新次数的下降曲线"

实现约束：
- 在线同化阶段依然优先放在 `algorithms/swe_pinn/` 中完成训练、推理与评估逻辑
- `gym_ocean/` 仅提供环境、观测接口和评估场景，不承载 PINN 训练器本体

#### 3.2 硬件实测（为论文提供工程可信度）

在 Jetson Orin NX 或 x86 工控机上实测：
- PINN 单次推理延迟
- 10 步在线微调延迟
- 内存/显存占用

产出一张"嵌入式硬件上的推理/微调耗时表格"，**这张表是 Codex 指出的必要证据**。

---

## 三、关于"线性 SWE 是否够用"的处理策略

**第一阶段：使用线性 SWE，但在论文中写明**

> "本文第一阶段采用线性化 SWE 进行验证，适用于以正压潮汐为主、水深变化平缓的海域。对于存在显著底摩擦和非线性平流的强潮流海峡，可在损失函数中扩展为含底摩擦项 ($-C_d |u| u / H$) 和非线性对流项 ($u \partial u / \partial x + v \partial u / \partial y$) 的完整 SWE，网络结构无需改变。"

**需要强调的现实约束：**

- 扩展到非线性 SWE 不只是“多写两个残差项”，还会连带影响无量纲化、损失平衡、采样策略、训练稳定性与超参数
- 因此线性 SWE 不是“偷懒版”，而是第一阶段为了先建立可验证闭环而做的受控简化
- 若真实海域表现出明显底摩擦、变水深与强非线性平流，则应把“完整 SWE 扩展”视为第二阶段后的专题增强，而不是默认一步到位

**如果后续必须扩展到非线性：**

在 PINN 损失中增加以下项，并同步重新评估训练稳定性与量纲缩放：
- 底摩擦：$F_{friction} = -C_d \frac{\sqrt{u^2+v^2}}{H} \cdot (u, v)$
- 非线性对流：$u \frac{\partial u}{\partial x} + v \frac{\partial u}{\partial y}$（autograd 自动计算）

---

## 四、基线与对比实验矩阵

为避免论文中只证明“PINN 比直线航行更好”而无法回答“为什么一定要用 PINN”，对比实验必须分为三层：流场重建基线、规划层基线、PINN 自身消融。

### 4.1 流场重建基线（必须做）

| 方法 | 类型 | 是否用物理先验 | 是否用稀疏观测 | 角色 |
|------|------|---------------|---------------|------|
| **Harmonic Fitting + Spatial Interpolation** | 传统潮流方法 | ✅ 分潮频率先验 | ✅ | 最强传统潮流基线，回答“简单调和分析是否已经足够” |
| **时空 GP / Kriging** | 纯统计方法 | ❌ | ✅ | 最强纯数据驱动平滑基线，回答“普通插值/回归是否已足够” |
| **Pure NN（无 PDE）** | 神经网络消融 | ❌ | ✅ | 与 PINN 共用网络结构，只去掉 `L_SWE`，回答“提升是否来自物理约束” |
| **SWE-PINN（本文）** | 物理约束神经网络 | ✅ SWE + 边界 + 分潮编码 | ✅ | 主方法 |

说明：
- `Harmonic Fitting` 建议在每个浮标点独立拟合 `M2/S2/K1/...` 分潮，再对振幅/相位或逐时刻流速做空间插值
- `GP/Kriging` 建议优先实现为**时空模型**，而不是只做静态空间插值
- `Pure NN` 必须与 PINN 保持相同输入、相同网络规模、相同训练数据，只移除 PDE/边界物理损失

### 4.2 规划层基线（必须做）

规划层实验必须尽量复用同一个规划器框架和同一个低层执行模型，只改变“流场信息来源”和“是否具备前瞻能力”。

| 方法 | 流场来源 | 是否前瞻 | 角色 |
|------|---------|---------|------|
| **Baseline-Straight** | 无流场信息 | ❌ | 最原始下限，证明忽略流场的代价 |
| **DVL-Reactive** | 当前位置局部测量 | 局部、短视 | 被动反应式基线，证明只靠当前位置感知不够 |
| **Harmonic + A\*** | 调和拟合重建场 | ✅ | 证明传统潮流建模能带来多少规划收益 |
| **GP/Kriging + A\*** | 统计重建场 | ✅ | 证明纯数据驱动重建带来的规划收益 |
| **SWE-PINN + A\*** | PINN 重建场 | ✅ | 主方法 |
| **Oracle + A\*** | 真值流场 | ✅ 完美前瞻 | 理论上限 |

说明：
- 如果第一阶段时间有限，规划层最小组合可以先跑 `Baseline-Straight`、`DVL-Reactive`、`SWE-PINN + A*`、`Oracle + A*`
- 若要支撑“PINN 比传统方法更适合规划”的结论，则必须进一步补 `Harmonic + A*` 和 `GP/Kriging + A*`

### 4.3 PINN 自身消融（强烈建议做）

| 消融项 | 目的 | 优先级 |
|--------|------|--------|
| **PINN w/o PDE（即 Pure NN）** | 证明物理约束的价值 | 🔴 必做 |
| **PINN w/o Fourier / Tidal Encoding** | 证明分潮先验是否真的有效 | 🔴 必做 |
| **PINN w/o Open Boundary Loss** | 证明开边界条件的重要性 | 🟡 建议做 |
| **PINN w/o Coast Boundary Loss** | 证明岸线约束的重要性 | 🟡 建议做 |
| **PINN offline only vs offline + online assimilation** | 证明在线同化是否真的带来收益 | 🔴 必做（第三阶段） |

### 4.4 每个核心问题对应的实验

| 研究问题 | 对应实验 | 主要指标 |
|---------|---------|---------|
| PINN 是否比传统方法重建得更好？ | PINN vs Harmonic vs GP/Kriging vs Pure NN | RMSE, MAE, R², 峰值流速误差, 相位误差 |
| 物理约束和潮汐先验是否真的有效？ | PINN vs Pure NN；PINN vs PINN w/o Fourier；PINN vs w/o BC | RMSE, 时间外推误差, 边界附近误差 |
| 更好的重建是否真的能转化成更好的规划？ | Harmonic/GP/PINN/Oracle 分别喂给同一个 A* | 总能耗, 任务时间, 路径长度, 到达率 |
| 在线同化是否真的有增益？ | offline only vs online assimilation | 沿航程误差下降曲线, 累计能耗下降曲线 |

### 4.5 推荐实验矩阵

**第一阶段最小可发表组合：**
- 当前可直接运行：
  - 流场重建：`Zero`、`Climatology`、`fair Linear Interp`、`SWE-PINN`
  - 路径规划：`Baseline-Straight`、`mock PINN + A*`、`Oracle + A*`
- 第一阶段需优先补齐：
  - 流场重建：`Pure NN`
  - 规划：真实 `SWE-PINN + A*`
  - 消融：`PINN w/o Fourier`

**实际执行顺序（按代码恢复难度排序）：**
1. 用当前 `train_tidal_pinn.py` / `evaluate_pinn.py` 跑通训练与公平评估
2. 补 `Pure NN` 消融
3. 将真实 `TidalPredictor` 接入 `run_optimal_planning_comparison.py`
4. 再补 `Harmonic`、`GP/Kriging`
5. 最后补 `DVL-Reactive` 与能量代价版本规划器

**第二阶段增强组合：**
- 规划层补充：`Harmonic + A*`、`GP/Kriging + A*`
- 边界消融：`PINN w/o Open Boundary Loss`、`PINN w/o Coast Boundary Loss`
- 真实数据验证：`Leave-one-station-out`、`TPXO/FES 外部参考`、`HF 雷达辅助验证`

### 4.6 实验维度建议

每组核心方法不应只在单一设置下测试，建议至少覆盖以下维度：

| 维度 | 建议取值 | 作用 |
|------|---------|------|
| 观测稀疏度 | 3 / 5 / 8 站 | 检验对稀疏观测的鲁棒性 |
| 噪声水平 | 低 / 中 / 高 | 检验对观测噪声的敏感性 |
| 时间外推长度 | 12 h / 24 h / 48 h | 检验长期预测能力 |
| 潮流复杂度 | M2；M2+S2；M2+S2+K1 | 检验对多分潮叠加的建模能力 |
| 在线更新频率 | 无更新 / 10 min / 5 min | 检验在线同化收益 |

---

## 五、优先级排序（从今天开始做什么）

```
紧急且重要（本周）：
  1. 用 `algorithms/swe_pinn/train_tidal_pinn.py` 与 `evaluate_pinn.py` 固化当前基线结果
  2. 实现 `Pure NN` 消融，补上真正的第一组物理约束对比
  3. 将真实 `TidalPredictor` 接入 `run_optimal_planning_comparison.py`
  4. 激活海岸线边界损失，并为开边界损失预留接口

重要不紧急（未来 2~3 周）：
  5. 实现其余基线方法（优先时空 GP/Kriging、调和拟合）
  6. 将规划器从时间代价扩展到能量代价
  7. 跑完四组对比实验，产出论文核心图表

并行推进：
  8. 下载 TPXO9/FES 数据，验证其作为边界先验或外部参考的可用性
  9. 联系课题组询问 ADCP 数据可得性
  10. 明确 DVL/ADCP/HF 雷达三类观测的测量方程与数据质量要求
```
