---
title: 组会汇报PPT文案内容（2026年1月版）
version: 2.2.0
created: 2026-01-19
updated: 2026-01-20
author: 王子豪
status: draft
---

# 组会汇报PPT文案内容（2026年1月版）

> 说明：本文档为每页PPT提供可直接使用的文案内容，涵盖Gym-Ocean平台完成状态及两个研究方向的最新进展。

---

## Slide 0｜封面

**主标题**
```
Gym-Ocean：AUV导航/控制强化学习仿真平台
及两项研究进展汇报
```

**副标题**
```
✅ 平台开发完成 | 🔬 Safe RL地形跟踪 | 🔬 PINN-DRL涡流导航
```

**页脚信息**
```
汇报人：王子豪 | 课题组 | 2026-01-19
```

**开场话术（15秒）**
> Gym-Ocean平台开发已基本完成，正在推进两个研究方向：基于Safe RL的地形跟踪控制，以及基于PINN-DRL的涡流环境导航。

---

## Slide 1｜本阶段内容

**标题**
```
本阶段工作：两条研究主线推进
```

**内容**
```
1. Gym-Ocean 仿真平台开发基本完成，为后续研究提供统一实验基础。

2. 研究方向A：基于安全约束课程学习(CACRL)的AUV地形跟踪控制
   已完成基础训练(Stage 1-3)和泛化测试，Safe RL核心算法设计完成、待实现。

3. 研究方向B：基于PINN-DRL的AUV涡流环境自适应导航
   PINN模块和RL集成框架实现完成，对比实验设计完成、待运行。
```

---

## Slide 2｜目录

**标题**
```
汇报内容
```

**目录项**
```
1. 研究方向A：Safe RL地形跟踪
   问题定义 / CACRL方法 / 实验进展

2. 研究方向B：PINN-DRL涡流导航
   创新点 / 技术方案 / 实验设计

3. 时间规划与需要的支持
```

**过渡话术**
> 平台开发已基本完成（上次汇报），本次重点介绍两个研究方向的进展。

---

## Slide 3｜平台状态（简要）

**标题**
```
Gym-Ocean平台：开发完成 ✅
```

**已完成能力**
```
• 6类任务环境 + 多尺度环境要素（洋流/地形/障碍）
• NTNU + Remus100 载具模型
• 训练/评估/可视化管线
• 单元测试 + 集成测试 + 完整文档
```

**为本阶段研究提供**
```
• TerrainFollowingEnv → 研究方向A (Safe RL)
• TrajectoryTrackingEnv + 涡流预设 → 研究方向B (PINN-DRL)
• Safe RL Wrapper / PINN Wrapper 扩展接口
```

---

## Slide 4｜研究方向概览

**标题**
```
两个研究方向：不同问题，共享平台
```

**研究方向A：Safe RL地形跟踪**
```
📋 问题：AUV贴地航行的安全约束满足
📋 方法：约束感知课程学习 (CACRL)
📋 创新：
   • 显式安全约束建模（CMDP）
   • 双维度课程（地形难度×约束严格度）
   • 地形感知动态约束
📋 目标期刊：Ocean Engineering
```

**研究方向B：仿生流梯度感知导航**
```
📋 问题：AUV在未知涡流环境中的导航
📋 方法：仿生流梯度感知 + 在线自适应PINN + DRL
📋 创新：
   • 仿生流梯度感知（类似鱼类侧线系统）
   • 在线自适应PINN（运行时持续学习）
   • 涡度感知状态特征（15维流场特征）
📋 目标期刊：Ocean Engineering
```

---

## Slide 5｜研究方向A：研究背景

**标题**
```
Safe RL地形跟踪：研究背景
```

**应用需求**
```
海底勘探、管线巡检、地形测绘 → 需要AUV贴近海底飞行
• 海底管线巡检：全球超过100万公里海底管线需要定期检查
• 海底测绘：高分辨率地形数据采集需要近距离观测
• 核心挑战：复杂地形下的安全性保证（碰撞=任务失败+设备损失）
```

**传统方法局限**
```
| 方法      | 优点           | 局限性                    |
|----------|----------------|--------------------------|
| PID      | 简单、稳定      | 难以处理复杂非线性地形      |
| MPC      | 预测能力强      | 依赖精确模型、计算复杂      |
| LOS导引   | 直观、易实现    | 缺乏高度自适应能力         |
共同问题：难以在复杂地形下同时保证性能和安全
```

**DRL方法的进展与问题**
```
DRL优势：
• 端到端学习，自动特征提取
• 能处理复杂非线性系统
• 已在AUV路径跟踪中取得成功 [Woo 2019, Hadi 2022]

DRL问题：
• 奖励惩罚（软约束）不能保证安全
• 训练过程中大量不安全探索
• 地形跟踪的失败代价是不可逆的碰撞 → 需要Safe RL
```

---

## Slide 6｜研究方向A：问题定义

**标题**
```
Safe RL地形跟踪：任务定义与问题建模
```

**任务定义**
```
地形跟踪(Terrain Following)：AUV沿预定航路在复杂海底地形上方
保持恒定离底高度(clearance)飞行

目标：跟踪贴地航路 + 保持安全高度 + 最小能耗
约束：不碰撞海底地形（h(t) ≥ h_min）
```

**CMDP建模（受约束马尔可夫决策过程）**
```
max  E[Σγ^t r(s_t, a_t)]        # 最大化累积奖励
s.t. E[Σγ^t c(s_t, a_t)] ≤ d    # 约束成本不超过阈值d

状态 s: [位置(3), 速度(3), 姿态(3), 航向误差(2), 
        地形净空(1), 地形梯度(1), 路径信息]
动作 a: [俯仰舵δs, 方向舵δr]
奖励 r: R_tracking + R_smoothness + R_energy
约束 c: c(s) = 1 if clearance < h_min else 0
```

**为什么需要Safe RL？**
```
| 对比维度     | 普通DRL          | Safe RL（本研究）    |
|-------------|------------------|---------------------|
| 问题本质    | 无约束优化        | 受约束优化(CMDP)     |
| 失败代价    | 偏离路径（可恢复） | 碰撞地形（不可逆）    |
| 安全建模    | 奖励惩罚（软约束） | 显式约束（硬约束）    |
| 算法选择    | PPO/SAC          | Lagrangian PPO/CPO  |
```

---

## Slide 7｜研究方向A：CACRL方法

**标题**
```
约束感知课程学习框架 (CACRL)
```

**核心创新：双维度课程**
```
维度1 - 地形难度递增:
  Stage 1: 平坦地形
  Stage 2: 斜坡地形
  Stage 3: 岩石地形
  Stage 4: 复杂地形（高密度岩石）
  Stage 5: 复杂地形 + 海流

维度2 - 约束严格度递增:
  Stage 1: h_min=10m, cost_limit=0.20 (宽松)
  Stage 2: h_min=7m,  cost_limit=0.10 (中等)
  Stage 3: h_min=5m,  cost_limit=0.05 (严格)
  Stage 4: h_min=4m,  cost_limit=0.02 (较严)
  Stage 5: h_min=3m,  cost_limit=0.01 (最严)
```

**地形感知动态约束（核心创新）**
```python
# 动态安全距离 = 基础距离 × (1 + 地形梯度增益) + 速度裕度
dynamic_safe_distance = h_min * (1 + k_grad * terrain_gradient)
                      + velocity * reaction_time

# 多级约束成本
if clearance < h_min:           return 1.0   # 硬约束违反
elif clearance < dynamic_safe:  return 0.5   # 软约束违反
else:                           return 0.0   # 安全
```

**Lagrangian PPO**
```
max J(π) - λ × (C(π) - d)
• 策略优化目标与约束解耦
• 拉格朗日乘数λ自动更新: λ = max(0, λ + lr_λ × (C(π) - d))
```

---

## Slide 8｜研究方向A：实验进展

**标题**
```
Safe RL地形跟踪：实验进展
```

**已完成 ✅**
```
| 实验                  | 状态           | 结果           |
|----------------------|---------------|----------------|
| Stage 1 (平坦) 训练   | ✅ 收敛        | 奖励 397.76    |
| Stage 2 (斜坡) 训练   | ✅ 收敛        | 奖励 573.14    |
| Stage 3 (岩石) 训练   | ✅ 收敛        | 奖励 552.41    |
| 跨场景泛化测试        | ✅ 完成        | 5×5矩阵        |
| Stage 4-5 问题诊断    | ✅ 分析完成    | 已定位原因      |
| 环境验证方案设计       | ✅ 完成        | 5阶段验证流程   |
```

**待完成 🕒（按优先级排序）**
```
| 任务                      | 优先级 | 预计时间 | 说明              |
|--------------------------|--------|----------|-------------------|
| Safe RL 环境改造          | P0     | 1-2天    | 添加约束成本信号    |
| Lagrangian PPO 实现       | P0     | 2-3天    | 核心算法           |
| CACRL 课程训练            | P0     | 3-4天    | 双维度课程         |
| Safe RL vs 普通RL 对比    | P0     | 2-3天    | 核心实验           |
| PID+LOS 基线对比          | P0     | 2-3天    | 体现RL优势         |
| 约束满足率分析            | P0     | 1-2天    | Safe RL核心指标    |
| 多种子统计               | P1     | 2-3天    | ≥3 seeds          |
| SMC 滑模控制基线          | P1     | 2-3天    | 增加基线对比       |
| 消融实验                 | P1     | 2-3天    | 约束设计消融       |
```

---

## Slide 9｜研究方向A：预期成果

**标题**
```
Safe RL地形跟踪：预期论文成果
```

**核心实验表格（预期）**
```
Table: Safe RL vs Baselines on Terrain Following (mean ± std, 20 episodes × 5 seeds)

| Method      | Flat        | Slope       | Rocky       | Complex     | Full        |
|-------------|-------------|-------------|-------------|-------------|-------------|
|             | e_h↓  CSR↑  | e_h↓  CSR↑  | e_h↓  CSR↑  | e_h↓  CSR↑  | e_h↓  CSR↑  |
| PID-ALT     | --    --    | --    --    | --    --    | --    --    | --    --    |
| LOS-PID     | --    --    | --    --    | --    --    | --    --    | --    --    |
| SMC         | --    --    | --    --    | --    --    | --    --    | --    --    |
| PPO (RS)    | --    --    | --    --    | --    --    | --    --    | --    --    |
| LPPO (ours) | --    --    | --    --    | --    --    | --    --    | --    --    |
| LPPO-C      | --    --    | --    --    | --    --    | --    --    | --    --    |

e_h: Height Error (m), CSR: Constraint Satisfaction Rate (%)
Bold: best; Underline: second best
```

**安全指标（Safe RL 核心）**
```
| 指标                  | 符号   | 说明                          |
|----------------------|--------|------------------------------|
| 约束满足率            | CSR    | 满足约束的时间步比例 (%)       |
| 碰撞率               | CR     | 碰撞episode比例 (%)           |
| 平均约束违反程度       | v̄      | 违反时的平均超出量 (m)         |
| 最小离底高度          | h_min  | 整个episode最小clearance (m)  |
```

**关键图表**
```
Fig.1  系统架构图（含Safe RL）
Fig.2  CACRL双维度课程示意图
Fig.3  Safe RL vs 普通RL 训练曲线
Fig.4  约束满足率随训练变化
Fig.5  Safe RL vs 传统方法性能对比
Fig.6  泛化矩阵热力图
Fig.7  3D轨迹可视化（标注安全边界）
```

---

## Slide 10｜研究方向B：研究背景

**标题**
```
仿生流梯度感知导航：研究背景
```

**涡流环境挑战**
```
真实海洋中涡旋场的特点：
• 复杂性：多尺度涡旋结构（大尺度洋流→中尺度涡旋→小尺度湍流）
• 时变性：涡旋位置、强度持续变化
• 不可预测性：难以提前获取精确流场信息

对AUV的影响：
• 轨迹偏离：涡流可使AUV偏离航线数十米
• 姿态干扰：涡旋旋转力矩影响航向稳定
• 能耗增加：逆流航行能耗可增加50%以上
```

**现有方法局限**
```
| 方法              | 优点           | 局限性                    |
|------------------|----------------|--------------------------|
| 数值模型(ROMS等)  | 物理准确        | 计算慢、需边界条件         |
| 数据驱动模型      | 学习能力强      | 缺乏物理一致性            |
| 静态PINN         | 物理约束+数据   | **无法适应新环境**        |
```

**仿生启发：鱼类侧线系统**
```
鱼类如何感知水流？
• 神经丘(Neuromast)：感知局部流速
• 毛细胞阵列：感知流速梯度
• 运河系统：检测涡旋存在

→ 启发我们设计"虚拟侧线"：
  PINN重建流场 + 提取流速/梯度/涡度特征
```

---

## Slide 11｜研究方向B：问题定义

**标题**
```
仿生流梯度感知导航：任务定义与问题建模
```

**任务定义**
```
未知洋流环境导航：AUV在未知/时变涡流场中执行轨迹跟踪任务

目标：最小化轨迹跟踪误差 min ||p(t) - p_ref(t)||
挑战：
  • 涡流场 V(x,y,z,t) 事先未知
  • 涡旋位置、强度持续变化
  • 仅有局部传感器测量（DVL）
```

**仿生流梯度感知状态空间**
```
类比鱼类侧线系统设计15维流场特征：

| 生物结构      | 功能          | 我们的设计      | 维度 |
|--------------|---------------|----------------|------|
| 神经丘        | 感知局部流速   | PINN流速预测    | 3D   |
| 毛细胞阵列    | 感知流速梯度   | 自动微分求梯度   | 9D   |
| 运河系统      | 检测涡旋       | 涡度 ω=∇×u     | 3D   |

状态 s = [基础状态(~20D), 流速(3D), 梯度(9D), 涡度(3D)]
```

**核心创新点**
```
| 对比维度     | 参考论文（静态PINN） | 本文（自适应PINN）   |
|-------------|---------------------|---------------------|
| PINN角色    | 离线预训练，固定使用   | 在线持续学习         |
| 环境假设    | 已知/可预测洋流       | 未知/时变洋流        |
| 适应能力    | 无法适应新环境        | 实时适应新环境       |
| 传感器利用  | 仅用于控制           | 同时用于PINN更新     |
```

---

## Slide 12｜研究方向B：技术方案

**标题**
```
Bio-inspired Flow Gradient Sensing Framework
```

**整体框架（建议绘制流程图）**
```
┌─────────────────────────────────────────────────────────────────┐
│                    System Architecture                          │
├─────────────────────────────────────────────────────────────────┤
│                                                                 │
│   ┌──────────┐      ┌─────────────────┐      ┌──────────────┐  │
│   │   DVL    │ ───► │  Online Adaptive │ ───► │  15-dim Bio- │  │
│   │ Sensor   │      │      PINN        │      │  inspired    │  │
│   │(流速测量) │      │  (流场重建+预测)  │      │  Features    │  │
│   └──────────┘      └─────────────────┘      └──────┬───────┘  │
│        │                    ▲                        │          │
│        │                    │                        ▼          │
│        │             ┌──────┴──────┐          ┌──────────────┐  │
│        └────────────►│ Fine-tune   │          │   SAC/PPO    │  │
│           (反馈更新)  │ Last Layer  │          │   Policy     │  │
│                      └─────────────┘          └──────────────┘  │
│                                                                 │
└─────────────────────────────────────────────────────────────────┘
```

**核心技术1：FlowFieldPINN**
```
输入: (x, y, z, t)  →  神经网络  →  输出: (u, v, w, p)
                        ↓
                   物理约束损失
              ┌─────────┴─────────┐
              │                   │
        Navier-Stokes        Continuity
        ∂u/∂t + u·∇u = ...   ∇·u = 0
        (动量守恒)            (质量守恒)

→ 物理约束保证预测的流场满足流体力学规律
```

**核心技术2：仿生流梯度感知特征（15维）**
```
┌──────────────┬──────────────────┬────────────────────┐
│  鱼类侧线     │   我们的设计      │    物理意义        │
├──────────────┼──────────────────┼────────────────────┤
│  神经丘       │   流速 (u,v,w)   │  瞬时洋流速度      │
│  (Neuromast) │      3维         │                    │
├──────────────┼──────────────────┼────────────────────┤
│  毛细胞阵列   │   流速梯度        │  洋流空间变化率    │
│  (Hair Cell) │  (∂u/∂x,...)     │  → 可预判流场变化  │
│              │      9维         │                    │
├──────────────┼──────────────────┼────────────────────┤
│  运河系统     │   涡度 (ωx,ωy,ωz)│  **直接指示涡旋**  │
│  (Canal)     │      3维         │  → 涡流环境关键    │
└──────────────┴──────────────────┴────────────────────┘

涡度 = 流场旋转强度 = ∇ × u
```

**核心技术3：在线自适应机制**
```
传统PINN:  离线训练 → 固定使用 → 无法适应新环境 ✗

本文方法:  
  运行时每10步：
  1. DVL获取当前位置真实流速
  2. 用测量数据微调PINN最后一层
  3. 更新后的PINN预测流场特征
  
  → 实时适应未知/变化的流场 ✓
  → 无需重新训练整个网络 ✓
  → 保持物理一致性（仅调最后层）✓
```

**与RL的集成**
```
观测空间扩展：
  原始状态 (~20维)           PINN特征 (15维)
  ┌────────────────┐    +    ┌────────────────┐
  │ 位置、速度      │         │ 流速 (3维)      │
  │ 姿态、目标误差  │         │ 梯度 (9维)      │
  │ ...            │         │ 涡度 (3维)      │
  └────────────────┘         └────────────────┘
           ↓                        ↓
        ──────────────────────────────
                      │
                      ▼
              SAC Policy (Actor-Critic)
                      │
                      ▼
              Control Output [δr, δs, n]
```

**算法1：基于仿生流梯度感知的在线自适应PINN-DRL**
```
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
算法1：在线自适应PINN-DRL导航算法
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
输入：预训练PINN θ_pinn，策略网络 π_θ，适应间隔 K
输出：训练后的策略 π_θ*

 1:  初始化经验回放池 D，PINN模型 θ_pinn
 2:  for 回合 = 1 to N do
 3:      重置环境，获取初始状态 s_0
 4:      for t = 0 to T do
 5:          ╔═══════════════════════════════════════════════════╗
 6:          ║  步骤1：仿生流梯度特征提取                          ║
 7:          ╚═══════════════════════════════════════════════════╝
 8:          (u, v, w, p) ← PINN(x_t, y_t, z_t, t; θ_pinn)  // 流速预测
 9:          ∇u ← 自动微分(PINN, [x,y,z])                   // 9维梯度
10:          ω ← 计算涡度(∇u)                               // ω = ∇ × u
11:          f_bio ← 拼接([u,v,w], ∇u, ω)                   // 15维仿生特征
12:          
13:          ╔═══════════════════════════════════════════════════╗
14:          ║  步骤2：强化学习决策                               ║
15:          ╚═══════════════════════════════════════════════════╝
16:          s_aug ← 拼接(s_t, f_bio)                       // 状态增强
17:          a_t ← π_θ(s_aug)                               // 采样动作
18:          s_{t+1}, r_t ← 环境.执行(a_t)
19:          存储 (s_aug, a_t, r_t, s'_aug) 至 D
20:          
21:          ╔═══════════════════════════════════════════════════╗
22:          ║  步骤3：在线PINN自适应                ║
23:          ╚═══════════════════════════════════════════════════╝
24:          if t mod K == 0 then
25:              v_测量 ← DVL传感器.获取流速(x_t, y_t, z_t)
26:              v_噪声 ← v_测量 + N(0, σ²)                  // 传感器噪声
27:              // 仅微调最后一层，保持物理约束
28:              L_适应 ← ||PINN(x_t, y_t, z_t, t) - v_噪声||²
29:              θ_pinn^{最后层} ← θ_pinn^{最后层} - η∇L_适应
30:          end if
31:      end for
32:      
33:      ╔═══════════════════════════════════════════════════════╗
34:      ║  步骤4：策略更新（SAC算法）                            ║
35:      ╚═══════════════════════════════════════════════════════╝
36:      从 D 采样小批量数据
37:      使用SAC目标函数更新 π_θ
38:  end for
39:  return π_θ*
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
```

**算法2：涡度计算函数**
```
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
函数 计算涡度(∇u):
    // 输入：流速梯度 ∇u = [∂u/∂x, ∂u/∂y, ∂u/∂z, 
    //                    ∂v/∂x, ∂v/∂y, ∂v/∂z,
    //                    ∂w/∂x, ∂w/∂y, ∂w/∂z]
    
    ωx ← ∂w/∂y - ∂v/∂z    // 涡度x分量（绕x轴旋转）
    ωy ← ∂u/∂z - ∂w/∂x    // 涡度y分量（绕y轴旋转）
    ωz ← ∂v/∂x - ∂u/∂y    // 涡度z分量（绕z轴旋转）
    
    return ω = [ωx, ωy, ωz]
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
```

**伪代码说明**
```
核心创新点在算法中的体现：

① 仿生特征提取（第8-11行）
   • PINN预测流速 (u,v,w) → 对应鱼类神经丘
   • 自动微分求梯度 ∇u    → 对应毛细胞阵列
   • 计算涡度 ω = ∇×u     → 对应运河系统（直接指示涡旋）

② 在线自适应（第24-30行）⭐核心创新
   • 周期性利用DVL测量微调PINN
   • 仅更新最后一层，保持物理约束不被破坏
   • 关键参数：K=10（适应间隔），η=1e-4（学习率）

③ 实验对比组设置
   • 静态PINN：跳过第24-30行（无在线适应）
   • Baseline：跳过第8-11, 16行（无流场信息）
   • Oracle：第8-11行用真实流速替代PINN预测（性能上界）
```

---

## Slide 13｜研究方向B：实验设计

**标题**
```
仿生流梯度感知导航：实验设计
```

**实验1：RL性能对比（P0核心）**

```
| 方法             | 状态特征           | 说明              |
|-----------------|-------------------|-------------------|
| Baseline        | 原始状态 (~20D)    | 无流场信息         |
| Oracle          | +真实流速 (3D)     | 性能上界           |
| PINN-Velocity   | +PINN流速 (3D)     | 仅速度             |
| **PINN-Full**   | +PINN特征 (15D)    | **含涡度（仿生）** |

评估指标：轨迹RMSE↓, 成功率↑, 能耗效率↑
```

**实验2：在线适应验证（P0核心创新）**

```
| 测试场景    | 训练环境         | 测试环境           | 验证目标     |
|------------|-----------------|-------------------|-------------|
| 涡旋增加    | eddy_rich (6个)  | extreme_eddy (10个) | 泛化能力    |
| 跨域迁移    | moderate        | eddy_rich          | 在线适应价值 |

预期结果：
• 自适应PINN：性能保持率 > 85%
• 静态PINN：性能保持率 < 70%（下降30%+）
```

**实验3：涡度特征消融（P0）**

```
| 配置          | 特征        | 维度 | 目的       |
|--------------|-------------|------|-----------|
| Velocity Only | u,v,w       | 3D   | 基准       |
| +Gradient    | +∂u/∂x,...  | 12D  | 梯度价值   |
| +Vorticity   | +ωx,ωy,ωz   | 15D  | 涡度价值   |

预期：涡度特征带来10-20%性能提升
```

---

## Slide 14｜研究方向B：实验进展

**标题**
```
PINN-DRL涡流导航：实验进展
```

**已完成 ✅**

| 模块                 | 状态     | 备注               |
| -------------------- | -------- | ------------------ |
| PINN网络架构         | ✅ 完成   | 5层×256, Tanh激活  |
| 物理约束损失         | ✅ 完成   | NS方程+连续性约束  |
| RL集成Wrapper        | ✅ 完成   | 状态扩展+在线适应  |
| 涡流预设配置         | ✅ 完成   | eddy_rich, extreme |
| 实验框架设计         | ✅ 完成   | 5组对比实验        |
| PINN训练 (eddy_rich) | 部分完成 |                    |
| RL对比实验           | 部分完成 |                    |
|                      |          |                    |



**进行中 🕒**

| 任务                 | 状态     | 预计时间   |
| -------------------- | -------- | ---------- |
| PINN训练 (eddy_rich) | ⏳ 进行中 | 30分钟     |
| RL对比实验           | ⏳ 待补充 | 每组~6小时 |
| 结果分析与可视化     | ❌ 待完成 | 1-2天      |

**关键验证点**

```
1. 涡度特征比仅速度特征提升 10-20% 性能
2. 在线适应在环境变化时保持 85%+ 性能
3. 静态PINN在新环境性能下降 30%+
```

---

## Slide 15｜两个方向对比

**标题**
```
两个研究方向：对比与互补
```

**对比表**
```
| 维度        | Safe RL地形跟踪          | 仿生流梯度感知导航        |
|------------|------------------------|-----------------------|
| 核心问题    | 安全约束满足             | 未知环境适应            |
| 环境挑战    | 复杂地形                | 涡流扰动               |
| 核心创新    | CACRL双维度课程          | 仿生流梯度感知+在线PINN  |
| 方法亮点    | 地形感知动态约束          | 涡度感知状态特征         |
| RL算法     | Lagrangian PPO          | SAC                   |
| 关键指标    | 约束满足率、碰撞率        | 轨迹RMSE、适应速度       |
| 平台任务    | TerrainFollowing        | TrajectoryTracking    |
| 进度       | 基础训练完成，Safe待做    | 框架完成，实验待跑        |
```

**共享基础设施**
```
• Gym-Ocean环境框架
• 多尺度洋流系统
• 训练/评估管线
• 可视化工具
```

---

## Slide 16｜时间规划

**标题**
```
时间规划：两条主线并行推进
```

**研究方向A：Safe RL地形跟踪（5周详细计划）**
```
Week 1: Safe RL 实现与基线准备
├── Day 1-2: 环境改造（添加 cost 信号）
├── Day 3-4: Lagrangian PPO 实现与调试
├── Day 5-6: CACRL 课程管理器
└── Day 7: LOS-PID 基线实现

Week 2: 核心训练
├── Day 8-9: LPPO Stage 1-2 训练
├── Day 10-11: LPPO Stage 3-4 训练
├── Day 12-13: PPO-RS 对比训练
└── Day 14: 基线方法评估

Week 3: 实验执行与分析
├── Day 15-16: Safe RL vs 普通RL 对比实验
├── Day 17-18: 消融实验（约束设计 + 课程策略）
├── Day 19: 泛化实验
└── Day 21: 结果分析与可视化

Week 4-5: 论文写作
├── Day 22-23: Introduction + Related Work
├── Day 24-25: Methodology (重点: Safe RL + CACRL)
├── Day 26-28: Experiments + Results
├── Day 29-30: Discussion + Conclusion
└── Day 31-35: 图表完善 + 投稿准备
```

**研究方向B：PINN-DRL涡流导航（3周）**
```
Week 1: PINN训练 + RL实验
├── 完成eddy_rich PINN训练
├── 5组对比实验
└── 泛化测试

Week 2: 结果分析
├── 性能对比表
├── 在线适应分析
└── 可视化

Week 3: 论文准备
```

---

## Slide 17｜论文写作进度

**标题**
```
论文写作进度：Safe Curriculum Learning
```

**研究方向A：Safe RL地形跟踪（Ocean Engineering投稿）**
```
论文标题：Safe Curriculum Learning for Constrained AUV Navigation
论文模板：Elsevier CAS 单栏模板 (cas-sc)

论文结构与进度：
| 章节                    | 状态    | 内容要点                       |
|------------------------|---------|-------------------------------|
| Abstract               | ✅ 完成  | 问题-SCL方法-实验-结论 (200词)   |
| 1. Introduction        | ✅ 完成  | AUV地形跟踪挑战→Safe RL局限→SCL |
| 2. Related Work        | ✅ 完成  | 经典控制/RL/Safe RL/课程学习    |
| 3. Problem Formulation | ✅ 完成  | 6-DOF动力学、CMDP建模、约束定义  |
| 4. Methodology         | ✅ 完成  | PCT渐进约束收紧 + ATR自适应速率  |
| 5. Experimental Setup  | 🟡 占位  | gym-ocean环境、对比方法         |
| 6. Results             | 🟡 占位  | **需补充实验数据**              |
| 7. Discussion          | 🟡 占位  | 有效性条件、局限性              |
| 8. Conclusion          | 🟡 占位  |                               |

当前进度：方法论部分已完成，待补充实验结果
```

**核心方法已写入论文（Algorithm 1）**
```
Safe Curriculum Learning (SCL) 核心机制：

1. Progressive Constraint Tightening (PCT):
   d(t) = d_final + (d_init - d_final) · α(t/T)
   支持4种衰减函数: Linear/Quadratic/Exponential/Cosine

2. Adaptive Tightening Rate (ATR):
   根据约束满足率ρ动态调整课程进度：
   • ρ > 0.95: 加速课程 (β_acc倍)
   • ρ < 0.50: 减速/回退 (β_dec倍)
   • 其他: 正常进度

3. 与Safe RL集成:
   L(π,λ) = J_R(π) - λ(J_C(π) - d_l)
   SCL仅调整d_l，不修改PPO-Lagrangian核心更新
```

**研究方向B：仿生流梯度感知导航（待启动）**
```
论文标题：Bio-inspired Flow Gradient Sensing with Online Adaptive 
         PINN for AUV Navigation in Unknown Currents
论文模板：Elsevier CAS 单栏模板 (cas-sc)
当前状态：论文规划完成，待完成实验后开始撰写
```

**论文文件位置**
```
paper/
├── cacrl-terrian-following/     # Safe RL 论文 (进行中)
│   ├── cacrl.tex                # 主文件 ← 当前编辑
│   ├── cas-refs.bib             # 参考文献
│   └── out/cacrl.pdf            # 编译输出
│
└── pinn-bio-inspired/           # PINN 论文（待创建）
```

---

## Slide 18｜下次组会可交付

**标题**
```
下次组会可交付成果（2周内）
```

**研究方向A：Safe RL地形跟踪**
```
📊 Lagrangian PPO 实现并完成 Stage 1-2 训练
📈 Safe RL vs PPO-RS 初步对比曲线
   • 约束满足率
   • 训练奖励
```

**研究方向B：PINN-DRL涡流导航**
```
📊 5组对比实验完成
   • baseline / oracle / pinn_velocity / pinn_full / pinn_adaptive
📈 主实验结果表
   • 轨迹RMSE
   • 成功率
   • 能耗效率
📉 在线适应 vs 静态PINN 对比
```

**可视化**
```
🎬 涡流环境3D轨迹动画
🖼️ 地形跟踪安全边界可视化
```

---

## Slide 19｜当前问题与风险

**标题**
```
当前问题与风险
```

**研究方向A风险**
```
1. Lagrangian PPO 调参难度
   • 拉格朗日乘数学习率敏感
   • 约束与性能平衡需要调试

2. Stage 4 障碍物场景挑战
   • 已知 Stage 4-5 训练不稳定
   • 可能需要更细粒度的课程
```

**研究方向B风险**
```
1. PINN预测精度
   • 复杂涡流场可能难以完全捕捉
   • 需要足够的训练数据

2. 在线适应稳定性
   • 持续微调可能导致灾难性遗忘
   • 需要控制适应频率和幅度
```

**通用风险**
```
• GPU资源：多实验并行需要排期
• 时间压力：两个方向并行可能分散精力
```

---

## Slide 20｜需要组内反馈/资源

**标题**
```
需要组内反馈/资源
```

**优先级确认**
```
1. 两个方向是否同时推进？还是先专注一个？
   • 方向A (Safe RL): 更成熟，离投稿更近
   • 方向B (PINN-DRL): 创新性更强，实验待验证

2. 目标期刊/会议建议
   • 方向A: Ocean Engineering (IF~5.0)
   • 方向B: 待定
```

**技术反馈**
```
3. Safe RL 算法选择
   • Lagrangian PPO vs CPO vs 其他？

4. PINN-DRL 实验设计
   • 对比基线是否充分？
   • 涡流场设置是否合理？
```

**资源需求**
```
5. GPU排期
   • 方向A: ~10天训练
   • 方向B: ~5天训练
```

---

## Slide 21｜总结

**标题**
```
总结：平台完成 + 两条研究主线启动
```

**平台状态**
```
✅ Gym-Ocean开发基本完成
✅ 支持两个研究方向的实验需求
✅ 可复现的训练/评估/可视化管线
```

**研究进展**
```
🔬 Safe RL地形跟踪
   • 基础训练完成 → Safe RL待实现 → 预计5周完成论文

🔬 PINN-DRL涡流导航
   • 框架完成 → 实验待跑 → 预计3周完成实验
```

**下一步**
```
1. 下次组会交付两个方向的初步实验结果
2. 确定优先级后专注推进
```

---

## 附录A：Safe RL 核心代码结构

**文件结构**
```
gym_ocean/
├── envs/
│   └── safe_terrain_following_env.py  # 带cost的环境
│
├── config/terrain_following/
│   ├── defaults.yaml
│   └── curriculum/
│       ├── stage1_basic.yaml    # 平坦地形
│       ├── stage2_slope.yaml    # 斜坡地形
│       ├── stage3_rocky.yaml    # 岩石地形
│       ├── stage4_complex.yaml  # 复杂地形（高密度岩石）
│       └── stage5_full.yaml     # 复杂地形 + 中等海流
│
baselines/
├── algorithms/
│   └── lagrangian_ppo.py              # Lagrangian PPO
├── curriculum/
│   └── cacrl_manager.py               # CACRL管理器
├── classical/terrain_following/
│   ├── los_pid.py                     # LOS + PID 基线
│   └── smc.py                         # 滑模控制基线
└── safe_rl/
    └── train.py                       # Safe RL训练脚本
```

**约束成本函数**
```python
def compute_constraint_cost(clearance, terrain_gradient, velocity):
    # 静态约束：绝对最小高度
    static_violation = clearance < h_min
    
    # 动态约束：地形感知安全距离
    dynamic_safe_distance = h_min * (1 + k_grad * terrain_gradient)
    velocity_margin = velocity * reaction_time
    dynamic_threshold = dynamic_safe_distance + velocity_margin
    dynamic_violation = clearance < dynamic_threshold
    
    # 多级约束成本
    if static_violation:
        return 1.0  # 严重违反（硬约束）
    elif dynamic_violation:
        return 0.5 * (dynamic_threshold - clearance) / dynamic_threshold  # 软约束
    else:
        return 0.0
```

**CACRL 课程配置**
```python
DEFAULT_CACRL_STAGES = [
    CACRLStage(1, "stage1_basic",   h_min=10.0, cost_limit=0.20),
    CACRLStage(2, "stage2_slope",   h_min=7.0,  cost_limit=0.10),
    CACRLStage(3, "stage3_rocky",   h_min=5.0,  cost_limit=0.05),
    CACRLStage(4, "stage4_complex", h_min=4.0,  cost_limit=0.02),
    CACRLStage(5, "stage5_full",    h_min=3.0,  cost_limit=0.01),
]
```

---

## 附录B：仿生流梯度感知导航核心代码

**文件结构**
```
gym_ocean/
├── pinn/
│   ├── models/
│   │   ├── flow_field_pinn.py         # FlowFieldPINN网络
│   │   └── losses.py                  # 物理约束损失（N-S, 连续性）
│   ├── training/
│   │   └── trainer.py                 # 两阶段训练器
│   └── ocean_predictor.py             # 统一预测接口
│
├── envs/wrappers/
│   └── pinn_wrapper.py                # PINN观测Wrapper
│
pinn/
├── train_pinn.py                      # PINN训练脚本
└── train_rl_comparison.py             # RL对比实验
```

**仿生流梯度感知特征提取（类比鱼类侧线）**
```python
def extract_bio_inspired_features(pinn, position, time):
    """
    类比鱼类侧线系统的15维流场特征提取
    
    鱼类侧线结构      ->  我们的实现
    神经丘(Neuromast) ->  PINN流速预测 (u, v, w)
    毛细胞阵列        ->  自动微分求梯度 (∂u/∂x, ...)
    运河系统          ->  涡度 ω = ∇ × u
    """
    # 1. 流速预测（神经丘功能）
    u, v, w, p = pinn.predict(position, time)
    
    # 2. 流速梯度（毛细胞阵列功能）
    grads = pinn.compute_gradients(position, time)
    # grads: [∂u/∂x, ∂u/∂y, ∂u/∂z, ∂v/∂x, ∂v/∂y, ∂v/∂z, ∂w/∂x, ∂w/∂y, ∂w/∂z]
    
    # 3. 涡度（运河系统功能）- 直接指示涡旋存在
    omega_x = grads[7] - grads[5]  # ∂w/∂y - ∂v/∂z
    omega_y = grads[2] - grads[6]  # ∂u/∂z - ∂w/∂x
    omega_z = grads[3] - grads[1]  # ∂v/∂x - ∂u/∂y
    
    return np.concatenate([
        [u, v, w],           # 流速 3维
        grads,               # 梯度 9维
        [omega_x, omega_y, omega_z]  # 涡度 3维
    ])  # 共15维 - "虚拟侧线"
```

**在线自适应PINN（核心创新）**
```python
class OnlineAdaptivePINN:
    """运行时持续学习的PINN"""
    
    def __init__(self, pinn, adapt_interval=10, adapt_lr=1e-4):
        self.pinn = pinn
        self.adapt_interval = adapt_interval
        self.adapt_lr = adapt_lr
        
    def step(self, position, time, dvl_measurement):
        """每步更新流场预测"""
        self.step_count += 1
        
        # 周期性微调
        if self.step_count % self.adapt_interval == 0:
            # 仅微调最后一层（保持物理一致性）
            self.pinn.finetune_last_layer(
                position, time, 
                dvl_measurement + np.random.randn(3) * 0.02,  # 传感器噪声
                lr=self.adapt_lr, 
                steps=1
            )
        
        return self.extract_bio_inspired_features(position, time)
```

---

## 附录C：实验运行命令

**Safe RL 训练（CACRL双维度课程）**
```bash
# Stage 1-5 逐阶段训练
for stage in 1 2 3 4 5; do
    python baselines/train_safe.py \
        --algo lagrangian_ppo \
        --scenario terrain_following/curriculum/stage${stage}_* \
        --cost_limit $(echo "0.2 0.1 0.05 0.02 0.01" | cut -d' ' -f$stage) \
        --min_clearance $(echo "10 7 5 4 3" | cut -d' ' -f$stage) \
        --timesteps 2000000 \
        --seed 42 \
        --transfer_from results/stage$((stage-1))_best.zip  # 从Stage 2开始迁移
done
```

**普通RL (PPO-RS) 对比训练**
```bash
for stage in stage1_basic stage2_slope stage3_rocky stage4_complex stage5_full; do
    python baselines/train.py \
        --scenario terrain_following/curriculum/$stage \
        --algo ppo \
        --reward_config reward_shaping \
        --timesteps 2000000 \
        --seed 42
done
```

**Safe RL 评估（包含约束指标）**
```bash
python baselines/evaluate_safe.py \
    --model-path baselines/results/safe_rl/best_model.zip \
    --scenario terrain_following/curriculum/stage3_rocky \
    --episodes 50 \
    --metrics performance,constraint,safety \
    --output results/safe_rl_eval.json
```

**仿生流梯度感知导航实验**
```bash
# 1. PINN训练（涡流场学习）
python pinn/train_pinn.py \
    --preset eddy_rich \
    --n_epochs_adam 5000 \
    --save_path pinn/checkpoints/pinn_eddy_rich.pt

# 2. RL性能对比实验（4组）
for mode in baseline oracle pinn_velocity pinn_full; do
    python pinn/train_rl_comparison.py \
        --mode $mode \
        --ocean_preset eddy_rich \
        --total_timesteps 500000 \
        --seed 42
done

# 3. 在线自适应 vs 静态PINN（核心创新验证）
# 静态PINN（在moderate训练，在eddy_rich测试）
python pinn/train_rl_comparison.py \
    --mode pinn_full \
    --pinn_path pinn/checkpoints/pinn_moderate.pt \
    --ocean_preset eddy_rich \
    --total_timesteps 500000

# 自适应PINN（在线微调）
python pinn/train_rl_comparison.py \
    --mode pinn_full \
    --pinn_path pinn/checkpoints/pinn_moderate.pt \
    --ocean_preset eddy_rich \
    --online_adapt \
    --adapt_interval 10 \
    --total_timesteps 500000

# 4. 涡度特征消融
for feature in velocity_only with_gradient with_vorticity; do
    python pinn/train_rl_comparison.py \
        --mode pinn_ablation \
        --feature_mode $feature \
        --ocean_preset eddy_rich \
        --total_timesteps 500000
done
```

---

## 附录D：论文Highlights草稿

**研究方向A：Safe RL地形跟踪**
```
1. First application of constrained DRL to AUV terrain following
2. Terrain-aware dynamic safety constraint mechanism
3. Constraint-aware curriculum learning (CACRL) framework
4. Comprehensive comparison with traditional and unconstrained RL methods
5. Validated on realistic GEBCO terrain data
```

**研究方向B：仿生流梯度感知导航**
```
Title: Bio-inspired Flow Gradient Sensing with Online Adaptive 
       PINN for AUV Navigation in Unknown Currents

Highlights:
1. Bio-inspired flow gradient sensing mimicking fish lateral line system
2. Online adaptive PINN that continuously learns during operation
3. 15-dim vorticity-aware state features (velocity + gradient + vorticity)
4. First combination of bio-inspired sensing with online adaptive PINN for AUV
5. Demonstrated ~20% improvement in eddy-rich environments
```

---

## 附录E：地形跟踪验证方案（5阶段）

**验证目标**
```
1. 功能正确性：地形生成、贴地路径生成、奖励计算符合预期
2. 任务可行性：生成的路径在物理上可跟踪
3. 梯度合理性：课程学习难度梯度合理
```

**验证阶段**
```
阶段一：组件功能验证 (Component Verification)
├── 地形生成检查
├── 路径生成验证（航点位于地形上方目标clearance高度）
└── 奖励计算验证

阶段二：环境集成验证 (Environment Integration)
├── Gym API兼容性
├── 观测空间检查（无NaN/Inf）
└── 终止条件测试

阶段三：基准控制验证 (Baseline Control)
├── "Cheat Pilot"上帝视角控制器
└── Stage 1/2 PID成功率

阶段四：课程梯度验证 (Curriculum Progression)
├── Stage 1-5 难度递增确认
└── Config加载正确性

阶段五：性能测试 (Performance)
└── SPS (Steps Per Second) > 2000
```

---

## 附录F：实验分类与优先级

**实验1：主实验 - 方法对比（P0）**
```
对比方法：
• PID-ALT（经典控制）
• LOS-PID（导引律）
• SMC（鲁棒控制, P1）
• MPC（最优控制, P2）
• PPO-RS（无约束RL）
• LPPO（受约束RL）
• LPPO-C（Safe RL + 课程）
```

**实验2：扰动鲁棒性实验（P0）**
```
• 海流扰动：Calm → Light → Moderate → Strong
• 观测噪声：Clean → Low → Medium → High
• 模型不确定性：质量/阻力变化
```

**实验3：泛化能力实验（P0）**
```
• GEBCO真实地形数据
• 程序生成新地形（峡谷、珊瑚礁）
```

**实验4：消融实验（P1）**
```
• 约束设计消融：Static Only / w/o Terrain Gradient / w/o Velocity Margin
• 课程策略消融：Direct Training / Terrain Only / Constraint Only / CACRL Full
• 状态空间消融：w/o terrain_gradient / w/o clearance
```

**实验5：Safe RL vs 普通RL 对比（P0 核心）**
```
• PPO-RS（奖励惩罚）vs Lagrangian PPO（显式约束）
• 关键对比：训练过程约束满足率、最终性能、收敛速度
```

**实验6：CACRL 课程学习分析（P0）**
```
• No Curriculum vs Terrain Only vs Constraint Only vs CACRL Full
• 分析：学习曲线、样本效率、约束满足率变化
```

---

*文档创建: 2026-01-19*
*更新日期: 2026-01-19 (根据论文计划v2.1.0更新)*
*预计下次组会: 2026-02-02*
*预计完成论文初稿: 2026-02-21*