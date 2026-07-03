---
title: POMDP 研究定位与 Gym-Ocean 可观测性现状
version: 1.0.0
created: 2026-07-03
updated: 2026-07-03
author: wangzihao / AI 协作
status: draft
---

# POMDP 研究定位与 Gym-Ocean 可观测性现状

## 1. 研究定位（已定）

三种候选定位中选择了 **B. 方法驱动**：

| 定位 | 含义 | 结论 |
| --- | --- | --- |
| A. 领域问题驱动 | 用成熟 POMDP 工具系统研究水下部分可观测导航 | 未选 |
| **B. 方法驱动** | **提出/改进 POMDP 方法，Gym-Ocean 为实验平台之一** | **已选** |
| C. Benchmark 驱动 | 把 Gym-Ocean 打造成 AUV POMDP benchmark 发布 | 未选 |

部分可观测性主线选择**海流不可观测**：海流是*动力学扰动*而非观测噪声，agent 必须从
自身运动的"意外偏移"中在线推断流场，本质是隐变量系统辨识问题；难度可用现有
current preset（calm/moderate/rough）连续调节。传感器噪声（USBL/FLS/DVL）作为
第二条消融轴。"导航信息缺失"轴不做——若 agent 完全没有目标信息来源，任务变成
不可解而非部分可观测（POMDP 要求信息原则上可从历史恢复）。

## 2. 方法驱动定位带来的三个硬约束

1. **Motivation 实验必须先成立**：要证明现有工具（RecurrentPPO、frame stack）在
   该问题上确实不够，方法才有存在理由。若 RecurrentPPO 直接把可观测性差距追平，
   方法故事不成立，需尽早知道（一票否决检查点，见 `03_phase0_common_plan.md`）。
2. **需要外部验证平台**：只在 Gym-Ocean 上测会被质疑。"隐动力学扰动"问题定义下
   合适的外部平台是 dynamics-randomized MuJoCo（meta-RL 社区标准）、风扰动无人机
   环境等。POPGym 不合适——那是离散记忆谜题，与本问题不同族。
3. **Baseline 要求更高**：除 memory 梯队（MLP / frame stack / LSTM）外，还需比
   RMA 类自适应方法和 meta-RL 类方法，审稿人会视它们为该问题的"现有解"。

## 3. Gym-Ocean 可观测性现状盘点

观测由 `gym_ocean/envs/base_env.py` 的 `ObsSegment` 体系拼接：通用段
（vehicle/current/fls/dvl/energy，由 `observe_components` 控制）+ 任务段
（各 env 的 `_build_task_observation()`）。环境只输出 raw 物理量，归一化交给
训练侧 `VecNormalize`。

| 信息类型 | 默认可观测性 | POMDP 含义 |
| --- | --- | --- |
| 全局位置 | 不在 vehicle 段（只有相对水速、姿态、角速度） | 部分隐藏 |
| 海流（当前位置真值） | `observe_current: true` 时给 3D 真值速度 | **可一键关闭**，主实验开关 |
| 海流场结构（全场分布） | 任何配置下不可观测 | 天然 POMDP 来源 |
| 地形几何 | 无 heightmap；FLS / DVL altitude / clearance 间接感知 | 部分可观测 |
| 路径 / 目标 | 多数任务给 tracker 误差或目标相对位置真值 | 偏 oracle，偏 MDP |
| 传感器噪声 | FLS/DVL/USBL 已有高斯 / outlier 噪声模型和 robustness preset | 第二消融轴现成 |

关键结论：Gym-Ocean 已具备"组件化观测 + 传感器噪声 + 海流 oracle 开关"，
适合快速搭 POMDP 实验；但默认 preset 偏 oracle 导航，训练栈
（`algorithms/baseline/drl/train.py`，SB3 MlpPolicy）无任何记忆架构，
无 wrapper 体系（`gym_ocean/envs/` 下无 `wrappers/`）。

## 4. 与仓库当前重心的关系

`CURRENT_FOCUS.md` 当前重心是"简单难度下跑出有效 DRL baseline，确认环境可用"。
POMDP 研究依赖该前提：full-obs baseline 未钉死之前，POMDP 消融的差距无法归因
（分不清"缺信息"还是"环境/reward 没调好"）。full-obs baseline 同时充当
POMDP 实验的 oracle 上界对照组，两条线是衔接而非冲突关系。
