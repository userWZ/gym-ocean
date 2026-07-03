---
title: POMDP Phase 0 公共前置计划
version: 1.0.0
created: 2026-07-03
updated: 2026-07-03
author: wangzihao / AI 协作
status: draft
---

# POMDP Phase 0 公共前置计划

> 所有候选方向（见 `02_direction_candidates.md`）共享的前置工作，
> 可在方向未锁定时先做。产出同时是全部方向的 motivation 实验和 baseline 梯队。

## 1. 前置依赖

full-obs baseline 必须先钉死（当前仓库主线，见 `CURRENT_FOCUS.md`）。
它是 POMDP 实验的 oracle 上界对照组；没有它，可观测性差距无法归因。

## 2. 工作项一：记忆基线集成（训练侧，`algorithms/baseline/drl/train.py`）

- 加 `sb3-contrib` 依赖，集成 **RecurrentPPO**（LSTM 策略）。
- 加 **frame stacking**（gymnasium `FrameStackObservation` 或 SB3 `VecFrameStack`），
  4-16 帧，作为廉价记忆对照（审稿人必问；很多"需要 LSTM"的结论在 frame stack 面前站不住）。
- 遵守现有 gate 纪律：记录 VecNormalize train/eval 一致性、`vec_normalize.pkl` 与
  `best_model.zip` 时点、success 的 `info` 来源、多 seed 编排。
- RecurrentPPO 样本效率与 wall-clock 明显差于 PPO，排队列时预留预算。

## 3. 工作项二：可观测性差距验证（motivation 实验）

实验矩阵（全部走远程 GPU，按 `documents/guides/10_experiment_execution_standard.md` 留痕）：

| 维度 | 取值 |
| --- | --- |
| 任务 | TidalNav（主）、WaypointNav（复用现有 baseline 作对照） |
| 海流 | rough preset |
| 观测 | `observe_current: true` / `false` |
| 策略 | MLP / frame stack / RecurrentPPO |
| seeds | ≥ 3 |

判读标准：

- **gap 存在**：masked（`observe_current: false`）MLP 明显差于 full obs MLP
  → 海流信息在该任务里值钱，主线成立。
- **gap 不存在**：masked 不掉点 → 该任务里海流信息本来不值钱，换任务或加大 current 强度。
- **一票否决检查点**：若 RecurrentPPO 直接把 gap 追平 → 方法故事不成立，主线需转向
  （加大湍流时变性，或转向能效轴——能效维度上即使 LSTM 追平成功率也未必追平能耗）。

后续 Phase 1 在此基础上补齐 baseline 梯队：oracle MLP / masked MLP / frame stack /
RecurrentPPO / 域随机化 MLP（训练时随机化海流强度但不给观测，代表"不推断只鲁棒"的对照）。

## 4. 关键代码事实（2026-07-03 核实）

方向 D 可行性核查中确认的事实，改动前以此为准：

1. **潮汐模型已存在**：`gym_ocean/environment/current/components/mean_current.py`
   的 `MeanCurrentConfig` 含 `tidal_enabled / tidal_period / tidal_amplitude / tidal_phase`，
   模型为 `V_tidal(t) = A · cos(2π/T · t + φ)`，默认周期 44712 s（M2 潮 ~12.42 h）。
2. **episode 与潮周期严重失配**：TidalNav 默认 `max_steps: 2000` × `step_size: 0.1`
   = 200 s 仿真时间，只覆盖默认潮周期的 0.4%。做方向 D 需把潮周期压缩到 episode
   尺度（如 100-400 s，让 episode 覆盖 1-2 个周期）——周期/幅度/相位均为配置字段，
   **纯 YAML 可调**，不必改代码。
3. **流向不反转**：潮汐只调制流速大小且钳位非负
   （`strength = max(0, base + tidal)`，方向每 episode 固定）。真实潮汐涨落转向。
   不改代码可做"憩流窗口"版故事（等流弱时冲）；改 `mean_current.py` 支持流向反转
   则故事更完整。
4. **TidalNav 默认配置**（`gym_ocean/config/tidal_nav/default.yaml`）：
   `current preset: rough`、`observe_current: true`、reward 已含
   `energy_efficiency`（`current_scale: 2.0`）与 `time_penalty: -0.02`，
   "等待值不值"的代价结构天然存在。
5. **观测开关**：海流观测由顶层 `observe_current` 与
   `task_config.observe_components` 中的 `current` 段共同控制。

## 5. 环境改动纪律提醒

- 改 preset / 环境代码后先 random rollout 20 episodes（现有规范）。
- 改动涉及观测空间 / wrapper / train.py 时补一次可选 pipeline smoke。
- 不为让训练 work 反推 success 阈值或 evaluator 包装。
