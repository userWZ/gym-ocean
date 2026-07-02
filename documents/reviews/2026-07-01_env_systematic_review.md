---
title: 环境代码系统审查
version: 1.0.0
created: 2026-07-01
updated: 2026-07-01
author: Codex
status: draft
---

# 环境代码系统审查

## 审查范围

本轮审查面向 `gym_ocean/envs/` 下 10 个任务环境：

- `path_following`
- `waypoint_nav`
- `hover`
- `trajectory_tracking`
- `docking`
- `data_collection`
- `terrain_following`
- `tidal_nav`
- `depth_tracking`
- `target_tracking`

重点检查：

- reset / step / task state 合同是否清楚；
- observation 与 observation_space 是否一致；
- reward 组件是否被配置实际接管；
- success / truncation 语义是否符合任务目标；
- FLS / DVL / USBL 等传感器是否真正进入任务逻辑；
- 训练和评估常用的 `info.task_metrics` 是否容易误导。

## 证据

已完成源码阅读：

- `gym_ocean/envs/base_env.py`
- 每个任务的 `env.py` 与 `rewards.py`
- `gym_ocean/envs/components/energy_monitor.py`
- 与本轮问题相关的配置 preset 和集成测试

已执行轻量验证：

```bash
/opt/anaconda3/envs/auv/bin/python - <<'PY'
# 86 个 config 逐一 gym_ocean.make/reset/step，并抽取 reward_terms
PY
```

结果：`checked=86, errors=0`。

```bash
/opt/anaconda3/envs/auv/bin/python - <<'PY'
# hover/tidal_nav 的 FLS obstacle preset 各跑 5 步，检查 r_obstacle_avoidance_raw
PY
```

结果：FLS 与障碍物均存在，但 `r_obstacle_avoidance_raw` 连续为 `0.0`。

```bash
/opt/anaconda3/envs/auv/bin/python - <<'PY'
# 构造 docking 最差 cone/entry 状态，但 distance/alignment/speed 满足成功
PY
```

结果：`DockingEnv._is_terminated()` 返回 `True`。

## 高优先级发现

### P1. `hover` 的 FLS 避障 reward 目前是死逻辑，且 reward 开关没有被执行

证据：

- `HoverEnv._update_task()` 执行了 FLS scan，但返回的 state 只有 `progress`、`target_position`、`position_error`、`consecutive_stable_steps` 和 `stability_progress`，没有 `sensor_readings`：`gym_ocean/envs/hover/env.py:155`
- `HoverReward.compute()` 只在 `state_dict` 存在 `sensor_readings` 时计算避障，否则 `obstacle_avoidance = 0.0`：`gym_ocean/envs/hover/rewards.py:188`
- `HoverEnv._compute_reward()` 不使用 `env_config.rewards` 做 gating，而是对 reward model 返回的所有组件按 `reward_weights.get(component, 1.0)` 加权：`gym_ocean/envs/hover/env.py:207`
- `hover/robustness/obstacle_sparse_static` 启用 FLS 和障碍物，但没有在 `rewards` 或 `reward_weights` 中启用 `obstacle_avoidance`：`gym_ocean/config/hover/robustness/obstacle_sparse_static.yaml:34`

运行验证：

```text
hover/robustness/obstacle_sparse_static fls=True obstacles=3 values=[(0.0, 0.0), ...]
hover/robustness/sensor_fls_noisy       fls=True obstacles=3 values=[(0.0, 0.0), ...]
```

影响：

- hover 的 obstacle / noisy FLS 场景当前主要依赖观测和碰撞截断，不存在避障 shaping。
- 如果后续简单地把 FLS 读数塞进 `state_dict["sensor_readings"]`，因为 HoverEnv 没有遵守 `rewards` 开关，`obstacle_avoidance` 可能会以默认权重 `1.0` 突然参与训练，即使配置没有显式启用。

建议：

- 先决定 hover 是否需要避障 shaping。
- 如果需要：在 `HoverEnv._update_task()` 中传入标准化 FLS 读数，同时让 `_compute_reward()` 像 `TidalNavEnv` / `WaypointNavEnv` 一样遵守 `env_config.rewards`。
- 如果不需要：删除 hover reward 中的 `obstacle_avoidance` 分支和相关 `reward_configs`，避免配置误导。

### P1. `docking` success 没有把 approach cone / funnel quality 作为硬条件

证据：

- `DockingEnv._update_task()` 计算了 `cone_deviation`、`lateral_distance`、`entry_angle` 等对接几何字段：`gym_ocean/envs/docking/env.py:394`
- `DockingReward` 使用这些字段计算 `funnel_quality` 和 `r_contact`：`gym_ocean/envs/docking/rewards.py:177`
- 但 `DockingEnv._is_terminated()` 只检查 `docking_distance`、`docking_alignment` 和 `contact_speed`：`gym_ocean/envs/docking/env.py:513`

运行验证：

```text
state = {
  docking_distance: 0.0,
  docking_alignment: 0.0,
  contact_speed: 0.0,
  cone_deviation: pi,
  entry_angle: pi,
  lateral_distance: 99.0,
  along_distance: -1.0,
}
_is_terminated(state) == True
```

影响：

- 如果目标是“物理对接成功”，当前 success 可能过宽。
- reward 会惩罚低质量漏斗接触，但 evaluator / episode success 仍可能记录成功。
- 这会污染 docking benchmark 的成功率指标，尤其是 terminal / precision 类实验。

建议：

- 把 `cone_deviation <= approach_cone_angle` 或 `funnel_quality > 0` 纳入 success。
- 或者明确把当前 success 定义为“低速到达 docking point”，并把“物理漏斗成功”作为单独 metric。

## 中优先级发现

### P2. `tidal_nav` 的 FLS obstacle reward 配置存在但不生效

证据：

- `TidalNavEnv._update_task()` 执行 FLS scan，但 state 中没有 `sensor_readings`：`gym_ocean/envs/tidal_nav/env.py:228`
- `TidalNavReward.compute()` 只在 `state_dict["sensor_readings"]` 存在时计算 `obstacle_avoidance`，否则返回 `0.0`：`gym_ocean/envs/tidal_nav/rewards.py:172`
- `tidal_nav/robustness/obstacle_sparse_static` 启用 FLS 并配置了 `reward_configs.obstacle_avoidance`，但 `rewards` 列表没有启用 `obstacle_avoidance`：`gym_ocean/config/tidal_nav/robustness/obstacle_sparse_static.yaml:32`

运行验证：

```text
tidal_nav/robustness/obstacle_sparse_static fls=True obstacles=4 values=[(0.0, 0.0), ...]
tidal_nav/trainability/hard                 fls=True obstacles=4 values=[(0.0, 0.0), ...]
```

影响：

- tidal_nav 的 obstacle 场景目前是“FLS 观测 + collision penalty”，不是“FLS shaping reward”。
- 如果论文矩阵写成“传感器/避障 reward 鲁棒性”，当前证据不足。

建议：

- 若只想测试观测鲁棒性，删除 `reward_configs.obstacle_avoidance`，矩阵文档写清是 observation-only。
- 若想测试避障 shaping，把 FLS 读数接入 state，并在相关 presets 的 `rewards` 中显式加入 `obstacle_avoidance`。

### P2. `task_metrics.progress` 语义跨任务不一致，容易误导评估脚本

证据：

- `BaseAUVEnv` 把 `_update_task()` 返回的 `progress` 同时交给 `EnergyMonitor.update()` 和 `info.task_metrics`：`gym_ocean/envs/base_env.py:338`
- `EnergyMonitor` 只有在 `reference_length > 0` 时才计算可解释能效：`gym_ocean/envs/components/energy_monitor.py:80`
- `path_following` / `terrain_following` 的 `progress` 是路径弧长，语义合理。
- `trajectory_tracking` / `hover` / `target_tracking` 的 `progress` 是时间。
- `data_collection` 的 `progress` 是采集比例。
- `waypoint_nav` 的 `progress` 是当前航点距离：`gym_ocean/envs/waypoint_nav/env.py:213`
- `tidal_nav` 的 `progress` 是目标距离：`gym_ocean/envs/tidal_nav/env.py:249`
- `depth_tracking` 的 `progress` 是深度误差：`gym_ocean/envs/depth_tracking/env.py:201`

影响：

- 对 waypoint / tidal / depth 来说，`progress` 越小反而越好。
- 训练日志、评估脚本或可视化若把 `task_metrics.progress` 当作“越大越完成”，会得出反向结论。
- 当前 `reference_length` 多数非路径任务为 0，因此能效计算未直接受害，但 info 指标仍容易误读。

建议：

- 保留 `progress` 为 Base 兼容字段，但新增任务内清晰字段：
  - `progress_ratio`：统一 `[0,1]`，越大越接近完成；
  - `distance_to_goal` / `depth_error` / `elapsed_time`：保留 raw 物理量。
- 评估脚本统一消费 `progress_ratio`，没有则按任务专属字段计算。

## 逐环境结论

| 环境 | 代码结构 | Reward | Termination | 主要结论 |
| --- | --- | --- | --- | --- |
| `path_following` | `PathProgressTracker` 是单一状态源，路径生成、观测和 reward 分离清楚 | `tracking/waypoint_bonus/attitude/collision` 有效 | goal reached 或 goal distance 阈值成功；路径偏离/航向异常/安全截断失败 | 当前结构较稳，适合作为 baseline 首选任务 |
| `waypoint_nav` | 离散航点链逻辑清楚，观测使用 raw 相对位置和距离 | reward 差分逻辑合理，时间项独立 | 全部航点到达成功 | `progress` 字段命名容易误导，应补 `progress_ratio` |
| `hover` | 稳定计数和目标采样清楚 | 位置/速度/姿态/能耗有效；FLS obstacle 分支死逻辑 | 连续稳定成功，位置误差过大失败 | 需要优先处理 reward gating 和 FLS obstacle 语义 |
| `trajectory_tracking` | 时间参数化轨迹和 tracker 分层清楚 | tracking/time_progress/attitude/completion/collision 有效 | 轨迹结束且终点达标成功 | 结构较稳；注意 trajectory success 比路径任务更严格 |
| `docking` | 几何状态字段完整，reward v3/v4 分层清楚 | funnel quality 已进入 reward | success 未硬约束 cone/funnel | 成功语义需要与研究目标重新对齐 |
| `data_collection` | 节点、buffer、目标选择和通信速率都在 task 内闭环 | 距离/采集/边界/地形/能耗/overflow 有效 | 达到采集次数成功 | 当前可用；reward_terms 只记录非零项，后续分析时注意组件缺省 |
| `terrain_following` | 路线生成、clearance、FLS terrain profile 设计较完整 | tracking/clearance/waypoint/roll/collision 有效 | 终点 + clearance band occupancy 同时达标 | 当前是 10 个任务里 success 语义最严格的一类 |
| `tidal_nav` | 起终点采样和海流投影清楚 | progress/energy_efficiency/smoothness/collision/success 有效；obstacle 分支当前不生效 | 到达即成功 | obstacle preset 应明确 observation-only 还是 shaping reward |
| `depth_tracking` | profile 生成和深度误差观测清楚 | depth/pitch/smoothness/collision/success 有效 | 连续 on-target 成功 | `progress` 字段应改成或补充 `progress_ratio` |
| `target_tracking` | 目标运动、USBL measurement 和稳定计数分层清楚 | range/bearing/speed/visibility/smoothness/energy/collision/success 有效 | 连续稳定追踪成功；失联/过远/目标碰撞失败 | 当前所有 presets 启用 USBL，语义闭合；不要轻易创建 no-USBL preset |

## 已核查但暂不列为问题

- 成功与截断同帧同时置位：构造 10 个环境的成功+碰撞状态后，`TerminationTracker` 保持 success，没有被 `_is_truncated()` 覆盖成 failure。
- `terrain_following` 默认 reward 配置：当前只启用实际产出的 `tracking/clearance/roll_stability/waypoint_bonus/collision`，没有发现默认 preset 中的静默 reward 组件。
- 86 个公开 config：均可 `gym_ocean.make()`、`reset()`、`step()`。

## 建议下一轮工作顺序

1. 修 `hover` reward gating：让 `env_config.rewards` 真正控制组件；同时决定是否接入 FLS obstacle shaping。
2. 对齐 `docking` success：加入 cone/funnel 条件，或显式拆成 `arrival_success` 与 `funnel_success`。
3. 整理 `tidal_nav` obstacle presets：选择 observation-only 或 shaping reward，不要两边混写。
4. 为所有任务补统一 `progress_ratio`，并调整评估脚本优先读取它。
5. 针对上述变更补测试：
   - FLS obstacle reward 非零路径；
   - docking cone/funnel 不满足时不能 success；
   - progress_ratio 单调/范围合同；
   - 所有 config contract 继续通过。
