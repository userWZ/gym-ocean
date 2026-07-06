---
title: Path Following 运行判定树
version: 1.2.0
created: 2026-07-06
updated: 2026-07-06
author: Codex
status: draft
---

# Path Following 运行判定树

## 0. 目的

本文总结当前 `path_following` 环境中 AUV 每一步运行时的主要判定逻辑，重点解释：

- 每个 step 的执行顺序；
- success / truncated 如何被设置；
- `cross_track_error` 等路径状态如何进入 observation；
- reward 与 success/evaluation 如何解耦；
- 修订后的 success 与 hard failure 语义。

本文只基于当前代码阅读，不包含任何本地实验运行。

关键代码来源：

- `gym_ocean/envs/base_env.py`
- `gym_ocean/envs/path_following/env.py`
- `gym_ocean/envs/path_following/rewards.py`
- `gym_ocean/envs/components/navigation/path_progress_tracker.py`
- `gym_ocean/envs/components/safety/termination_tracker.py`
- `gym_ocean/envs/components/safety/collision_detector.py`

## 1. 每一步运行主流程

```mermaid
flowchart TD
    A["agent action"] --> B["动作校验 / auto thrust 补全"]
    B --> C["海流推进 / 障碍物移动 / 车辆动力学积分"]
    C --> D["碰撞检测"]
    D --> E["路径 tracker 更新"]
    E --> F["计算 reward"]
    F --> G["生成 observation"]
    G --> H["终止 / 截断判定"]
    H --> I["写 info: termination / reward_terms / task_metrics"]
```

说明：

- 动力学积分先发生，之后才基于新位置计算 tracker、reward 和 termination。
- `collision_info` 由 `CollisionDetector` 生成，随后并入 `state_dict`。
- `PathProgressTracker` 更新 `progress`、`cross_track_error`、`heading_error`、`pitch_error`、
  `waypoint_index` 等任务状态。
- `info["termination"]` 是 evaluate / metrics 读取 success 的主要来源。

## 2. 当前真实终止判定顺序

当前 `BaseAUVEnv.step()` 的关键顺序是：

```python
terminated = self._is_terminated(state_dict)
truncated = self._is_truncated(state_dict)
```

也就是说，`path_following` 仍会先调用 success 判定，再调用失败截断判定。为避免 success 抢在硬
失败前触发，当前 success gate 内部会先排除 collision、seafloor collision、hard cross-track 和
hard attitude failure。

当前树如下：

```mermaid
flowchart TD
    A["开始终止判定"] --> B{"progress 到最后航点?"}
    B -->|否| D{"cross_track 过大?"}
    B -->|是| C{"goal_distance <= 5m?"}
    C -->|否| D
    C -->|是| C1{"collision / cross-track / attitude 硬失败?"}
    C1 -->|否| S["success"]
    C1 -->|是| D
    D -->|是| F1["cross_track_exceeded"]
    D -->|否| G{"碰撞?"}
    G -->|海底| F3["collision_seafloor"]
    G -->|障碍物| F4["collision_obstacle"]
    G -->|否| H{"超过 max_steps?"}
    H -->|是| F5["max_steps_exceeded"]
    H -->|否| I{"roll / pitch 超限?"}
    I -->|是| F6["attitude_exceeded"]
    I -->|否| J["继续 episode"]
```

关键点：

- `TerminationTracker` 仍采用“第一个终止原因胜出”策略。
- success 不再只靠 progress；必须同时满足真实终点距离。
- heading error 不再是 hard truncation，只保留为 observation / reward 信号。

## 3. 当前 success 语义

当前 `path_following` 的 success 语义为：

```text
success =
  progress_complete
  AND goal_distance <= goal_threshold
  AND no hard safety failure
```

其中 `progress_complete` 来自：

```python
waypoint_index >= n_waypoints - 1
```

`waypoint_index` 由路径投影进度 `progress` 推导。

因此当前 success 树是：

```mermaid
flowchart TD
    A["车辆位置"] --> B["投影到路径上"]
    B --> C["计算 progress"]
    C --> D["推导 waypoint_index"]
    D --> E{"waypoint_index 到最后一个?"}
    E -->|否| N["未成功"]
    E -->|是| F["计算 goal_distance"]
    F --> G{"goal_distance <= 5m?"}
    G -->|否| N
    G -->|是| H{"无 collision / hard cross-track / hard attitude failure?"}
    H -->|是| S["success"]
    H -->|否| N
```

这一定义避免了旧逻辑中“投影进度到末端但真实距离终点仍很远”的假成功。

## 4. 当前会实际触发的主要终止原因

在当前 `path_following` 调用链中，主要会触发：

| reason | 类型 | 当前含义 |
| --- | --- | --- |
| `success` | terminated | progress 到末端且 goal distance 小于阈值，且无硬安全失败 |
| `numerical_instability` | truncated | 车辆状态出现 NaN / Inf |
| `cross_track_exceeded` | truncated | 横向偏离超过 `max_cross_track_error` |
| `collision_seafloor` | truncated | 海底碰撞 |
| `collision_obstacle` | truncated | 障碍物碰撞 |
| `max_steps_exceeded` | truncated | 达到最大步数 |
| `attitude_exceeded` | truncated | roll / pitch 超过阈值 |

代码中还存在但当前 path_following 默认没有主动接线的原因包括：

- `out_of_bounds`
- `energy_depleted`
- `vortex_danger`
- `altitude_exceeded`
- `progress_stalled`
- `goal_not_reached`
- `heading_deviation`
- `collision_boundary`
- `contact_overspeed`

## 5. 当前 path-following 任务观测

当前 path-following 的任务观测从原来的 heading/pitch 两维扩展为 6 维：

```text
[
  cross_track_error,   # m, 相对路径投影点的横向误差
  altitude_error,      # m, 相对路径投影点的垂向误差
  heading_error,       # rad
  pitch_error,         # rad
  progress_ratio,      # [0, 1]
  goal_distance,       # m
]
```

这让 policy 直接看到 reward / termination 使用的核心路径几何状态，不再只通过 heading/pitch 间接推断
cross-track。

## 5.1 当前 reward 语义

当前 path-following reward 不再使用 `reached_goal`，也不再包含终点 `completion_bonus`。success 只属于
termination / evaluation 语义，不参与 dense reward。

当前 reward 参照 `PathColav3d` 成功案例，采用更完整的 dense 分项：

- `tracking`: cross-track penalty + heading penalty + pitch penalty + 正向 progress delta。
- `waypoint_bonus`: 只在通过中间/阶段 waypoint 时给即时奖励。
- `control_quality`: 动作变化、控制幅值和可选能效弱正则。
- `motion_stability`: roll + pitch + yaw_rate 弱正则。
- `collision`: 碰撞惩罚。

这样 reward 曲线主要解释为“跟踪质量、正向推进、阶段通过和安全失败”，而 `success_rate` 只解释为 episode
是否真正满足任务终止条件。

## 6. 目标判定顺序

期望语义如下：

```mermaid
flowchart TD
    A["开始判定"] --> B{"数值 / 碰撞 / 姿态 / cross-track 硬失败?"}
    B -->|是| F["truncated: 对应失败原因"]
    B -->|否| C{"progress 到路径末端?"}
    C -->|否| D{"超过 max_steps?"}
    C -->|是| E{"goal_distance <= 5m?"}
    E -->|否| D
    E -->|是| G{"成功质量达标?"}
    G -->|是| S["success"]
    G -->|否| D
    D -->|是| T["max_steps_exceeded"]
    D -->|否| K["继续 episode"]
```

其中“成功质量达标”建议至少包含：

- roll / pitch 未超限
- 无 collision
- hard cross-track 未超限
- 必要时未来加入更严格的 terminal cross-track / altitude / clearance 门槛

## 7. 当前 success 语义

当前实现为：

```text
success =
  progress_complete
  AND goal_distance <= goal_threshold
  AND no collision
  AND attitude within limit
  AND cross_track_error <= max_cross_track_error
```

其中：

- `progress_complete` 防止策略直接靠近终点但没有沿路径走。
- `goal_distance <= goal_threshold` 保证真实到达终点。
- `no collision` 和 `attitude within limit` 保证成功不是安全失败抢出来的。
- heading 不参与最终 success 判定。

## 8. 对实验配置的影响

采用新的 observation / success / termination 语义后，当前旧结果应全部视为不可直接比较：

- 旧 reported success 是基于旧版宽松 success 语义。
- 新 success 会更严格，尤其会降低 default / easy / init_high_noise / sensor_fls_noisy 的表面成功率。
- observation space 已改变，旧模型不能与新模型直接比较。
- 修复后必须重新远程运行 env-validation、pilot 和 formal confirmation。

推荐下一步：

1. commit 当前 observation / success / termination 修改。
2. 远程跑 12 scenario random rollout。
3. 远程跑 default / medium / init_high_noise / sensor_fls_noisy pilot。
4. reported success 与 strict success 对齐后，再进入 3 seed formal。

·
