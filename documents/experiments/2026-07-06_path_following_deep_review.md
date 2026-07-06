---
title: Path Following 深度实验复盘
version: 1.1.0
created: 2026-07-06
updated: 2026-07-06
author: Codex
status: draft
---

# Path Following 深度实验复盘

## 0. 结论先行

本轮 `path_following` remote-only 实验完成了环境验证、SAC pilot、3 seed formal confirmation 的执行链路，
但**当前统计结果不能升级为正式算法结论**。核心原因不是远程 pipeline 失败，而是环境 success 语义、
reward shaping 和训练设计之间出现了系统性错位：

1. reported success 主要由 `PathProgressTracker.progress` 推导出的 `all_waypoints_reached` 触发，
   不要求真实车辆位置进入 `goal_threshold=5m`。在已同步的 20260705/06 结果中，所有带
   `goal_distance` 的 `success=True` episode 均未满足 `goal_distance <= 5m`。
2. waypoint / completion bonus 与同一 progress 机制绑定，导致未真实到达终点时也能获得较高 bonus。
   这解释了 `reward` 较高但 `strict success` 为 0 的现象。
3. 困难场景的主要失败类型是 `attitude_exceeded`、`collision_seafloor` 和 `collision_obstacle`，
   但 path reward 对 pitch 稳定、垂向误差、clearance / obstacle clearance 的 shaping 不足。
4. `path_following/default` 与 `path_following/trainability/easy` resolved env 完全一致，
   不能作为两个独立难度点使用。
5. 当前 formal 只覆盖 default、init_high_noise、sensor_fls_noisy；medium、hard、current、obstacle
   场景仍停留在单 seed pilot，不能下算法层结论。

本轮最终 verdict：**INSPECT / exploratory only**。应先修环境 success 与 reward 语义，再重新远程
env-validation、pilot、formal confirmation。

当前代码修订已采纳三点核心结论：`path_following` success 改为 `progress_complete AND goal_distance <=
goal_threshold AND no hard safety failure`；path reward 不再读取 `reached_goal` 或发放终点
`completion_bonus`；reward 参照 `PathColav3d` 成功案例补入 pitch tracking、control_quality 和
motion_stability。旧实验结果仍按 exploratory 处理，修订后需要重新远程验证。

## 1. 证据范围

### 1.1 已读取的主要产物

- Env validation:
  `analysis/env_validation/result/path_following_env_validation_20260705_d0a89f7`
- Pilot/evaluation:
  `algorithms/baseline/result/path_following/**/evaluation.json`
  `algorithms/baseline/result/path_following/**/episodes.tsv`
  `algorithms/baseline/result/path_following/**/metrics.json`
- Formal aggregate:
  `algorithms/baseline/result/path_following_default_sac_formal_3seeds_100k_20260706_a5778d9`
  `algorithms/baseline/result/path_following_init_high_noise_sac_formal_3seeds_100k_20260706_b993720`
  `algorithms/baseline/result/path_following_sensor_fls_noisy_sac_formal_3seeds_100k_20260706_f844c79`
- 关键代码:
  `gym_ocean/envs/base_env.py`
  `gym_ocean/envs/path_following/env.py`
  `gym_ocean/envs/path_following/rewards.py`
  `gym_ocean/envs/components/navigation/path_progress_tracker.py`
  `gym_ocean/envs/components/safety/termination_tracker.py`

### 1.2 原始复盘阶段没有做的事

- 没有在本机运行 `validate_env.py`、`train.py`、`evaluate.py`、`aggregate_seeds.py`、random rollout
  或 pipeline smoke。
- 原始复盘阶段没有修改环境代码、reward、配置或 evaluator；后续代码修订见结论段记录。
- 没有把当前数字升级为 claim。

## 2. 当前数字的表面结果

### 2.1 Pilot 结果

| scenario | seed | reported success | strict goal<=5m | mean reward | main termination |
| --- | ---: | ---: | ---: | ---: | --- |
| path_following/default | 101 | 1.00 | 0.00 | 113.35 | success 10/10 |
| path_following/trainability/easy | 101 | 1.00 | 0.00 | 113.35 | success 10/10 |
| path_following/trainability/medium | 101 | 0.00 | 0.00 | -19.23 | attitude_exceeded 9/10 |
| path_following/trainability/hard | 101 | 0.00 | 0.00 | -41.58 | collision_seafloor 9/10 |
| path_following/robustness/current_moderate | 101 | 0.00 | 0.00 | 10.00 | attitude_exceeded 7/10 |
| path_following/robustness/current_rough | 101 | 0.00 | 0.00 | -5.82 | attitude_exceeded 10/10 |
| path_following/robustness/geometry_complex | 101 | 0.00 | 0.00 | 1.97 | attitude_exceeded 10/10 |
| path_following/robustness/init_high_noise | 101 | 0.60 | 0.00 | 39.03 | success 6/10, seafloor 4/10 |
| path_following/robustness/obstacle_dynamic | 101 | 0.00 | 0.00 | -0.09 | attitude_exceeded 10/10 |
| path_following/robustness/obstacle_sparse_static | 101 | 0.00 | 0.00 | -13.29 | attitude_exceeded 10/10 |
| path_following/robustness/sensor_fls_noisy | 101 | 0.60 | 0.00 | 42.19 | success 6/10, attitude 2/10, obstacle 2/10 |
| path_following/robustness/terrain_slope | 101 | 0.20 | 0.00 | 40.34 | attitude 5/10, success 2/10 |

`strict goal<=5m` 是基于 episode `termination_details.goal_distance` 的复核口径，不替代环境 evaluator，
但它揭示了 reported success 和配置中的 `goal_threshold=5.0` 不一致。

### 2.2 Formal 结果的重新解释

| scenario | formal reported success | per seed | strict goal<=5m | interpretation |
| --- | ---: | --- | ---: | --- |
| path_following/default | 0.933 ± 0.076 | 201:0.85, 202:0.95, 203:1.00 | 0/60 | progress completion 可重复，但物理到终点证据不成立 |
| path_following/robustness/init_high_noise | 0.700 ± 0.312 | 311:0.95, 312:0.35, 313:0.80 | 0/60 | 高方差，且 seed312 有 goal_distance >100m 的 success |
| path_following/robustness/sensor_fls_noisy | 0.517 ± 0.501 | 301:0.00, 302:0.55, 303:1.00 | 0/60 | 极高 seed 方差，reported success 不可直接解释为任务完成 |

Formal aggregate 文件本身纳入了 3 个 seed，`seeds_summary.json` 的 seed coverage 是完整的；问题在 metric
语义，而不是聚合漏 seed。

## 3. 根因一：success 语义与物理目标错位

`BaseAUVEnv.step()` 在 `gym_ocean/envs/base_env.py` 中先调用 `_is_terminated(state_dict)`，再调用
`_is_truncated(state_dict)`。`TerminationTracker` 一旦已经被设为 success，后续 collision、step limit、
attitude 等 truncated 检查不会覆盖原因。

`PathFollowingEnv._is_terminated()` 修复前逻辑：

- 如果 `state_dict["reached_goal"]` 为真，直接 `set_success(...)`。
- 否则才检查 `goal_distance < self._goal_threshold`。

而 `state_dict["reached_goal"]` 来自 `PathProgressTracker.all_waypoints_reached`，其定义为
`waypoint_index >= n_waypoints - 1`。`waypoint_index` 又由 progress 是否超过 `path.us[i] - 1.0`
推导。也就是说，修复前 success 的第一触发器是路径投影进度，而不是车辆真实接近终点。

这会导致：

- AUV 可以在投影到路径末端附近时被判成功，即使真实欧氏距离终点仍有 10m、20m、甚至 100m。
- 如果 success 先触发，后续 cross-track / collision / attitude 检查失去改写终止原因的机会。
- `goal_threshold=5.0` 在很多 success episode 上没有实际约束力。

证据：

- 所有 163 条带 `goal_distance` 的 `success=True` episode，`goal_distance <= 5m` 数量为 0。
- default formal reported `56/60` success，但 strict goal<=5m 为 `0/60`。
- init_high_noise formal reported `42/60` success，但 strict goal<=5m 为 `0/60`；其中 seed312 的 success
  episode 平均 goal distance 约 112m。

## 4. 根因二：修复前 reward 主项奖励“投影进度”，不是“物理完成质量”

修复前 `PathFollowingReward` 的主 reward 由四项组成：

- `tracking`: cross-track penalty + heading penalty + positive progress delta。
- `waypoint_bonus`: waypoint pass 事件奖励。
- `attitude`: roll + yaw_rate 的弱惩罚。
- `collision`: 碰撞事件硬惩罚。

设计上 progress 使用 `max(0, prog - prev_prog)`，避免了简单往返刷分；这点是好的。但修复前 success 和
waypoint / completion bonus 都依赖 progress 推导，策略会被鼓励“让投影进度到达路径末端”，而不一定被迫满足真实
终点距离、垂向误差、姿态质量或安全 clearance。

典型异常：

- `current_moderate` pilot success=0，但 mean reward 为 `+10.00`。失败 episode 中 max_steps 样本
  仍可获得 `weighted_waypoint_bonus=31.5`。
- `sensor_fls_noisy` seed301 reported success=0，但前几条 `attitude_exceeded` episode reward 为
  `+26~32`，主要来自 waypoint bonus。
- `terrain_slope` pilot reported success=0.20，mean reward `+40.34`，但 strict goal<=5m 仍为 0。

这不是单纯“bonus 太大”的问题，而是 bonus 触发条件与 success 语义共享了同一个偏松的 progress 代理。

## 5. 根因三：姿态/垂向/clearance 没有足够训练信号

困难场景的主要失败不是 cross-track，而是姿态和安全：

- pilot 总体 120 个 episode 中，`attitude_exceeded` 64 个，占 53.3%。
- `hard` 的主要失败是 `collision_seafloor` 9/10。
- `obstacle_dynamic` 和 `obstacle_sparse_static` 均是 `attitude_exceeded` 10/10，策略在避障前已失稳。
- `sensor_fls_noisy` formal seed301 是 `attitude_exceeded` 17/20。

当前 reward 的姿态项只惩罚 roll 和 yaw_rate，没有使用已在 state_dict 中存在的 `pitch_error` /
`upsilon_error`。但 path following 的 3D 路径和 terrain/current 场景里，pitch 是核心安全变量。
结果上，很多 episode 在 pitch 接近 70° 时被硬终止，而 reward 中姿态惩罚通常只有 `-0.2` 到 `-1.5`
量级，无法提前塑形。

同时，path reward 对 seafloor clearance 和 obstacle clearance 没有连续 shaping：

- seafloor / obstacle 主要通过 collision 终止或 collision penalty 体现，缺少“接近危险前”的梯度。
- 对有 FLS 的 obstacle 场景，FLS 进入 observation，但 reward 没有基于 FLS/closest distance 的避障软项。

## 6. Scenario 分层复盘

### 6.1 default / easy

`default` 和 `trainability/easy` 的 resolved env 完全一致，因此不能同时作为 default 与 easy 两个独立
训练点。当前它们显示的是同一环境的重复结果。

reported success 很高，说明 SAC 可以学习到沿 progress 推进的行为；但 strict goal<=5m 为 0，说明当前
不能证明策略真正完成路径终点。

### 6.2 trainability/medium

seed101 reported success=0，主要失败为 `attitude_exceeded` 9/10、`cross_track_exceeded` 1/10。
这说明从 default/easy 到 medium 的难度跳跃首先击穿姿态稳定，而不是纯路径横向误差。

当前 100k 单 seed 不足以说明 SAC 不行；但足以说明当前 reward 对 medium 的姿态稳定和垂向控制引导不足。

### 6.3 trainability/hard

seed101 reported success=0，`collision_seafloor` 9/10。hard 同时引入 rough current、slope terrain、
更复杂路径和更大初始噪声，是多因素叠加。当前失败不能归因到单一因素。

下一轮不应直接在 hard 上调算法，应先在 medium/current/terrain_slope 分别隔离姿态、海流、地形 clearance。

### 6.4 current_moderate / current_rough

current_moderate: reported success=0，但 reward 为正，且有 max_steps episode 拿到较高 waypoint bonus。
current_rough: 10/10 attitude_exceeded。

这说明海流扰动下的稳定控制没有被 reward 充分约束。需要确认 current observation 与车辆相对速度语义正确，
但从现有结果看，更直接的问题是 pitch/roll 失稳缺少早期惩罚。

### 6.5 geometry_complex

10/10 attitude_exceeded。复杂几何下策略未能稳定跟踪曲率变化，当前 reward 没有显式曲率/转弯/垂向姿态
调节项。它是 geometry 难度和姿态 shaping 问题的交叉点。

### 6.6 init_high_noise

reported formal mean 为 0.70，但 seed variance 高，且 strict goal<=5m 为 0。seed312 尤其异常：
reported success 7/20，但 success episode 平均 goal distance 约 112m。

这类结果最危险，因为表面 success 不低，但实际反映的是投影进度成功而非物理完成。应作为修 success 后的
重点回归场景。

### 6.7 obstacle_dynamic / obstacle_sparse_static

两个 obstacle pilot 都是 10/10 attitude_exceeded，而不是主要死于 collision_obstacle。说明策略并没有
进入“避障能力比较”的阶段，已经先在控制稳定性上失败。

此外，FLS 进入 observation 但 reward 缺少 clearance shaping，collision penalty 是终端稀疏信号。
即使姿态问题修复后，obstacle 场景仍可能需要 FLS / nearest obstacle distance 的软惩罚。

### 6.8 sensor_fls_noisy

reported formal mean 0.517，但 std 0.501，seed301=0、seed303=1。这个方差太大，不能支持 robustness claim。
即使不考虑 strict goal<=5m，它也只能说明“存在能跑出 progress completion 的 seed”，不能说明稳定鲁棒。

### 6.9 terrain_slope

pilot reported success=0.20，mean reward `+40.34`，主要终止为 attitude、max_steps、seafloor。它同时暴露
terrain clearance 与 pitch 稳定问题。当前不能证明 terrain_slope 是算法难，还是 reward 缺少 clearance
梯度。

## 7. 训练设计复盘

### 7.1 做对的部分

- 所有目标 scenario 均通过远程 env-validation，入口可加载，random rollout 没有崩溃。
- train/evaluate/result layout 可写，`evaluation.json`、`episodes.tsv`、`metrics.json`、config snapshot
  基本齐全。
- success_source 来自 `termination.success`，没有从 reward 反推。
- VecNormalize 评估加载路径存在，`best_model.zip` 与 `vec_normalize.pkl` 的 gate 记录齐全。
- formal 聚合未 cherry-pick seed，`seeds_summary.json` 纳入了 3 个 seed。

### 7.2 不能支持结论的部分

- formal metric 的底层 success 语义不可信，因此 formal aggregate 不能作为对外数字。
- 单 seed pilot 覆盖了多数场景，但不能对 medium/hard/current/obstacle 做算法结论。
- SAC 100k、n_envs=1 是合理 pilot 预算，但对 FLS、高海流、复杂几何和地形并不等价于充分训练。
- 当前没有 PPO/TD3/DDPG 对照，因此不能区分算法问题与环境/reward 问题。
- 没有视觉 evidence；但在 success 语义修复前，不应急着补视觉证据，否则只是展示错误 metric 下的行为。

## 8. 推荐修复顺序

### P0: 修 success 语义

目标：让 `termination.success` 表示物理任务完成，而不是单纯 progress completion。

建议最小修改：

1. `PathFollowingEnv._is_terminated()` 中，success 需要同时满足：
   - `goal_distance <= goal_threshold`；
   - 或者如果保留 `all_waypoints_reached`，也必须附加终点距离 / cross-track / altitude / attitude 质量门槛。
2. 避免 `_is_terminated` 在明显 collision、attitude、path deviation 已发生时抢先 success。
   可在 path env 内先检查必要安全状态，或调整 path success 条件让其天然不覆盖安全失败。
3. 在 `termination_details` 中写入足够诊断字段：
   `goal_distance`、`progress`、`path_length`、`cross_track_error`、`altitude_error`、`heading_error`、
   `pitch_error`、`waypoint_index`。

修复后必须远程执行 env-validation random rollout 20 episodes，并重新跑 default/easy/init_high_noise/sensor
pilot。旧结果全部标记为 non-comparable。

### P1: 修 reward 与 success 的绑定

目标：progress 可以继续作为密集引导，但不应单独触发 completion 类奖励。

建议最小修改：

1. waypoint pass bonus 可以保留，但终点 `completion_bonus` 已从 path-following reward 中移除。
2. `success` 只作为 termination / evaluation 指标，不作为 dense reward 输入。
3. 记录 reward_terms 中的 progress delta、cross_track、altitude、goal_distance，便于远程 monitor 判断是否刷分。

### P2: 增加 pitch / vertical / clearance shaping

目标：在 hard/current/terrain/obstacle 场景中给姿态和安全足够早的梯度。

当前已采纳 `PathColav3d` 中的 pitch tracking、control quality 和 roll/pitch/yaw_rate motion stability。
clearance / obstacle soft shaping 仍保留为下一轮基于远程验证结果再决定的最小修改。

建议最小修改：

1. tracking 中加入 `upsilon_error` / `pitch_error` 惩罚，或单独增加 `pitch_stability` 分项。
2. attitude 分项同时惩罚 roll、pitch、roll_rate/pitch_rate/yaw_rate，而不是只惩罚 roll/yaw_rate。
3. terrain/hard 相关 preset 加入 seafloor clearance soft penalty，碰撞前给梯度。
4. obstacle/FLS 场景加入 obstacle clearance soft penalty；collision penalty 保留硬惩罚。

### P3: 清理 scenario ladder

目标：让 scenario 名称对应真实难度，不重复。

1. `trainability/easy` 与 `default` 必须二选一：
   - 要么声明 easy 是 default alias，不进入独立训练矩阵；
   - 要么调整 easy，使其与 default 有明确差异。
2. medium/hard/current/geometry/terrain/obstacle 不应一次性全混在 hard 上调，先做因素隔离。

### P4: 重新组织远程实验

修复并 commit 后，按 remote-only 规则重新跑：

1. 远程 env-validation：12 scenario random rollout 20 episodes。
2. 远程 pilot 第一批：default、easy/alias、medium、init_high_noise、sensor_fls_noisy。
3. 远程 pilot 第二批：current_moderate、current_rough、geometry_complex、terrain_slope。
4. 远程 pilot 第三批：obstacle_sparse_static、obstacle_dynamic。
5. 只有 strict success 与 reported success 一致后，才进入 3 seed formal。

## 9. 下一轮判定标准

下一轮 monitor 不能只看 reported success，需要同时看：

- `termination.success == True` 且 `goal_distance <= goal_threshold`。
- success episode 的 cross-track / altitude / heading / pitch 误差在可解释范围内。
- reward 高的 episode 不应大量以 `attitude_exceeded`、`collision_*` 或 `max_steps_exceeded` 结束。
- waypoint bonus 不应主导失败 episode 的总 reward。
- medium/hard 的失败如果仍集中在 attitude，优先继续 reward/env 侧修复，不先下算法结论。
- obstacle 场景只有在姿态稳定后，才能评价 FLS/避障能力。

## 10. 对当前结果的安全表述

可以说：

- 当前 remote pipeline 已能稳定调度、训练、评估和聚合 path_following 实验。
- SAC 在 default/easy 等简单配置中学到了推进 path progress 的行为。
- 当前困难场景暴露了姿态稳定、地形 clearance、障碍 clearance 和 seed variance 问题。
- 当前 success metric 与物理终点距离不一致，因此已有 success rate 只能作为 debugging signal，不可作为正式任务完成率。

不能说：

- SAC 已稳定解决 `path_following/default`。
- init_high_noise 或 sensor_fls_noisy 已被 3 seed 证明鲁棒。
- hard/current_rough/obstacle_dynamic 的失败证明算法不适合 path following。
- 当前 formal success rate 可以用于论文/报告 claim。
