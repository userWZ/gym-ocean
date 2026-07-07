# Waypoint Navigation Config Matrix

这个文件是 `waypoint_nav` 任务环境配置的人读清单。训练入口使用 `Scenario`
列，例如：

```bash
python algorithms/baseline/drl/train.py --scenario waypoint_nav/trainability/medium
```

`matrix.yaml` 维护难度轴、打分规则和固定语义；本文件只负责让所有 config 一眼可查。

当前训练主线只把 `n_waypoints >= 3` 的 scenario 作为有效 WaypointNav 模型证据。
`WaypointNavEnv` 使用 `waypoints[0]` 作为出生点，因此目标腿段数是 `n_waypoints - 1`：
`n_waypoints=2` 实际只有一个目标腿段，只用于配置加载、渲染、终止条件、传感器或单轴扰动诊断，
不能升级为主任务训练结论。

## Config 总览

| ID | Scenario | 文件 | 类型 | 难度 | 分数 | 测试轴 | 海流 | 地形 | 航点链 | 障碍物 | 传感器 | 精度 | 用途 |
| --- | --- | --- | --- | --- | ---: | --- | --- | --- | --- | --- | --- | --- | --- |
| default | `waypoint_nav/default` | `default.yaml` | default | easy | - | baseline | calm | flat | two_points_one_target_leg | none | vehicle_current | threshold_10m | 保守可启动默认配置。 |
| trainability_easy | `waypoint_nav/trainability/easy` | `trainability/easy.yaml` | trainability | easy | 0 | combined | calm | flat | two_points_one_target_leg | none | vehicle_current | threshold_10m | 航点导航第一道可训练性门槛。 |
| trainability_medium | `waypoint_nav/trainability/medium` | `trainability/medium.yaml` | trainability | medium | 4 | combined | moderate | slope | three_points_two_target_legs | none | vehicle_current | threshold_8m | 无障碍物的主论文 benchmark。 |
| medium_reward_terminal_v1 | `waypoint_nav/trainability/medium_reward_terminal_v1` | `trainability/medium_reward_terminal_v1.yaml` | reward_ablation | medium | 4 | reward_terminal | moderate | slope | three_points_two_target_legs | none | vehicle_current | threshold_8m | medium 语义不变，只增强航点/终局奖励。 |
| medium_reward_dense_v1 | `waypoint_nav/trainability/medium_reward_dense_v1` | `trainability/medium_reward_dense_v1.yaml` | reward_ablation | medium | 4 | reward_dense | moderate | slope | three_points_two_target_legs | none | vehicle_current | threshold_8m | medium 语义不变，只增强连续接近/航向梯度。 |
| medium_reward_fast_v1 | `waypoint_nav/trainability/medium_reward_fast_v1` | `trainability/medium_reward_fast_v1.yaml` | reward_ablation | medium | 4 | reward_speed | moderate | slope | three_points_two_target_legs | none | vehicle_current | threshold_8m | medium 语义不变，只增强接近速度并保留稳定惩罚。 |
| medium_reward_success_aligned_v2 | `waypoint_nav/trainability/medium_reward_success_aligned_v2` | `trainability/medium_reward_success_aligned_v2.yaml` | reward_ablation | medium | 4 | reward_success_aligned | moderate | slope | three_points_two_target_legs | none | vehicle_current | threshold_8m | medium 语义不变，压低长 episode shaping 收益并强化完成奖励。 |
| trainability_hard | `waypoint_nav/trainability/hard` | `trainability/hard.yaml` | trainability | hard | 9 | combined | rough | complex | four_points_three_target_legs | sparse_dynamic | vehicle_current_fls_clean | threshold_7m | 困难综合 benchmark，含地形、海流、动态障碍物和 FLS。 |
| hard_reward_stability_v1 | `waypoint_nav/trainability/hard_reward_stability_v1` | `trainability/hard_reward_stability_v1.yaml` | reward_ablation | hard | 9 | reward_stability | rough | complex | four_points_three_target_legs | sparse_dynamic | vehicle_current_fls_clean | threshold_7m | hard 语义不变，只增强完成/进度牵引与姿态/动作稳定正则。 |
| hard_reward_reliability_v2 | `waypoint_nav/trainability/hard_reward_reliability_v2` | `trainability/hard_reward_reliability_v2.yaml` | reward_ablation | hard | 9 | reward_reliability | rough | complex | four_points_three_target_legs | sparse_dynamic | vehicle_current_fls_clean | threshold_7m | hard 语义不变，针对 v1 seed-sensitive timeout 失败，强化完成/时间对齐并压低未完成 dense shaping 收益。 |
| hard_reward_reliability_v3 | `waypoint_nav/trainability/hard_reward_reliability_v3` | `trainability/hard_reward_reliability_v3.yaml` | reward_ablation | hard | 9 | reward_completion_dominant | rough | complex | four_points_three_target_legs | sparse_dynamic | vehicle_current_fls_clean | threshold_7m | hard 语义不变，针对 v2 仍大量 max_steps 且 partial waypoint reward 过高，压低部分完成收益并强化全链完成。 |
| hard_reward_reliability_v4 | `waypoint_nav/trainability/hard_reward_reliability_v4` | `trainability/hard_reward_reliability_v4.yaml` | reward_ablation | hard | 9 | reward_attitude_control | rough | complex | four_points_three_target_legs | sparse_dynamic | vehicle_current_fls_clean | threshold_7m | hard 语义不变，针对 v3 eval20 的 19/20 姿态越界和控制面饱和，加入 control_effort 并强化稳定控制。 |
| hard_reward_reliability_v5 | `waypoint_nav/trainability/hard_reward_reliability_v5` | `trainability/hard_reward_reliability_v5.yaml` | reward_ablation | hard | 9 | reward_time_to_completion | rough | complex | four_points_three_target_legs | sparse_dynamic | vehicle_current_fls_clean | threshold_7m | hard 语义不变，针对 v4 eval20 的 18/20 max_steps 失败，恢复进度/速度/时间压力并保留中等控制正则。 |
| hard_reward_reliability_v6 | `waypoint_nav/trainability/hard_reward_reliability_v6` | `trainability/hard_reward_reliability_v6.yaml` | reward_ablation | hard | 9 | reward_success_stability_balance | rough | complex | four_points_three_target_legs | sparse_dynamic | vehicle_current_fls_clean | threshold_7m | hard 语义不变，针对 v5 eval20 的 14/20 max_steps 与 5/20 姿态越界，压低 partial/high-reward 失败轨迹收益，强化全链完成与提前稳定控制。 |
| hard_reward_reliability_v7 | `waypoint_nav/trainability/hard_reward_reliability_v7` | `trainability/hard_reward_reliability_v7.yaml` | reward_ablation | hard | 9 | reward_stability_first | rough | complex | four_points_three_target_legs | sparse_dynamic | vehicle_current_fls_clean | threshold_7m | hard 语义不变，针对 v6 eval20 的 17/20 姿态越界和高 reward 失败轨迹，进一步降低 partial/dense credit 并强化姿态与控制稳定优先级。 |
| hard_reward_reliability_v8 | `waypoint_nav/trainability/hard_reward_reliability_v8` | `trainability/hard_reward_reliability_v8.yaml` | reward_ablation | hard | 9 | reward_arrival_stability_balance | rough | complex | four_points_three_target_legs | sparse_dynamic | vehicle_current_fls_clean | threshold_7m | hard 语义不变，针对 v7 40k-70k 近满长 episode plateau，恢复中等进度/速度/航点牵引并保留强于 v5、弱于 v7 的稳定控制正则。 |
| hard_reward_reliability_v9 | `waypoint_nav/trainability/hard_reward_reliability_v9` | `trainability/hard_reward_reliability_v9.yaml` | reward_ablation | hard | 9 | reward_attitude_guard | rough | complex | four_points_three_target_legs | sparse_dynamic | vehicle_current_fls_clean | threshold_7m | hard 语义不变，针对 v8 20k best eval20 的 18/20 姿态越界，引入接近姿态截断阈值的软 guard，同时保留中等到达牵引。 |
| current_moderate | `waypoint_nav/robustness/current_moderate` | `robustness/current_moderate.yaml` | robustness | medium | 1 | current | moderate | flat | two_points_one_target_leg | none | vehicle_current | threshold_10m | 单轴测试：从 calm 到 moderate 的海流鲁棒性。 |
| current_rough | `waypoint_nav/robustness/current_rough` | `robustness/current_rough.yaml` | robustness | hard | 2 | current | rough | flat | two_points_one_target_leg | none | vehicle_current | threshold_10m | 单轴测试：从 calm 到 rough 的海流鲁棒性。 |
| terrain_slope | `waypoint_nav/robustness/terrain_slope` | `robustness/terrain_slope.yaml` | robustness | medium | 1 | terrain | calm | slope | two_points_one_target_leg | none | vehicle_current | threshold_10m | 保持航点链不变，仅测试坡地地形影响。 |
| chain_long | `waypoint_nav/robustness/chain_long` | `robustness/chain_long.yaml` | robustness | hard | 2 | waypoint_chain | calm | flat | four_points_three_target_legs | none | vehicle_current | threshold_8m | 测试更长航点链和更长单段距离。 |
| chain_long_fls_bridge | `waypoint_nav/robustness/chain_long_fls_bridge` | `robustness/chain_long_fls_bridge.yaml` | curriculum | hard | 3 | waypoint_chain+sensors | calm | flat | four_points_three_target_legs | none | vehicle_current_fls_clean | threshold_8m | 保持 chain_long 的 4 航点语义并启用 FLS，作为 hard FLS fine-tune 桥接模型。 |
| chain_long_fls_bridge_v2 | `waypoint_nav/robustness/chain_long_fls_bridge_v2` | `robustness/chain_long_fls_bridge_v2.yaml` | reward_curriculum | hard | 3 | waypoint_chain+sensors+reward | calm | flat | four_points_three_target_legs | none | vehicle_current_fls_clean | threshold_8m | v1 出现正 reward 但满长 episode 后的 reward-only 迭代，强化完成/时间对齐并压低 dense cruising credit。 |
| chain_long_fls_bridge_v3 | `waypoint_nav/robustness/chain_long_fls_bridge_v3` | `robustness/chain_long_fls_bridge_v3.yaml` | reward_curriculum | hard | 3 | waypoint_chain+sensors+reward | calm | flat | four_points_three_target_legs | none | vehicle_current_fls_clean | threshold_8m | v2_flsbase 70k eval5 出现 3/5 姿态越界后的 stability-first reward-only 迭代，降低速度/航向激励并提前姿态 guard。 |
| chain_long_fls_bridge_v4 | `waypoint_nav/robustness/chain_long_fls_bridge_v4` | `robustness/chain_long_fls_bridge_v4.yaml` | reward_curriculum | hard | 3 | waypoint_chain+sensors+reward | calm | flat | four_points_three_target_legs | none | vehicle_current_fls_clean | threshold_8m | v1 三 seed 确认失败后的 reward-only 迭代：保留进度梯度、降低巡航刷分、强化全链完成并保留姿态软 guard。 |
| chain_long_fls_bridge_v5 | `waypoint_nav/robustness/chain_long_fls_bridge_v5` | `robustness/chain_long_fls_bridge_v5.yaml` | reward_curriculum | hard | 3 | waypoint_chain+sensors+reward | calm | flat | four_points_three_target_legs | none | vehicle_current_fls_clean | threshold_8m | v4 三 seed 确认失败后的 reward-only 迭代：压低 partial/dense credit，强化全链完成和时间压力，并保留中等稳定控制正则。 |
| chain_long_fls_bridge_v6 | `waypoint_nav/robustness/chain_long_fls_bridge_v6` | `robustness/chain_long_fls_bridge_v6.yaml` | reward_curriculum | hard | 3 | waypoint_chain+sensors+reward | calm | flat | four_points_three_target_legs | none | vehicle_current_fls_clean | threshold_8m | v5 eval20 仅 1/20 后的 reward-only 迭代：恢复 leg-completion/progress/speed 牵引，同时保持 full-chain dominance 并提前姿态软 guard。 |
| precision_tight | `waypoint_nav/robustness/precision_tight` | `robustness/precision_tight.yaml` | robustness | hard | 2 | precision | calm | flat | two_points_one_target_leg | none | vehicle_current | threshold_6m | 测试更紧航点到达阈值下的稳定穿越能力。 |
| obstacle_sparse_static | `waypoint_nav/robustness/obstacle_sparse_static` | `robustness/obstacle_sparse_static.yaml` | robustness | medium | 2 | obstacles | calm | flat | two_points_one_target_leg | sparse_static | vehicle_current_fls_clean | threshold_10m | 可见静态障碍物下的航点导航。 |
| obstacle_dynamic | `waypoint_nav/robustness/obstacle_dynamic` | `robustness/obstacle_dynamic.yaml` | robustness | hard | 4 | obstacles | calm | flat | two_points_one_target_leg | sparse_dynamic | vehicle_current_fls_clean | threshold_10m | 同一基础航点链下测试动态障碍物。 |
| sensor_fls_noisy | `waypoint_nav/robustness/sensor_fls_noisy` | `robustness/sensor_fls_noisy.yaml` | robustness | hard | 5 | sensors | calm | flat | two_points_one_target_leg | sparse_static | vehicle_current_fls_noisy | threshold_10m | 避障分支中的 FLS 噪声退化测试。 |

## 使用建议

- `trainability/*`：用于展示航点导航从 easy 到 hard 的可训练性阶梯。
- `trainability/*reward*_v1` 到 `trainability/*reward*_v9`：只做 reward ablation，不改变 success / termination / task_config 语义。
- `trainability/easy`、`default` 和所有 `two_points_one_target_leg` 配置：只用于诊断，不作为主任务 evidence-bearing run。
- `robustness/current_*`：用于海流单因素诊断；当前仍是 one-target-leg，不作为主任务鲁棒性结论。
- `robustness/terrain_slope`：用于地形扰动诊断；当前仍是 one-target-leg，不作为主任务鲁棒性结论。
- `robustness/chain_long`：用于航点链长度和长距离导航实验。
- `robustness/chain_long_fls_bridge*`：4 航点、3 target legs、FLS 观测的桥接 curriculum；只在 eval evidence 达标后用于 hard FLS fine-tune，不作为最终 hard 场景证据。v2/v3/v4/v5 均只改 reward 权重 / reward configs，不改 success、termination 或 waypoint 语义；`v5` 是 v4 confirmation failed 后的下一候选。
- `robustness/precision_tight`：用于航点到达精度诊断；当前仍是 one-target-leg。
- `robustness/obstacle_*` 和 `sensor_fls_noisy`：当前 one-target-leg 配置只作为 FLS / 避障 / 传感器诊断或 warm-start 来源；主任务仍需 3/4 waypoint 版本。
