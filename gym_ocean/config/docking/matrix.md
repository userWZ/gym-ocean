# Docking Config Matrix

这个文件是 `docking` 任务环境配置的人读清单。训练入口使用 `Scenario` 列，例如：

```bash
python algorithms/baseline/drl/train.py --scenario docking/benchmarks/sac_easy_v1
```

## Config 总览

| ID | Scenario | 文件 | 类型 | 难度 | 测试轴 | 进近 | 精度 | 海流 | 障碍物 | 传感器 | 用途 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| default | `docking/default` | `default.yaml` | default | medium | baseline | standard | standard+attitude_guard | calm | none | fls_usbl_no_noise | 保守可启动默认配置，success 语义不变。 |
| sac_easy_v1 | `docking/benchmarks/sac_easy_v1` | `benchmarks/sac_easy_v1.yaml` | benchmark | easy | trainability | short_approach | standard+attitude_guard | calm | none | current_only | SAC easy baseline，success 语义不变。 |
| sac_terminal_v1 | `docking/benchmarks/sac_terminal_v1` | `benchmarks/sac_terminal_v1.yaml` | benchmark | easy | terminal | terminal | standard+attitude_guard+gated_distance | calm | none | current_only | 终端对接学习门槛 v1，dense distance 只在对准/走廊/速度合格时发放。 |
| sac_terminal_v2 | `docking/benchmarks/sac_terminal_v2` | `benchmarks/sac_terminal_v2.yaml` | benchmark | easy | terminal | terminal | speed_guard | calm | none | current_only | 终端对接学习门槛 v2，含 overspeed guard。 |
| docking_accuracy | `docking/benchmarks/docking_accuracy` | `benchmarks/docking_accuracy.yaml` | benchmark | medium | accuracy | standard | standard+attitude_guard | moderate | none | default | 标准对接精度 benchmark。 |
| docking_precision | `docking/benchmarks/docking_precision` | `benchmarks/docking_precision.yaml` | benchmark | hard | precision | standard | tight+attitude_guard | calm | none | default | 高精度对接 benchmark。 |
| docking_with_currents | `docking/benchmarks/docking_with_currents` | `benchmarks/docking_with_currents.yaml` | benchmark | hard | current | long | relaxed+attitude_guard | rough | none | default | 强海流对接 benchmark。 |
| docking_with_obstacles | `docking/benchmarks/docking_with_obstacles` | `benchmarks/docking_with_obstacles.yaml` | benchmark | hard | obstacles | standard | standard+attitude_guard | moderate | sparse | default | 障碍物对接 benchmark。 |

## Reward Guard

- v3 presets use a mild `attitude_guard` as reward-only shaping: roll/pitch near the base safety truncation threshold becomes negative before `attitude_exceeded`.
- v3 presets use `out_of_bounds` as reward-only failure shaping; `max_distance` termination truth remains unchanged.
- `sac_terminal_v1` uses `distance_reward_mode: gated` to prevent max-step failures from accumulating positive dense distance reward without alignment, corridor, and safe contact speed.
- `sac_terminal_v2` keeps the stronger v4 terminal shaping/overspeed guard as a separate ablation; success thresholds and termination truth remain unchanged.
