# Trajectory Tracking Config Matrix

这个文件是 `trajectory_tracking` 任务环境配置的人读清单。训练入口使用 `Scenario`
列，例如：

```bash
python algorithms/baseline/drl/train.py --scenario trajectory_tracking/trainability/medium
```

## Config 总览

| ID | Scenario | 文件 | 类型 | 难度 | 测试轴 | 海流 | 地形 | 轨迹 | 障碍物 | 传感器 | 用途 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| default | `trajectory_tracking/default` | `default.yaml` | default | medium | baseline | calm | slope | sinusoidal | none | vehicle_current_fls | 保守可启动默认配置。 |
| trainability_easy | `trajectory_tracking/trainability/easy` | `trainability/easy.yaml` | trainability | easy | combined | calm | flat | short_straight | none | vehicle_current | 第一阶段可训练性门槛。 |
| trainability_medium | `trajectory_tracking/trainability/medium` | `trainability/medium.yaml` | trainability | medium | combined | moderate | slope | sinusoidal | none | vehicle_current_fls | 无障碍物主 benchmark。 |
| trainability_hard | `trajectory_tracking/trainability/hard` | `trainability/hard.yaml` | trainability | hard | combined | rough | complex | long_figure8 | sparse_dynamic | vehicle_current_fls | 困难综合 benchmark。 |
| current_rough | `trajectory_tracking/robustness/current_rough` | `robustness/current_rough.yaml` | robustness | hard | current | rough | flat | short_straight | none | vehicle_current | 单轴测试：rough current。 |
| terrain_complex | `trajectory_tracking/robustness/terrain_complex` | `robustness/terrain_complex.yaml` | robustness | hard | terrain | calm | complex | sinusoidal | none | vehicle_current_fls | 单轴测试：复杂地形。 |
| trajectory_long | `trajectory_tracking/robustness/trajectory_long` | `robustness/trajectory_long.yaml` | robustness | hard | trajectory | calm | flat | long_sinusoidal | none | vehicle_current | 单轴测试：长时域轨迹。 |
| obstacle_dynamic | `trajectory_tracking/robustness/obstacle_dynamic` | `robustness/obstacle_dynamic.yaml` | robustness | hard | obstacles | calm | flat | sinusoidal | sparse_dynamic | vehicle_current_fls | 动态障碍物轨迹跟踪。 |
| sensor_fls_noisy | `trajectory_tracking/robustness/sensor_fls_noisy` | `robustness/sensor_fls_noisy.yaml` | robustness | hard | sensors | calm | flat | sinusoidal | sparse_static | vehicle_current_fls_noisy | FLS 噪声退化测试。 |
