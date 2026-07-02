# Target Tracking Config Matrix

这个文件是 `target_tracking` 任务环境配置的人读清单。训练入口使用 `Scenario`
列，例如：

```bash
python algorithms/baseline/drl/train.py --scenario target_tracking/trainability/medium
```

## Config 总览

| ID | Scenario | 文件 | 类型 | 难度 | 测试轴 | 海流 | 目标运动 | 距离精度 | 障碍物 | 传感器 | 用途 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| default | `target_tracking/default` | `default.yaml` | default | easy | baseline | calm | slow_straight | default_tolerance | none | vehicle_current_fls | 保守可启动默认配置。 |
| trainability_easy | `target_tracking/trainability/easy` | `trainability/easy.yaml` | trainability | easy | combined | calm | slow_straight | default_tolerance | none | vehicle_current_fls | 慢速直线目标的可训练性门槛。 |
| trainability_medium | `target_tracking/trainability/medium` | `trainability/medium.yaml` | trainability | medium | combined | moderate | patrol | medium_tolerance | none | vehicle_current_fls | 主 target tracking benchmark。 |
| trainability_hard | `target_tracking/trainability/hard` | `trainability/hard.yaml` | trainability | hard | combined | rough | fast_patrol | tight_tolerance | sparse_dynamic | vehicle_current_fls | 困难综合 benchmark。 |
| current_rough | `target_tracking/robustness/current_rough` | `robustness/current_rough.yaml` | robustness | hard | current | rough | slow_straight | default_tolerance | none | vehicle_current_fls | 单轴测试：rough current。 |
| target_fast | `target_tracking/robustness/target_fast` | `robustness/target_fast.yaml` | robustness | hard | target_motion | calm | fast_straight | default_tolerance | none | vehicle_current_fls | 单轴测试：目标速度提升。 |
| target_maneuver | `target_tracking/robustness/target_maneuver` | `robustness/target_maneuver.yaml` | robustness | hard | target_motion | calm | patrol_vertical | medium_tolerance | none | vehicle_current_fls | 单轴测试：机动目标。 |
| obstacle_dynamic | `target_tracking/robustness/obstacle_dynamic` | `robustness/obstacle_dynamic.yaml` | robustness | hard | obstacles | calm | slow_straight | default_tolerance | sparse_dynamic | vehicle_current_fls | 动态障碍物目标跟踪。 |
| sensor_fls_noisy | `target_tracking/robustness/sensor_fls_noisy` | `robustness/sensor_fls_noisy.yaml` | robustness | hard | sensors | calm | slow_straight | default_tolerance | sparse_static | vehicle_current_fls_noisy | FLS 噪声退化测试。 |
