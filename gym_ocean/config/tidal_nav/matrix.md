# Tidal Navigation Config Matrix

这个文件是 `tidal_nav` 任务环境配置的人读清单。训练入口使用 `Scenario` 列，例如：

```bash
python algorithms/baseline/drl/train.py --scenario tidal_nav/trainability/medium
```

## Config 总览

| ID | Scenario | 文件 | 类型 | 难度 | 测试轴 | 海流 | 目标距离 | 障碍物 | 传感器 | 用途 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| default | `tidal_nav/default` | `default.yaml` | default | medium | baseline | rough | medium | none | vehicle_current | 保守可启动默认配置。 |
| trainability_easy | `tidal_nav/trainability/easy` | `trainability/easy.yaml` | trainability | easy | combined | moderate | short | none | vehicle_current | 潮流导航第一阶段可训练性门槛。 |
| trainability_medium | `tidal_nav/trainability/medium` | `trainability/medium.yaml` | trainability | medium | combined | rough | medium | none | vehicle_current | 主 tidal navigation benchmark。 |
| trainability_hard | `tidal_nav/trainability/hard` | `trainability/hard.yaml` | trainability | hard | combined | rough_dynamic | long | sparse_dynamic | vehicle_current_fls | 困难综合 benchmark。 |
| distance_long | `tidal_nav/robustness/distance_long` | `robustness/distance_long.yaml` | robustness | hard | goal_distance | rough | long | none | vehicle_current | 单轴测试：长距离目标。 |
| obstacle_sparse_static | `tidal_nav/robustness/obstacle_sparse_static` | `robustness/obstacle_sparse_static.yaml` | robustness | medium | obstacles | rough | medium | sparse_static | vehicle_current_fls_clean | 静态障碍物潮流导航。 |
| sensor_dvl_noisy | `tidal_nav/robustness/sensor_dvl_noisy` | `robustness/sensor_dvl_noisy.yaml` | robustness | hard | sensors | rough | medium | none | vehicle_current_dvl_noisy | DVL 高噪声退化测试。 |
