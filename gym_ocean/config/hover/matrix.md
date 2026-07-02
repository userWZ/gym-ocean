# Hover Config Matrix

这个文件是 `hover` 任务环境配置的人读清单。训练入口使用 `Scenario` 列，例如：

```bash
python algorithms/baseline/drl/train.py --scenario hover/trainability/medium
```

## Config 总览

| ID | Scenario | 文件 | 类型 | 难度 | 测试轴 | 海流 | 初始位置 | 容差 | 障碍物 | 传感器 | 用途 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| default | `hover/default` | `default.yaml` | default | medium | baseline | calm | fixed | tolerance_1m | none | vehicle_current_fls | 保守可启动默认配置。 |
| trainability_easy | `hover/trainability/easy` | `trainability/easy.yaml` | trainability | easy | combined | calm | fixed | tolerance_2m | none | vehicle_current | 悬停第一阶段可训练性门槛。 |
| trainability_medium | `hover/trainability/medium` | `trainability/medium.yaml` | trainability | medium | combined | moderate | spawn_radius_8m | tolerance_1m | none | vehicle_current_fls | 主 hover benchmark。 |
| trainability_hard | `hover/trainability/hard` | `trainability/hard.yaml` | trainability | hard | combined | rough | spawn_radius_18m | tolerance_0_6m | sparse_dynamic | vehicle_current_fls | 困难综合 benchmark。 |
| hover_stability | `hover/benchmarks/hover_stability` | `benchmarks/hover_stability.yaml` | benchmark | hard | precision | moderate | fixed | tolerance_0_5m | none | default | 历史 station-keeping benchmark。 |
| current_rough | `hover/robustness/current_rough` | `robustness/current_rough.yaml` | robustness | hard | current | rough | fixed | tolerance_1m | none | vehicle_current | 单轴测试：rough current。 |
| obstacle_sparse_static | `hover/robustness/obstacle_sparse_static` | `robustness/obstacle_sparse_static.yaml` | robustness | medium | obstacles | calm | fixed | tolerance_1m | sparse_static | vehicle_current_fls_clean | 静态障碍物悬停。 |
| sensor_fls_noisy | `hover/robustness/sensor_fls_noisy` | `robustness/sensor_fls_noisy.yaml` | robustness | hard | sensors | calm | fixed | tolerance_1m | sparse_static | vehicle_current_fls_noisy | FLS 噪声退化测试。 |
