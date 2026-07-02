# Depth Tracking Config Matrix

这个文件是 `depth_tracking` 任务环境配置的人读清单。训练入口使用 `Scenario` 列，例如：

```bash
python algorithms/baseline/drl/train.py --scenario depth_tracking/trainability/medium
```

## Config 总览

| ID | Scenario | 文件 | 类型 | 难度 | 测试轴 | 海流 | profile | 深度带 | 传感器 | 用途 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| default | `depth_tracking/default` | `default.yaml` | default | medium | baseline | moderate | sinusoidal | medium_band | vehicle_energy | 保守可启动默认配置。 |
| trainability_easy | `depth_tracking/trainability/easy` | `trainability/easy.yaml` | trainability | easy | combined | calm | constant | shallow_narrow | vehicle_energy | 深度保持第一阶段可训练性门槛。 |
| trainability_medium | `depth_tracking/trainability/medium` | `trainability/medium.yaml` | trainability | medium | combined | moderate | sinusoidal | medium_band | vehicle_energy | 主 depth tracking benchmark。 |
| trainability_hard | `depth_tracking/trainability/hard` | `trainability/hard.yaml` | trainability | hard | combined | rough | step | wide_band | vehicle_current_energy | 困难综合 benchmark。 |
| current_rough | `depth_tracking/robustness/current_rough` | `robustness/current_rough.yaml` | robustness | hard | current | rough | sinusoidal | medium_band | vehicle_current_energy | 单轴测试：rough current。 |
| profile_step | `depth_tracking/robustness/profile_step` | `robustness/profile_step.yaml` | robustness | hard | profile | calm | step | medium_band | vehicle_energy | 单轴测试：阶跃深度目标。 |
| sensor_dvl_noisy | `depth_tracking/robustness/sensor_dvl_noisy` | `robustness/sensor_dvl_noisy.yaml` | robustness | hard | sensors | moderate | sinusoidal | medium_band | vehicle_dvl_high_noise_energy | DVL 高噪声退化测试。 |
