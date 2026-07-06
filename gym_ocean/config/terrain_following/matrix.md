# Terrain Following Config Matrix

这个文件是 `terrain_following` 任务环境配置的人读清单。训练入口使用 `Scenario`
列，例如：

```bash
python algorithms/baseline/drl/train.py --scenario terrain_following/trainability/medium
```

## Config 总览

| ID | Scenario | 文件 | 类型 | 难度 | 测试轴 | 海流 | 地形 | clearance | route | 传感器 | 用途 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| default | `terrain_following/default` | `default.yaml` | default | medium | baseline | calm | slope | standard | medium_s_curve | terrain_fls | 保守可启动默认配置。 |
| trainability_easy | `terrain_following/trainability/easy` | `trainability/easy.yaml` | trainability | easy | combined | calm | slope_smooth | wide_band | short_smooth | terrain_fls_clean | 第一阶段可训练性门槛。 |
| trainability_medium | `terrain_following/trainability/medium` | `trainability/medium.yaml` | trainability | medium | combined | moderate | slope | standard_band | medium_s_curve | terrain_fls | 主 terrain following benchmark。 |
| trainability_hard | `terrain_following/trainability/hard` | `trainability/hard.yaml` | trainability | hard | combined | rough | complex | tight_band | long_complex | terrain_fls | 困难综合 benchmark。 |
| complex_no_obstacles | `terrain_following/benchmarks/complex_no_obstacles` | `benchmarks/complex_no_obstacles.yaml` | benchmark | hard | benchmark | eddy_rich | complex | tight_band | long_complex | terrain_fls | 复杂地形无障碍历史 benchmark。 |
| stress_rough_clearance | `terrain_following/benchmarks/stress_rough_clearance` | `benchmarks/stress_rough_clearance.yaml` | benchmark | stress | stress | rough_dynamic | custom_multi_feature | tight_band_low_margin | long_complex_high_amplitude | terrain_fls | 粗糙地形和低 clearance 压力测试。 |

备注：trainability/benchmark preset 可启用 `time_penalty`、clearance `out_of_band_penalty`、tracking soft-boundary penalty 与 `failure_guard` 作为 reward shaping；success 仍只由终点、终端 clearance band 和 band occupancy 决定。
