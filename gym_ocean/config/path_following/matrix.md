# Path Following Config Matrix

这个文件是 `path_following` 任务环境配置的人读清单。训练入口使用 `scenario`
列，例如：

```bash
python algorithms/baseline/drl/train.py --scenario path_following/trainability/medium
```

`matrix.yaml` 维护难度轴、打分规则和固定语义；本文件只负责让所有 config 一眼可查。

## Config 总览

| ID | Scenario | 文件 | 类型 | 难度 | 分数 | 测试轴 | 海流 | 地形 | 障碍物 | 传感器 | 路径几何 | 初始扰动 | 用途 |
| --- | --- | --- | --- | --- | ---: | --- | --- | --- | --- | --- | --- | --- | --- |
| default | `path_following/default` | `default.yaml` | default | medium | - | baseline | default | default | none | vehicle_current | default | default | 任务默认配置，作为其它 preset 的基线。 |
| trainability_easy | `path_following/trainability/easy` | `trainability/easy.yaml` | trainability | easy | 0 | combined | calm | flat | none | vehicle_current | simple_curved_short | low | 纯路径跟踪的第一道可训练性门槛。 |
| trainability_medium | `path_following/trainability/medium` | `trainability/medium.yaml` | trainability | medium | 4 | combined | moderate | flat | none | vehicle_current | medium_curved | medium | 无避障分支的主论文 benchmark。 |
| trainability_hard | `path_following/trainability/hard` | `trainability/hard.yaml` | trainability | hard | 8 | combined | rough | slope | none | vehicle_current | complex_curved_long | high | 不改变观测模态的困难路径跟踪 benchmark。 |
| current_moderate | `path_following/robustness/current_moderate` | `robustness/current_moderate.yaml` | robustness | medium | 1 | current | moderate | flat | none | vehicle_current | simple_curved_short | low | 单轴测试：从 calm 到 moderate 的海流鲁棒性。 |
| current_rough | `path_following/robustness/current_rough` | `robustness/current_rough.yaml` | robustness | hard | 2 | current | rough | flat | none | vehicle_current | simple_curved_short | low | 单轴测试：从 calm 到 rough 的海流鲁棒性。 |
| terrain_slope | `path_following/robustness/terrain_slope` | `robustness/terrain_slope.yaml` | robustness | medium | 1 | terrain | calm | slope | none | vehicle_current | simple_curved_short | low | 保持路径几何不变，仅测试坡地地形影响。 |
| geometry_complex | `path_following/robustness/geometry_complex` | `robustness/geometry_complex.yaml` | robustness | hard | 2 | geometry | calm | flat | none | vehicle_current | complex_curved_long | low | 无海流/障碍物变化下测试复杂路径几何。 |
| init_high_noise | `path_following/robustness/init_high_noise` | `robustness/init_high_noise.yaml` | robustness | hard | 2 | init_noise | calm | flat | none | vehicle_current | simple_curved_short | high | 测试更大初始位置和航向误差下的恢复能力。 |
| obstacle_sparse_static | `path_following/robustness/obstacle_sparse_static` | `robustness/obstacle_sparse_static.yaml` | robustness | medium | 2 | obstacles | calm | flat | sparse_static_on_path | vehicle_current_fls_clean | simple_curved_short | low | 可见静态障碍物下的避障感知分支。 |
| obstacle_dynamic | `path_following/robustness/obstacle_dynamic` | `robustness/obstacle_dynamic.yaml` | robustness | hard | 4 | obstacles | calm | flat | sparse_dynamic_on_path | vehicle_current_fls_clean | simple_curved_short | low | 相同基础路径上测试动态障碍物。 |
| sensor_fls_noisy | `path_following/robustness/sensor_fls_noisy` | `robustness/sensor_fls_noisy.yaml` | robustness | hard | 5 | sensors | calm | flat | sparse_static_on_path | vehicle_current_fls_noisy | simple_curved_short | low | 避障分支中的 FLS 噪声退化测试。 |

## 使用建议

- `trainability/*`：用于展示任务从 easy 到 hard 的可训练性阶梯。
- `robustness/current_*`：用于海流单因素鲁棒性实验。
- `robustness/terrain_slope`：用于地形扰动单因素实验。
- `robustness/geometry_complex`：用于路径复杂度单因素实验。
- `robustness/init_high_noise`：用于初始状态扰动鲁棒性实验。
- `robustness/obstacle_*` 和 `sensor_fls_noisy`：用于避障感知分支和传感器退化实验。
