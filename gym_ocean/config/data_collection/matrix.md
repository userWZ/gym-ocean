# Data Collection Config Matrix

这个文件是 `data_collection` 任务环境配置的人读清单。训练入口使用 `Scenario` 列，例如：

```bash
python algorithms/baseline/drl/train.py --scenario data_collection/trainability/medium
```

## Config 总览

| ID | Scenario | 文件 | 类型 | 难度 | 测试轴 | 海流 | 节点场 | 采集预算 | 通信 | 障碍物 | 传感器 | 用途 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| default | `data_collection/default` | `default.yaml` | default | medium | baseline | moderate | standard | standard_quota | standard_radius | none | vehicle_current_fls | 保守可启动默认配置。 |
| trainability_easy | `data_collection/trainability/easy` | `trainability/easy.yaml` | trainability | easy | combined | calm | sparse_near | low_quota | generous_radius | none | vehicle_current | 数据采集第一阶段可训练性门槛。 |
| trainability_medium | `data_collection/trainability/medium` | `trainability/medium.yaml` | trainability | medium | combined | moderate | standard | standard_quota | standard_radius | none | vehicle_current_fls | 主 data collection benchmark。 |
| trainability_hard | `data_collection/trainability/hard` | `trainability/hard.yaml` | trainability | hard | combined | rough | dense_wide | high_quota | tight_radius | sparse_static | vehicle_current_fls_clean | 困难综合 benchmark，含复杂地形、海流、更多节点和障碍物。 |
| current_rough | `data_collection/robustness/current_rough` | `robustness/current_rough.yaml` | robustness | hard | current | rough | standard | standard_quota | standard_radius | none | vehicle_current_fls | 单轴测试：rough current。 |
| nodes_dense | `data_collection/robustness/nodes_dense` | `robustness/nodes_dense.yaml` | robustness | hard | node_field | moderate | dense_wide | high_quota | standard_radius | none | vehicle_current_fls | 单轴测试：节点密度和采集预算提升。 |
| obstacle_sparse_static | `data_collection/robustness/obstacle_sparse_static` | `robustness/obstacle_sparse_static.yaml` | robustness | medium | obstacles | moderate | standard | standard_quota | standard_radius | sparse_static | vehicle_current_fls_clean | 静态障碍物下的数据采集。 |
| sensor_fls_noisy | `data_collection/robustness/sensor_fls_noisy` | `robustness/sensor_fls_noisy.yaml` | robustness | hard | sensors | moderate | standard | standard_quota | standard_radius | sparse_static | vehicle_current_fls_noisy | FLS 噪声退化测试。 |

## 使用建议

- `trainability/*`：展示数据采集从 easy 到 hard 的可训练性阶梯。
- `robustness/current_rough`：隔离海流扰动对节点接近与采集效率的影响。
- `robustness/nodes_dense`：隔离节点密度、采集预算和 buffer 压力。
- `robustness/obstacle_sparse_static`：测试避障与采集目标切换的耦合。
- `robustness/sensor_fls_noisy`：测试避障感知噪声退化。
