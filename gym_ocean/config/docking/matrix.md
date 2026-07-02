# Docking Config Matrix

这个文件是 `docking` 任务环境配置的人读清单。训练入口使用 `Scenario` 列，例如：

```bash
python algorithms/baseline/drl/train.py --scenario docking/benchmarks/sac_easy_v1
```

## Config 总览

| ID | Scenario | 文件 | 类型 | 难度 | 测试轴 | 进近 | 精度 | 海流 | 障碍物 | 传感器 | 用途 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| default | `docking/default` | `default.yaml` | default | medium | baseline | standard | standard | calm | none | fls_usbl_no_noise | 保守可启动默认配置。 |
| sac_easy_v1 | `docking/benchmarks/sac_easy_v1` | `benchmarks/sac_easy_v1.yaml` | benchmark | easy | trainability | short_approach | standard | calm | none | current_only | SAC easy baseline。 |
| sac_terminal_v1 | `docking/benchmarks/sac_terminal_v1` | `benchmarks/sac_terminal_v1.yaml` | benchmark | easy | terminal | terminal | standard | calm | none | current_only | 终端对接学习门槛 v1。 |
| sac_terminal_v2 | `docking/benchmarks/sac_terminal_v2` | `benchmarks/sac_terminal_v2.yaml` | benchmark | easy | terminal | terminal | speed_guard | calm | none | current_only | 终端对接学习门槛 v2，含 overspeed guard。 |
| docking_accuracy | `docking/benchmarks/docking_accuracy` | `benchmarks/docking_accuracy.yaml` | benchmark | medium | accuracy | standard | standard | moderate | none | default | 标准对接精度 benchmark。 |
| docking_precision | `docking/benchmarks/docking_precision` | `benchmarks/docking_precision.yaml` | benchmark | hard | precision | standard | tight | calm | none | default | 高精度对接 benchmark。 |
| docking_with_currents | `docking/benchmarks/docking_with_currents` | `benchmarks/docking_with_currents.yaml` | benchmark | hard | current | long | relaxed | rough | none | default | 强海流对接 benchmark。 |
| docking_with_obstacles | `docking/benchmarks/docking_with_obstacles` | `benchmarks/docking_with_obstacles.yaml` | benchmark | hard | obstacles | standard | standard | moderate | sparse | default | 障碍物对接 benchmark。 |
