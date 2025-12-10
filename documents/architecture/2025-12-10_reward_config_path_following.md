# 路径跟踪奖励配置问题与改进草案

## 背景
- 现有路径跟踪奖励实现分散在 `PathFollowingReward`、`PathFollowingEnv`、`RewardCalculator`，且配置与默认值多处不一致，导致 YAML/EnvConfig 中的权重和开关无法生效。

## 已发现的问题
- **未应用权重/开关**：`PathFollowingEnv` 加载了 `reward_weights`，但 `_compute_reward` 直接返回 `PathFollowingReward.compute`，未乘权重，也无法按 `rewards` 列表启用/禁用组件。
- **字段命名不匹配**：`reward_configs.tracking` 提供 `cross_track_weight/heading_weight/...`，但 `PathFollowingReward` 读取 `k_cross_track/k_heading/...`，自定义配置被静默忽略。
- **组件集合冲突**：`EnvConfig.defaults.yaml` 的组件名（tracking/obstacle_avoidance/...）与 `PathFollowingEnv.REWARD_SCHEMA`（progress/cross_track/heading/...）两套并存，用户难以理解且实际不起作用。
- **旧实现残留**：`envs/components/reward_calculator.py` 与当前路径跟踪流程无交集，易误导继续修改错误入口。
- **无法显式关闭组件**：避障仅在无 `sensor_readings` 时为 0，无法通过配置关闭；其他组件也不可选。

## 改进目标
- 统一奖励组件命名、权重和开关的配置契约，默认值与代码行为一致且可覆盖。
- 保持向后兼容（接受旧字段），但显式告警或记录兼容路径。
- 支持最小变更地控制“启用哪些组件、每个组件的权重、具体参数”。

## 方案草案
1) **规范奖励组件集合**（建议沿用 defaults.yaml 的命名）
   - 组件：`tracking`, `obstacle_avoidance`, `roll_stability`, `rudder_usage`, `elevator_usage`, `energy`, （可扩展 `smoothness`, `safety`, `progress_bonus` 等）
   - 配置入口：
     - `rewards: [list]` 决定启用的组件
     - `reward_weights: {component: float}` 线性加权
     - `reward_configs: {component: {...}}` 组件参数

2) **统一字段，不做多层别名**
   - 配置只接受 `k_cross_track/k_heading/k_pitch/k_progress` 等标准键，移除旧别名。
   - 避障相关直接使用 `sonar_range/sensor_span/sensor_suite`，不再从其他层映射。

3) **应用权重与开关**
   - 在 `PathFollowingEnv._compute_reward` 中：
     - 根据 `rewards` 列表决定调用哪些组件函数（缺省则按默认列表）
     - 对每个组件输出乘以 `reward_weights.get(name, 1.0)`，汇总为 total
     - 未启用的组件返回 0 并保留在 `reward_components` 里便于记录
   - 预留 `lambda` 风格组合（例如 `tracking` 与 `obstacle_avoidance` 的凸组合）作为兼容选项。

4) **整理旧实现**
   - 将 `envs/components/reward_calculator.py` 标记为 deprecated 或移除路径跟踪调用链，避免误用。

5) **文档与示例更新**
   - 在 `defaults.yaml` 与 `env_config.py` 注释中更新新字段/别名说明。
   - 给出最小可用示例：
     ```yaml
     rewards: [tracking, obstacle_avoidance, energy]
     reward_weights:
       tracking: 0.6
       obstacle_avoidance: 0.4
       energy: 1.0
     reward_configs:
       tracking:
         k_cross_track: 0.0001   # 兼容 cross_track_weight
         k_heading: 1.0
         k_pitch: 1.0
         k_progress: 0.0
       obstacle_avoidance:
         sonar_range: 25
         sensor_span: [140, 140]
         sensor_suite: [15, 15]
       energy:
         penalty_coefficient: 0.1
         efficiency_coefficient: 0.05
         max_efficiency_reward: 0.05
     ```

## 决策点（请确认）
- 组件命名与默认列表是否沿用 defaults.yaml（tracking/obstacle_avoidance/...）？
- 是否需要保留 lambda 风格组合（tracking/obstacle_avoidance 的凸权重）？
- 兼容层的警告策略：logger.warn 还是静默映射？
- 旧 `RewardCalculator` 是否直接标记 deprecated 或移除？
