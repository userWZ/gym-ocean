# 奖励构成精简指南（与当前实现对齐）

## 组件来源与别名
- 主目录：通用奖励/成本组件位于 `gym_ocean/envs/rewards/`。  
- 别名：path_following、hover、trajectory_tracking 任务下的奖励文件仅做导出别名，直接复用上述实现。  
- 例外：Area Coverage 任务自带 `coverage`、`coverage_efficiency` 等组件（`gym_ocean/tasks/area_coverage/rewards/`），不是统一收敛到 envs/rewards。

## 当前组合器行为（AUVEnv._initialize_rewards）
- 入口：`create_reward_composer`。  
- 组件列表来源：优先使用运行时 `rewards`；否则读取对应任务 `config/<task>/default.yaml` 的 `rewards`；若缺省则回退为 `['tracking']`。`config/defaults.yaml` 中列出的奖励列表不会自动加入。  
- 权重合并：`config/defaults.yaml` 的 `reward_weights`（已扁平化）→ 任务默认 `reward_weights` → 运行时 `reward_weights`。  
- 组件配置：仅传入运行时 `reward_configs`；`config/defaults.yaml` 中的 `reward_configs` 目前不会被自动合并。

## 现有默认组合（代码实际生效）
- path_following：`['tracking']`（因为任务默认未声明 `rewards`，回退到单一 tracking）。  
- hover / docking：`['position_tracking', 'obstacle_avoidance', 'smoothness']`。  
- trajectory_tracking：`['trajectory_tracking', 'obstacle_avoidance', 'energy']`。  
- Safe RL：`SafeRLWrapper` 默认成本组件为 `['collision', 'velocity']`，其余成本需手动指定。

## 配置与覆盖示例
- Python 运行时覆盖：
  ```python
  import gymnasium as gym
  import gym_ocean

  env = gym.make(
      'Ocean-PathFollowing-v0',
      rewards=['tracking', 'obstacle_avoidance', 'energy'],
      reward_weights={'tracking': 0.7, 'obstacle_avoidance': 0.3, 'energy': 1.0},
      reward_configs={'tracking': {'progress_weight': 0.1}},  # 仅运行时配置会生效
  )
  ```
- YAML 预设：在 `config/<task>/default.yaml` 中声明 `rewards` / `reward_weights`，可作为默认被 AUVEnv 读取；若需要 `reward_configs` 生效，需通过运行时参数传入。

## 调试要点
- `info['rewards']['reward_components']`：各组件原始值；`info['rewards']['reward_weighted']`：乘权后值。  
- 若需要 defaults.yaml 中的 `reward_configs`（如 tracking/energy 细节）参与，请在创建环境时显式提供同名 `reward_configs`。  
- 调整新组件或权重时，建议先单独激活目标组件跑一小段采样，校验符号与量级，再加入组合。
