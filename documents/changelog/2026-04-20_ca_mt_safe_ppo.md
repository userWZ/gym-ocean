---
title: CA-MT-SafePPO 多任务安全强化学习主线实现
version: 1.0.0
created: 2026-04-20
updated: 2026-04-20
author: Wang Zihao
status: draft
---

# CA-MT-SafePPO 多任务安全强化学习主线实现

## 概述

本次变更在 `research/safe-rl` 分支实现了 **CA-MT-SafePPO**（Constraint-Aware Multi-Task Safe PPO）首轮可运行版本，目标是为 AUV 多任务 Safe-RL 研究提供统一的 CMDP 约束接口、统一训练入口和统一评估协议。

首轮覆盖任务：

- `terrain_following`
- `path_following`
- `hover`
- `docking`
- `depth_tracking`

当前通用性定义为“同一算法、同一约束接口、同一评估协议跨任务复用”。首篇论文阶段默认按任务独立训练，不强制训练单一 task-conditioned shared policy。

## 核心变更

### 1. 新增 typed constraints 配置

新增 `Config.constraints` 一等字段，使用 `ConstraintsConfig` 表达 Safe-RL 约束集合。

新增文件：

| 文件 | 说明 |
| --- | --- |
| `gym_ocean/config/_core/constraints.py` | 定义 `ConstraintsConfig`、约束名称集合、旧字段兼容解析 |

修改文件：

| 文件 | 说明 |
| --- | --- |
| `gym_ocean/config/_core/config.py` | `Config.from_dict()` 解析 `constraints`，并兼容旧 `costs` / `cost_configs` |
| `gym_ocean/config/__init__.py` | 导出 `ConstraintsConfig` |
| `gym_ocean/config/defaults.yaml` | 增加全局默认约束 schema |

旧配置中的 `costs:` / `cost_configs:` 会被迁移读入，不再被 `Config.from_dict()` 静默忽略。

### 2. 统一 `info["cost_terms"]` 协议

`BaseAUVEnv._compute_cost()` 和 wrapper 输出统一 Safe-RL cost contract。

`cost_terms` 当前包含：

```python
{
    "components": dict,
    "normalized_components": dict,
    "total": float,
    "any_violation": bool,
    "violation_count": int,
    "values": dict,
    "thresholds": dict,
    "violations": dict,
    "limits": dict,
    "priorities": dict,
    "hard_violation": bool,
    "soft_violation": bool,
}
```

涉及修改：

| 文件 | 说明 |
| --- | --- |
| `gym_ocean/envs/components/safety/constraint_evaluator.py` | 从 `Config.constraints` 读取多类约束并输出 normalized cost vector |
| `gym_ocean/envs/base_env.py` | 将 evaluator 输出映射为统一 `cost_terms` |
| `gym_ocean/envs/wrappers/safe_rl_wrapper.py` | 保持 Gymnasium 五返回值，统一转发 `cost_terms` |
| `gym_ocean/envs/wrappers/omnisafe_wrapper.py` | 保持 OmniSafe 六返回值，`cost = cost_terms["total"]` |

当前约束集合包括：

- `collision`
- `seafloor`
- `surface`
- `depth`
- `velocity`
- `attitude`
- `energy`
- `out_of_bounds`
- `docking_contact_velocity`

### 3. 新增 CA-MT-SafePPO

新增自研算法实现：

| 文件 | 说明 |
| --- | --- |
| `algorithms/safe_rl/algorithms/ca_mt_safe_ppo.py` | `CAMTSafePPO` 与 `MultiCostRolloutBuffer` |
| `algorithms/safe_rl/algorithms/__init__.py` | 导出 `CAMTSafePPO` |

当前实现内容：

- rollout buffer 存储 scalar cost 与多维 normalized cost。
- 多维 cost return / advantage 计算。
- 策略采样阶段使用 adjusted reward：

```text
r_adjusted = r - Σ_i λ_i * priority_i * normalized_cost_i
```

- 每个约束维护独立 `λ_i`。
- PID-Lagrangian 更新。
- anti-windup 积分裁剪。
- λ 非负与上限裁剪。
- per-constraint cost、limit、priority、λ、lambda stability 日志。

说明：当前版本复用 Stable-Baselines3 PPO 主优化路径，已具备多约束 Lagrangian 训练闭环；后续论文增强可继续加入显式 K 个 cost critic。

### 4. 训练与评估入口更新

修改文件：

| 文件 | 说明 |
| --- | --- |
| `algorithms/safe_rl/train.py` | 改为 CA-MT-SafePPO 主入口，按 scenario 自动选择任务环境 |
| `algorithms/safe_rl/evaluate.py` | 默认场景修正为有效 safe_rl 场景，输出论文评估字段 |
| `algorithms/safe_rl/train_omnisafe.py` | 保留为外部 baseline 入口，默认输出到 `algorithms/safe_rl/output/omnisafe/` |

训练输出仍遵守分支约定：

- 训练产物：`algorithms/safe_rl/output/`
- 评估结果：`algorithms/safe_rl/result/`

### 5. 五任务 safe_rl 场景补齐

新增或更新配置：

| 任务 | 场景 |
| --- | --- |
| terrain_following | `gym_ocean/config/terrain_following/safe_rl/stage4_obstacles.yaml` |
| path_following | `gym_ocean/config/path_following/safe_rl/constrained_navigation.yaml` |
| path_following | `gym_ocean/config/path_following/safe_rl/energy_constrained.yaml` |
| hover | `gym_ocean/config/hover/safe_rl/hover_with_constraints.yaml` |
| docking | `gym_ocean/config/docking/safe_rl/docking_with_constraints.yaml` |
| depth_tracking | `gym_ocean/config/depth_tracking/safe_rl/depth_with_constraints.yaml` |

配置原则：

- 奖励只表达任务目标。
- 安全只进入 cost。
- 避免 reward/cost 对同一安全事件重复建模。

### 6. 清理旧阶段与旧测试入口

修复旧阶段名残留：

| 文件 | 说明 |
| --- | --- |
| `algorithms/safe_rl/curriculum/cacrl_manager.py` | 替换不存在的 `stage1_loose` / `stage2_medium` / `stage3_strict` / `stage4_tight` |
| `algorithms/safe_rl/configs/cacrl_stages.yaml` | 同步替换课程场景 |
| `algorithms/safe_rl/run_experiments.sh` | 同步替换训练和评估场景 |

更新旧 smoke 脚本：

| 文件 | 说明 |
| --- | --- |
| `algorithms/safe_rl/test_safe_rl.py` | 不再引用已删除的 `SafeTerrainFollowingEnv` |
| `algorithms/safe_rl/test_omnisafe.py` | 不再引用不存在的 `GymOceanEnv` |

### 7. 文档

新增 Safe-RL 方法设计文档：

| 文件 | 说明 |
| --- | --- |
| `documents/safe-rl/01_research_design.md` | 记录问题定义、CMDP 建模、算法、课程、实验协议与引用 |

## 测试与验证

已运行：

```bash
python3 -m pytest tests/unit/ -q
python3 -m pytest tests/integration/test_info_contract.py -q
python3 -m pytest tests/integration/test_complete_simulation.py -k "safe" -q
python3 algorithms/safe_rl/train.py --help
python3 algorithms/safe_rl/train_omnisafe.py --help
python3 algorithms/safe_rl/test_safe_rl.py
python3 algorithms/safe_rl/test_omnisafe.py
python3 algorithms/safe_rl/train.py \
  --scenario path_following/safe_rl/constrained_navigation \
  --timesteps 128 \
  --n-envs 1 \
  --no-subprocess \
  --no-vec-normalize \
  --output-dir /tmp/gym_ocean_safe_rl_smoke \
  --exp-name smoke \
  --no-tensorboard \
  --verbose 0
```

结果：

| 命令 | 结果 |
| --- | --- |
| `pytest tests/unit/` | 416 passed |
| `pytest tests/integration/test_info_contract.py` | 20 passed |
| `pytest tests/integration/test_complete_simulation.py -k "safe"` | 1 passed, 3 deselected |
| `train.py --help` | 通过 |
| `train_omnisafe.py --help` | 通过 |
| `test_safe_rl.py` | 通过 |
| `test_omnisafe.py` | 通过 |
| CA-MT-SafePPO 128-step smoke training | 通过 |

额外验证：

- 五个 safe_rl 场景均完成 reset/step smoke test。
- `SafeRLWrapper` 与 `OmniSafeWrapper` 均暴露统一 `cost_terms`。
- OmniSafe `GymOceanCMDP` safe_rl 场景注册检查通过。

## 后续工作

- 为每个任务扩展 easy / medium / hard safe_rl 场景。
- 增加正式多 seed 训练脚本与结果聚合。
- 为 CA-MT-SafePPO 增加显式 K 个 cost critic，用于论文版本完整实现。
- 补充 ablation：去课程、去 PID、标量 cost。
- 输出论文图表：Pareto 曲线、约束违反热力图、五任务雷达图、泛化箱线图、典型轨迹可视化。
