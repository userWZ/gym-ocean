---
title: Gym-Ocean 实验配置规范
version: 1.3.0
created: 2026-06-25
updated: 2026-07-02
author: Wang Zihao
status: draft
---
# Gym-Ocean 实验配置规范

本文定义 Gym-Ocean 日常实验中配置文件的分层、命名、修改、冻结和验证规则。目标是让一次实验能回答三个问题：

- 用了哪个环境定义？
- 用了哪个算法和超参数配置？
- 命令行覆盖了哪些字段，最终配置快照保存在哪里？

实验配置规范与实验执行规范配套使用：

- 执行流程、run_id、结果目录和远程同步见 `documents/guides/10_experiment_execution_standard.md`。
- 环境配置系统本身的字段含义见 `documents/guides/02_configuration_guide.md`。
- 训练能力模块、skills / agents 使用边界见 `documents/guides/11_training_skills_standard.md`；
  本文只约束配置分层和 run 级快照，不重复定义 agent / skill 工作流。

## 1. 配置分层

实验配置分为四层，禁止混用职责：

| 层级                  | 路径                                                                         | 作用                                             | 是否可复用 |
| --------------------- | ---------------------------------------------------------------------------- | ------------------------------------------------ | ---------- |
| 环境基础配置          | `gym_ocean/config/defaults.yaml`、`gym_ocean/config/<task>/default.yaml`                 | 定义任务、车辆、环境、奖励和终止条件的默认行为         | 是         |
| 环境 preset           | `gym_ocean/config/<task>/{trainability,robustness,benchmarks}/<preset>.yaml`              | 定义可重复引用的训练难度、鲁棒性或 benchmark 场景      | 是         |
| 环境矩阵索引          | `gym_ocean/config/<task>/matrix.yaml`、`gym_ocean/config/<task>/matrix.md`                 | 维护论文实验矩阵、难度轴、scenario id 与 preset 的映射 | 是         |
| 算法配置              | `algorithms/<method>/drl/configs/<algo>.yaml`                                             | 定义 PPO/SAC/TD3/DDPG 等训练超参数                     | 是         |
| run 级配置快照        | `algorithms/<method>/result/<run_id>/config/`                                             | 保存本次实验实际使用的配置副本、覆盖项和解析结果       | 否         |

加载顺序遵循：

```text
gym_ocean/config/defaults.yaml
-> gym_ocean/config/<task>/default.yaml
-> gym_ocean/config/<task>/<category>/<preset>.yaml
-> 运行时覆盖
```

其中 `<category>` 目前推荐使用 `trainability/`、`robustness/`、`benchmarks/`。
`matrix.yaml` 是实验矩阵索引，不参与 `compose_config()` 加载链，也不作为训练脚本的
`--scenario` 直接输入。

算法侧遵循：

```text
train.py 内置算法默认值
-> algorithms/<method>/drl/configs/<algo>.yaml
-> 命令行参数覆盖
```

命令行覆盖优先级最高，但也最容易丢失，因此必须记录到 `commands.sh` 和
`EXPERIMENT_PRESET.md`。

## 2. 固定目录

环境 preset 只放在 `gym_ocean/config/`。训练环境配置不得放在 `gym_ocean/` 外、
`algorithms/` 内或 `documents/` 内；这些位置只能引用环境 preset 或保存 run 级快照。

```text
gym_ocean/config/<task>/default.yaml
gym_ocean/config/<task>/matrix.yaml
gym_ocean/config/<task>/matrix.md
gym_ocean/config/<task>/trainability/<level>.yaml
gym_ocean/config/<task>/robustness/<axis_or_case>.yaml
gym_ocean/config/<task>/benchmarks/<preset>.yaml
```

算法配置只放在对应方法目录：

```text
algorithms/<method>/drl/configs/<algo>.yaml
algorithms/<method>/drl/configs/<variant>.yaml
algorithms/<method>/drl/configs/validation/<scenario>.yaml
```

每次实验的配置快照固定放：

```text
algorithms/<method>/result/<run_id>/config/
```

推荐结构：

```text
config/
├── algorithm.yaml          # 本次使用的算法 YAML 副本
├── env_preset.yaml         # 本次使用的环境 preset 副本；default 可按需保存
├── resolved_env.yaml       # compose_config 后的环境配置快照
├── cli_overrides.yaml      # 命令行覆盖项
└── config_sources.md       # 配置来源、commit、sha256、人工备注
```

训练脚本自动写入的 `algorithms/<method>/output/.../config.yaml` 是模型产物侧快照；
`result/<run_id>/config/` 是实验记录侧快照。正式实验需要让两者能互相对应。

## 3. 命名规则

环境 preset 使用小写 snake_case：

```text
easy.yaml
medium.yaml
hard.yaml
current_rough.yaml
obstacle_dynamic.yaml
stress_rough_clearance.yaml
```

推荐目录语义：

- `trainability/`：任务可训练性阶梯，通常含 `easy.yaml`、`medium.yaml`、`hard.yaml`。
- `robustness/`：单环境元素扫描或压力 case，例如 `current_rough.yaml`、`sensor_fls_noisy.yaml`。
- `benchmarks/`：长期主 benchmark 或历史已固定 benchmark。
- `matrix.yaml`：维护矩阵元数据、难度轴、打分规则和固定语义；文件名固定。
- `matrix.md`：维护便于查看的 config 清单和逐场景表格；文件名固定。

算法配置使用算法名或明确变体名：

```text
ppo.yaml
sac.yaml
ppo_smoke.yaml
sac_seed3.yaml
```

不要把日期、run_id 或个人备注写进可复用 preset 文件名。日期和本次目的属于
`run_id`、`EXPERIMENT_PRESET.md` 和 `RUN_NOTE.md`。

## 4. 修改准则

一次性探索只写 run 级覆盖：

```text
algorithms/<method>/result/<run_id>/config/cli_overrides.yaml
```

同一算法超参数预计重复使用两次以上，再提升为算法配置：

```text
algorithms/<method>/drl/configs/<variant>.yaml
```

场景定义本身需要被多个实验引用时，必须提升为 `gym_ocean/config/<task>/`
下的环境 preset。根据用途选择目录：

```text
gym_ocean/config/<task>/trainability/<level>.yaml
gym_ocean/config/<task>/robustness/<axis_or_case>.yaml
gym_ocean/config/<task>/benchmarks/<preset>.yaml
```

论文实验矩阵需要同步更新：

```text
gym_ocean/config/<task>/matrix.yaml
gym_ocean/config/<task>/matrix.md
```

禁止为了某一次训练结果直接修改共享 `default.yaml`。如果必须修改默认行为，需要同时说明它是环境定义变更，并补充测试和环境验证。

## 5. 算法配置必填项

算法 YAML 至少应表达以下内容：

- `algorithm`：`PPO`、`SAC`、`TD3`、`DDPG`。
- `total_timesteps`：默认训练预算；正式 run 可由 CLI 覆盖，但必须记录。
- `n_envs`：并行环境数；off-policy 算法默认谨慎使用 `1`。
- 归一化：`normalize_obs`、`normalize_reward`、`clip_obs`、`clip_reward`。
- 核心超参数：学习率、batch、discount、更新频率等。
- `policy_kwargs`：网络结构。
- 保存与评估节奏：`save_freq`、`eval_freq`、`n_eval_episodes`。

PPO 当前默认要求显式记录 `normalize_obs: true`，因为环境输出 raw 物理量，训练侧需要
`VecNormalize` 平衡观测量级。关闭归一化必须写入实验风险。

## 6. 环境 preset 与矩阵准则

环境 preset 定义的是任务本身，不定义训练技巧。

允许写入：

- 任务名、车辆、步长、episode 长度。
- 海流、地形、障碍物、传感器、路径或目标。
- reward 组件、reward 权重、termination / success 所需阈值。
- Safe-RL 明确消费的 `costs`、`cost_configs`、`constraints`。

禁止写入：

- PPO/SAC/TD3/DDPG 超参数。
- TensorBoard、checkpoint、远程主机或 GPU。
- 只为某一次 run 服务的 seed、run_id、输出路径。
- 为了适配训练曲线而事后改 success 阈值、evaluator 或 wrapper 顺序。

论文矩阵使用 `gym_ocean/config/<task>/matrix.yaml` 和
`gym_ocean/config/<task>/matrix.md` 成对维护。`matrix.yaml` 记录：

- 难度轴：例如 `current`、`terrain`、`obstacles`、`sensors`、`geometry`、`init_noise`。
- 难度分层：`easy`、`medium`、`hard`、`stress` 的判定口径。

`matrix.md` 记录一行一个 scenario 的表格字段：

- scenario id 与 preset 文件映射。
- level、score、axis_under_test。
- current、terrain、obstacles、sensors、geometry、init_noise 等环境元素取值。
- 每个 scenario 的实验目的：trainability、main benchmark、single-axis robustness、stress 等。

矩阵只描述和索引环境 preset，不写算法超参数、训练预算、seed、GPU 或输出路径。

## 7. Run 级配置记录

正式实验提交前，`EXPERIMENT_PRESET.md` 必须写清：

- `scenario / preset`：例如 `path_following/trainability/medium`。
- `matrix id`：如果来自任务矩阵，记录 `gym_ocean/config/<task>/matrix.md` 表格中的 `ID`。
- 环境配置来源：默认配置、trainability/robustness/benchmark preset、是否有运行时覆盖。
- 算法配置来源：例如 `algorithms/baseline/drl/configs/ppo.yaml`。
- CLI 覆盖：`--timesteps`、`--n-envs`、`--seed`、`--pretrained` 等。
- wrapper / normalization：是否启用 `VecNormalize`，统计量保存在哪里。
- 输出目录：`output/` 模型产物和 `result/<run_id>/config/` 配置快照。

`commands.sh` 必须保留真实命令。只在聊天里说过、不写进文件的覆盖项，视为不可复现实验。

## 8. 配置冻结

提交远程前固定记录：

```bash
git status --short
git rev-parse --short HEAD
```

正式实验推荐冻结配置快照：

```bash
mkdir -p algorithms/<method>/result/<run_id>/config
cp algorithms/<method>/drl/configs/<algo>.yaml \
  algorithms/<method>/result/<run_id>/config/algorithm.yaml
```

环境 preset 应从 `gym_ocean/config/<task>/...` 复制到 run 级快照：

```bash
cp gym_ocean/config/<task>/<category>/<preset>.yaml \
  algorithms/<method>/result/<run_id>/config/env_preset.yaml
```

解析后的环境配置可用以下方式保存：

```bash
python3 - <<'PY'
from pathlib import Path
import yaml
from gym_ocean.config import compose_config

scenario = "<scenario>"
out = Path("algorithms/<method>/result/<run_id>/config/resolved_env.yaml")
out.parent.mkdir(parents=True, exist_ok=True)
with out.open("w", encoding="utf-8") as fh:
    yaml.safe_dump(compose_config(scenario), fh, allow_unicode=True, sort_keys=True)
PY
```

如果实验使用 dirty worktree，该 run 不能作为正式结果解释，除非 `EXPERIMENT_PRESET.md`
明确列出 dirty 文件并说明它们不影响本次远程执行。

## 9. 验证规则

新增或修改环境 preset 后，至少运行：

```bash
conda run -n auv pytest tests/integration/test_config_preset_contracts.py -m "not slow"
conda run -n auv python algorithms/baseline/validate_env.py --config <scenario> --episodes 20 --verbose
```

新增或修改算法配置后，至少运行目标算法的 pipeline smoke。该命令只验证配置加载、
env/wrapper、日志和模型保存链路，不判断算法是否有效：

```bash
conda run -n auv python algorithms/baseline/drl/train.py \
  --scenario <scenario> \
  --config algorithms/<method>/drl/configs/<config>.yaml \
  --timesteps 1000 \
  --n-envs 1
```

修改训练配置加载逻辑时，补充或运行算法侧单元测试：

```bash
conda run -n auv pytest tests/unit/algorithms/ -m "not slow"
```

## 10. 禁止事项

- 不把 run 级实验覆盖写进共享 `default.yaml`。
- 不把算法超参数写进 `gym_ocean/config/`。
- 不把环境定义写进 `algorithms/<method>/drl/configs/`。
- 不在 `gym_ocean/config/` 外维护可复用训练环境配置；外部目录只能保存快照、记录或引用。
- 不让命令行覆盖只存在于聊天记录中。
- 不在远程直接编辑配置后继续训练。
- 不为旧配置字段、旧目录和旧实验记录格式增加兼容层。
- 不把 `output/.../config.yaml` 当作唯一记录；正式实验仍要有 `result/<run_id>/config/`。

## 11. 晋升规则

环境配置从临时到稳定的晋升顺序：

```text
cli_overrides.yaml
-> gym_ocean/config/<task>/trainability/<level>.yaml
-> gym_ocean/config/<task>/robustness/<axis_or_case>.yaml
-> gym_ocean/config/<task>/benchmarks/<preset>.yaml
-> gym_ocean/config/<task>/default.yaml
```

算法超参数的晋升顺序单独处理：

```text
cli_overrides.yaml
-> algorithms/<method>/drl/configs/<variant>.yaml
-> algorithms/<method>/drl/configs/<algo>.yaml
```

晋升时必须同步：

- 文档中的命名和用途说明。
- 相关测试或 smoke 命令。
- 旧 run 的 `RUN_NOTE.md`，说明新配置从哪个 run 提炼而来。

默认配置是最后一步，不是调参草稿纸。
