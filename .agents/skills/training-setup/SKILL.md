---
name: training-setup
description: >-
  为 Gym-Ocean DRL 训练做配置与训练前 preflight:SB3 PPO/SAC/TD3/DDPG 超参、VecEnv/Monitor/
  EvalCallback、VecNormalize train/eval 一致性、seed、action noise;scenario/config 可加载、
  SANITY_FIRST、命令生成;以及正式比较前冻结 evaluator/metric/seed 的 training contract。
---
# Gym-Ocean Training Setup

## 治理元数据

```yaml
tier: daily
status: active
scope: 训练配置(SB3)+ 训练前 preflight;正式比较前的 contract 冻结为 formal 档动作
tool_generated_artifacts:
  - "config 快照 / commands.sh / RUN_CONTEXT.json : algorithms/baseline/drl/train.py + evaluate.py"
  - "TRAINING_CONTRACT.md : algorithms/baseline/drl/train.py(formal 档冻结口径)"
```

## 目标

把已验证环境上的一次训练,配置成**可比较、可复现、可执行**的命令与口径。本 skill 不改环境真值、
不改 evaluator,只做训练侧配置、preflight 和(formal 档)冻结。

## A. SB3 算法配置(原 stable-baselines3-specialist)

- 算法 YAML 只来自 `algorithms/<method>/drl/configs/<algo_or_variant>.yaml`;环境只通过
  `--scenario <task>/<category>/<preset>` 引用 `gym_ocean/config/`。
- **VecNormalize 一致性(高价值 gate)**:训练开启则评估加载同一统计,`vec_normalize.pkl↔best_model.zip`、
  `vec_normalize_final.pkl↔final_model.zip` 时点对应(`train.py` 已在 `RUN_CONTEXT.vec_normalize_gate`
  记录 sha256 与 aligned 标志)。
- seed 同时作用于 env、action space、SB3 model。
- PPO(on-policy)与 SAC/TD3/DDPG(off-policy)的 `n_envs` 差异要记录;TD3/DDPG 结果异常一致时
  优先查 action noise、seed、policy、加载逻辑。
- 详细排查清单见 `references/sb3-checklist.md`。

## B. 训练前 preflight(原 drl-experiment-bridge)

- scenario 是 `gym_ocean.config.list_configs()` 可列出的加载名;不把 `matrix.yaml`/`matrix.md`/
  自由路径当 `--scenario`。
- 算法超参不写入 `gym_ocean/config/`;环境定义不写入算法 YAML。
- **SANITY_FIRST**:批量远程训练前必须先跑小预算 sanity(可训练、可评估、可写 result)。
- 生成命令后运行 `../artifact-layout` verifier:探索 quickrun 用 `--mode quickrun`,正式 preflight
  默认 `--mode pilot`;环境未验证时 manifest 标 `exploratory: true`。
- 所有运行时覆盖同时写入 `commands.sh` 和 `config/cli_overrides.yaml`。

## C. 冻结口径 contract(原 training-contract,formal 档)

正式比较 / 多 seed / 提交长训练前,冻结 `TRAINING_CONTRACT.md`:

- primary metric、方向、解析规则、最小有意义 delta、secondary metrics。
- immutable files:evaluator、metric、success condition、环境配置、env validation evidence。
- editable tuning surface:只有主 Codex 在批准 `WRITE_SET` 内可改的训练侧参数。
- baseline / pilot / confirmation 命令,含 seeds、预算、timeout、keep/fail/crash policy。
- 写入或引用 `ENV_DEPENDENCIES.json`(scenario/config hash、env class、validation verdict)。
- 冻结细则与 immutable hash 检查见 `references/training-contract.md`。

## 硬规则

- 不因某算法默认超参不佳就改 evaluator、success metric 或环境真值。
- 不把 PPO/SAC/TD3/DDPG 超参写进 `gym_ocean/config/`;不把环境 preset 写进算法 YAML。
- 不把单 seed pilot 写成算法结论;改超参记为 pilot tuning candidate。
- immutable file 或 env validation hash 变化后,旧结果不得直接比较。
- 需要代码/配置修改时输出 `ENGINEERING_HANDOFF`,不在 preflight 路径偷改。
