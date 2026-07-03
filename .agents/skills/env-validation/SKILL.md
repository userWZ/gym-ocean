---
name: env-validation
description: >-
  检查、完善并验证 Gym-Ocean Gymnasium 任务环境是否可信、可进入 DRL 训练。覆盖 Gymnasium
  API/space/dtype、与底层物理解耦、config schema、seed 确定性、reward/termination/success 审计、
  random rollout、pipeline smoke、环境验证 verdict 与 env_validation_id。改环境后必用。
---
# Gym-Ocean Environment Validation

## 治理元数据

```yaml
tier: daily
status: active
scope: 改动 gym_ocean/envs、reward、termination、observation、space、config 后的环境可信验证
tool_generated_artifacts:
  - "random rollout / pipeline smoke summary : algorithms/baseline/validate_env.py + train.py --timesteps 1000"
```

## 目标

在把训练结果当作证据前,先证明环境本身可信。环境验证不证明算法有效,只决定训练结果能否从
`exploratory` 升级为可比较证据。改环境语义就要跑本 skill;领域正确性交叉参考
`../auv-task-domain`。

## 触发条件

- 新建或修改 `gym_ocean/envs/` 任务环境(reward / termination / success / observation / wrapper)。
- 修改 `gym_ocean/environment/`、`vehicles/` 或影响真值的组件。
- 新增或修改将进入训练的 scenario / preset。
- 训练结果异常,需要判断问题是否来自环境定义。

## 三层检查

### A. 环境代码 / API 结构(原 env-architect)

- `reset(self, *, seed=None, options=None)` 返回 `(obs, info)`;`step` 返回 5 元组。
- 任务环境只定义 reward/termination/truncation/success/observation/action mapping;车辆动力学、
  海流、地形推进交给 `OceanEnvironment` / `vehicles` / 组件,不在任务环境重写真值。
- space/dtype/shape 稳定;observation 暴露真实物理量,归一化放训练侧 wrapper。
- 新增配置字段先进入 `gym_ocean/config/_core/` dataclass,再写 YAML preset。
- 补齐 `tests/unit/envs/`:reset/step、space contains、seed determinism、关键 reward/termination 分支。

### B. 环境语义审计(原 env-validation-loop)

- `Config.from_yaml(<scenario>)` / `compose_config(<scenario>)` 可加载并计算 SHA256;不用
  `matrix.yaml` / `matrix.md` 或自由路径当 scenario。
- preset contract:未知 top-level、`env.current`、`env.terrain`、`task_config`、`task_config.path`、
  `task_config.obstacles`、reward/cost/constraint key 必须通过测试。
- seed determinism;物理、安全、边界、约束不变量(碰撞、越界、深度)。
- reward 分项、termination reason、success condition 可解释且来自环境 `info` 明确字段。

### C. 工程可运行性 gate(原 env-trainability-gate)

- random policy 稳定 reset/step 无 NaN/Inf;reward、episode length、termination、collision、success
  分布可解释(非全 0/常数、终端奖励未压垮 shaping、非大量瞬时终止、非永远 timeout)。
- **适用范围**:只改 reward 数值 → 只需 random rollout,直接远程;改了观测/动作空间/wrapper/
  config/train.py → 补一次 PPO/SAC pipeline smoke(能启动、保存模型、写 evaluation JSON/TSV)。
- 不从 1k/5k 步短训 success 或曲线判断 reward 是否有效;学习信号看远程 pilot / full run。

## 最低验证命令

```bash
conda run -n auv pytest tests/unit/envs/ tests/integration/test_info_contract.py -m "not slow"
conda run -n auv pytest tests/integration/test_config_preset_contracts.py -m "not slow"
conda run -n auv python algorithms/baseline/validate_env.py --config <scenario> --episodes 20 --verbose
# 仅当改了观测/动作/wrapper/config/train.py 时补 pipeline smoke:
conda run -n auv python algorithms/baseline/drl/train.py --scenario <scenario> --algo ppo --timesteps 1000 --n-envs 1
```

## Verdict(机器契约值,写入 ENV_DEPENDENCIES.json.validation_verdict)

verdict 值是 `verify_research_artifacts.py` 的契约,**不可改写**:

- `validated` — 完全通过;formal pilot / confirmation / claim 可进行。
- `validated_with_warnings` — 通过但有已知 warning;训练可进行,claim 须披露。
- `exploratory_only` — 只可用于调试或 pilot;不可用于 confirmation / formal claim。
- `failed` — 环境不可信;**禁止正式训练 claim**,修复后重新生成 `env_validation_id`。

verdict 细则见 `references/env-validation-verdicts.md`。

## 产物(仅 formal/claim 需要留档时)

daily 直接跑验证,rollout 摘要由工具产出,不需事前审批 WRITE_SET。formal/claim 需留档时按
`../artifact-layout` schema 写 `analysis/env_validation/result/<env_validation_id>/`
(`ENV_CONTEXT.json`、`ENV_CONTRACT.md`、`config_snapshot/`、`rollout_checks/`、`trainability_smoke/`、
`reports/`、`audit/ENV_AUDIT.json`、`index.json`)。

## 硬规则

- verdict `failed` 时禁止正式训练 claim;`exploratory_only` 时训练只用于调试或 pilot。
- 不为让曲线好看而反推 success 阈值、termination 或环境真值;要改环境设计先对齐研究意图。
- 环境改动后必须重新生成 `env_validation_id`,不覆盖旧 id(旧 run 变 non-comparable)。
- 验证执行阶段不改写 `.py`/`.yaml`/环境/训练/测试代码;需修改时输出 `ENGINEERING_HANDOFF`。
- 环境 preset 不得写训练超参、seed、GPU、输出路径、run id。
