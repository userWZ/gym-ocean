---
name: env-trainability-gate
description: >-
  对 Gym-Ocean 新建或修改后的 DRL 任务环境运行工程可运行性与训练前 gate。包括 random policy rollout、
  reward/length/termination 分布、PPO/SAC pipeline smoke、远程 pilot 升级建议和
  trainability_smoke/results_summary.json。
---
# Gym-Ocean Env Trainability Gate

## 治理元数据

```yaml
tier: daily
status: active
owner_agent: environment-agent
tool_generated_artifacts:
  - "rollout / pipeline smoke summary : algorithms/baseline/validate_env.py + train.py --timesteps 1000"
```


## 目标

确认任务环境不是明显不可 rollout，且训练管线没有入口、wrapper、日志、保存或 NaN/崩溃问题。
它是环境验证的一部分，不证明模型可训练，也不是正式算法比较。

适用范围（可选）：本 gate 的 PPO/SAC pipeline smoke 只在**改动了训练管线**（观测/动作空间、
wrapper、算法 config、train.py）时才需要跑；**只改 reward 数值**时不需要，直接 random rollout →
远程即可。random rollout 检查始终保留。

## 输入

- scenario 或 Gym id。
- `ENV_CONTEXT.json` 和 `ENV_CONTRACT.md`（若是正式环境验证）。
- `Config.from_yaml(<scenario>)` 能加载的 scenario；不要使用 `matrix.yaml`、`matrix.md` 或自由文件路径。
- random rollout seeds。
- PPO/SAC pipeline smoke 预算和通过标准。

## 必查项

- random policy 能稳定 reset/step，不出现 NaN/Inf。
- `pytest tests/integration/test_config_preset_contracts.py -m "not slow"` 对目标 preset 不报未知字段。
- reward、episode length、termination reason、collision、success 分布可解释。
- PPO/SAC pipeline smoke 能启动、保存模型、写 evaluation JSON/TSV。
- 不从 1k/5k 步短训 success 或曲线判断 reward 是否有效；学习信号必须看远程 pilot / full run。
- 若 reward 高但 success 为 0，标记 success threshold / termination 需要审计。

## 输出

```text
trainability_smoke/
├── results_summary.json
├── ppo_smoke/
└── sac_smoke/
rollout_checks/
├── random_policy_summary.json
└── random_policy_episodes.tsv
```

## Verdict

- `pass`：工程链路可进入远程 pilot / 正式训练。
- `pass_with_warnings`：工程链路可跑，但进入远程 pilot / claim 前需披露 warning。
- `exploratory_only`：只可用于调试或 pilot。
- `fail`：禁止作为正式训练环境。

## 硬规则

- 不在本地跑长训练；需要判断学习趋势时使用 `remote-experiment-runner` 跑远程 pilot / full run。
- 不修改 reward、success 或 termination 来“修到可训练”，除非用户明确要求环境设计改动。
- 不把训练步数、seed、GPU、PPO/SAC 超参或输出路径写入环境 preset。
