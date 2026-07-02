---
name: stable-baselines3-specialist
description: >-
  专门处理 Gym-Ocean 中 Stable-Baselines3 的 PPO/SAC/TD3/DDPG 配置、VecEnv、Monitor、
  EvalCallback、action noise、seed、policy kwargs、训练/eval 保存加载和算法间公平比较。
---
# Gym-Ocean Stable-Baselines3 Specialist

## 治理元数据

```yaml
tier: daily
status: active
owner_agent: training-design-agent
used_by_agents: [monitor-diagnosis-agent]
tool_generated_artifacts:
  - "RUN_CONTEXT.json (VecNormalize / seed contract) : algorithms/baseline/drl/train.py + evaluate.py"
```


## 目标

保证 SB3 baseline 的训练和评估可比较、可复现、可审计。

## 重点检查

- 算法 YAML 只能来自 `algorithms/<method>/drl/configs/<algo_or_variant>.yaml`；
  环境定义只能通过 `--scenario <task>/<category>/<preset>` 引用 `gym_ocean/config/`。
- PPO on-policy 与 SAC/TD3/DDPG off-policy 的 `n_envs` 差异是否记录。
- VecEnv、Monitor、EvalCallback 使用是否一致。
- seed 是否同时作用于 env、action space、SB3 model。
- TD3/DDPG 是否配置合理 action noise；异常一致时优先检查 noise、seed、policy、加载逻辑。
- train/eval 使用同一 scenario 和冻结 evaluator。
- policy kwargs、learning starts、buffer、batch、gamma、tau 等写入算法 config、run context 和
  `config/algorithm.yaml` 快照。
- 模型保存路径、best model、checkpoint、TensorBoard 路径可追溯。

## 硬规则

- 不因某算法默认超参不佳就改 evaluator。
- 不把 PPO/SAC/TD3/DDPG 超参写入 `gym_ocean/config/`；不把环境 preset 写入算法 YAML。
- 不把单 seed pilot 写成算法结论。
- 如果修改超参，必须记录为 pilot tuning candidate。
