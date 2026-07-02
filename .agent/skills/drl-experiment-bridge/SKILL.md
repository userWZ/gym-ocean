---
name: drl-experiment-bridge
description: >-
  把 Gym-Ocean DRL 实验 preset/contract/plan 转换成可执行 argparse、config 快照、
  queue、sanity 和 remote submit 命令。用于训练前 preflight、scenario/config 检查、
  ENV_DEPENDENCIES 检查、SANITY_FIRST、manifest 生成和初始结果确认。
---
# Gym-Ocean DRL Experiment Bridge

## 治理元数据

```yaml
tier: reference
status: active
owner_agent: training-design-agent
tool_generated_artifacts:
  - "config snapshots / commands.sh / RUN_CONTEXT.json : algorithms/baseline/drl/train.py"
```


## 目标

连接实验计划与真实训练入口，确保命令、配置、输出路径和 artifact gate 都可执行。
此 skill 不修改代码，只做 preflight、命令生成和 sanity-first。

## 资源

- Layout/verifier：使用 `artifact-layout-manager`
- Config contract：读 `../artifact-layout-manager/references/experiment-config-contract.md`
- Queue template：`../artifact-layout-manager/assets/templates/queue_manifest.yaml`
- Remote execution：需要远程时交给 `remote-experiment-runner`

## 工作流

1. 读取 `EXPERIMENT_PRESET.md`、`TRAINING_CONTRACT.md`、`EXPERIMENT_PLAN.md`、
   `ENV_DEPENDENCIES.json`、`commands.sh`、`config/` 和 run `index.json`。
2. 检查 scenario 是否是 `gym_ocean.config.list_configs()` 可列出的加载名；不要把
   `matrix.yaml`、`matrix.md` 或任意文件路径当成 `--scenario`。
3. 检查算法配置来自 `algorithms/<method>/drl/configs/`，训练超参不写入 `gym_ocean/config/`。
4. 检查 train/evaluate 脚本、argparse 参数、scenario/config 加载、seed、output/result、eval episodes。
5. 检查 expected artifacts：run log、evaluation JSON/TSV、episode evidence、queue state、metrics summary。
6. 运行或要求运行 artifact verifier：
   - exploratory quickrun 用 `--mode quickrun`。
   - 正式 bridge 默认用 `--mode pilot`。
7. 生成或检查 `queue_manifest.yaml`；每个 job 明确 `scenario`、`algorithm_config` 和 CLI 覆盖。
8. 先提交 sanity run；sanity 可训练、可评估、可写 result 后，才允许批量远程提交。

## 输出

- validated command list
- queue manifest 或 backfill request
- sanity run id/result
- preflight warning/failure list

## 硬规则

- `SANITY_FIRST`：批量远程训练前必须跑小预算 sanity。
- 环境未验证时，manifest 必须标记 `exploratory: true`。
- 不生成自由格式环境 YAML；可复用环境定义必须先进入 `gym_ocean/config/<task>/`。
- 所有运行时覆盖必须同时写入 `commands.sh` 和 `config/cli_overrides.yaml`。
- 不凭计划文本直接提交批量训练；必须有可写 artifact 路径、sanity log 和 verifier gate。
- preflight 只修执行管线问题，不调算法效果。
