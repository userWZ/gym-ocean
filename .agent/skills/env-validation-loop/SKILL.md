---
name: env-validation-loop
description: >-
  验证 Gym-Ocean Gymnasium 任务环境是否能被 DRL 训练实验正式引用。覆盖 API/space/config、
  seed 确定性、物理/安全不变量、reward/termination/success 审计、random rollout、
  pipeline smoke、ENV_CONTEXT/ENV_CONTRACT 和 env validation verdict。
---
# Gym-Ocean Environment Validation Loop

## 治理元数据

```yaml
tier: daily
status: active
owner_agent: environment-agent
used_by_agents: [monitor-diagnosis-agent]
tool_generated_artifacts:
  - "random rollout summary : algorithms/baseline/validate_env.py"
```


## 目标

在任何正式训练 claim 前，先证明任务环境本身可信。环境验证不证明算法有效，只决定训练
结果是否可以从 `exploratory` 升级为可比较证据。

这是 daily 档技能：验证用已有入口 `algorithms/baseline/validate_env.py` 直接跑，rollout 摘要
由工具产出，不需要事前审批 `WRITE_SET`，也不手工复制模板。只有在 formal/claim 档需要保留
`analysis/env_validation/result/<env_validation_id>/` 记录时，才按 `artifact-layout-manager`
的 schema 核对目录字段。
环境验证执行阶段不允许改写环境/训练/测试代码；缺少验证入口、配置错误或环境 bug 时，输出
`ENGINEERING_HANDOFF` 并停止。

## 资源

- Verdicts：`references/env-validation-verdicts.md`
- Layout/backfill：使用 `artifact-layout-manager`
- Config contract：读 `../artifact-layout-manager/references/experiment-config-contract.md`
- 可训练性 smoke：使用 `env-trainability-gate`

## 触发条件

- 新建或修改 `gym_ocean/envs/` 任务环境。
- 修改 `gym_ocean/environment/`、`vehicles/`、reward、termination、success condition。
- 新增或修改将进入训练的 scenario、`trainability/`、`robustness/` 或 `benchmarks/` YAML。
- 训练结果异常，需要判断问题是否来自环境定义。

## 工作流

1. 先读 `CURRENT_FOCUS.md` 和 `AGENTS.md`。
2. 同时执行相关工程检查：
   - 环境代码：使用 `env-architect` 检查 Gymnasium API、space、reward 和 termination。
   - 测试覆盖：直接阅读并运行相关 `tests/unit/`、`tests/integration/`。
   - YAML preset：直接阅读 `gym_ocean/config/` 的加载代码、preset、覆盖链和
     `tests/integration/test_config_preset_contracts.py`。
3. daily 档：直接跑验证，不需要事前 artifact plan / 审批。仅在 formal/claim 需要留档时，
   记录 env_validation_id、使用的命令、要保留的 evidence，并按 schema 核对
   `analysis/env_validation/result/<env_validation_id>/`（`ENV_CONTEXT.json`、`ENV_CONTRACT.md`、
   `config_snapshot/`）。
4. 运行验证块：
   - Gymnasium reset/step/space/API。
   - `Config.from_yaml(<scenario>)` / `compose_config(<scenario>)` load 与 SHA256。
   - preset contract：未知 top-level、`env.current`、`env.terrain`、`task_config`、
     `task_config.path`、`task_config.obstacles`、reward/cost/constraint key 必须通过测试。
   - seed determinism。
   - 物理、安全、边界和约束不变量。
   - reward components、termination reason、success condition。
   - random policy rollout。
   - `env-trainability-gate`。
5. 输出 verdict：
   - `validated`
   - `validated_with_warnings`
   - `exploratory_only`
   - `failed`

## 产物

```text
analysis/env_validation/result/<env_validation_id>/
├── ENV_CONTEXT.json
├── ENV_CONTRACT.md
├── config_snapshot/
├── rollout_checks/
│   ├── random_policy_summary.json
│   └── random_policy_episodes.tsv
├── trainability_smoke/
│   └── results_summary.json
├── metrics/
├── reports/
│   └── ENV_VALIDATION_REPORT.md
├── audit/
│   └── ENV_AUDIT.json
└── index.json
```

## 硬规则

- 环境 verdict 为 `failed` 时，不允许启动正式训练 claim。
- verdict 为 `exploratory_only` 时，训练只能用于调试或 pilot。
- 训练 run 必须通过 `ENV_DEPENDENCIES.json` 引用环境验证结果。
- 环境 scenario 必须来自 `gym_ocean/config/<task>/default.yaml` 或
  `<task>/{trainability,robustness,benchmarks}/<preset>.yaml`；`matrix.yaml`/`matrix.md` 只做索引。
- `index.json` 是训练 run 解析环境验证的入口；缺少时必须 backfill 或降级为 exploratory。
- 不要用训练 reward 反推环境正确性；环境正确性必须有独立证据。
- 禁止默认在全局 `analysis/env_validation/scripts/` 创建 task-specific `.py`。
- 禁止默认保留 `model.zip`、checkpoint、TensorBoard、视频、长轨迹和完整大日志副本。
- 如果必须使用临时脚本，只能在批准的 result 目录 `tmp/` 下创建，并在结束后清理。
- 执行 agent 不允许修改 `.py`、`.yaml`、环境代码、训练代码或测试；需要修改时转交工程流程。
- 执行 agent 不允许用运行时临时 YAML 替代可复用环境 preset；需要新环境场景时转交工程流程。
