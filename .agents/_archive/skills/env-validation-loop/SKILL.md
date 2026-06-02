---
name: env-validation-loop
description: >-
  验证 Gym-Ocean Gymnasium 任务环境是否能被 DRL 训练实验正式引用。覆盖 API/space/config、
  seed 确定性、物理/安全不变量、reward/termination/success 审计、random rollout、
  trainability smoke、ENV_CONTEXT/ENV_CONTRACT 和 env validation verdict。
---

# Gym-Ocean Environment Validation Loop

## 目标

在任何正式训练 claim 前，先证明任务环境本身可信。环境验证不证明算法有效，只决定训练
结果是否可以从 `exploratory` 升级为可比较证据。

默认只规划，不落盘。除非用户明确批准 `WRITE_SET`，不得创建
`analysis/env_validation/result/<env_validation_id>/`、不得生成 helper `.py`、不得提交远程任务。
环境验证目录必须符合 `artifact-layout-manager` 的标准 layout；非标准目录不得被训练 run
引用为正式 evidence。
环境验证执行阶段不允许写额外代码；缺少验证入口、配置错误或环境 bug 时，输出
`ENGINEERING_HANDOFF` 并停止。

## 触发条件

- 新建或修改 `gym_ocean/envs/` 任务环境。
- 修改 `gym_ocean/environment/`、`vehicles/`、reward、termination、success condition。
- 新增或修改将进入训练的 scenario/curriculum/benchmark YAML。
- 训练结果异常，需要判断问题是否来自环境定义。

## 工作流

1. 先读 `CURRENT_FOCUS.md` 和 `AGENTS.md`。
2. 同时使用相关工程 skill：
   - 环境代码：`env_architect` + `tdd_guardian`
   - YAML preset：`yaml_master`
3. 先输出 artifact plan：
   - env_validation_id。
   - 将使用的已有命令或缺失入口。
   - 预计远程机器。
   - `WRITE_SET`。
   - 会保留的 evidence。
   - 会丢弃或禁止生成的临时产物。
4. 获得用户批准后，才建立 `analysis/env_validation/result/<env_validation_id>/`。
5. 写入或检查：
   - `ENV_CONTEXT.json`
   - `ENV_CONTRACT.md`
   - `config_snapshot/`
6. 运行验证块：
   - Gymnasium reset/step/space/API。
   - config load 与 SHA256。
   - seed determinism。
   - 物理、安全、边界和约束不变量。
   - reward components、termination reason、success condition。
   - random policy rollout。
   - `env-trainability-gate`。
7. 输出 verdict：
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
- `index.json` 是训练 run 解析环境验证的入口；缺少时必须 backfill 或降级为 exploratory。
- 不要用训练 reward 反推环境正确性；环境正确性必须有独立证据。
- 禁止默认在全局 `analysis/env_validation/scripts/` 创建 task-specific `.py`。
- 禁止默认保留 `model.zip`、checkpoint、TensorBoard、视频、长轨迹和完整大日志副本。
- 如果必须使用临时脚本，只能在批准的 result 目录 `tmp/` 下创建，并在结束后清理。
- 执行 agent 不允许修改 `.py`、`.yaml`、环境代码、训练代码或测试；需要修改时转交工程流程。
