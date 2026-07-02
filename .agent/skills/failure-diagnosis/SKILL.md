---
name: failure-diagnosis
description: >-
  将 Gym-Ocean 环境验证和 DRL 训练失败结构化分类。用于 runtime、training、
  environment_definition、rl_evaluation、claim_integrity 的证据归因、repair prompt、
  重跑策略、审计记录和最小下一步建议。
---
# Gym-Ocean Failure Diagnosis

## 治理元数据

```yaml
tier: daily
status: active
owner_agent: monitor-diagnosis-agent
used_by_agents: [research-orchestrator]
tool_generated_artifacts: []
```


## 目标

把失败从“训练失败了”拆成可行动的类别、证据、最小修复和 rerun 策略。

## 资源

- 读 `references/failure-taxonomy.md`：需要分类定义、边界规则、记录格式或 verifier 触发失败时。

## 输出字段

- `failure_type`
- `severity`
- `evidence_paths`
- `minimal_repair_allowed`
- `requires_user_or_main_agent_decision`
- `rerun_required`

## 工作流

1. 读取最小证据：报错尾部、`commands.sh`、`EXPERIMENT_PRESET.md`、`config/` 快照、
   最近改动、monitor 记录和关键 result 文件。
2. 从 failure taxonomy 中选择一个或多个类型。
3. 标出最小可验证下一步：runtime 修复、训练侧 tuning、环境修复、evaluation audit 或 claim 降级。
4. 如需代码/配置修改，输出 `ENGINEERING_HANDOFF` 或交给主 Codex 工程流程。

## 硬规则

- 不把“不收敛”直接归咎于算法；先排除 runtime、pipeline、environment 和 evaluation。
- 不用大范围重构代替最小诊断。
- 不自动修改 evaluator、success metric、environment truth、任务定义或 claim 数字。
- 发现未知 YAML 字段、scenario 不在 `list_configs()`、算法超参写进环境 preset 或环境定义写进算法
  config 时，优先归为 `environment_definition` 或 pipeline/config failure。
