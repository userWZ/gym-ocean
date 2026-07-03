---
name: training-monitor
description: >-
  只读监控 Gym-Ocean DRL 训练并输出 CONTINUE/WAIT/STOP/INSPECT/COMPLETED/BLOCKED。合并运行时健康
  (SSH/tmux/GPU/log/OOM/stale)、训练质量(reward/loss/success_rate/NaN/plateau/发散)、评估一致性
  (success 来源、reward 高但 success=0、train/eval wrapper mismatch、TD3/DDPG 异常一致)和五类失败诊断。
---
# Gym-Ocean Training Monitor

## 治理元数据

```yaml
tier: daily
status: active
scope: 训练期只读监控 + 失败诊断 + 评估一致性初筛
tool_generated_artifacts:
  - "reports/TRAINING_MONITOR.md : algorithms/baseline/drl/train.py"
  - "TensorBoard logs / metrics.json : algorithms/baseline/drl/train.py"
  - "evaluation.json / episodes.tsv / success_source : algorithms/baseline/drl/evaluate.py"
```

## 目标

把运行时健康、训练质量、评估一致性和失败分类汇总成一次**只读**监控判断。监控不改代码、配置、
evaluator、metric、环境定义或 claim。

## A. 运行时健康(原 runtime-watchdog)

- `remote_experiment status`;tmux/session 是否存在;GPU util/memory 是否符合预期。
- `run.log` 是否增长,尾部有无 Traceback/OOM;`queue_state/`、worker TSV、evaluation JSON 是否生成/增长。
- 远程目录、权限、conda/PATH/PYTHONPATH 是否异常。
- 连续 3 次 SSH/路径失败 → `INSPECT`/`STOP` 并建议暂停 automation,不静默重试。

## B. 训练质量(原 training-quality-monitor)

- reward curve、eval mean reward、success_rate、episode length、termination/collision rate。
- policy/value/critic loss、entropy、learning rate;NaN/Inf、发散、长期 plateau。
- scenario/算法 config/CLI 覆盖是否与 `EXPERIMENT_PRESET.md` / `config/` 快照一致。
- reward 高但 success_rate 为 0、TD3/DDPG 结果异常一致、train/eval wrapper 或 VecEnv 不一致 → 交 C 层。

## C. 评估一致性(原 rl-eval-auditor)

daily 初筛评估是否可信;正式 claim 前的深审在 `experiment-evidence`。核心:success 只能来自环境
`info` 明确字段;`evaluation.json` ↔ `episodes.tsv` 聚合一致;reward 高但 success=0 要标 warning。
逐项清单见 `references/eval-consistency.md`。输出 `PASS`/`WARN`/`FAIL`/`UNVERIFIABLE`;WARN/FAIL 不删结果。

## D. 失败诊断(原 failure-diagnosis)

把"训练失败了"拆成类别 + 证据 + 最小下一步。五类:`runtime` / `training` /
`environment_definition` / `rl_evaluation` / `claim_integrity`(定义、边界、verifier 卡死表见
`references/failure-taxonomy.md`)。不把"不收敛"直接归咎算法,先排除 runtime/pipeline/environment/evaluation;
需要代码修改时输出 `ENGINEERING_HANDOFF`。

## Verdict

`CONTINUE` / `WAIT` / `STOP` / `INSPECT` / `COMPLETED` / `BLOCKED`(细则见 `references/monitor-verdicts.md`)。
`STOP` 必须有明确证据(OOM loop、进程死、日志长期停滞、反复 NaN/Inf、关键产物缺失);`BLOCKED` 表示
监控本身失明,应暂停/关闭 automation。

## 记录模板(追加到 reports/TRAINING_MONITOR.md)

```markdown
## <timestamp> <run/job id>
Decision: CONTINUE | WAIT | STOP | INSPECT | COMPLETED | BLOCKED
Evidence:
- Runtime:
- Training:
- Eval consistency:
- Failure type (if any):
- Log path / Result path:
Reason:
Action taken:
```

## 硬规则

- 监控只读,不启动新实验、不同步代码、不改代码/配置/evaluator/metric/环境/claim。
- 不因单个噪声点 `STOP`;pilot 信号只生成候选,不生成正式 claim。
- 旧 run 无 `reports/` 时先 backfill 到标准 layout 或只读输出 `INSPECT/BLOCKED`,不写旧式根目录文件。
- 训练质量异常不等于环境错误;需要时交 `env-validation`,claim 完整性交 `experiment-evidence`。
