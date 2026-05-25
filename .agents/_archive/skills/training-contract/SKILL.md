---
name: training-contract
description: >-
  在训练搜索或强化学习实验开始前锁定 evaluator、数据划分、指标、预算、editable
  tuning surface、baseline 命令、环境验证依赖和 rollback 策略时使用。适用于 Gym-Ocean
  的 DRL 算法训练 contract。
---

# Training Contract Entry

这是 `training-research-loop` 的阶段入口。先读取 `../training-research-loop/SKILL.md`，然后只执行 Phase 0。

输出优先放到 `algorithms/<method>/result/<run_id>/TRAINING_CONTRACT.md`。模板见 `../training-research-loop/templates/TRAINING_CONTRACT.md`。

最低要求：

- 明确 `env_validation_id` 或说明该 run 只能是 `exploratory`。
- 写入或引用 `ENV_DEPENDENCIES.json`，包含 scenario/config hash、env class、validation verdict、known warnings 和 trainability smoke verdict。
- 明确 primary metric、方向、解析规则和最小有意义 delta。
- 列出 immutable files 并记录 SHA256。
- immutable files 必须包含 evaluator、metric、success condition、环境配置和被引用的 env validation 证据。
- 列出 editable tuning surface；只有主 Codex Engineering / Tuning Change 流程能在批准的
  `WRITE_SET` 内修改，pilot execution path 只能运行已批准候选。
- 写清 baseline / pilot / confirmation 命令。
- 写清 seed、预算、timeout、keep/fail/crash/simplicity policy；如需 revert，必须限定在隔离分支或专用 worktree。
- 写清允许的 DRL pilot tuning 空间，如 learning rate、batch、n_steps、action noise、reward scale 或 seed expansion。
- 明确禁止修改 evaluator、success metric、environment ground truth、任务定义和已验证环境配置。
- 若 immutable file 或 env validation hash 变化，旧结果不得直接比较，baseline 和环境验证必须按需重跑。
