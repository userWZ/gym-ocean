---
name: training-pilot-search
description: >-
  已有 TRAINING_CONTRACT 后，运行 autoresearch 风格短预算训练搜索：
  baseline first、单假设候选、跑训练、解析指标、results.tsv 记录、
  指标/简洁性胜出则 keep，否则标记失败。适用于 Gym-Ocean DRL 训练优化候选发现，
  只允许 contract 中声明且用户批准的训练侧调参空间。
---

# Training Pilot Search Entry

这是 `training-research-loop` 的阶段入口。先读取 `../training-research-loop/SKILL.md`，然后执行 Phase 1 到 Phase 3。

## 模式边界

Pilot search 分两种模式，不能混用：

- Pilot execution path：只运行已批准候选命令或已有配置，不改代码、不新增 helper、
  不 commit、不 revert。需要修改时输出 `ENGINEERING_HANDOFF`。
- 主 Codex Engineering / Tuning Change 模式：只有用户明确批准 `WRITE_SET`、editable
  tuning surface、隔离分支或 worktree 后，才允许实现候选修改并提交。

硬规则：

- 先确认 run 使用标准 artifact layout，并且 `RUN_CONTEXT.json`、`METHOD_CONTEXT.json`、
  `ENV_DEPENDENCIES.json`、`TRAINING_CONTRACT.md`、`EXPERIMENT_PLAN.md`、
  `queue_manifest.yaml`、`queue_state/queue_state.json`、`reports/` 和 `index.json` 存在。
- 先确认 `ENV_DEPENDENCIES.json` 存在且可读；否则该 run 只能标记为 exploratory，并应先
  backfill layout。
- pilot execution path 只使用 contract 允许的训练侧参数和已有配置。
- 主 Codex 修改候选时，只能编辑 contract 允许且用户批准的训练侧文件。
- 不改 eval、metric、success condition、environment ground truth、任务定义、数据 split 或测试集。
- 每个 candidate 一个单句 hypothesis。
- 每轮结果都写入 `results.tsv`，crash/OOM 也写。
- 远程或队列状态写入 `queue_state/queue_state.json` 和 `reports/TRAINING_MONITOR.md`，
  不写散落状态文件。
- pilot 只能产生候选，不能产生论文 claim。
- DRL 允许调参包括 learning rate、batch size、PPO n_steps/n_epochs、SAC/TD3/DDPG buffer/learning_starts/action noise、reward scale、normalization、seed expansion。
- 候选胜出后必须进入 confirmation；claim 数字必须经 `verified-result-registry` 和 audit。

注意当前 worktree 若有用户未提交改动，不要用 `git reset --hard` 覆盖；先隔离分支或让候选 commit 可安全回滚。pilot execution path 不自行执行 revert。
