---
name: training-pilot-search
description: >-
  已有 TRAINING_CONTRACT 后，运行 autoresearch 风格短预算训练搜索：
  baseline first、单假设改动、commit、跑训练、解析指标、results.tsv 记录、
  指标/简洁性胜出则 keep，否则 revert。适用于 Gym-Ocean DRL 训练优化候选发现，
  只允许 contract 中声明的训练侧调参空间。
---

# Training Pilot Search Entry

这是 `training-research-loop` 的阶段入口。先读取 `../training-research-loop/SKILL.md`，然后执行 Phase 1 到 Phase 3。

硬规则：

- 先确认 `TRAINING_CONTRACT.md` 存在。
- 先确认 `ENV_DEPENDENCIES.json` 存在；否则该 run 只能标记为 exploratory。
- 只改 contract 允许的训练侧文件。
- 不改 eval、metric、success condition、environment ground truth、任务定义、数据 split 或测试集。
- 每个 candidate 一个单句 hypothesis。
- 每轮结果都写入 `results.tsv`，crash/OOM 也写。
- pilot 只能产生候选，不能产生论文 claim。
- DRL 允许调参包括 learning rate、batch size、PPO n_steps/n_epochs、SAC/TD3/DDPG buffer/learning_starts/action noise、reward scale、normalization、seed expansion。
- 候选胜出后必须进入 confirmation；claim 数字必须经 `verified-result-registry` 和 audit。

注意当前 worktree 若有用户未提交改动，不要用 `git reset --hard` 覆盖；先隔离分支或让候选 commit 可安全回滚。
