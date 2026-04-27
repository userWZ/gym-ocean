---
name: training-audit
description: >-
  在使用实验结果写 claim 前审计训练/评估完整性：evaluator immutability、
  ground truth 来源、metric 计算、结果文件存在性、数字匹配、seed cherry-pick、
  data leakage、scope inflation、环境验证依赖、episode evidence、verified result registry、
  DRL reward/success/termination 一致性。适用于 Gym-Ocean 实验诚实度检查。
---

# Training Audit Entry

这是 `training-research-loop` 的阶段入口。先读取 `../training-research-loop/SKILL.md`，然后执行 Phase 6。

审计产物：

- `EXPERIMENT_AUDIT.md`
- `EXPERIMENT_AUDIT.json`

核心原则：

- 执行者收集路径，主 Codex 切换到独立审计 skill pass 判断完整性；只有用户明确要求 subagent 审计时才使用角色卡。
- 审计输入必须优先是原始 artifact 路径、日志、JSON/TSV 和 registry，不接受执行者口头总结替代证据。
- 审计前先运行 `verify_research_artifacts.py --mode confirmation` 或 `--mode claim`，失败项进入 required fixes。
- 没有完整性证据时标记 unverifiable，不要默认 supported。
- WARN/FAIL 不删除结果，而是标记 non-comparable、integrity concern 或 required fixes。
- 若缺少 `ENV_DEPENDENCIES.json`、环境 verdict 为 `failed/exploratory_only`，正式算法 claim 必须降级。
- claim 中每个数字必须存在于 `verified_results.jsonl`，并能追溯到 JSON/TSV、seed、config hash 和 commit。
- DRL 特有 warning 必须显式标记：reward 高但 success_rate 为 0、termination reason 分布异常、TD3/DDPG 结果异常一致、eval wrapper mismatch、episode evidence 缺失。

若用户明确要求 subagent 审计，可把 `.agents/subagents/eval-integrity-auditor.md` 作为薄包装角色卡，并只传递必要的原始 artifact 路径；默认直接使用本 skill。
