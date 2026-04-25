---
name: training-result-to-claim
description: >-
  将 Gym-Ocean 训练 confirmation、ablation 和 audit 结果转成 defensible claims。
  判断 supported、partially_supported、not_supported、
  unsupported_due_to_integrity_concern 或 not_evaluable_yet。要求环境验证、episode evidence、
  verified result registry 与 audit 证据齐备。
---

# Training Result-To-Claim Entry

这是 `training-research-loop` 的阶段入口。先读取 `../training-research-loop/SKILL.md`，然后执行 Phase 7。

输出 `CLAIMS_FROM_RESULTS.md`：

- 每个 claim 的 verdict。
- 支持证据和缺失证据。
- 建议的更安全表述。
- 最小下一步实验。

规则：

- 写 claim 前必须运行 `verify_research_artifacts.py --mode claim`；失败时不得升级 claim。
- 数字不是 claim；claim 必须经过正确 baseline、多 seed/预算、ablation 和 audit 支撑。
- claim 数字必须来自 `verified_results.jsonl`，未注册数字不得引用。
- 环境 verdict 为 `failed` 或 `exploratory_only` 时，正式算法 claim 必须降级为 `not_evaluable_yet` 或 integrity concern。
- pilot-only 结果只能写成候选观察，不能写成 robust/general/comprehensive。
- 一个 task、一个 seed、一个短预算正结果不能写成 general/robust/comprehensive。
- audit fail 时，对应 claim 必须降级为 integrity concern 或 not supported。
- reward 高但 success_rate 为 0 时，只能支持“候选优先级”或“reward 改善”，不能支持“任务已解决”。
