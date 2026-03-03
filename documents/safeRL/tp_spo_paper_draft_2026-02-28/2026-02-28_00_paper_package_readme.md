---
title: TP-SPO 论文文档包索引
version: 1.0.0
created: 2026-02-28
updated: 2026-02-28
author: Wang Zihao
status: draft
---

# TP-SPO 论文文档包（独立目录）

本目录用于组织 TP-SPO 投稿初稿所需文档，按“可直接拼接为论文”的顺序拆分。

## 文档清单

1. `2026-02-28_01_abstract_intro_draft.md`
   - 摘要草稿
   - 引言草稿（问题、挑战、贡献）

2. `2026-02-28_06_related_work_draft.md`
   - 相关工作草稿（AUV控制 / RL / Safe RL / Curriculum RL）

3. `2026-02-28_02_method_draft.md`
   - 问题建模（CMDP）
   - TP-SPO 方法定义
   - 核心公式与符号

4. `2026-02-28_03_experiments_results_draft.md`
   - 实验设置
   - 主对比与消融
   - 鲁棒性与显著性结果

5. `2026-02-28_04_discussion_conclusion_draft.md`
   - 结果讨论
   - 局限性
   - 结论与未来工作

6. `2026-02-28_05_submission_materials_checklist.md`
   - 图表/表格对照
   - 可复现性材料
   - 投稿前最后检查

7. `2026-02-28_07_full_manuscript_draft.md`
   - 单文件主文草稿（Abstract 到 Conclusion 连续版本）

## 当前证据绑定（已完成）

- 鲁棒性汇总：`safe_rl/results/robustness/20260228_160321/robustness_summary.csv`
- 显著性检验：`safe_rl/results/robustness/20260228_160321/significance_summary.csv`
- 鲁棒性图：`evaluation_plots/terrain_following/robustness/robustness_reward_csr.png`
- 消融汇总：`evaluation_plots/terrain_following/ablation/ablation_summary.csv`

## 使用建议

- 若你要快速拼初稿：按 `01 -> 06 -> 02 -> 03 -> 04` 依次复制到论文主文件。
- 若你要准备投稿包：再按 `05` 检查图表编号、统计口径和附录材料。
- 若你要直接进入润色阶段：优先使用 `07` 作为主文起点，再回到 `01~06` 做分节增强。
