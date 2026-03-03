---
title: TP-SPO 投稿材料检查清单
version: 1.0.0
created: 2026-02-28
updated: 2026-02-28
author: Wang Zihao
status: draft
---

# TP-SPO 投稿材料检查清单

## A. 主文必须项

- [ ] 标题与摘要已对齐“安全-性能权衡”主结论
- [ ] 引言包含明确问题定义、动机与贡献点
- [ ] 方法章节给出完整符号定义与核心公式
- [ ] 实验章节包含基线设置、公平性说明、评测协议
- [ ] 结果章节同时报告优势与非优势结果（避免单侧叙事）
- [ ] 结论与局限表述一致且可被结果支持

## B. 图表与编号

- [ ] 主结果表（四类方法）
- [ ] 消融表（四组件）
- [ ] 鲁棒性图（Reward/CSR）
- [ ] 机制图（λ、Vc、predictive cost）
- [ ] 图题、坐标、单位、episode/seed信息完整
- [ ] 图表编号在正文中全部被引用

## C. 统计与可复现性

- [ ] 均值与方差/标准差完整报告
- [ ] 显著性检验方法已说明（配对置换检验等）
- [ ] 显著性结果含 p 值、效应量、置信区间
- [ ] 训练与评测脚本路径已给出
- [ ] 关键配置与随机种子策略已说明

## D. 结果文件索引（当前）

- 鲁棒性汇总：`safe_rl/results/robustness/20260228_160321/robustness_summary.csv`
- 显著性结果：`safe_rl/results/robustness/20260228_160321/significance_summary.csv`
- 消融汇总：`evaluation_plots/terrain_following/ablation/ablation_summary.csv`
- 鲁棒性图：`evaluation_plots/terrain_following/robustness/robustness_reward_csr.png`

## E. 投稿前最终自检

- [ ] 结论中无超出证据范围的强断言
- [ ] 所有关键数字可追溯到结果文件
- [ ] 文中术语一致（TP-SPO / predictive cost / dual-critic）
- [ ] 引用格式与目标期刊模板一致
