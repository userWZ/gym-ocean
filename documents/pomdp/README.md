---
title: POMDP 研究方向文档导航
version: 1.0.0
created: 2026-07-03
updated: 2026-07-03
author: wangzihao / AI 协作
status: draft
---

# POMDP 研究方向（documents/pomdp/）

本目录沉淀"基于 Gym-Ocean 开展 POMDP 研究"的方向论证、候选清单和推进计划。
研究分支：`research/pomdp`。

## 当前状态（2026-07-03）

- **已定**：方法驱动定位（提出新方法，Gym-Ocean 为实验平台之一）；部分可观测性主线选**海流不可观测**。
- **未定**：具体方法方向。四个候选（D 潮汐择时 / A 信息寻求机动 / C 信念安全 / B 空间记忆）按可行性排序推进，暂不锁定。
- **下一步**：先做所有方向共享的第 0 项（记忆基线 + 可观测性差距验证），见 `03_phase0_common_plan.md`。

## 文档列表

| 文档 | 内容 |
| --- | --- |
| `01_research_positioning.md` | 研究定位、Gym-Ocean 可观测性现状盘点、方法驱动定位带来的硬约束 |
| `02_direction_candidates.md` | 已否决方向及理由；四个候选方向详述；可行性排序与组合观察 |
| `03_phase0_common_plan.md` | 公共前置工作：记忆基线集成、可观测性差距验证实验设计、关键代码事实 |
| `04_literature_notes.md` | 相关文献指针与撞车风险记录 |

## 维护约定

- 本目录是长期维护文档，原位更新并递增 front matter 的 `version` / `updated`，不新增时间戳文件。
- 方向锁定、Phase 0 出结果、文献格局变化时更新 README 的"当前状态"一节。
- 实验记录本身仍按仓库规范写入 `algorithms/<method>/result/<run_id>/` 与 `documents/experiments/`，本目录只放方向层面的论证与计划。
