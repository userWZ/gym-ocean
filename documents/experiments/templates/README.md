---
title: 实验记录模板
version: 1.0.0
created: 2026-06-25
updated: 2026-06-25
author: Wang Zihao
status: draft
---

# 实验记录模板

本目录保存 Gym-Ocean 日常实验的可复制模板。完整执行纪律见
`documents/guides/10_experiment_execution_standard.md`。训练环境、远程执行、监控、
失败诊断和结果记录的能力模块见 `documents/guides/11_training_skills_standard.md`。

建议在创建 `algorithms/<method>/result/<run_id>/` 时复制：

- `EXPERIMENT_PRESET_TEMPLATE.md` -> `EXPERIMENT_PRESET.md`
- `RUN_NOTE_TEMPLATE.md` -> `RUN_NOTE.md`
- `METRICS_TEMPLATE.json` -> `metrics.json`
- `TRAINING_MONITOR_TEMPLATE.md` -> `monitor/TRAINING_MONITOR.md`
- `ANALYSIS_TEMPLATE.md` -> `ANALYSIS.md`
- `CODEX_AUTOMATION_PROMPT_TEMPLATE.md` -> 按需作为只读监控 prompt
