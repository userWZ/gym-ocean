---
title: 实验记录模板
version: 1.2.0
created: 2026-06-25
updated: 2026-07-02
author: Wang Zihao
status: draft
---

# 实验记录模板

本目录保存 Gym-Ocean 日常实验的可复制模板。完整执行纪律见
`documents/guides/10_experiment_execution_standard.md`。训练环境、远程执行、监控、
失败诊断和结果记录的能力模块见 `documents/guides/11_training_skills_standard.md`。
实验配置分层、命名、冻结和验证规则见
`documents/guides/12_experiment_configuration_standard.md`。

日常 `train.py` / `evaluate.py` 是 run layout 主生成器；本目录模板只作为人工记录或
schema 参考，缺失标准产物时优先修工具或重跑，不手工补账。

需要补充人工说明时可参考：

- `RUN_NOTE_TEMPLATE.md` -> `RUN_NOTE.md`（train.py 自动生成含 preset 要点;人工补充目标/keep-discard 时用）
- `METRICS_TEMPLATE.json` -> `metrics.json`
- `TRAINING_MONITOR_TEMPLATE.md` -> `reports/TRAINING_MONITOR.md`
- `ANALYSIS_TEMPLATE.md` -> `ANALYSIS.md`
- `CODEX_AUTOMATION_PROMPT_TEMPLATE.md` -> 按需作为只读监控 prompt

formal / gated 实验还应由工具生成或更新：

- `config/algorithm.yaml`
- `config/env_preset.yaml`
- `config/resolved_env.yaml`
- `config/cli_overrides.yaml`
- `config/config_sources.md`
- `RUN_CONTEXT.json`
- `METHOD_CONTEXT.json`
- `ENV_DEPENDENCIES.json`
- `metrics/results_summary.json`（evaluate.py，status=evaluated）
- `evaluations/`
- `reports/TRAINING_MONITOR.md`
- `seeds_summary.json`（aggregate_seeds.py，confirmation/claim 需 n_seeds>=3）
