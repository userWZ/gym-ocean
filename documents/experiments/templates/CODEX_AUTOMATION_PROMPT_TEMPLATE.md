---
title: Codex 只读实验监控 Prompt 模板
version: 1.1.0
created: 2026-06-25
updated: 2026-07-02
author: Wang Zihao
status: draft
---

# Codex 只读实验监控 Prompt

只读监控 Gym-Ocean 远程实验。

run_id: <run_id>
host: <host>
remote_run_id: <remote_run_id>
result_dir: algorithms/<method>/result/<run_id>/

每次只执行：

1. `python3 scripts/remote_gpu/remote_experiment.py status <host>`
2. `python3 scripts/remote_gpu/remote_experiment.py tail <host> <remote_run_id> -n 120`
3. 读取 `result_dir` 中已有 metrics / reports 文件
4. 追加 `result_dir/reports/TRAINING_MONITOR.md`

禁止：

- 启动新实验
- sync 代码
- 修改代码、配置、reward、termination、success、evaluator
- 删除远程产物
- 写论文 claim

输出 `CONTINUE` / `WAIT` / `STOP` / `INSPECT` / `COMPLETED`。
连续 3 次无法读取远程状态时标记 `INSPECT`，并停止 automation。
