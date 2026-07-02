---
title: WRITE_SET Policy (Canonical)
version: 1.0.0
created: 2026-05-13
updated: 2026-05-13
author: Wang Zihao
status: draft
---

# WRITE_SET Policy

## 0. 适用范围（档位澄清）

本策略只治理 **人/agent 手工写入证据文件** 的场景（主要是 formal/claim 档，以及新增 `.py`、
新建目录、启动远程任务、创建 automation）。

**daily 档不受三阶段审批约束**：`train.py` / `evaluate.py` / `validate_env.py` /
`remote_experiment.py` 在运行时自动生成 run layout、config 快照、metrics、evaluation evidence
和 `.remote_runs/`，这些是确定性工具产物，不需要事前 Plan/Dry Run/Execute 审批。

以下三阶段适用于手工写入 / 工程修改 / 远程提交场景：

```text
Plan Only -> Dry Run -> Execute With Approved WRITE_SET
```

## 1. 三阶段定义

| 阶段 | 允许的动作 | 禁止的动作 |
| --- | --- | --- |
| `Plan Only` | 输出计划:目标、命令、远程机器、artifact plan、临时产物、清理策略、需要用户批准的 WRITE_SET | 创建文件 / 写脚本 / 启动远程任务 / 创建 automation |
| `Dry Run` | 读取已有文件、检查已有 CLI、检查远程状态、运行 `--dry-run` | 新建脚本、写入 `analysis/` `algorithms/*/result/` `algorithms/*/output/` `scripts/` `gym_ocean/` `tests/` `documents/` |
| `Execute` | 在用户明确批准的 WRITE_SET 范围内写入 | 写 WRITE_SET 外的任何路径 |

进入 `Execute` 前用户必须明示批准,例:

```text
批准执行。
WRITE_SET 仅限:
- analysis/env_validation/result/<env_validation_id>/
- algorithms/<method>/result/<run_id>/
- 远程 <worktree>/.remote_runs/<run_id>/

禁止新增 .py 文件。
禁止保存 model.zip、checkpoint、tensorboard、视频和长轨迹。
缺少工具时停止并报告,不要自建脚本。
```

## 2. 三档权限层级

| 权限 | 可以做 | 不可以做 | 适用 |
| --- | --- | --- | --- |
| `Level 1: 只读诊断` | 读日志 / 结果 / 配置;提出下一步实验 | 改代码;启动长训练;写 claim | 不确定失败来源 |
| `Level 2: 实验执行` | 同步 worktree;提交远程 sanity/baseline/pilot;监控分析 | 改 evaluator / 环境定义 / success metric | baseline、pilot、overnight |
| `Level 3: 受限修改` | 在明确 patch plan 下修训练侧或环境侧文件,并补测试 | 改旧结果;篡改 metric;混合不同 env 版本结果 | 环境修复、pipeline 修复 |

默认从 Level 2 开始。环境定义修改需要单独授权。

## 3. 默认禁止落盘的产物

```text
task-specific helper *.py
__pycache__/  *.pyc
model.zip
checkpoint*
tensorboard/  events.out.tfevents*
*.mp4  视频
完整长轨迹
完整大日志副本
```

如必须保留,只登记 artifact pointer(远程路径或本地大目录位置)。

## 4. 角色分离

实验执行 agent 与工程修改 agent 必须分开:

- **实验执行 agent 只允许**:读已有代码 / 配置 / 文档 / 结果;调已有 CLI、训练入口、评估入口、远程调度脚本;同步已存在代码到远程;提交远程实验、查看状态、拉轻量结果;写入已批准 WRITE_SET 内的 JSON/TSV/MD 证据文件。
- **实验执行 agent 默认禁止**:新增或修改 `.py` `.sh` `.yaml` 等代码或配置文件;新增 helper script;修改 `gym_ocean/` `algorithms/` `scripts/` `tests/`;为了让实验跑通而改 evaluator / metric / success condition / 环境定义。

发现需要代码或配置变更时停止并输出:

```text
ENGINEERING_HANDOFF
Problem:
Evidence:
Required code/config changes:
Suggested files:
Suggested tests:
Why execution cannot continue safely:
```

## 5. 主 Codex Engineering / Tuning Change 流程

主 Codex 可以编辑代码,但必须同时满足:

1. 用户明确批准 WRITE_SET 和 editable tuning surface。
2. 修改范围只限 contract 声明的训练侧文件或明确批准的工程修复文件。
3. 不修改 evaluator / success metric / environment ground truth / 任务定义 / termination 语义 / claim 数字来源 / 已冻结环境配置。
4. 修改后运行与风险匹配的测试 / sanity / dry-run。
5. 若要远程运行,候选改动必须先提交并推送;远程只拉取已提交代码。

## 6. Automation 的硬边界

`experiment-automation-manager` 创建的 Codex heartbeat / cron 永远禁止:

```text
1. 启动新实验
2. 同步代码
3. 修改代码、配置、测试、evaluator、metric、success condition 或环境定义
4. 删除远程产物
5. 写正式 claim
6. 扩大预算或新增研究方向
```

automation 只能写入批准 run 目录下的 `reports/TRAINING_MONITOR.md` 和
`reports/AUTOMATION_STATE.json`,不得借监控扩大 WRITE_SET。

## 7. WRITE_SET 违规返回码

skill / subagent 命中以下情况必须返回标准错误码,不要静默继续:

| 错误码 | 触发条件 |
| --- | --- |
| `ENGINEERING_HANDOFF` | 需要代码 / 配置 / 测试修改才能继续 |
| `WRITE_SET_VIOLATION` | 即将写入 WRITE_SET 外的路径 |
| `ARTIFACT_LAYOUT_VIOLATION` | 当前 run 目录不满足 `artifact-layout.md` 要求 |
| `EXPLORATORY_PROMOTION_REQUIRED` | `quickrun` run 想做 pilot/confirmation/claim 但 mode 字段仍是 `exploratory_quickrun` |
