---
title: Gym-Ocean Agent 共享约定（轻量版）
version: 2.1.0
created: 2026-05-25
updated: 2026-06-24
author: Wang Zihao
status: active
---

# Gym-Ocean Agent 共享约定（轻量版）

> 设计目标：让 agent 协助用户把基于 Gym-Ocean 的 DRL 环境跑出可用模型。
> 论文级 / claim 级的完整 contract 体系已归档到 `.agents/_archive/`，
> 想写论文时可以再启用，平时不要把它当默认门槛。

## 1. 核心研究循环

```text
跑训练 → 看曲线/指标 → 判断是环境问题 还是 reward/超参 还是 算法 还是 runtime
       → 改对应一处 → 再跑 → 直到训练出可用模型
```

agent 在这个循环里做四件事，对应 4 个核心 skill：

- 启动+调度训练 → `experiment-runner`
- 训练监控 → `training-monitor`
- 失败诊断+下一步建议 → `failure-doctor`
- 环境侧迭代 → `env-iteration`

工程辅助保留 3 个：`yaml_master`（配置）、`pyvista_renderer`（可视化）、`tdd_guardian`（测试）。

当同一个 baseline / env 问题需要连续 2 轮以上候选优化时，使用 `arbor-lite` 作为候选搜索记忆层：

- `arbor-lite` 维护轻量 Idea Tree，记录 hypothesis、run_ids、dev/test 结果、insight 和 promote/prune 决策。
- 它不是 `arbor-agent` runtime，不安装新依赖，不接管训练或远程调度。
- 它不是 paper-level contract，不默认写 `verified_results.jsonl` / `audit/` / `claims/`。
- 执行仍交给 `experiment-runner`、`env-iteration`、`failure-doctor`。

## 2. 推荐 run 产物（**不是强制 contract**）

每个训练 run 默认建议产物：

```text
algorithms/<method>/result/<run_id>/
├── RUN_NOTE.md        必需  人话写：目标、命令、关键变量、本次结论
├── metrics.json       必需  机读：训练命令、commit、关键指标终值/最佳值
├── train.log          可选  本地或远程日志路径指针
└── plots/             可选  reward / success / loss / length 曲线
```

`run_id` 命名建议：`<method>_<scenario_short>_<yyyymmdd>_<6位hash>`。

如果某次 run 属于 Arbor Lite campaign，可在 `RUN_NOTE.md` 和 `metrics.json`
中可选记录 `campaign_id`、`idea_node_id`、`parent_node_id`、`hypothesis`。
这些字段用于回填 `idea_tree.json`，旧 run 不需要补写。

模型、checkpoint、完整 TensorBoard 仍然写入 `algorithms/<method>/output/`，
`result/<run_id>/` 只保留摘要、曲线和指针。

环境验证产物（不是每次都要做，只在环境改动较大时）：

```text
analysis/env_validation/result/<env_id>/
├── ENV_NOTE.md        目标 / 改了什么 / 结论 / 是否能进入训练
├── env_summary.json   random rollout 统计 + 短 PPO/SAC smoke 关键指标
└── plots/             reward / length / termination 分布
```

**没有 verifier 卡门。** 这是建议模板，不写 `verified_results.jsonl` / `audit/` / `claims/` / `index.json` / `RUN_CONTEXT.json` 等一长串。
真要写论文时，去 `.agents/_archive/skills/training-research-loop/` 启用完整 contract。

## 3. 失败 5 类（保留 taxonomy，作为诊断词汇）

`failure-doctor` 输出失败分类时使用：

| 类型 | 例子 | 主管 skill | 默认动作 |
| --- | --- | --- | --- |
| `runtime` | SSH 断、tmux 没了、OOM、stale log、import error、磁盘满 | `experiment-runner` + `training-monitor` | 修运行环境，重启 |
| `training` | NaN/Inf、reward collapse、plateau、发散、eval 长期不动 | `experiment-runner` | 调超参 / 换算法 / 调 reward scale |
| `env_definition` | API 不合规、space mismatch、reward 符号错、termination 逻辑错、success 不可达 | `env-iteration` | 改环境定义；改完跑短 smoke 验证 |
| `rl_eval` | reward 高但 success 为 0、train/eval wrapper 不一致、TD3/DDPG 异常一致 | `failure-doctor` + `env-iteration` | 优先检查 evaluator 包装、success 阈值、action noise / seed |
| `algorithm` | 算法选错（off-policy 用错 buffer / on-policy n_steps 太短）、超参严重偏离 | `experiment-runner` | 换算法或对齐 SB3 推荐配置 |

一次失败可以同时属于多类，全部列出。`env_definition` 类别最危险——
修复后用一个新的 `env_id` 重新跑验证，不要覆盖旧 id 的产物。

## 4. 权限模型（轻量）

默认放权：agent 可以在同一个 session 里：

- 改 `gym_ocean/envs/<env>/` 的 reward / termination / observation / wrapper / info
- 改 `algorithms/<method>/configs/` 和 `algorithms/<method>/train.py` 调用参数
- 改 `gym_ocean/config/*.yaml` 中的 scenario / preset 字段
- 然后立刻跑训练验证

**先打招呼再做**的情况：

- 动 `gym_ocean/environment/`（海流、地形物理引擎）或 `gym_ocean/vehicles/`（动力学）
- 动 `tests/` 主测试套件
- 在仓库根或 `algorithms/<method>/` 根目录**新增 `.py` 脚本**（避免脚本散乱）
- 批量 overnight 远程任务（多 seed 长跑）

`scripts/` 下的远程编排工具（`remote_experiment.py` 等）和远程 GPU 节点状态不属于"打招呼"范围，agent 直接用。

## 5. 何时升级到完整 contract

只在以下时刻把 `.agents/_archive/` 的 paper-level 体系拉回来：

- 用户明确说"我要写论文 / 投稿 / 写组会汇报这个数字"。
- 用户要把某个 run 的数字作为可比 baseline 长期引用。
- 多人协作，需要可追溯审计。

升级流程：

1. 从 `.agents/_archive/skills/artifact-layout-manager/` 初始化标准 `result/<run_id>/` layout。
2. 启用 `.agents/_archive/skills/training-contract/` 锁定 evaluator / metric。
3. 跑 confirmation + audit + verified registry + claim。

平时不要主动触发这条升级路径。
