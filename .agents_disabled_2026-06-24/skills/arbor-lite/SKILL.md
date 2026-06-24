---
name: arbor-lite
description: >-
  用轻量 Hypothesis Tree 管理 Gym-Ocean 的 DRL baseline、环境调参和系统性候选搜索。
  当用户提到 Arbor、假设树、候选搜索、系统性调参，或同一 baseline/env 问题需要连续
  2 轮以上迭代时使用。负责初始化/维护 Idea Tree、提出候选、吸收 RUN_NOTE.md 和
  metrics.json、决定 continue/prune/promote；不直接跑训练、不直接改环境。
---

# Arbor Lite

> Shared 约定：`.agents/skills/_shared/conventions.md`

## 定位

Arbor Lite 是候选搜索的记忆层，不是 `arbor-agent` runtime，也不是 paper-level contract。
它把多轮"跑训练 → 看指标 → 改一处 → 再跑"组织成轻量假设树，帮助当前主线更快跑出有效 DRL baseline。

执行边界：

- 只管理 campaign、node、证据和决策。
- 不直接改代码 / reward / config，不直接提交远程训练。
- 执行交给 `experiment-runner`、`env-iteration`、`failure-doctor`。
- 只有用户明确要写论文或长期引用数字时，才切到 `.agents/_archive/` 的 ARIS-style confirmation / audit / claim。

## Artifact

每个 Arbor Lite campaign 放在：

```text
algorithms/<method>/result/<campaign_id>/
├── IDEA_TREE.md
├── idea_tree.json
└── README.md
```

`idea_tree.json` 使用 v1 最小 schema：

```json
{
  "schema_version": "gym-ocean-arbor-lite-v1",
  "campaign_id": "baseline_path_following_simple_202606",
  "objective": "在简单 path_following 场景跑出有效 baseline",
  "current_best_node_id": "N000",
  "dev_gate": {
    "description": "本地短 smoke 或单 seed 远程小预算",
    "primary_metric": "success_rate",
    "secondary_metric": "mean_reward"
  },
  "test_gate": {
    "description": "3 seeds + 固定 evaluator",
    "promotion_rule": "success_rate 提升优先；同等 success 下比较 mean_reward 与稳定性"
  },
  "nodes": [
    {
      "id": "N000",
      "parent_id": null,
      "status": "active",
      "hypothesis": "baseline 起点",
      "change_surface": "none",
      "expected_signal": "建立可比较指标",
      "run_ids": [],
      "dev_result": null,
      "test_result": null,
      "insight": "",
      "decision": "continue",
      "code_ref": ""
    }
  ]
}
```

允许的 `status`：`active | pending | running | done | merged | pruned`。
允许的 `change_surface`：`env | reward | termination | observation | algorithm | hyperparam | wrapper | config | eval_check | none`。

若后续 run 属于某个 node，`RUN_NOTE.md` 和 `metrics.json` 增加可选字段：

- `campaign_id`
- `idea_node_id`
- `parent_node_id`
- `hypothesis`

旧 run 没有这些字段时保持有效。

## 工作流

### 1. INIT

当用户要开始一轮系统性候选搜索时，先创建 campaign 目录和 3 个 artifact。

必填：

- `campaign_id`：建议 `<method>_<scenario_short>_<yyyymm>_<topic>`。
- `objective`：一句话目标。
- `dev_gate`：探索门槛，通常是本地短 smoke 或单 seed 小预算。
- `test_gate`：晋升门槛，默认 3 seeds + 固定 evaluator。
- root node `N000`：表示当前 baseline 起点。

`README.md` 写给人看：目标、入口命令、当前 best、如何继续。
`IDEA_TREE.md` 是 `idea_tree.json` 的 Markdown 视图，方便快速阅读。

### 2. IDEATE

每轮只生成 1-3 个 `pending` node。每个 node 必须写清：

- `hypothesis`：可验证/可证伪的一句话。
- `change_surface`：只选允许枚举之一。
- `expected_signal`：跑完 dev gate 后应该看到什么。
- `parent_id`：默认挂在当前 best 或最相关的 active/done node 下。

不要重复已 `pruned` 的失败模式。没有证据时优先提出最小、低成本、可快速验证的候选。

### 3. DISPATCH

Arbor Lite 只决定"该测哪个 node"，不自己执行：

- `env | reward | termination | observation | wrapper | config` → 交给 `env-iteration`，改完必须 random rollout + 短 smoke。
- `algorithm | hyperparam` → 交给 `experiment-runner`，先跑 dev gate。
- `eval_check` → 交给 `failure-doctor` 或 `experiment-runner` 检查 evaluator / wrapper / VecNormalize。

派发前把 node 标为 `running`，并在执行 skill 的计划里带上 `campaign_id`、`idea_node_id`、`hypothesis`。

### 4. INGEST

训练或验证结束后，从对应 `RUN_NOTE.md` / `metrics.json` 摘要证据写回 node：

- `run_ids`：追加 run id。
- `dev_result` 或 `test_result`：写关键指标、预算、seed、位置、日志/模型指针。
- `insight`：写本轮学到了什么，包括失败原因。
- `code_ref`：写 commit、branch 或 remote run 指针。

不要把完整日志塞进树里，只存决策需要的摘要和路径。

### 5. DECIDE

根据证据更新 node：

- dev gate 变好：`status = done`，`decision = continue`，可作为 confirmation 候选。
- dev gate 不变好但暴露有用诊断：`status = done`，`decision = continue` 或 `prune`。
- 明确失败或重复失败：`status = pruned`，`decision = prune`，写清原因。
- 只有 test gate 通过：`status = merged`，`decision = promote`，更新 `current_best_node_id`。

单 seed dev positive 不允许写"算法有效"或更新 current best；它只能说明"值得 confirmation"。

## 输出格式

每次使用 Arbor Lite 后，给用户简短输出：

```text
Campaign: <campaign_id>
Current best: <node_id>
本轮节点：
- <node_id> [status] <hypothesis> → <decision>
下一步：
- <交给哪个 skill / 跑什么 / 期望看到什么>
```

## 硬规则

- 不新增 `verified_results.jsonl` / `claims/` / `audit/`，除非用户明确升级到论文级流程。
- 不安装或调用 `arbor-agent` 原生 CLI/MCP。
- 不改变 `algorithms/baseline/drl/train.py` 或 `evaluate.py` 的命令行接口。
- 不接管远程 GPU 调度；远程仍走 `scripts/remote_gpu/remote_experiment.py`。
- 如果 active Idea Tree 存在，相关 run 必须回填 `campaign_id` 和 `idea_node_id`。
