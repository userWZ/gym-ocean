---
title: Arbor Lite 引入指南
version: 1.0.0
created: 2026-06-24
updated: 2026-06-24
author: Wang Zihao
status: draft
---

# Arbor Lite 引入指南

本文说明如何在 Gym-Ocean 中轻量引入 Arbor 的 Hypothesis Tree 思路，用于日常 DRL baseline
和环境调参候选搜索。第一版不安装 `arbor-agent`，不接入原生 CLI/MCP，也不改变现有训练脚本接口。

## 1. 定位

Arbor Lite 是**候选搜索记忆层**。它解决的问题是：多轮训练/环境修改后，agent 和用户不再只靠聊天记忆判断
"试过什么、为什么失败、下一步该测什么"。

它不替代现有执行 skill：

| 层级 | 责任 |
| --- | --- |
| `arbor-lite` | 维护 Idea Tree，提出候选，吸收结果，决定 continue / prune / promote |
| `experiment-runner` | 启动训练、评估、远程提交、多 seed，写 `RUN_NOTE.md` + `metrics.json` |
| `env-iteration` | 修改 reward / termination / success / observation，并做 random rollout + 短 smoke |
| `failure-doctor` | 诊断失败类型，把下一步候选交回 Idea Tree |

## 2. 与 ARIS 的分工

Gym-Ocean 已把 ARIS 风格的完整 contract / audit / claim 流程归档在 `.agents/_archive/`。
两者分工如下：

```text
Arbor Lite：发现候选，组织多轮探索，避免线性遗忘。
ARIS-style archive：证明候选，做 confirmation / audit / result-to-claim。
```

日常默认用 Arbor Lite 辅助轻量迭代；只有用户明确说"写论文 / 投稿 / 长期引用这个数字"时，
才升级到 `_archive` 中的 paper-level 流程。

## 3. 推荐工作流

```text
baseline campaign
  -> candidate nodes
  -> dev smoke
  -> failure insight / prune
  -> 3-seed held-out gate
  -> promote current best
```

### 3.1 Baseline campaign

为一组相关实验创建 campaign：

```text
algorithms/<method>/result/<campaign_id>/
├── README.md
├── IDEA_TREE.md
└── idea_tree.json
```

`campaign_id` 建议包含方法、场景和月份，例如：

```text
baseline_path_following_simple_202606
```

### 3.2 Candidate nodes

每个 candidate node 必须能被验证或证伪：

- `hypothesis`：这次尝试为什么可能变好。
- `change_surface`：改动面，限定为 env / reward / termination / observation / algorithm / hyperparam / wrapper / config / eval_check / none。
- `expected_signal`：dev smoke 预期看到什么。
- `run_ids`：关联的训练或验证 run。
- `insight`：结果说明了什么，包括失败原因。

### 3.3 Dev smoke

dev gate 只用于探索。默认可以是：

- 环境类：random rollout 20 episodes + 本地 PPO/SAC 短 smoke。
- 训练类：单 seed、本地短跑或远程小预算。

单 seed dev 变好只能说明"值得 confirmation"，不能更新 `current_best_node_id`。

### 3.4 Held-out gate

只有通过 test gate 的 node 才能 promote：

- 默认 3 seeds。
- 使用固定 evaluator 和相同 scenario。
- 优先比较 `success_rate`；同等 success 下比较 `mean_reward`、方差、episode length 和资源成本。

promote 后把 node 标为 `merged`，并更新 `current_best_node_id`。

## 4. Artifact Schema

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

允许的 `status`：

```text
active | pending | running | done | merged | pruned
```

允许的 `change_surface`：

```text
env | reward | termination | observation | algorithm | hyperparam | wrapper | config | eval_check | none
```

`RUN_NOTE.md` 和 `metrics.json` 可以增加可选字段：

```text
campaign_id
idea_node_id
parent_node_id
hypothesis
```

旧 run 不需要补写这些字段。

## 5. 边界

- 不默认安装或调用 `arbor-agent`。
- 不新增 runtime 依赖。
- 不改变 `algorithms/baseline/drl/train.py` / `evaluate.py` 的 CLI。
- 不接管远程 GPU 调度；远程仍走 `scripts/remote_gpu/remote_experiment.py`。
- 不默认写 `verified_results.jsonl`、`claims/`、`audit/`。
- 不把 dev smoke positive 写成论文或长期 claim。

