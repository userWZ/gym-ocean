---
name: experiment-runner
description: >-
  在 Gym-Ocean 中启动一次具体的 DRL 训练或评估：选本地 sanity 还是远程 GPU、
  挑算法（PPO/SAC/TD3/DDPG）、组装命令、提交、记录命令和指针、跑完后写
  RUN_NOTE.md + metrics.json。覆盖单次实验、多 seed 小批量、overnight 队列。
---

# Experiment Runner

> Shared 约定：`.agents/skills/_shared/conventions.md`

## 目标

帮用户跑一次训练，**不堆 contract / audit / claim**。核心循环：
确定目标 → 选位置（本地 / 远程）→ 选算法和超参 → 启动 → 留下能找回来的痕迹。

## 适用场景

- "跑一下 SAC baseline 在 path_following 简单难度下"
- "用 PPO sanity 一下当前 reward 改完能不能学"
- "多 seed 跑 3 次确认结果稳定"
- "提交远程 5090 跑一晚"
- 评估已有模型在不同 scenario 下的表现

## 工作流

### 0. Arbor Lite 协作

如果当前任务属于已有 Arbor Lite campaign，先读取
`algorithms/<method>/result/<campaign_id>/idea_tree.json`，确认本次训练对应的
`idea_node_id`、`parent_node_id` 和 `hypothesis`。启动训练时在小计划和最终
`RUN_NOTE.md` / `metrics.json` 中写入这些可选字段；跑完后把 `run_id`、关键指标和
日志/模型指针交回 `arbor-lite` 回填 node。

### 1. 明确目标和决策

先输出 1-3 行小计划，让用户能拦下方向：

```text
目标：<一句话>
算法：PPO / SAC / TD3 / DDPG
scenario / preset：<config 路径>
预算：<timesteps>，<n_envs>，<seeds 数>
位置：local sanity / remote 5090 / remote ouc-server / remote 2080ti
预计时长：<估算>
```

### 2. 位置决策

- **本地短 sanity**（< 5 分钟，timesteps < 50k）：直接跑，不走远程。
- **本地长跑（>15min 或 >100k）**：默认走远程。除非用户明确说"本地跑"。
- **远程节点选择**：
  - `5090`：RTX 5090，单卡正式训练 / 快速强算力。默认 GPU 0。
  - `ouc-server`：4×RTX 3090，多 seed / 批量。默认 GPU `0,1,2`，避开 `3`。
  - `2080ti`：轻量 sanity，不承担长任务或大显存。

远程命令模板：

```bash
python3 scripts/remote_gpu/remote_experiment.py inventory
python3 scripts/remote_gpu/remote_experiment.py check <node>
python3 scripts/remote_gpu/remote_experiment.py submit <node> \
  --name <run_id> --sync --gpus 0 \
  -- python algorithms/<method>/train.py <args>
python3 scripts/remote_gpu/remote_experiment.py status <node>
python3 scripts/remote_gpu/remote_experiment.py tail <node> <run_id>
```

远程前要先 `git commit && git push`，远程只拉已提交 HEAD。
本地有未提交改动时，先提示用户："这些改动会随这次远程一起 commit & push 吗？"

### 3. 算法侧关键检查（SB3）

- PPO（on-policy）：`n_envs` 影响 batch；先用 4-8 envs 跑小预算 sanity。
- SAC / TD3 / DDPG（off-policy）：`n_envs=1` 即可，看重 `buffer_size` / `learning_starts`。
- TD3/DDPG 必须配 action noise，否则可能不学；多 seed 异常一致优先怀疑 noise=0 或 seed 没生效。
- VecNormalize（如果用）：训练和评估都要用同一份 stats；evaluate.py 必须加载。
- EvalCallback / Monitor / seed：env、action_space、SB3 model 都要 seed 一次。

### 4. 多 seed 决策

- 单 seed 只能算一次试探，不能下"算法行/不行"结论。
- 当一次 seed 看着不错，跑 **3 seeds** 确认；
- 跑 3 seeds 后均值方差还看不清，再加 seed 或拉长预算。
- 远程多 seed 用 `remote_experiment.py submit` 多次或一个 wrapper 脚本提交。

### 5. 完成后留痕

每次 run（不管本地远程）跑完后写最小产物：

```text
algorithms/<method>/result/<run_id>/
├── RUN_NOTE.md        必需
└── metrics.json       必需
```

`RUN_NOTE.md` 模板：

```markdown
# <run_id>

## 目标
<一句话：为什么跑这个>

## 配置
- 算法：<PPO/SAC/...>
- scenario：<config 路径或 preset>
- timesteps：<int>
- n_envs / n_seeds：<int> / <int>
- 位置：local | remote-<node>
- commit：<git short hash>
- campaign_id / idea_node_id：<如果属于 Arbor Lite campaign>
- hypothesis：<如果属于 Arbor Lite node>

## 关键变量（相对上一次改了什么）
- <reward 公式 / termination 条件 / wrapper / 超参>

## 结果
- mean_reward（最佳/最后 eval）：
- success_rate：
- mean_episode_length：
- 训练曲线特征：（学习 / plateau / 发散 / NaN）

## 结论
- 环境侧：< OK / 有问题：xxx >
- 算法侧：< OK / 调 xxx >
- 下一步：< 跑什么 / 改什么 >

## 产物指针
- 模型：algorithms/<method>/output/<...>
- 日志：<本地路径 或 远程 .remote_runs/<run_id>/>
```

`metrics.json` 模板：

```json
{
  "run_id": "<run_id>",
  "method": "<method>",
  "algo": "ppo",
  "scenario": "<config_path>",
  "timesteps": 200000,
  "n_envs": 4,
  "seeds": [42, 43, 44],
  "commit": "abc1234",
  "campaign_id": null,
  "idea_node_id": null,
  "parent_node_id": null,
  "hypothesis": null,
  "location": "remote-5090",
  "command": "python algorithms/baseline/drl/train.py ...",
  "metrics": {
    "mean_reward_best": null,
    "mean_reward_last": null,
    "success_rate_best": null,
    "success_rate_last": null,
    "mean_episode_length": null,
    "completed_at": null
  },
  "artifacts": {
    "model": "algorithms/<method>/output/...",
    "log": "..."
  }
}
```

需要解析日志取 metric 时可用：

```bash
python .agents/_archive/skills/training-research-loop/scripts/extract_metrics.py \
  --log <path> --metric-name success_rate \
  --metric-regex '^success_rate:\s*([0-9.]+)' \
  --json-out <out>
```

（该脚本归档但仍可用。）

## 硬规则（轻量）

- 不要在本地无声跑超过 15 分钟的训练；超过就转远程。
- 远程任务必须先 `git push`，远程只跑已提交代码。
- 多次实验同一 `run_id`：覆盖前先确认用户意图。
- 单 seed 不写"算法 work / 不 work"的结论；只能写"这次看着 +/-"。
- 不动 evaluator 包装顺序、success 阈值、reward 公式来"修到 work"，
  这些是 `env-iteration` 的范围，要先和用户对齐。
