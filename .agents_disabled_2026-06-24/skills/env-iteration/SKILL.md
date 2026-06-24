---
name: env-iteration
description: >-
  调 Gym-Ocean 任务环境：reward / termination / success / observation / wrapper /
  preset。改完用最短路径验证"能不能 step、有没有学习信号、能不能短训练出非零 success"，
  避免每次都堆完整 env_validation contract。配套 yaml_master / tdd_guardian / pyvista_renderer。
---

# Env Iteration

> Shared 约定：`.agents/skills/_shared/conventions.md`

## 目标

让"改环境 → 验证环境 → 喂回训练"这条路尽量短。
不是 paper-level env validation；那套已归档到 `.agents/_archive/skills/env-validation-loop/`。

适用循环：

```text
跑训练发现问题 → failure-doctor 定位是 env_definition / rl_eval 问题
              → env-iteration 改环境 → 短验证 → experiment-runner 重跑
```

## 适用场景

- 改 `gym_ocean/envs/<env>/env.py` 的 reward / termination / success / observation
- 改任务的 wrapper / info dict / action mapping
- 改 `gym_ocean/config/` 下 scenario / preset YAML 中环境参数
- 训练发现 success 永远 0，怀疑是 env 设计问题

不在范围（用别的 skill）：

- 改 `gym_ocean/environment/`（海流、地形）或 `gym_ocean/vehicles/`（动力学）→ 先打招呼，再用 `tdd_guardian` 配套测试
- 纯 YAML 配置层级问题 → `yaml_master`
- 可视化问题 → `pyvista_renderer`

## 工作流

### 0. Arbor Lite 协作

如果当前环境修改来自 Arbor Lite candidate，先读取
`algorithms/<method>/result/<campaign_id>/idea_tree.json` 中对应 node。改动前确认
`hypothesis`、`change_surface` 和 `expected_signal`，改动后把 random rollout、
短 smoke 结果、失败/成功 insight 交回 `arbor-lite` 写入 node。不要绕过 Idea Tree
直接把单次 smoke 结果当成 promote。

### 1. 改之前先回答 3 个问题

- 为什么要改？（来自哪份失败证据）
- 改哪一项？reward 公式 / termination 条件 / success 阈值 / observation 维度 / wrapper / info / preset 参数
- 期望改完之后看到什么？（reward 范围变化 / success 开始出现 / termination 分布变化）

如果答不上来第 3 个，先别改——回去看证据或问用户。

### 2. 改完立刻跑 random rollout

20 episodes 足够看出环境是不是 sane：

```python
import gymnasium as gym, gym_ocean, numpy as np
env = gym.make('<env_id>')
rs, ls, ts, succ = [], [], [], 0
for _ in range(20):
    o, _ = env.reset()
    done = False; R = 0; L = 0; tr = None
    while not done:
        a = env.action_space.sample()
        o, r, term, trunc, info = env.step(a)
        R += r; L += 1; done = term or trunc
        if done:
            tr = info.get('termination_reason', '-')
            if info.get('is_success', False): succ += 1
    rs.append(R); ls.append(L); ts.append(tr)
print(f'reward mean={np.mean(rs):.2f} std={np.std(rs):.2f} '
      f'min={np.min(rs):.2f} max={np.max(rs):.2f}')
print(f'length mean={np.mean(ls):.1f}  min={np.min(ls)} max={np.max(ls)}')
print(f'termination: {dict(zip(*np.unique(ts, return_counts=True)))}')
print(f'random success: {succ}/20')
```

健康标准（简单难度下，random policy）：

- reward 不是常数、不是全 NaN、有合理跨度
- episode length 有分布，不是全部 max_steps（说明能 terminate）
- termination 原因有多样性（不只 truncation）
- random success 通常应该是 0；如果 random 都能 success 说明任务太简单
- 如果 random success 0，但 reward 分布有正向梯度（reward 范围内有比 baseline 高的），说明有学习信号

### 3. 改完跑短训练 smoke

random 看着 OK 后跑 **本地 30k timesteps PPO** 或 **50k SAC**（5-10 分钟）：

```bash
# 本地 PPO smoke
conda run -n auv python algorithms/baseline/drl/train.py \
  --scenario <preset> --algo ppo --timesteps 30000 --n-envs 4

# 本地 SAC smoke
conda run -n auv python algorithms/baseline/drl/train.py \
  --scenario <preset> --algo sac --timesteps 50000 --n-envs 1
```

期望看到（简单难度）：

- 训练曲线 reward 在涨（哪怕只涨一点）
- success_rate 开始出现非零（一两次 success 也算）
- 没有 NaN / 没有 reward collapse / entropy 不雪崩

如果 30k/50k 后仍然完全没学到（reward 不涨、success 全 0），交给 `failure-doctor` 再分类。

### 4. 改完留痕（轻量）

如果环境改动较大（reward 公式 / termination 逻辑 / success 阈值有质变），
在 `analysis/env_validation/result/<env_id>/` 下写：

```text
ENV_NOTE.md     改了什么 / random rollout 结果 / smoke 结果 / 结论
env_summary.json {random_stats, smoke_stats}
```

不强制。小幅 reward 系数调整 / 微调 termination 阈值不需要单独留痕，
直接在下一次 `experiment-runner` 的 `RUN_NOTE.md` 里写"本次改了什么"即可。

## 改 reward 的常见坑

- **不要为了让训练 work 反推 success 阈值**。如果你为了让 success_rate 非零去放松 success 条件，下次需要再放松。先看是不是 reward 没指向 success。
- **reward 量级**：单 step 绝对值最好在 [-10, 10] 之间，否则 SB3 默认超参可能学不动。整个 episode 累积 reward 在 [-1000, 1000] 比较舒服。
- **稀疏 reward**：如果只在 success 时给奖励，random 永远拿不到信号；加一项"距离 / 进度"shaping。
- **terminal bonus 太大**：episode 末尾给 +1000，前面的 reward 会被掩盖，agent 容易学到提前 terminate。

## 改 observation 的常见坑

- 改了 observation 维度，VecNormalize 老 stats 不能用，要重新训。
- 改完后所有引用旧 env_id 的 model checkpoint 都失效（动作空间没变可以接着用，观测空间变了不行）。

## 硬规则

- 改环境后不要直接提交 100k+ 远程训练；必须先过 random rollout + 短 smoke。
- 物理引擎和动力学不在本 skill 范围。
- 不为了让训练 work 去改 evaluator 包装、success 阈值或 reward 公式而不告诉用户。
- 改完先告诉用户改了什么（一段 diff 摘要），再跑验证。
