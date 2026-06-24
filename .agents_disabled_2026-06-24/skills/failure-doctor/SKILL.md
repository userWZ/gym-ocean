---
name: failure-doctor
description: >-
  把 Gym-Ocean DRL 训练失败结构化：定位 5 类失败之一（runtime / training /
  env_definition / rl_eval / algorithm），给出具体改哪儿、跑什么、期望看到什么。
  包含 reward 高但 success 为 0、train/eval mismatch、TD3 异常一致等 RL-specific 检查。
---

# Failure Doctor

> Shared 约定：`.agents/skills/_shared/conventions.md`（含失败 5 类定义）

## 目标

当 `training-monitor` 给出 `STOP` / `INSPECT`，或用户拿一个失败的 run 来问"怎么回事、下一步怎么办"，
你的工作是：

1. 用证据定位失败属于哪一类（可以多类）。
2. 给出**最小修复动作**：改哪个文件 / 哪个超参 / 哪个 wrapper。
3. 给出**验证方案**：跑什么 sanity，期望看到什么。
4. 不自己动手修，把方案交回 `experiment-runner` 或 `env-iteration` 执行。

## 适用场景

- 训练崩了 / 没学 / 学了但 success 始终 0
- 多个 seed 结果异常一致
- train 看着 OK 但 eval 完全不行
- "我改了 reward 之后训练崩了，回不去"

## 5 类失败诊断要点

### Arbor Lite 协作

如果失败 run 属于 Arbor Lite campaign，诊断时读取对应
`algorithms/<method>/result/<campaign_id>/idea_tree.json` node。输出里附上
`campaign_id`、`idea_node_id`、当前失败分类和建议的下一类 candidate；诊断结论交回
`arbor-lite` 作为 node insight，而不是只留在聊天记录里。

### 1. `runtime`

证据：SSH/tmux 没响应、OOM、`Traceback`、进程 PID 没了、log 长期不增长、磁盘满、import error。

下一步：

- OOM → 减 `n_envs` / `batch_size` / `buffer_size`；换更大显存节点（5090 vs 2080ti）
- Traceback → 直接读 traceback，定位代码或配置
- SSH 不通 → 通知用户检查节点 / 切换节点

**这一类通常不是研究问题，先修运行环境再说。**

### 2. `training`

证据：reward 持续 NaN/Inf、reward 大幅 collapse、loss 爆炸、长 plateau、entropy 崩到 0。

下一步：

- NaN：observation / reward 含 NaN（去 env 加 `np.isfinite` 断言），learning_rate 减半，reward scale 缩 10x
- reward collapse：on-policy 看 KL 是否爆，off-policy 看 buffer 是否被早期烂经验污染（提高 `learning_starts`）
- plateau：reward shaping 信号不足（→ `env_definition` 类），或学率太低 / 探索不足（PPO `ent_coef`、SAC `target_entropy`、TD3 `action_noise`）
- entropy 雪崩：`ent_coef` 太小，或 reward 信噪比太低

验证：跑短 sanity 看前 10% 能否复现异常。

### 3. `env_definition`（最危险）

证据：

- step/reset 不符合 Gymnasium API（返回值个数错）
- observation/action space 与实际 obs/act 维度不符
- reward 符号方向错（鼓励 wrong behavior）
- termination 永远不触发 / 提前触发
- success 条件实际不可达（阈值过严或几何上不可能）
- 多个 seed reward 都一致 → 大概率 env 没真随机

下一步：

- 改 `gym_ocean/envs/<env>/env.py` 中的 reward / termination / success
- 跑 random policy 20 episodes 看分布（reward 范围、episode length、termination 原因）：

  ```bash
  conda run -n auv python -c "
  import gymnasium as gym, gym_ocean, numpy as np
  env = gym.make('<env_id>')
  rs, ls, ts = [], [], []
  for _ in range(20):
      o,_=env.reset(); done=False; R=0; L=0; tr=None
      while not done:
          a = env.action_space.sample()
          o,r,term,trunc,info = env.step(a)
          R += r; L += 1; done = term or trunc
          if done: tr = info.get('termination_reason','-')
      rs.append(R); ls.append(L); ts.append(tr)
  print('reward', np.mean(rs), np.std(rs), np.min(rs), np.max(rs))
  print('length', np.mean(ls), np.min(ls), np.max(ls))
  print('term  ', ts)
  "
  ```

- 改完后用 `env-iteration` 跑短 PPO/SAC smoke 验证可学性。
- **修复后用一个新的 `env_id` 重新跑验证**，不要覆盖旧 id。

### 4. `rl_eval`

证据：

- mean_reward 漂亮但 success_rate 一直 0
- TD3 / DDPG 多 seed 数值高度一致（前 3 位小数都相同）
- train log 看着学了但 eval JSON 显示完全没学
- 评估时一改 wrapper 顺序就完全变样

下一步：

- success 0 但 reward 高 → 检查 success 阈值是否过严 / reward 公式是否其实和 success 解耦
- TD3 异常一致 → 检查 action_noise 是否真的非零、seed 是否真的传到 env.action_space.seed()
- train/eval mismatch → 检查 VecNormalize stats 是否在 evaluate.py 加载、wrapper 顺序是否一致、evaluator 是否用了和 trainer 不同的 scenario

这一类用 `env-iteration` 或 `experiment-runner` 改完后必须验证。

### 5. `algorithm`

证据：算法选错（off-policy 用错 buffer / on-policy n_steps 过短）、超参严重偏离 SB3 默认。

下一步：

- 先用 SB3 推荐配置（PPO `n_steps=2048 batch=64 n_epochs=10`，SAC `learning_starts=10000 buffer_size=1e6`）跑一次。
- 如果 SB3 推荐配置都不行，回到 `env_definition` 或 `rl_eval` 排查——
  通常不是算法本身的锅。

## 输出格式

```text
失败分类：<runtime | training | env_definition | rl_eval | algorithm>（可多选）
严重程度：<low | medium | high>
证据：
- <路径或日志行>
- <metric 值>

根因假设（按可能性）：
1. <一句话>
2. <一句话>

最小修复动作：
- 改文件：<path:line 或 path>
- 改字段：<具体配置项>
- 责任 skill：<experiment-runner | env-iteration | yaml_master>

验证方案：
- 跑：<具体命令或 scenario>
- 预算：<timesteps>
- 期望看到：<reward 范围 / success 出现非零 / NaN 消失>

如果验证仍不通过：
- <下一个排查方向>
```

## 硬规则

- 不自己改代码 / 配置。诊断完交回执行 skill。
- 不在没看到证据时下结论；reward 不动可能是 5 类原因之一，要看具体日志。
- 一次同时给多类时按"最致命的先修"排序：`runtime` → `env_definition` → `rl_eval` → `training` → `algorithm`。
- 不让用户跑 100k+ timesteps 才能验证假设；尽量给 5-10 分钟的最小验证方案。
