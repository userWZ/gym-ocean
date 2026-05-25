---
name: training-monitor
description: >-
  监控正在运行的 Gym-Ocean DRL 训练：进程 / GPU / 日志增长是否健康，reward / success /
  loss 是否在学，有没有 NaN / plateau / 发散 / reward 高但 success 为 0。输出
  CONTINUE / WAIT / STOP / INSPECT / COMPLETED 五档判断和证据。
---

# Training Monitor

> Shared 约定：`.agents/skills/_shared/conventions.md`

## 目标

回答两个问题：
1. **运行时是否还活着？**（进程、GPU、日志增长、远程 SSH）
2. **训练信号是否值得继续看？**（reward / success / loss / 异常模式）

不写 paper-level audit，不维护 `AUTOMATION_STATE.json`。
只输出一段简明判断和证据，必要时附一两行图或数字。

## 适用场景

- "看看那个远程 5090 上的 SAC 跑得怎么样了"
- "训练曲线突然平了，看看是不是死了"
- "提交了 3 个 seed，全跑完了没有"
- "PPO 跑了 30 分钟，reward 不动，要不要停"

## 检查清单

### 运行时层

- 本地：`ps` / log file mtime / GPU util / 进程是否还在
- 远程：`python3 scripts/remote_gpu/remote_experiment.py status <node>` / `tail <node> <run_id>`
- 日志尾部有没有 `Traceback` / `CUDA out of memory` / `Killed`
- 输出文件（model / eval JSON / TensorBoard event）的 mtime 在涨

### 训练信号层

按训练阶段看：

| 阶段 | 主要看 | 红旗 |
| --- | --- | --- |
| 前 5% timesteps | reward 是否在 baseline 区间，loss 数值合理 | NaN / Inf / loss=0 / reward=0 一直不动 |
| 5%-30% | reward 在涨 / success 开始出现非零 | reward collapse、entropy 雪崩、value loss 爆 |
| 30%-70% | 趋势是否稳，eval reward vs train reward 是否一致 | reward 涨但 eval success=0 一直 0 |
| 70%-100% | 收敛 / plateau / 还在涨 | 突然崩、最后 5% 反向 |

### 常见异常模式

- **reward 高但 success_rate 一直 0**：success 阈值过严，或 reward 设计没逼向 success；通知 `env-iteration`。
- **TD3/DDPG 多 seed 异常一致**：action noise=0 或 seed 没真正生效；查 `experiment-runner` 配置。
- **train/eval 数值差距巨大**：VecNormalize stats、wrapper 顺序、scenario 不一致；查评估脚本。
- **早期 NaN**：reward 量级太大没归一化、observation 含 NaN、learning rate 过大。
- **plateau > 30% 预算**：reward shaping 信号不足、success 不可达、学到了局部最优。

## 输出格式

```text
Decision: CONTINUE | WAIT | STOP | INSPECT | COMPLETED

Runtime:
- 进程/SSH/tmux：<OK / 异常>
- GPU util / mem：<数字>
- log 增长：<最近 N 分钟字节数>

Training:
- mean_reward：<最近 / 趋势>
- success_rate：<最近 / 是否抬头>
- 关键 loss：<actor / critic / value / entropy>
- 异常信号：<NaN / plateau / 发散 / mismatch>

Evidence:
- log: <路径>
- eval JSON: <路径>
- plot: <如果有>

下一步建议：
- <继续等多久 / 现在停 / 让 failure-doctor 接管 / 让 env-iteration 改 reward>
```

## 五档判断

- **CONTINUE**：信号健康，按预定预算继续。
- **WAIT**：信号还不足够判断（如刚起步 5%），下次检查时间。
- **STOP**：浪费预算了——NaN 持续、OOM 循环、进程死、reward 持续 collapse、plateau 超过 30% 预算且没有任何 success 信号。保留产物再停。
- **INSPECT**：需要用户或 `failure-doctor` 介入——reward 涨但 success 0、TD3 异常一致、train/eval 严重不一致。
- **COMPLETED**：达到 timesteps 或全部 seed 跑完，输出文件齐了。建议进入 `experiment-runner` 写 `RUN_NOTE.md` + `metrics.json`，或挑下一轮改进。

## 硬规则

- 不因单点噪声 STOP。STOP 要有持续 2+ 次检查的证据，或单次明确 fatal（NaN 持续 / OOM 循环 / 进程死）。
- 远程 SSH 连续 3 次失败 → INSPECT 通知用户，不要假装训练还在跑。
- 不自己改训练配置 / reward / evaluator。判断完只输出建议，让用户或 `experiment-runner` / `env-iteration` 去执行。
- 不创建 heartbeat / cron / automation。需要长时间监控时由用户自己定时调用本 skill，
  或让 `experiment-runner` 提交完远程任务后给出"预计 N 分钟后检查"的提醒。
