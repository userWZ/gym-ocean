---
title: 日常训练操作卡（只看这个就够）
version: 1.1.0
created: 2026-07-02
updated: 2026-07-02
author: Wang Zihao
status: published
---

# 日常训练操作卡（只看这个就够）

> 你日常只需要这一页。skills / agents / tier / 审计文件都是 **AI 的内部资料**，你不用碰。
> 你手上永远只有下面 5 条命令。

## 一张图看懂运转

```text
① 改 reward           编辑 gym_ocean/envs/<env>/ 或 gym_ocean/config/<task>/
        │
② 验证没崩            validate_env.py --config <场景> --episodes 20
        │
③ 本地入口 smoke       train.py --scenario <场景> --algo ppo --timesteps 1000 --n-envs 1
        │             只看是否崩溃 / NaN / 写产物，不判断是否学会
        │
   工程错误？──是──▶ 回 ①
        │否
④ 远程 pilot / 3 seed  remote_experiment.py submit <机器> --sync -- python ... train.py ...
        │
⑤ 看曲线 + 评估聚合    tensorboard --logdir algorithms/baseline/output
                      evaluate.py --model .../best_model.zip ...
                      aggregate_seeds.py --glob '<run>_seed*' --label <name>
        │
   看 seeds_summary.json 的 mean±std → 有效就是 baseline；想比别的算法换 worktree 重跑 ④⑤
```

## 5 条命令（复制改场景名即可）

以 `path_following` + PPO 为例，`conda activate auv` 后：

> 场景名要带层级：`<任务>/default`（如 `path_following/default`）或 `<任务>/trainability/easy`；
> 别用裸 `path_following`，会解析失败。可用 `train.py --list-scenarios` 查全部。

```bash
# ② 改完环境先验证（random rollout，看有没有 NaN / 崩）
python algorithms/baseline/validate_env.py --config path_following/default --episodes 20 --verbose

# ③ 本地 pipeline smoke（<15 分钟），只检查入口/NaN/日志/保存，不判断可训练性
python algorithms/baseline/drl/train.py --scenario path_following/default --algo ppo --timesteps 1000 --n-envs 1

# ④ 环境 OK 后，远程 pilot 或正式跑（学习趋势只看远程训练）
python3 scripts/remote_gpu/remote_experiment.py submit 5090 --name ppo_path_s1 --sync -- \
  python algorithms/baseline/drl/train.py --scenario path_following/default --algo ppo --seed 1
#   换 --seed 2 / --seed 3 各提交一次

tensorboard --logdir algorithms/baseline/output

# ⑤ 评估 + 多 seed 聚合（看 mean±std，别看单个 best seed）
python algorithms/baseline/drl/evaluate.py --model algorithms/baseline/output/ppo_path_s1/best_model.zip \
  --scenario path_following/default --n-episodes 20 --output-dir algorithms/baseline/result/ppo_path_s1
python algorithms/baseline/drl/aggregate_seeds.py \
  --glob 'algorithms/baseline/result/ppo_path_s*' --label ppo_path_following
```

## 三个目标怎么对应

| 你想做的 | 就是走 | 关键看 |
| --- | --- | --- |
| 训出有效 baseline | ①→⑤ 走一遍 | `seeds_summary.json` 的 success_rate mean±std |
| reward shaping | ①②③ 排除工程错，④⑤ 看学习信号 | 远程 TensorBoard 里 reward **分项**曲线，看哪项主导 |
| 比不同算法 | 每个算法换 worktree / 改 `--algo`，各跑 ④⑤ | 各自 `seeds_summary.json`，比 mean±std |

## 产物去哪了（你只需知道两个）

- 模型 / checkpoint / tensorboard → `algorithms/baseline/output/<run>/`
- 每次 run 摘要 + 评估 + 聚合 → `algorithms/baseline/result/<run>/`（`RUN_NOTE.md` + `metrics.json` + `seeds_summary.json`）

其余 `RUN_CONTEXT.json`、`config/` 快照、`reports/` 等都是工具**自动生成**的，你不用手写、不用管。

## 你不用管的东西（这是 AI 的活）

- `.agent/skills/`、`.agent/agents/`：AI 做事时的检查清单和角色卡，你不用打开。
- tier / 治理元数据 / agent role card：这是 AI 内部路由信息，你不用管。
- audit / registry / claim：只在写论文或对外报数字时启用；日常永远用不到。
- formal：远程 3-seed 或算法比较时由 AI 和工具处理，你只看最终 `seeds_summary.json`。
- 需要更深的规范时，AI 会自己去读 `documents/guides/11_training_skills_standard.md`。

## 只有两条纪律要你记住

1. **改了环境就先 ②③ 排除工程错误**，再喂 ④ 远程训练看学习信号。
2. **单 seed 不下结论**，永远看 ⑤ 的 3-seed mean±std。
