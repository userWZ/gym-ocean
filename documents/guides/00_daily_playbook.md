---
title: 日常训练操作卡（只看这个就够）
version: 1.1.0
created: 2026-07-02
updated: 2026-07-04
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
        ├─ 只改了 reward 数值 ──────────────▶ 直接跳到 ④
        │
③ (可选) 管线 smoke    仅当改了观测/动作空间 / wrapper / config / train.py 时：
        │             train.py --scenario <场景> --algo ppo --timesteps 1000 --n-envs 1
        │             只确认能起跑 + 保存产物，不判断是否学会
        ▼
④ 远程 pilot / 3 seed  remote_experiment.py submit <机器> --sync -- python ... train.py ...
        │
⑤ 看曲线 + 评估聚合    tensorboard --logdir algorithms/baseline/output
                      evaluate.py --model .../best_model.zip ...
                      aggregate_seeds.py --glob '<run>_seed*' --label <name>
        │
   看 seeds_summary.json 的 mean±std → 有效就是 baseline；想比别的算法换 worktree 重跑 ④⑤
```

> **本地 smoke 只是可选的管线排错**：`validate_env.py` 已经验证环境本身；本地 smoke 额外验证的是
> 训练管线接线（VecEnv / VecNormalize / 保存 / 日志）。**只改 reward 数值时它没用，跳过**；
> 只有改了观测/动作空间、wrapper、算法 config 或 train.py 时才值得跑一次，避免白烧远程 GPU。

## 5 条命令（复制改场景名即可）

以 `path_following` + PPO 为例，`conda activate auv` 后：

> 场景名要带层级：`<任务>/default`（如 `path_following/default`）或 `<任务>/trainability/easy`；
> 别用裸 `path_following`，会解析失败。查完整配置请用 `validate_env.py --list-configs`；
> `train.py --list-scenarios` 只列预定义场景组。

```bash
# ② 改完环境先验证（random rollout，看有没有 NaN / 崩）
python algorithms/baseline/validate_env.py --config path_following/default --episodes 20 --verbose

# ③ (可选) 管线 smoke：仅当改了观测/动作空间/wrapper/config/train.py 时才跑；只改 reward 数值可跳过
python algorithms/baseline/drl/train.py --scenario path_following/default --algo ppo --timesteps 1000 --n-envs 1

# ④ 环境 OK 后，远程 pilot 或正式跑（学习趋势只看远程训练）
python3 scripts/remote_gpu/remote_experiment.py submit 5090 --name ppo_path_s1 --sync -- \
  python algorithms/baseline/drl/train.py --scenario path_following/default --algo ppo --seed 1
#   换 --seed 2 / --seed 3 各提交一次

tensorboard --logdir algorithms/baseline/output

# ⑤ 评估 + 多 seed 聚合（看 mean±std，别看单个 best seed）
python algorithms/baseline/drl/evaluate.py --model algorithms/baseline/output/ppo_path_s1/best_model.zip \
  --scenario path_following/default --n-episodes 20 --run-dir algorithms/baseline/result/ppo_path_s1
python algorithms/baseline/drl/aggregate_seeds.py \
  --glob 'algorithms/baseline/result/ppo_path_s*' --label ppo_path_following
```

## 三个目标怎么对应

| 你想做的 | 就是走 | 关键看 |
| --- | --- | --- |
| 训出有效 baseline | ①→⑤ 走一遍 | `seeds_summary.json` 的 success_rate mean±std |
| reward shaping | ①② 验证 →(改 reward 直接)④⑤ 看学习信号 | 远程 TensorBoard 里 reward **分项**曲线，看哪项主导 |
| 比不同算法 | 每个算法换 worktree / 改 `--algo`，各跑 ④⑤ | 各自 `seeds_summary.json`，比 mean±std |

## 产物去哪了（你只需知道两个）

- 模型 / checkpoint / tensorboard → `algorithms/baseline/output/<run>/`
- 每次 run 摘要 + 评估 + 聚合 → `algorithms/baseline/result/<run>/`（`RUN_NOTE.md` + `metrics.json` + `seeds_summary.json`）

其余 `RUN_CONTEXT.json`、`config/` 快照、`reports/` 等都是工具**自动生成**的，你不用手写、不用管。

## 你不用管的东西（这是 AI 的活）

- `.agents/skills/`：AI 做事时的检查清单，你不用打开。
- tier / 治理元数据：这是 AI 内部路由信息，你不用管。
- audit / registry / claim：只在写论文或对外报数字时启用；日常永远用不到。
- formal：远程 3-seed 或算法比较时由 AI 和工具处理，你只看最终 `seeds_summary.json`。
- 需要更深的规范时，AI 会自己去读 `documents/guides/11_training_skills_standard.md`。

## 只有两条纪律要你记住

1. **改了环境就先 ② 验证**；改了观测/动作空间/wrapper/config/train.py 再补 ③ 管线 smoke，
   只改 reward 数值直接上 ④ 远程看学习信号。
2. **单 seed 不下结论**，永远看 ⑤ 的 3-seed mean±std。
