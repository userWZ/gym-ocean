---
title: WaypointNav 配置盘点与多航点主线训练计划
version: 1.2.0
created: 2026-07-05
updated: 2026-07-07
author: Wang Zihao
status: draft
---

# WaypointNav 配置盘点与多航点主线训练计划

## 目标

本轮 campaign 的目标不是再做本地短线 smoke，而是先盘点
`gym_ocean/config/waypoint_nav/` 下所有可加载 scenario，再只把
`n_waypoints >= 3` 的 3/4 waypoint 配置作为远程主线训练目标，尽量产出可用 SAC baseline。
注意 `WaypointNavEnv`
把 `waypoints[0]` 作为出生点，`n_waypoints=2` 实际只有 1 个目标腿段；这类配置只作为
配置链路、基础可训练性和单轴鲁棒性诊断，不作为“有效 waypoint_nav 模型”的主要证据。
高难度任务如果无法训练出有效策略，只在有评估证据后新增 reward preset，不反推
success 阈值，不改 evaluator 包装。

当前配置矩阵包含 29 个可加载 scenario：1 个 default、16 个 trainability preset、
12 个 robustness / curriculum preset。新增项主要来自 hard FLS reward 迭代
(`hard_reward_reliability_v2` 到 `v9`)和 4-waypoint FLS bridge curriculum
(`chain_long_fls_bridge` 到 `v4`)。

| 分支 | Scenario 数 | 说明 |
| --- | ---: | --- |
| default | 1 | 保守默认配置；`n_waypoints=2` 即起点 + 1 个目标腿段 |
| trainability | 16 | easy/medium/hard、4 个 medium reward ablation 与 hard reward stability/reliability v1-v9 |
| robustness | 12 | 海流、地形、长链、FLS bridge curriculum、精度、障碍物、FLS 噪声 |

## Skills 调度

| 阶段 | 使用 skill | 作用 |
| --- | --- | --- |
| 配置与预训练检查 | `training-setup` | 确认 scenario 来自配置系统，算法 YAML 来自 `algorithms/baseline/drl/configs/`，VecNormalize 契约可追溯 |
| 环境验证 | `env-validation` | 每个 scenario 训练前做配置加载、空间/API、random rollout 20 episodes |
| 远程执行 | `experiment-execution` | 本地只编排，训练趋势、pilot、confirmation 全部走远程 GPU |
| 监控 | `training-monitor` | 只读监控 reward、loss、success、NaN/OOM/stale、VecNormalize/eval 一致性 |
| 证据与评估 | `experiment-evidence` | pilot winner 升级 3 seeds，生成 evaluation evidence、visual evidence、seeds summary |
| 奖励迭代 | `auv-reward-shaping` | 失败后只新增 reward preset 或调 reward weights/configs，不改 success/evaluator |
| 产物布局 | `artifact-layout` | run context、metrics、evaluation、visual evidence、claim 升级入口保持统一 |

## 配置事实

配置由 `gym_ocean.config.list_configs()` 发现，训练入口使用 `--scenario` 选择。
`matrix.yaml` 和 `matrix.md` 只作为矩阵说明，不是训练 scenario。

| Scenario | 航点数 | 阈值 | max_steps | FLS | 观测组件 | 训练分支 |
| --- | ---: | ---: | ---: | --- | --- | --- |
| `waypoint_nav/default` | 2 | 10m | 2000 | 否 | vehicle,current,energy | no-FLS |
| `waypoint_nav/trainability/easy` | 2 | 10m | 2000 | 否 | vehicle,current,energy | no-FLS |
| `waypoint_nav/trainability/medium` | 3 | 8m | 3000 | 否 | vehicle,current,energy | no-FLS |
| `waypoint_nav/trainability/medium_reward_terminal_v1` | 3 | 8m | 3000 | 否 | vehicle,current,energy | no-FLS |
| `waypoint_nav/trainability/medium_reward_dense_v1` | 3 | 8m | 3000 | 否 | vehicle,current,energy | no-FLS |
| `waypoint_nav/trainability/medium_reward_fast_v1` | 3 | 8m | 3000 | 否 | vehicle,current,energy | no-FLS |
| `waypoint_nav/trainability/medium_reward_success_aligned_v2` | 3 | 8m | 3000 | 否 | vehicle,current,energy | no-FLS |
| `waypoint_nav/trainability/hard` | 4 | 7m | 4000 | 是 | vehicle,current,fls,energy | FLS |
| `waypoint_nav/trainability/hard_reward_stability_v1` | 4 | 7m | 4000 | 是 | vehicle,current,fls,energy | FLS reward iteration |
| `waypoint_nav/trainability/hard_reward_reliability_v2` | 4 | 7m | 4000 | 是 | vehicle,current,fls,energy | FLS reward iteration |
| `waypoint_nav/trainability/hard_reward_reliability_v3` | 4 | 7m | 4000 | 是 | vehicle,current,fls,energy | FLS reward iteration |
| `waypoint_nav/trainability/hard_reward_reliability_v4` | 4 | 7m | 4000 | 是 | vehicle,current,fls,energy | FLS reward iteration |
| `waypoint_nav/trainability/hard_reward_reliability_v5` | 4 | 7m | 4000 | 是 | vehicle,current,fls,energy | FLS reward iteration |
| `waypoint_nav/trainability/hard_reward_reliability_v6` | 4 | 7m | 4000 | 是 | vehicle,current,fls,energy | FLS reward iteration |
| `waypoint_nav/trainability/hard_reward_reliability_v7` | 4 | 7m | 4000 | 是 | vehicle,current,fls,energy | FLS reward iteration |
| `waypoint_nav/trainability/hard_reward_reliability_v8` | 4 | 7m | 4000 | 是 | vehicle,current,fls,energy | FLS reward iteration |
| `waypoint_nav/trainability/hard_reward_reliability_v9` | 4 | 7m | 4000 | 是 | vehicle,current,fls,energy | FLS reward iteration |
| `waypoint_nav/robustness/current_moderate` | 2 | 10m | 2000 | 否 | vehicle,current,energy | no-FLS |
| `waypoint_nav/robustness/current_rough` | 2 | 10m | 2200 | 否 | vehicle,current,energy | no-FLS |
| `waypoint_nav/robustness/terrain_slope` | 2 | 10m | 2200 | 否 | vehicle,current,energy | no-FLS |
| `waypoint_nav/robustness/precision_tight` | 2 | 6m | 2200 | 否 | vehicle,current,energy | no-FLS |
| `waypoint_nav/robustness/chain_long` | 4 | 8m | 3600 | 否 | vehicle,current,energy | no-FLS |
| `waypoint_nav/robustness/chain_long_fls_bridge` | 4 | 8m | 3600 | 是 | vehicle,current,fls,energy | FLS bridge curriculum |
| `waypoint_nav/robustness/chain_long_fls_bridge_v2` | 4 | 8m | 3600 | 是 | vehicle,current,fls,energy | FLS bridge reward curriculum |
| `waypoint_nav/robustness/chain_long_fls_bridge_v3` | 4 | 8m | 3600 | 是 | vehicle,current,fls,energy | FLS bridge reward curriculum |
| `waypoint_nav/robustness/chain_long_fls_bridge_v4` | 4 | 8m | 3600 | 是 | vehicle,current,fls,energy | FLS bridge reward curriculum |
| `waypoint_nav/robustness/obstacle_sparse_static` | 2 | 10m | 2400 | 是 | vehicle,current,fls,energy | FLS |
| `waypoint_nav/robustness/sensor_fls_noisy` | 2 | 10m | 2600 | 是 | vehicle,current,fls,energy | FLS |
| `waypoint_nav/robustness/obstacle_dynamic` | 2 | 10m | 2600 | 是 | vehicle,current,fls,energy | FLS |

关键判断：

- `n_waypoints=2` 配置在实现语义上是起点 + 1 个目标腿段，只适合作为基础可训练性和单轴鲁棒性，不足以证明主任务能力；即便成功率很高，也只记为 diagnostic pass。
- 2026-07-05 复核后，后续自动/人工调度不再启动新的 `n_waypoints=2` 训练；已占用主线资源的
  `precision_tight`、`sensor_fls_noisy`、`obstacle_dynamic` 诊断 run 已停止，把 GPU 槽位让给
  `medium_fast` 与 `chain_long` 的多 seed 确认。这类配置只在定位配置加载、渲染、终止条件、
  传感器或单轴环境 bug 时临时启用。
- 主训练目标是 `n_waypoints >= 3` 的配置：`medium`、4 个 medium reward ablation、`chain_long`、
  `chain_long_fls_bridge*`、`hard`、`hard_reward_stability_v1` 和 `hard_reward_reliability_v2` 到 `v9`。
- `medium_reward_dense_v1` 不是两航点，它是三航点 `three_medium_legs`，此前 3 seed SAC confirmation 可作为 no-FLS 分支的强参考。
- 预训练只能在相同观测结构内迁移。no-FLS 模型不能直接 warm-start FLS 任务。
- FLS 分支应先训练 `obstacle_sparse_static`，再迁移到 `sensor_fls_noisy`、`obstacle_dynamic` 和 `hard`。

## 阶段 0：Preflight 与环境验证

执行条件：

1. 工作区提交或明确允许远程只使用当前 committed HEAD。
2. 本地能列出当前 29 个 `waypoint_nav/*` scenario。
3. 每个 scenario 跑一次 random rollout 20 episodes，记录 `env_validation_id`。
4. 训练前确认目标 host 上若要使用预训练模型，该模型文件和对应 VecNormalize 统计都存在。

最小命令模板：

```bash
conda run -n auv python algorithms/baseline/validate_env.py \
  --config waypoint_nav/trainability/medium_reward_dense_v1 \
  --episodes 20 \
  --verbose
```

本地 pipeline smoke 只用于检查入口、wrapper、保存和 NaN/崩溃，不用于判断是否学会。

## 阶段 1：单 seed pilot

统一使用 SAC，配置为 `algorithms/baseline/drl/configs/sac.yaml`，seed 使用 11，远程执行。
计划队列见：

`documents/experiments/2026-07-05_waypoint_nav_all_config_training_queue.tsv`

当前短线活跃队列和远程恢复顺序见：

`documents/experiments/2026-07-06_waypoint_nav_active_queue.md`

预算规则（`n_waypoints=2` 行只保留为历史/诊断预算，不再自动调度为主线训练）：

| 类型 | 初始预算 | 说明 |
| --- | ---: | --- |
| one_target_leg 无障碍 | 250k | default/easy/current/terrain，只作 diagnostic/单轴 sanity |
| precision_tight/current_rough | 350k | 单轴更难，但仍是 `n_waypoints=2` 的 one-target-leg no-FLS |
| medium 三航点与 reward ablation | 300k | 对齐此前 `medium_reward_dense_v1` 成功预算 |
| chain_long 四航点 no-FLS | 600k | 可从 no-FLS medium_dense 预训练模型 warm-start |
| FLS sparse static | 500k | FLS 分支基础模型，从零训练 |
| FLS noisy/dynamic | 600k | 优先从 FLS sparse static warm-start |
| hard 综合任务 | 800k | 优先从 FLS sparse static 或 FLS dynamic warm-start |
| hard reward iteration | 400k pilot | 只在原始 hard 或上一版 hard reward confirmation 失败后从 hard/FLS 相关模型 warm-start，先验证奖励方向 |

远程训练模板：

```bash
python3 scripts/remote_gpu/remote_experiment.py submit ouc-server \
  --name wpn_medium_dense_sac_s11 \
  --sync \
  --gpus 0 \
  -- \
  python algorithms/baseline/drl/train.py \
    --scenario waypoint_nav/trainability/medium_reward_dense_v1 \
    --algo sac \
    --timesteps 300000 \
    --n-envs 1 \
    --seed 11 \
    --config algorithms/baseline/drl/configs/sac.yaml \
    --env-validation-id <env_validation_id>
```

no-FLS warm-start 示例：

```bash
python3 scripts/remote_gpu/remote_experiment.py submit ouc-server \
  --name wpn_chain_long_sac_s11 \
  --sync \
  --gpus 2 \
  -- \
  python algorithms/baseline/drl/train.py \
    --scenario waypoint_nav/robustness/chain_long \
    --algo sac \
    --timesteps 600000 \
    --n-envs 1 \
    --seed 11 \
    --config algorithms/baseline/drl/configs/sac.yaml \
    --pretrained algorithms/baseline/output/waypoint_nav/trainability/medium_reward_dense_v1_sac_20260704_024910/best_model.zip \
    --pretrained-lr 0.0001 \
    --env-validation-id <env_validation_id>
```

FLS warm-start 只在 `obstacle_sparse_static` 训练完成并通过评估后启用。依赖模型路径必须替换成该 run 的实际
`best_model.zip`，同时确认 `vec_normalize.pkl` 与 `best_model.zip` 时点一致。

## 阶段 2：评估与可视化

每个 pilot 训练完成后立即评估 20 episodes：

```bash
python algorithms/baseline/drl/evaluate.py \
  --model <output_dir>/best_model.zip \
  --scenario <scenario> \
  --n-episodes 20 \
  --save-plots \
  --run-dir <result_dir> \
  --media-dir <result_dir>/evaluations/media
```

可用模型的 pilot gate：

| Gate | 通过标准 |
| --- | --- |
| success | 20 episodes success_rate >= 0.8 |
| consistency | success 来源明确，不能出现 reward 很高但 success 为 0 的系统性错配 |
| VecNormalize | evaluate 加载与 best_model 对应的 `vec_normalize.pkl` |
| failure modes | collision、attitude、max_steps 中任一单项失败不应主导超过 20% episodes |
| visual evidence | 至少保留代表性成功、失败、最长 episode、最快成功的轨迹图或渲染示例 |

可视化不新增独立 skill，归入 `experiment-evidence` 的 evaluation evidence 部分，具体实现对齐
`gym_ocean/visualization/` 和 `evaluate.py --save-plots`。

## 阶段 3：3 seeds confirmation

pilot 通过后升级 3 seeds confirmation：

- 已完成 seed 11 的 run 不重跑。
- 追加 seed 12、13。
- 汇总 `seeds_summary.json`，记录 mean±std，不报 best seed。
- 只有 confirmation 通过后才允许把结果写进正式比较表。

confirmation gate：

| Gate | 通过标准 |
| --- | --- |
| seed 数 | n >= 3 |
| 平均成功率 | mean success_rate >= 0.8 |
| 稳定性 | std 可解释，不能只靠单 seed |
| 产物 | 每个 seed 有 RUN_CONTEXT、metrics、evaluation evidence、VecNormalize gate |

## 阶段 4：失败后的奖励迭代

只有在 pilot 或 confirmation 已经给出明确失败证据后才改 reward。

| 失败模式 | 优先动作 | 允许新增 preset |
| --- | --- | --- |
| reward 上升但 success 低 | 压低长 episode shaping 收益，提高完成奖励和未完成代价 | `*_reward_success_aligned_v1` |
| 一直 timeout，接近目标但不穿越 | 强化 waypoint crossing bonus 与末段 proximity，检查速度门控 | `*_reward_terminal_v1` |
| FLS 任务 collision 高 | 提高 clearance 梯度和 collision 权重，保留 success/termination | `*_reward_clearance_v1` |
| hard 任务完全无学习信号 | 先走课程迁移，FLS sparse static -> FLS noisy/dynamic -> hard | 暂不改 success |
| attitude failure 高 | 优先查控制稳定性和动作范围，再调 stability/smoothness | `*_reward_stability_v1` |

reward 改动纪律：

- 新建 preset，不覆盖旧 scenario。
- 只改 `reward_weights` 或 `reward_configs`，除非证据显示任务定义本身有 bug。
- 不放宽 success 阈值来制造成功。
- 改完先跑 `env-validation`，再远程 pilot。

## 远程资源安排

| Host | 用途 |
| --- | --- |
| `ouc-server` | 主批量队列，适合 no-FLS 和 FLS 分支多配置并行 |
| `5090` | hard、chain_long、动态障碍物的长训练或复跑 |
| `2080ti` | 仅用于 sanity，不用于学习趋势判断 |

当前注意事项：

- 当前 main 已推送到 `fa09514`，包含 FLS bridge v3 和最新调度判断。
- `ouc-server` 是当前 4-waypoint/FLS bridge 主训练节点；如果 SSH 仍返回
  `Connection closed by 111.228.32.202 port 6000` 或 banner timeout，只能判定为 monitor-chain
  `INSPECT/BLOCKED`，不能把训练判成失败。
- `5090` 当前也关闭 SSH；恢复前不承接 hard 或 bridge 长训练。
- `2080ti` 可检查环境但只适合 sanity，且远程 worktree 可能落后；不要把当前 FLS bridge 主线迁到 2080ti。
- 预训练模型属于大产物，不随 Git 同步。跨 host 使用前必须确认模型和 VecNormalize 统计已经存在。
- 如果远程训练依赖上一阶段产物，下一阶段命令中的 `--pretrained` 必须使用远程 host 上的真实路径。

## 2026-07-06 恢复后调度顺序

本节覆盖当前 FLS bridge / hard-FLS 主线的下一轮动作。恢复远程后先补证据，再做决策，不抢跑新实验。

| 优先级 | 动作 | 触发条件 | 目标 / 禁区 |
| ---: | --- | --- | --- |
| 1 | 读取 `v1_350k_cpu_eval20` 最终文件 | OUC SSH 恢复后，先读 `evaluation.json`、`episodes.tsv`、`metrics/results_summary.json` | 只补完整记录。已知 18/20 时为 5 成功，最高只能 7/20，不能超过 270k/280k 的 11/20，因此不触发 confirmation / hard-FLS fine-tune。 |
| 2 | 继续监控 v3_flsbase 到至少 100k | `go_20260706_165228_ouc-server_wpn_chain_long_fls_bridge_v3_flsbase_s11_sac` 仍正常运行 | v3 40k 前 reward 从 `-2108` 改善到 `-882`，但 episode 仍长且高方差。100k 前不下结论。 |
| 3 | v3 小诊断评估 | v3 到 100k 后仍持续改善，并且没有明显 attitude early-stop 主导 | 先做 eval5 或 eval10 诊断，确认短 episode 不是姿态早停，再决定 eval20。 |
| 4 | v4 reward-only bridge pilot | `chain_long_fls_bridge` seed11/12/13 confirmation failed，success_rate = 0.80 / 0.55 / 0.45，failure split 为 20 个 max_steps + 4 个 attitude | `chain_long_fls_bridge_v4` 已新增；只改 reward_weights / reward_configs，不改 success/termination/evaluator。先跑 seed11 600k，eval20 >= 14/20 后才追加 seed12/13 confirmation。 |
| 5 | hard-FLS fine-tune | FLS bridge 先通过 seed11 pilot，再通过 seed12/13 confirmation，且 failure split 不被 max_steps/attitude 主导 | 从 bridge best model 和匹配 VecNormalize stats warm-start hard reward candidate；否则禁止 fine-tune。 |
| 6 | 多 seed confirmation | 任一 pilot eval20 达到 gate | 追加 seed 12/13，汇总 mean±std，不报 best seed。 |

当前已知候选判断：

- `v1 chain_long_fls_bridge`: 有部分完成能力，270k/280k snapshot eval20 为 `11/20`，但仍低于 gate；350k snapshot 已确定不会更好。
- `v2 chain_long_fls_bridge_v2`: reward-only 完成/时间对齐候选，早期长期满长，需等远程恢复后读后续 100k/150k 行为。
- `v2_flsbase`: 70k eval5 为 `0/5`，3 个 attitude_exceeded，短 episode 不是好信号。
- `v3_flsbase`: stability-first 候选，40k 前持续改善但仍未产生成功证据；继续观察到至少 100k。

## 完成定义

本轮 campaign 完成时，每个 scenario 至少进入以下状态之一；其中 2 waypoint 的
`usable_model` 只能表示 diagnostic usable，不能作为主任务完成证据：

1. `usable_model`: pilot 或 confirmation 成功，保存 best model、evaluation evidence 和 visual evidence。
2. `needs_confirmation`: pilot 成功，等待 seed 12/13。
3. `needs_reward_iteration`: 有明确失败证据，并已提出下一版 reward preset。
4. `blocked_by_pipeline`: 训练入口、评估、VecNormalize 或远程执行本身有 bug，需要先修工具。
