# Safe RL for AUV Terrain Following

本目录包含 AUV 地形跟踪的 Safe RL 主线实现。当前论文方法以自研
**TDC-LPPO**（Terrain-Dynamic-Constrained Lagrangian PPO）为主，
配合 **CACRL**（地形难度 x 约束严格度双维课程）；OmniSafe 仅作为外部
标准基线对照。

## 目录结构

```text
safe_rl/
├── train.py                    # TDC-LPPO / TDC-LPPO-C 训练入口
├── evaluate.py                 # Safe RL 评估入口
├── train_omnisafe.py           # OmniSafe 外部基线入口
├── algorithms/
│   ├── tdc_lppo.py             # 自研 TDC-LPPO
│   ├── lagrangian_ppo.py       # 历史 Lagrangian PPO
│   └── callbacks.py
├── curriculum/
│   └── cacrl_manager.py        # CACRL 阶段管理与进阶判定
└── configs/
    ├── lagrangian_ppo.yaml     # TDC-LPPO/PID Lagrangian 超参数
    └── cacrl_stages.yaml       # 五阶段地形安全课程
```

训练产物默认写入 `algorithms/safe_rl/output/`，评估与分析结果默认写入
`algorithms/safe_rl/result/`。

## 主方法

### TDC-LPPO

TDC-LPPO 使用 CMDP 形式建模地形安全约束：

```text
A_safe = A_reward - lambda * A_cost
```

网络包含共享 MLP、连续高斯 actor、reward critic 和 cost critic。拉格朗日乘子
使用 episode-level cost 与 cost_limit 比较，并默认启用 PID Lagrangian：

```text
lambda <- clip(lambda + PID(C_episode - cost_limit), 0, lambda_max)
```

默认 PID 参数在 `configs/lagrangian_ppo.yaml` 中维护。

### 地形安全 cost

地形跟踪任务默认使用地形安全 evaluator，不再依赖独立悬浮障碍物。核心动态安全距离为：

```text
safe_clearance = min_clearance
               + gradient_gain * terrain_gradient
               + reaction_time * max(0, clearance_closing_rate)
```

cost 组件包括：

- `terrain_clearance_soft`
- `terrain_clearance_hard`
- `seafloor_collision`
- `velocity`
- `attitude`
- `energy`（可选）

独立障碍物 cost 只在场景中真实包含 obstacles 时启用。

### CACRL

CACRL 使用当前地形课程的五个阶段：

- `terrain_following/safe_rl/stage1_basic`
- `terrain_following/safe_rl/stage2_slope`
- `terrain_following/safe_rl/stage3_rocky`
- `terrain_following/safe_rl/stage4_complex`
- `terrain_following/safe_rl/stage5_full`

每阶段至少评估 20 个 episode，只有 `success_rate >= target_success_rate`
且 `CSR >= target_csr` 时才进入下一阶段；未达标会追加同阶段训练预算。

## 快速开始

从仓库根目录运行：

```bash
# 单阶段 TDC-LPPO
python3 algorithms/safe_rl/train.py \
    --scenario terrain_following/safe_rl/stage4_complex \
    --cost-limit 50 \
    --total-timesteps 800000 \
    --seed 42

# TDC-LPPO-C：CACRL 五阶段课程
python3 algorithms/safe_rl/train.py \
    --curriculum cacrl \
    --total-timesteps 3100000 \
    --seed 42

# 从普通 PPO actor warm-start
python3 algorithms/safe_rl/train.py \
    --scenario terrain_following/safe_rl/stage4_complex \
    --pretrained algorithms/baseline/output/best_model.zip \
    --total-timesteps 800000
```

评估自研 Safe RL 模型：

```bash
python3 algorithms/safe_rl/evaluate.py \
    --model-path algorithms/safe_rl/output/<run>/final_model.zip \
    --scenario terrain_following/safe_rl/stage5_full \
    --episodes 20 \
    --output algorithms/safe_rl/result/eval_stage5.json
```

OmniSafe 作为外部标准对照：

```bash
python3 algorithms/safe_rl/train_omnisafe.py \
    --algo PPOLag \
    --scenario terrain_following/safe_rl/stage4_complex \
    --cost-limit 50 \
    --total-steps 800000
```

## 主要评估指标

- 成功率
- 平均奖励
- cross-track error
- clearance error
- minimum clearance
- episode cost
- CSR
- hard violation rate
- seafloor collision rate
- attitude violation rate
- energy consumption

论文主表建议使用 `5 seeds x 20 eval episodes`，报告 `mean +/- std`。

## 回归测试

```bash
python3 -m pytest tests/unit/envs/test_safe_rl_wrapper.py -q
python3 -m pytest tests/unit/envs/test_rewards.py -k terrain -q
python3 -m pytest tests/unit/envs/test_task_envs_extended.py -k terrain -q
python3 -m pytest tests/unit/config/test_config.py -q
python3 -m pytest tests/unit/algorithms/test_tdc_lppo.py -q
python3 -m pytest tests/integration/ -q
```
