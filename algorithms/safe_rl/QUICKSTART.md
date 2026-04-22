# Safe RL 快速入门指南

## 当前主线

本分支的 Safe RL 主线是自研 **TDC-LPPO**，并使用 **CACRL** 五阶段课程
训练 AUV 地形跟踪策略。OmniSafe 保留为 PPOLag/PPOPID/CPO/FOCOPS 等外部
标准基线，不作为主实现入口。

## 快速验证

从仓库根目录运行：

```bash
python3 algorithms/safe_rl/test_safe_rl.py
```

该脚本会验证：

- `TerrainFollowingEnv + SafeRLWrapper` 能返回地形安全 cost。
- `TDC-LPPO` 能完成短训练。
- `CACRLManager` 使用新的五阶段地形安全课程。

## 单阶段训练

```bash
python3 algorithms/safe_rl/train.py \
    --scenario terrain_following/safe_rl/stage4_complex \
    --cost-limit 50 \
    --total-timesteps 800000 \
    --n-envs 8 \
    --seed 42
```

五个 Safe RL 阶段：

```text
terrain_following/safe_rl/stage1_basic    cost_limit=80
terrain_following/safe_rl/stage2_slope    cost_limit=70
terrain_following/safe_rl/stage3_rocky    cost_limit=60
terrain_following/safe_rl/stage4_complex  cost_limit=50
terrain_following/safe_rl/stage5_full     cost_limit=45
```

## CACRL 课程训练

```bash
python3 algorithms/safe_rl/train.py \
    --curriculum cacrl \
    --total-timesteps 3100000 \
    --n-envs 8 \
    --seed 42
```

CACRL 每阶段至少评估 20 个 episode，只有成功率和 CSR 同时达标才进入下一阶段。

## PPO Actor Warm-Start

```bash
python3 algorithms/safe_rl/train.py \
    --scenario terrain_following/safe_rl/stage4_complex \
    --pretrained algorithms/baseline/output/best_model.zip \
    --total-timesteps 800000
```

若普通 PPO 模型结构不匹配，TDC-LPPO 会记录 warm-start 跳过并从头训练。

## 评估

```bash
python3 algorithms/safe_rl/evaluate.py \
    --model algorithms/safe_rl/output/<run>/final_model.zip \
    --scenario terrain_following/safe_rl/stage5_full \
    --episodes 20 \
    --seeds 42,123,456,789,1000 \
    --output algorithms/safe_rl/result/stage5_eval.json
```

主要指标包括成功率、平均奖励、cross-track error、clearance error、minimum
clearance、episode cost、CSR、hard violation rate、seafloor collision rate、
attitude violation rate 和 energy consumption。

## OmniSafe 外部基线

```bash
python3 algorithms/safe_rl/train_omnisafe.py \
    --algo PPOLag \
    --scenario terrain_following/safe_rl/stage4_complex \
    --cost-limit 50 \
    --total-steps 800000

python3 algorithms/safe_rl/train_omnisafe.py \
    --algo CPO \
    --scenario terrain_following/safe_rl/stage5_full \
    --cost-limit 45 \
    --total-steps 1000000
```

## 批量脚本

```bash
bash algorithms/safe_rl/run_experiments.sh verify
bash algorithms/safe_rl/run_experiments.sh stage1
bash algorithms/safe_rl/run_experiments.sh cacrl
bash algorithms/safe_rl/run_experiments.sh eval
```

训练产物位于 `algorithms/safe_rl/output/`，评估结果位于
`algorithms/safe_rl/result/`。
