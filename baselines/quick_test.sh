#!/bin/bash
# 快速测试脚本 - 验证PPO在5个test场景上的表现
# 每个场景训练20万步（约20-30分钟每个）

set -e

echo "======================================================================"
echo "快速PPO验证测试"
echo "======================================================================"
echo "将训练5个test场景，每个200k步"
echo "预计总时间: 1.5-2.5小时（取决于CPU性能）"
echo "======================================================================"
echo ""

# 训练参数
TOTAL_TIMESTEPS=200000
N_ENVS=4
ALGO=ppo
SEED=42

# 训练所有test场景
python baselines/train_v2.py \
    --scenario-group tests \
    --algo $ALGO \
    --total_timesteps $TOTAL_TIMESTEPS \
    --n_envs $N_ENVS \
    --seed $SEED \
    --continue-on-error

echo ""
echo "======================================================================"
echo "训练完成！现在开始评估..."
echo "======================================================================"
echo ""

# 查找最新的训练结果并评估
for result_dir in results/path_following_tests_*ppo*; do
    if [ -d "$result_dir" ] && [ -f "$result_dir/best_model.zip" ]; then
        echo "评估: $result_dir"
        python baselines/evaluate_scenarios.py \
            --model-dir "$result_dir" \
            --scenario-group tests \
            --n-episodes 10 \
            --save-results "$result_dir/evaluation.yaml"
        echo ""
    fi
done

echo "======================================================================"
echo "✅ 所有测试完成！"
echo "======================================================================"
echo ""
echo "查看训练曲线:"
echo "  tensorboard --logdir results/"
echo ""
echo "查看评估结果:"
echo "  cat results/*/evaluation.yaml"
echo ""

