#!/bin/bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"

cd "${REPO_ROOT}"

# 消融研究进度监视脚本
# 实时显示训练进度

ABLATIONS=("E6a_ablation_no_predictive" "E6b_ablation_no_dual_critic" "E6c_ablation_fixed_clearance" "E6d_ablation_no_gradient")
EXPECTED_STEPS=600000

echo "🔄 Ablation Studies Progress Monitor"
echo "═══════════════════════════════════════════════════════════"
echo "Expected: 600,000 steps per ablation (~6 min each on GPU)"
echo ""

while true; do
    clear
    echo "🔄 Ablation Studies Progress - $(date '+%Y-%m-%d %H:%M:%S')"
    echo "═══════════════════════════════════════════════════════════"
    
    for ablation in "${ABLATIONS[@]}"; do
        log_file="safe_rl/results/${ablation}.log"
        
        echo ""
        echo "📊 ${ablation}:"
        
        if [ ! -f "$log_file" ]; then
            echo "   ⏳ Not started yet"
            continue
        fi
        
        # 检查是否完成
        if grep -q "✓ Training completed!" "$log_file" 2>/dev/null; then
            echo "   ✅ COMPLETED"
            # 显示最终指标
            tail -5 "$log_file" | grep -E "Reward|Collision|CSR|Training completed" || true
        elif grep -q "Training for" "$log_file" 2>/dev/null; then
            # 正在训练，尝试提取步数
            steps=$(grep -oP "(?<=Logging )\d+(?= steps)" "$log_file" | tail -1)
            if [ -z "$steps" ]; then
                steps=$(grep -o " step([0-9]*)" "$log_file" | tail -1 | grep -o "[0-9]*$")
            fi
            
            if [ -n "$steps" ]; then
                progress=$((steps * 100 / EXPECTED_STEPS))
                bar=$(printf '█%.0s' $(seq 1 $progress))
                echo "   ⏳ Training: ${bar}░ ${steps}/${EXPECTED_STEPS} (${progress}%)"
            else
                echo "   ⏳ Training in progress..."
            fi
        elif grep -q "Error\|Traceback" "$log_file" 2>/dev/null; then
            echo "   ❌ ERROR - Check log for details"
            tail -3 "$log_file" | head -1
        else
            echo "   ⏳ Setting up..."
        fi
    done
    
    echo ""
    echo "─────────────────────────────────────────────────────────"
    echo "Press Ctrl+C to exit. Refreshing every 30 seconds..."
    sleep 30
done
