#!/usr/bin/env bash
# ==============================================================================
# Gym-Ocean 环境 Benchmark 验证脚本
#
# 三阶段验证：
#   1. 单元测试 —— 每个环境的基本功能与 Gymnasium 兼容性
#   2. 集成 Benchmark —— check_env / 可复现 / 观测合规 / 奖励质量 / 生命周期 / 数值稳定
#   3. RL 冒烟测试 —— SB3 PPO 短训练，验证可训练性（可选，需 --rl 参数）
#
# 用法：
#   bash scripts/run_env_benchmark.sh          # 阶段 1 + 2
#   bash scripts/run_env_benchmark.sh --rl     # 阶段 1 + 2 + 3
#   bash scripts/run_env_benchmark.sh --all    # 同 --rl
# ==============================================================================

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$PROJECT_ROOT"

RUN_RL=false
for arg in "$@"; do
    case $arg in
        --rl|--all) RUN_RL=true ;;
    esac
done

SEP="$(printf '=%.0s' {1..80})"

echo "$SEP"
echo "  Gym-Ocean 环境 Benchmark 验证"
echo "  $(date '+%Y-%m-%d %H:%M:%S')"
echo "$SEP"
echo ""

# ----------------------------------------------------------------
# 阶段 1：单元测试
# ----------------------------------------------------------------
echo "$SEP"
echo "  阶段 1/3：单元测试（环境功能 + Gymnasium 兼容性）"
echo "$SEP"
pytest tests/unit/envs/ -v --tb=short -q 2>&1 || true
echo ""

# ----------------------------------------------------------------
# 阶段 2：集成 Benchmark
# ----------------------------------------------------------------
echo "$SEP"
echo "  阶段 2/3：集成 Benchmark（check_env / 可复现 / 观测 / 奖励 / 稳定性）"
echo "$SEP"
pytest tests/integration/test_env_benchmark.py -v --tb=short -s -m "not slow" 2>&1 || true
echo ""

# ----------------------------------------------------------------
# 阶段 3：RL 冒烟测试（可选）
# ----------------------------------------------------------------
if [ "$RUN_RL" = true ]; then
    echo "$SEP"
    echo "  阶段 3/3：RL 冒烟测试（SB3 PPO 短训练）"
    echo "$SEP"
    pytest tests/integration/test_rl_smoke.py -v --tb=short -s 2>&1 || true
    echo ""
else
    echo "  [跳过] 阶段 3：RL 冒烟测试（使用 --rl 启用）"
    echo ""
fi

# ----------------------------------------------------------------
# 汇总
# ----------------------------------------------------------------
echo "$SEP"
echo "  验证完成"
echo "$SEP"
echo ""
echo "  快速验证脚本（独立运行）："
echo "    python examples/04_advanced/verify_environments.py"
echo ""
echo "  单独运行各阶段："
echo "    pytest tests/unit/envs/ -v"
echo "    pytest tests/integration/test_env_benchmark.py -v -s"
echo "    pytest tests/integration/test_rl_smoke.py -v -s"
echo ""
