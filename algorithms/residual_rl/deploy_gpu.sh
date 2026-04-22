#!/bin/bash
# =============================================================================
# Residual RL Paper Experiments — GPU Server Deployment
# =============================================================================
# 
# Prerequisites on GPU server (2080Ti):
#   1. Python 3.8+ with pip
#   2. CUDA toolkit (NVIDIA driver compatible with 2080Ti)
#   3. Git
#
# Usage:
#   # Step 1: Copy this project to the GPU server
#   rsync -avz --exclude='.venv' --exclude='algorithms/residual_rl/result/' \
#     --exclude='algorithms/residual_rl/output/' --exclude='__pycache__' \
#     /path/to/gym_ocean/ user@gpu-server:/path/to/gym_ocean/
#
#   # Step 2: On the GPU server, run this script
#   cd /path/to/gym_ocean
#   bash algorithms/residual_rl/deploy_gpu.sh
#
# Estimated time on 2080Ti: depends on seeds and selected tasks
# =============================================================================

set -e

echo "============================================"
echo "  Residual RL Paper — GPU Setup & Run"
echo "============================================"

# Step 1: Create virtual environment (if needed)
if [ ! -d ".venv" ]; then
    echo "[1/4] Creating virtual environment..."
    python3 -m venv .venv
fi
source .venv/bin/activate

# Step 2: Install dependencies
echo "[2/4] Installing dependencies..."
pip install -e ".[training]" --quiet
pip install torch --quiet  # GPU-enabled torch
pip install scipy --quiet  # For trajectory interpolation

# Step 3: Verify GPU
echo "[3/4] Verifying GPU..."
python3 -c "
import torch
print(f'PyTorch: {torch.__version__}')
print(f'CUDA available: {torch.cuda.is_available()}')
if torch.cuda.is_available():
    print(f'GPU: {torch.cuda.get_device_name(0)}')
    print(f'Memory: {torch.cuda.get_device_properties(0).total_mem / 1e9:.1f} GB')
else:
    print('WARNING: No GPU detected! Training will be slow.')
"

# Step 4: Quick validation
echo "[4/4] Running quick validation..."
python3 algorithms/residual_rl/validate_envs.py 2>&1 | tail -5

echo ""
echo "============================================"
echo "  Setup complete! Starting experiments..."
echo "============================================"

# Run all experiments with nohup for overnight training
mkdir -p algorithms/residual_rl/result
nohup python3 algorithms/residual_rl/run_paper_experiments.py \
    --all \
    --seeds 42 43 44 \
    > algorithms/residual_rl/result/gpu_experiment_log.txt 2>&1 &

EXPERIMENT_PID=$!
echo ""
echo "Experiments started in background (PID: $EXPERIMENT_PID)"
echo "Monitor progress with:"
echo "  tail -f algorithms/residual_rl/result/gpu_experiment_log.txt"
echo "  grep 'Result:' algorithms/residual_rl/result/gpu_experiment_log.txt"
echo ""
echo "When done, run analysis:"
echo "  python3 algorithms/residual_rl/analyze_results.py"
echo "  python3 algorithms/residual_rl/analyze_gating.py"
