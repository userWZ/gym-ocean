#!/usr/bin/env bash
set -euo pipefail

# Record the exact commands used for this run.

# Example:
# python3 scripts/remote_gpu/remote_experiment.py check <host>
# python3 scripts/remote_gpu/remote_experiment.py sync <host> --dry-run
# python3 scripts/remote_gpu/remote_experiment.py submit <host> \
#   --name <run_id> \
#   --sync \
#   --gpus <gpu_ids> \
#   -- conda run -n auv python algorithms/baseline/drl/train.py \
#     --scenario <scenario> \
#     --config algorithms/<method>/drl/configs/<algo>.yaml \
#     --timesteps <steps> \
#     --n-envs <n_envs> \
#     --seed <seed>
