"""远程实验调度脚本的纯本地单元测试。"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest


REPO_ROOT = Path(__file__).resolve().parents[3]
SCRIPT_PATH = REPO_ROOT / "scripts" / "remote_gpu" / "remote_experiment.py"


def load_remote_experiment_module():
    spec = importlib.util.spec_from_file_location("remote_experiment", SCRIPT_PATH)
    assert spec is not None
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def test_inventory_marks_queue_nodes():
    remote_experiment = load_remote_experiment_module()

    assert remote_experiment.HOSTS["5090"].ready_for_queue is True
    assert remote_experiment.HOSTS["ouc-server"].ready_for_queue is True
    assert remote_experiment.HOSTS["2080ti"].ready_for_queue is True


def test_remote_dir_resolves_from_worktree_name():
    remote_experiment = load_remote_experiment_module()
    host = remote_experiment.HOSTS["ouc-server"]

    remote_dir = remote_experiment.remote_dir_for_worktree(
        host,
        Path("/Users/wangzihao/Projects/gym_ocean_safe_rl"),
    )

    assert remote_dir == "/disk1/all_users_sed/yangwj/gym_ocean_safe_rl"


def test_build_remote_script_sets_runtime_environment():
    remote_experiment = load_remote_experiment_module()
    host = remote_experiment.HOSTS["5090"]

    script = remote_experiment.build_remote_script(
        host,
        remote_dir="/home/wzh/gym-ocean",
        run_dir="/home/wzh/gym-ocean/.remote_runs/test",
        command="python algorithms/baseline/drl/train.py --timesteps 10",
        gpus="0",
    )

    assert "export PATH=/home/wzh/anaconda3/envs/auv/bin:\"$PATH\"" in script
    assert 'export PYTHONPATH="$PWD:${PYTHONPATH:-}"' in script
    assert "export CUDA_VISIBLE_DEVICES=0" in script
    assert "bash -c \"$COMMAND\"" in script


def test_sync_defaults_to_git_method():
    remote_experiment = load_remote_experiment_module()

    parser = remote_experiment.build_parser()
    sync_args = parser.parse_args(["sync", "5090"])
    submit_args = parser.parse_args(["submit", "5090", "--sync", "--shell", "true"])

    assert sync_args.command_name == "sync"
    assert submit_args.command_name == "submit"
    assert not hasattr(sync_args, "method")
    assert not hasattr(submit_args, "sync_method")


def test_rsync_sync_entry_points_are_removed():
    remote_experiment = load_remote_experiment_module()
    parser = remote_experiment.build_parser()

    assert not hasattr(remote_experiment, "sync_worktree")
    assert not hasattr(remote_experiment, "RSYNC_EXCLUDES")
    with pytest.raises(SystemExit):
        parser.parse_args(["sync", "5090", "--method", "rsync"])
    with pytest.raises(SystemExit):
        parser.parse_args(["submit", "5090", "--sync", "--sync-method", "rsync"])
