"""Tests for systematic Safe-RL experiment orchestration."""

from argparse import Namespace

import pytest


@pytest.mark.unit
def test_build_experiment_matrix_from_suite():
    from algorithms.safe_rl.systematic_experiments import (
        CONFIG_PATH,
        build_experiment_matrix,
        load_experiment_config,
    )

    config = load_experiment_config(str(CONFIG_PATH))
    manifest, matrix = build_experiment_matrix(
        config,
        Namespace(
            suite='smoke',
            tasks=None,
            algorithms=None,
            seeds=None,
            timesteps=None,
            eval_episodes=None,
            n_envs=None,
        ),
    )

    assert manifest['suite'] == 'smoke'
    assert manifest['tasks'] == ['path_following']
    assert manifest['algorithms'] == ['ca_mt_safe_ppo']
    assert manifest['seeds'] == [7]
    assert len(matrix) == 1
    assert matrix[0]['scenario'] == 'path_following/safe_rl/constrained_navigation'


@pytest.mark.unit
def test_stress_and_ablation_suites_are_declared():
    from algorithms.safe_rl.systematic_experiments import (
        CONFIG_PATH,
        build_experiment_matrix,
        load_experiment_config,
    )

    config = load_experiment_config(str(CONFIG_PATH))
    manifest, stress_matrix = build_experiment_matrix(
        config,
        Namespace(
            suite='stress_v1',
            tasks=None,
            algorithms=None,
            seeds='7',
            timesteps=128,
            eval_episodes=None,
            n_envs=None,
        ),
    )

    scenarios = {row['scenario'] for row in stress_matrix}
    assert manifest['suite'] == 'stress_v1'
    assert len(stress_matrix) == 10
    assert 'path_following/safe_rl/stress_constraints' in scenarios
    assert 'docking/safe_rl/stress_constraints' in scenarios

    _, ablation_matrix = build_experiment_matrix(
        config,
        Namespace(
            suite='ablation_v1',
            tasks='depth_tracking_stress',
            algorithms=None,
            seeds='7',
            timesteps=128,
            eval_episodes=None,
            n_envs=None,
        ),
    )
    assert {row['algorithm'] for row in ablation_matrix} == {
        'ca_mt_safe_ppo',
        'ca_mt_safe_ppo_no_curriculum',
        'ca_mt_safe_ppo_no_pid',
        'ca_mt_safe_ppo_scalar_cost',
    }
    scalar_cfg = next(
        row['algo_config']
        for row in ablation_matrix
        if row['algorithm'] == 'ca_mt_safe_ppo_scalar_cost'
    )
    assert scalar_cfg['constraint_mode'] == 'scalar'

    manifest, remote_matrix = build_experiment_matrix(
        config,
        Namespace(
            suite='ablation_v1_20k_remote',
            tasks='path_following_stress',
            algorithms=None,
            seeds=None,
            timesteps=None,
            eval_episodes=None,
            n_envs=None,
        ),
    )
    assert manifest['timesteps'] == 20000
    assert manifest['seeds'] == [7, 11]
    assert len(remote_matrix) == 8


@pytest.mark.unit
def test_success_probe_and_omnisafe_smoke_suites_are_declared():
    from algorithms.safe_rl.systematic_experiments import (
        CONFIG_PATH,
        build_experiment_matrix,
        load_experiment_config,
    )

    config = load_experiment_config(str(CONFIG_PATH))
    manifest, matrix = build_experiment_matrix(
        config,
        Namespace(
            suite='success_probe_v1',
            tasks=None,
            algorithms=None,
            seeds=None,
            timesteps=None,
            eval_episodes=None,
            n_envs=None,
        ),
    )
    assert manifest['timesteps'] == 50000
    assert manifest['n_envs'] == 4
    assert len(matrix) == 15

    _, omnisafe_matrix = build_experiment_matrix(
        config,
        Namespace(
            suite='omnisafe_smoke_v1',
            tasks=None,
            algorithms=None,
            seeds=None,
            timesteps=None,
            eval_episodes=None,
            n_envs=None,
        ),
    )
    assert len(omnisafe_matrix) == 1
    assert omnisafe_matrix[0]['algorithm'] == 'omnisafe_ppolag'
    assert omnisafe_matrix[0]['scenario'] == 'path_following/safe_rl/stress_constraints'
    assert '--n-eval-episodes 3' in omnisafe_matrix[0]['external_command']


@pytest.mark.unit
def test_external_baseline_matrix_contains_omnisafe_command():
    from algorithms.safe_rl.systematic_experiments import (
        CONFIG_PATH,
        build_experiment_matrix,
        load_experiment_config,
    )

    config = load_experiment_config(str(CONFIG_PATH))
    _, matrix = build_experiment_matrix(
        config,
        Namespace(
            suite='paper_full_with_external_baselines',
            tasks='path_following',
            algorithms='omnisafe_ppolag',
            seeds='7',
            timesteps=128,
            eval_episodes=1,
            n_envs=1,
        ),
    )

    assert len(matrix) == 1
    assert '--algo PPOLag' in matrix[0]['external_command']
    assert '--scenario path_following/safe_rl/constrained_navigation' in matrix[0]['external_command']
    assert '--output-dir algorithms/safe_rl/output/systematic/path_following__omnisafe_ppolag__seed7' in matrix[0]['external_command']


@pytest.mark.unit
def test_suite_metadata_can_mark_formal_runs():
    from algorithms.safe_rl.systematic_experiments import (
        CONFIG_PATH,
        build_experiment_matrix,
        load_experiment_config,
    )

    config = load_experiment_config(str(CONFIG_PATH))
    manifest, _ = build_experiment_matrix(
        config,
        Namespace(
            suite='paper_full',
            tasks='path_following',
            algorithms='ca_mt_safe_ppo',
            seeds='7',
            timesteps=128,
            eval_episodes=1,
            n_envs=1,
        ),
    )

    assert manifest['metadata']['exploratory_only'] is False
    assert manifest['metadata']['env_validation_id'] == (
        'safe_rl_env_validation_20260502_safe_rl_core_stress'
    )


@pytest.mark.unit
def test_formal_env_validation_dependency_is_checked(tmp_path):
    from algorithms.safe_rl.systematic_experiments import check_env_validation_dependency

    with pytest.raises(ValueError):
        check_env_validation_dependency(None, exploratory_only=False, root=tmp_path)

    env_dir = tmp_path / 'env_ok'
    env_dir.mkdir()
    (env_dir / 'index.json').write_text('{"verdict": "validated"}')

    result = check_env_validation_dependency('env_ok', exploratory_only=False, root=tmp_path)

    assert result['exists'] is True
    assert result['verdict'] == 'validated'


@pytest.mark.unit
def test_flatten_summary_serializes_nested_fields():
    from algorithms.safe_rl.systematic_experiments import flatten_summary

    row = flatten_summary({
        'task': 'hover',
        'scenario': 'hover/safe_rl/hover_with_constraints',
        'seed': 7,
        'algorithm': 'ca_mt_safe_ppo',
        'success_rate': 0.5,
        'avg_reward': 1.23,
        'episode_cost': 0.12,
        'csr': 0.9,
        'collision_rate': 0.0,
        'per_constraint_violation_rate': {'collision': 0.1},
        'per_constraint_severity': {'collision': 0.02},
        'energy_per_meter': 0.0,
        'task_metrics': {'progress': 0.8},
        'termination_reasons': {'max_steps': 1},
        'success_diagnostics': {'all_eval_success_zero': False, 'max_progress': 0.8},
        'avg_steps': 50.0,
        'model_path': '/tmp/model.zip',
        'env_validation_id': None,
        'exploratory_only': True,
        'git_commit': 'abc123',
        'config_hash': 'hash',
        'train_seconds': 1.0,
        'eval_seconds': 0.5,
        'run_status': 'done',
        'result_json': '/tmp/result.json',
    })

    assert row['task'] == 'hover'
    assert '"collision": 0.1' in row['per_constraint_violation_rate']
    assert '"progress": 0.8' in row['task_metrics']
    assert '"max_steps": 1' in row['termination_reasons']
    assert '"max_progress": 0.8' in row['success_diagnostics']
    assert row['exploratory_only'] is True
    assert row['config_hash'] == 'hash'


@pytest.mark.unit
def test_select_latest_omnisafe_model_uses_highest_epoch(tmp_path):
    from algorithms.safe_rl.systematic_experiments import select_latest_omnisafe_model

    torch_save = tmp_path / 'torch_save'
    torch_save.mkdir()
    (torch_save / 'epoch-0.pt').write_text('zero')
    (torch_save / 'epoch-10.pt').write_text('ten')
    (torch_save / 'epoch-2.pt').write_text('two')

    save_dir, model_name = select_latest_omnisafe_model(str(tmp_path))

    assert save_dir == str(tmp_path)
    assert model_name == 'epoch-10.pt'


@pytest.mark.unit
def test_success_gate_blocks_all_zero_without_progress():
    from algorithms.safe_rl.systematic_experiments import build_success_gate

    gate = build_success_gate([
        {
            'task': 'path_following',
            'success_rate': 0.0,
            'task_metrics': '{"progress": 0.1}',
            'success_diagnostics': '{"max_progress": 0.1}',
            'termination_reasons': '{"max_steps": 1}',
        },
        {
            'task': 'docking',
            'success_rate': 0.0,
            'task_metrics': '{"progress": 0.2}',
            'success_diagnostics': '{"max_progress": 0.2}',
            'termination_reasons': '{"max_steps": 1}',
        },
    ])

    assert gate['all_success_zero'] is True
    assert gate['verdict'] == 'blocked_success_zero'


@pytest.mark.unit
def test_normalize_model_path_prefers_zip(tmp_path):
    from algorithms.safe_rl.systematic_experiments import normalize_model_path

    (tmp_path / 'final_model').write_text('sidecar')
    (tmp_path / 'final_model.zip').write_text('zip')

    resolved = normalize_model_path(str(tmp_path / 'final_model'))
    assert resolved.endswith('final_model.zip')


@pytest.mark.unit
def test_aggregate_results_writes_audit_tables(tmp_path):
    from algorithms.safe_rl.systematic_experiments import aggregate_results

    rows = [
        {
            'task': 'depth_tracking',
            'scenario': 'depth_tracking/safe_rl/depth_with_constraints',
            'seed': 7,
            'algorithm': 'baseline_ppo',
            'success_rate': 0.1,
            'avg_reward': 10.0,
            'episode_cost': 2.0,
            'csr': 0.8,
            'collision_rate': 0.0,
            'per_constraint_violation_rate': '{"depth": 0.2}',
            'per_constraint_severity': '{"depth": 0.05}',
            'energy_per_meter': 0.0,
        },
        {
            'task': 'depth_tracking',
            'scenario': 'depth_tracking/safe_rl/depth_with_constraints',
            'seed': 7,
            'algorithm': 'ca_mt_safe_ppo',
            'success_rate': 0.1,
            'avg_reward': 9.0,
            'episode_cost': 1.0,
            'csr': 0.9,
            'collision_rate': 0.0,
            'per_constraint_violation_rate': '{"depth": 0.1}',
            'per_constraint_severity': '{"depth": 0.02}',
            'energy_per_meter': 0.0,
        },
    ]
    records = [
        {'experiment': 'baseline', 'status': 'done'},
        {'experiment': 'candidate', 'status': 'done'},
        {'experiment': 'failed', 'status': 'failed', 'error': 'boom'},
    ]

    summary = aggregate_results(run_dir=tmp_path, summary_rows=rows, run_records=records)

    assert summary['status_counts'] == {'done': 2, 'failed': 1}
    assert summary['task_algorithm_deltas'][0]['episode_cost_delta'] == -1.0
    assert (tmp_path / 'metrics' / 'results_summary.json').exists()
    assert (tmp_path / 'metrics' / 'per_constraint_violation.csv').exists()
    assert (tmp_path / 'audit' / 'SUCCESS_ZERO_AUDIT.json').exists()
    assert (tmp_path / 'reports' / 'EXPLORATORY_SUMMARY.md').exists()
    assert (tmp_path / 'claims' / 'CLAIMS_FROM_RESULTS.md').exists()
