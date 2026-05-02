"""Tests for Safe-RL environment validation artifacts."""

from argparse import Namespace

import pytest


@pytest.mark.unit
def test_select_scenarios_supports_core_stress_and_override():
    from algorithms.safe_rl.validate_envs import select_scenarios

    core = select_scenarios(Namespace(suite='core', scenarios=None))
    stress = select_scenarios(Namespace(suite='stress', scenarios=None))
    override = select_scenarios(
        Namespace(suite='all', scenarios='path_following/safe_rl/constrained_navigation')
    )

    assert len(core) == 5
    assert len(stress) == 5
    assert core['path_following'] == 'path_following/safe_rl/constrained_navigation'
    assert stress['path_following_stress'] == 'path_following/safe_rl/stress_constraints'
    assert override == {
        'path_following_safe_rl_constrained_navigation': (
            'path_following/safe_rl/constrained_navigation'
        )
    }


@pytest.mark.unit
def test_required_cost_terms_schema_is_present():
    from algorithms.safe_rl.validate_envs import REQUIRED_COST_TERMS, validate_api_and_schema

    result = validate_api_and_schema('path_following/safe_rl/constrained_navigation', seed=7)

    assert REQUIRED_COST_TERMS.issubset(set(result['cost_terms_keys']))
    assert result['cost_terms_missing_keys'] == []
    assert result['reward_finite'] is True
    assert result['cost_total_finite'] is True


@pytest.mark.unit
def test_validate_scenario_and_write_artifacts(tmp_path):
    from algorithms.safe_rl.validate_envs import ensure_run_dir, validate_scenario, write_artifacts

    scenario = 'path_following/safe_rl/constrained_navigation'
    result = validate_scenario(
        'path_following',
        scenario,
        episodes=1,
        max_steps=2,
        seed=7,
        trainability_steps=0,
    )
    run_dir = ensure_run_dir(tmp_path, 'envval_unit')
    index = write_artifacts(
        run_dir,
        scenarios={'path_following': scenario},
        results=[result],
        args=Namespace(
            suite='core',
            episodes=1,
            max_steps=2,
            seed=7,
            trainability_steps=0,
        ),
    )

    assert index['env_validation_id'] == 'envval_unit'
    assert index['verdict'] in {'validated', 'validated_with_warnings'}
    assert (run_dir / 'ENV_CONTEXT.json').exists()
    assert (run_dir / 'ENV_CONTRACT.md').exists()
    assert (run_dir / 'rollout_checks' / 'random_policy_episodes.tsv').exists()
    assert (run_dir / 'reports' / 'ENV_VALIDATION_REPORT.md').exists()
    assert (run_dir / 'audit' / 'ENV_AUDIT.json').exists()
