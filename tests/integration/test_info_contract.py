"""
统一 info contract 集成测试。

验证所有已注册环境在 reset/step 时都返回稳定的研究接口字段，
便于训练、评估和分析脚本共享同一套协议。
"""

import gymnasium as gym
import pytest

import gym_ocean  # noqa: F401  触发环境注册

ALL_ENV_IDS = [
    "Ocean-PathFollowing-v0",
    "Ocean-Hover-v0",
    "Ocean-TrajectoryTracking-v0",
    "Ocean-Docking-v0",
    "Ocean-DataCollection-v0",
    "Ocean-TerrainFollowing-v0",
    "Ocean-TidalNav-v0",
    "Ocean-WaypointNav-v0",
    "Ocean-DepthTracking-v0",
    "Ocean-TargetTracking-v0",
]

RESET_KEYS = {
    'task_name',
    'task',
    'bounds',
    'episode_summary',
    'termination',
    'reward_terms',
    'cost_terms',
    'task_metrics',
    'safety_metrics',
}

STEP_KEYS = RESET_KEYS | {
    'rewards',
    'collision',
    'progress',
}


def _assert_episode_schema(episode):
    assert isinstance(episode, dict)
    for key in ['episode', 'steps', 'reward', 'done', 'terminated', 'truncated', 'termination_reason', 'success_rate']:
        assert key in episode, f"episode 缺少字段: {key}"


def _assert_termination_schema(termination):
    assert isinstance(termination, dict)
    for key in ['reason', 'reason_category', 'terminated', 'truncated', 'success', 'step_count', 'details']:
        assert key in termination, f"termination 缺少字段: {key}"


def _assert_cost_terms_schema(cost_terms):
    assert isinstance(cost_terms, dict)
    for key in ['components', 'total', 'any_violation', 'violation_count', 'values', 'thresholds', 'violations']:
        assert key in cost_terms, f"cost_terms 缺少字段: {key}"


@pytest.mark.integration
@pytest.mark.parametrize("env_id", ALL_ENV_IDS)
def test_reset_info_contract(env_id):
    env = gym.make(env_id)
    try:
        _, info = env.reset(seed=42)

        assert RESET_KEYS.issubset(info.keys())
        assert info['task_name'] == env.unwrapped.task_name
        assert isinstance(info['task'], dict)
        assert isinstance(info['reward_terms'], dict)
        assert isinstance(info['task_metrics'], dict)
        assert isinstance(info['safety_metrics'], dict)

        _assert_episode_schema(info['episode_summary'])
        _assert_termination_schema(info['termination'])
        _assert_cost_terms_schema(info['cost_terms'])

        assert 'episode' not in info
        assert info['episode_summary']['steps'] == 0
        assert info['episode_summary']['done'] is False
        assert info['termination']['reason'] == 'not_terminated'
        assert info['cost_terms']['total'] == 0.0
    finally:
        env.close()


@pytest.mark.integration
@pytest.mark.parametrize("env_id", ALL_ENV_IDS)
def test_step_info_contract(env_id):
    env = gym.make(env_id)
    try:
        env.reset(seed=42)
        action = env.action_space.sample()
        _, _, terminated, truncated, info = env.step(action)

        assert STEP_KEYS.issubset(info.keys())
        assert info['task_name'] == env.unwrapped.task_name
        assert isinstance(info['task'], dict)
        assert isinstance(info['reward_terms'], dict)
        assert isinstance(info['rewards'], dict)
        assert isinstance(info['collision'], dict)
        assert isinstance(info['task_metrics'], dict)
        assert isinstance(info['safety_metrics'], dict)

        _assert_episode_schema(info['episode_summary'])
        _assert_termination_schema(info['termination'])
        _assert_cost_terms_schema(info['cost_terms'])

        assert info['reward_terms'] == info['rewards']
        assert info['episode_summary']['steps'] >= 1
        assert info['episode_summary']['done'] == (terminated or truncated)
        assert info['termination']['terminated'] == terminated
        assert info['termination']['truncated'] == truncated
        assert info['task_metrics']['progress'] == info['progress']
        assert info['safety_metrics']['total_cost'] == info['cost_terms']['total']

        if terminated or truncated:
            assert 'episode' in info
            _assert_episode_schema(info['episode'])
        else:
            assert 'episode' not in info
    finally:
        env.close()
