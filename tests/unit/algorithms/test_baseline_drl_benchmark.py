"""Baseline DRL 矩阵 runner 的本地单元测试。"""

from pathlib import Path

from algorithms.baseline.run_drl_benchmark import (
    ALGORITHMS,
    build_jobs,
    normalize_model_path,
    parse_csv_arg,
)


def test_baseline_algorithms_include_offpolicy_methods():
    assert {"ppo", "sac", "td3", "ddpg"}.issubset(ALGORITHMS)


def test_parse_csv_arg_strips_empty_items():
    assert parse_csv_arg("ppo, sac,,td3 ") == ["ppo", "sac", "td3"]


def test_build_jobs_uses_scenario_major_order():
    jobs = build_jobs(
        ["ppo", "sac"],
        ["path_following/default", "target_tracking/default"],
        seed=42,
        timesteps=100,
    )

    assert [job["algo"] for job in jobs] == ["ppo", "sac", "ppo", "sac"]
    assert jobs[2]["scenario"] == "target_tracking/default"
    assert jobs[2]["job_id"] == 2


def test_normalize_model_path_accepts_sb3_zip_suffix(tmp_path: Path):
    model_zip = tmp_path / "final_model.zip"
    model_zip.write_text("placeholder", encoding="utf-8")

    assert normalize_model_path(str(tmp_path / "final_model")) == model_zip


def test_hard_path_following_benchmark_resets_and_steps():
    import gym_ocean

    env = gym_ocean.make("path_following/benchmarks/hard_current_obstacles")
    obs, info = env.reset(seed=7)
    next_obs, reward, terminated, truncated, step_info = env.step(env.action_space.sample())
    env.close()

    assert env.observation_space.contains(obs)
    assert env.observation_space.contains(next_obs)
    assert info["task"]["task_name"] == "path_following"
    assert isinstance(reward, float)
    assert isinstance(terminated, bool)
    assert isinstance(truncated, bool)
    assert "reward_terms" in step_info
