"""
Gym-Ocean 环境 Benchmark 验证脚本。

验证项目：
1. Gymnasium 标准兼容性 (check_env)
2. 种子可复现性 (deterministic reset/step)
3. 观测空间合规性 (obs in obs_space)
4. 奖励尺度一致性
5. 终止/截断逻辑
6. 多 episode 稳定性

用法：
    python examples/04_advanced/verify_environments.py
"""

import sys
import time
import traceback
from dataclasses import dataclass, field
from typing import Dict, List

import numpy as np

try:
    import gym_ocean
    import gymnasium as gym
    from gymnasium.utils.env_checker import check_env
except ImportError:
    print("请先安装 gym_ocean: pip install -e .")
    sys.exit(1)


ALL_ENV_IDS = [
    "Ocean-PathFollowing-v0",
    "Ocean-Hover-v0",
    "Ocean-TrajectoryTracking-v0",
    "Ocean-Docking-v0",
    "Ocean-DataCollection-v0",
    "Ocean-TerrainFollowing-v0",
    "Ocean-TidalNav-v0",
]


@dataclass
class EnvReport:
    env_id: str
    check_env_pass: bool = False
    check_env_error: str = ""
    reproducible: bool = False
    obs_in_bounds: bool = False
    obs_violations: int = 0
    obs_total: int = 0
    obs_shape: tuple = ()
    action_shape: tuple = ()
    reward_min: float = 0.0
    reward_max: float = 0.0
    reward_mean: float = 0.0
    reward_std: float = 0.0
    episode_lengths: List[int] = field(default_factory=list)
    episode_returns: List[float] = field(default_factory=list)
    termination_reasons: Dict[str, int] = field(default_factory=dict)
    errors: List[str] = field(default_factory=list)
    elapsed_ms: float = 0.0


def verify_check_env(env_id: str, report: EnvReport) -> None:
    """验证 Gymnasium check_env。"""
    try:
        env = gym.make(env_id)
        check_env(env.unwrapped, skip_render_check=True)
        report.check_env_pass = True
        env.close()
    except Exception as e:
        report.check_env_error = str(e)[:200]
        report.errors.append(f"check_env: {e}")


def verify_reproducibility(env_id: str, report: EnvReport) -> None:
    """验证种子可复现性。"""
    try:
        env = gym.make(env_id)
        action = np.array([0.5, 0.1, -0.1])

        obs1, _ = env.reset(seed=42)
        for _ in range(10):
            obs1, r1, t1, tr1, _ = env.step(action)

        obs2, _ = env.reset(seed=42)
        for _ in range(10):
            obs2, r2, t2, tr2, _ = env.step(action)

        report.reproducible = (
            np.allclose(obs1, obs2, atol=1e-10)
            and abs(r1 - r2) < 1e-10
            and t1 == t2
            and tr1 == tr2
        )
        if not report.reproducible:
            diff = np.abs(obs1 - obs2).max()
            report.errors.append(f"Non-reproducible: max_obs_diff={diff:.2e}")
        env.close()
    except Exception as e:
        report.errors.append(f"reproducibility: {e}")


def verify_obs_bounds(env_id: str, report: EnvReport, n_episodes: int = 3, max_steps: int = 100) -> None:
    """验证观测空间合规性。"""
    try:
        env = gym.make(env_id)
        report.obs_shape = env.observation_space.shape
        report.action_shape = env.action_space.shape
        violations = 0
        total = 0

        for seed in range(n_episodes):
            obs, _ = env.reset(seed=seed)
            total += 1
            if not env.observation_space.contains(obs):
                violations += 1

            for _ in range(max_steps):
                action = env.action_space.sample()
                obs, _, term, trunc, _ = env.step(action)
                total += 1
                if not env.observation_space.contains(obs):
                    violations += 1
                if term or trunc:
                    obs, _ = env.reset(seed=seed + 100)

        report.obs_in_bounds = violations == 0
        report.obs_violations = violations
        report.obs_total = total
        if violations > 0:
            report.errors.append(f"Obs violations: {violations}/{total}")
        env.close()
    except Exception as e:
        report.errors.append(f"obs_bounds: {e}")


def verify_reward_and_episodes(
    env_id: str, report: EnvReport, n_episodes: int = 5, max_steps: int = 500
) -> None:
    """验证奖励尺度和 episode 行为。"""
    try:
        env = gym.make(env_id)
        all_rewards = []

        for seed in range(n_episodes):
            obs, _ = env.reset(seed=seed)
            ep_reward = 0.0
            ep_steps = 0
            reason = "max_steps"

            for _ in range(max_steps):
                action = env.action_space.sample()
                obs, r, term, trunc, info = env.step(action)
                all_rewards.append(r)
                ep_reward += r
                ep_steps += 1

                if term:
                    reason = "terminated"
                    break
                if trunc:
                    if "episode" in info:
                        reason = info["episode"].get("termination_reason", "truncated")
                    else:
                        reason = "truncated"
                    break

            report.episode_lengths.append(ep_steps)
            report.episode_returns.append(ep_reward)
            report.termination_reasons[reason] = report.termination_reasons.get(reason, 0) + 1

        if all_rewards:
            report.reward_min = min(all_rewards)
            report.reward_max = max(all_rewards)
            report.reward_mean = float(np.mean(all_rewards))
            report.reward_std = float(np.std(all_rewards))

        env.close()
    except Exception as e:
        report.errors.append(f"reward/episodes: {e}")


def verify_environment(env_id: str) -> EnvReport:
    """对单个环境执行全部验证。"""
    report = EnvReport(env_id=env_id)
    t0 = time.time()

    verify_check_env(env_id, report)
    verify_reproducibility(env_id, report)
    verify_obs_bounds(env_id, report)
    verify_reward_and_episodes(env_id, report)

    report.elapsed_ms = (time.time() - t0) * 1000
    return report


def print_report(reports: List[EnvReport]) -> None:
    """打印验证报告。"""
    SEP = "=" * 90

    print(f"\n{SEP}")
    print("  Gym-Ocean 环境 Benchmark 验证报告")
    print(f"{SEP}\n")

    all_pass = True

    for r in reports:
        name = r.env_id.replace("Ocean-", "").replace("-v0", "")
        status = "PASS" if (r.check_env_pass and r.reproducible and r.obs_in_bounds) else "FAIL"
        if status == "FAIL":
            all_pass = False

        print(f"  [{status}] {name}")
        print(f"    check_env: {'PASS' if r.check_env_pass else 'FAIL - ' + r.check_env_error[:80]}")
        print(f"    reproducible: {'YES' if r.reproducible else 'NO'}")
        print(f"    obs_space: {r.obs_shape}  action_space: {r.action_shape}  "
              f"obs_violations: {r.obs_violations}/{r.obs_total}")
        print(f"    reward: min={r.reward_min:8.3f}  max={r.reward_max:8.3f}  "
              f"mean={r.reward_mean:8.3f}  std={r.reward_std:8.3f}")
        if r.episode_lengths:
            print(f"    episodes: lengths={r.episode_lengths}  "
                  f"returns=[{', '.join(f'{x:.1f}' for x in r.episode_returns)}]")
            print(f"    terminations: {dict(r.termination_reasons)}")
        if r.errors:
            for err in r.errors:
                print(f"    ERROR: {err}")
        print(f"    elapsed: {r.elapsed_ms:.0f}ms")
        print()

    print(SEP)
    n_pass = sum(1 for r in reports if r.check_env_pass and r.reproducible and r.obs_in_bounds)
    print(f"  总结: {n_pass}/{len(reports)} 个环境全部通过")

    if all_pass:
        print("  状态: ALL PASS - 所有环境可用于 RL 训练")
    else:
        print("  状态: 存在问题，请检查上方 FAIL 项")

    print(SEP)
    return all_pass


def main():
    print("开始 Gym-Ocean 环境 Benchmark 验证...\n")
    reports = []
    for env_id in ALL_ENV_IDS:
        print(f"  验证 {env_id}...")
        try:
            report = verify_environment(env_id)
            reports.append(report)
        except Exception as e:
            print(f"    严重错误: {e}")
            traceback.print_exc()
            r = EnvReport(env_id=env_id)
            r.errors.append(f"Fatal: {e}")
            reports.append(r)

    all_pass = print_report(reports)
    sys.exit(0 if all_pass else 1)


if __name__ == "__main__":
    main()
