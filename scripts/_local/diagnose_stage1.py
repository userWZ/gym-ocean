"""临时诊断：对比 path_following 与 terrain_following 的 stage1_basic
失败模式（termination 分布、reward 区间、ep_length）。"""

import sys
from pathlib import Path

import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

import gym_ocean


CASES = [
    (
        "path_following/curriculum_simple/stage1_basic",
        "algorithms/baseline/output/path_following/curriculum_simple/stage1_basic_ppo_20260525_194302",
    ),
    (
        "terrain_following/curriculum/stage1_basic",
        "algorithms/baseline/output/terrain_following/curriculum/stage1_basic_ppo_20260526_092022",
    ),
]


def diagnose(scenario: str, model_dir: str, n_episodes: int = 20, seed: int = 42):
    md = Path(model_dir)
    env = DummyVecEnv([lambda: gym_ocean.make(scenario)])
    env = VecNormalize.load(str(md / "vec_normalize.pkl"), env)
    env.training = False
    env.norm_reward = False
    model = PPO.load(str(md / "best_model.zip"), env=env)

    term_counter: dict = {}
    rewards_by_term: dict = {}
    lengths_by_term: dict = {}
    final_z_by_term: dict = {}
    min_clearance_by_term: dict = {}

    for ep in range(n_episodes):
        env.seed(seed + ep)
        obs = env.reset()
        done = False
        ep_rew = 0.0
        ep_len = 0
        last_info: dict = {}
        min_clearance = float("inf")
        while not done:
            action, _ = model.predict(obs, deterministic=True)
            obs, reward, dones, infos = env.step(action)
            ep_rew += float(reward[0])
            ep_len += 1
            last_info = infos[0]
            cl = last_info.get("clearance")
            if cl is not None:
                try:
                    min_clearance = min(min_clearance, float(cl))
                except Exception:
                    pass
            done = bool(dones[0])

        term = last_info.get("termination", {})
        reason = term.get("reason", "unknown")
        term_counter[reason] = term_counter.get(reason, 0) + 1
        rewards_by_term.setdefault(reason, []).append(ep_rew)
        lengths_by_term.setdefault(reason, []).append(ep_len)
        if min_clearance != float("inf"):
            min_clearance_by_term.setdefault(reason, []).append(min_clearance)

        vehicle = last_info.get("vehicle", {})
        if isinstance(vehicle, dict):
            pos = vehicle.get("position")
            if pos is not None and len(pos) >= 3:
                final_z_by_term.setdefault(reason, []).append(float(pos[2]))

    print(f"\n=== {scenario} ===")
    print(f"  model: {model_dir}")
    for reason, count in sorted(term_counter.items(), key=lambda x: -x[1]):
        rews = rewards_by_term[reason]
        lens = lengths_by_term[reason]
        print(
            f"  {reason}: {count}/{n_episodes} "
            f"| reward mean={np.mean(rews):.1f} "
            f"range=[{min(rews):.0f}, {max(rews):.0f}] "
            f"| ep_len mean={np.mean(lens):.0f}"
        )
        if reason in final_z_by_term:
            zs = final_z_by_term[reason]
            print(f"    final_z (NED): mean={np.mean(zs):.2f} range=[{min(zs):.2f}, {max(zs):.2f}]")
        if reason in min_clearance_by_term:
            cls = min_clearance_by_term[reason]
            print(f"    min_clearance (m): mean={np.mean(cls):.2f} range=[{min(cls):.2f}, {max(cls):.2f}]")


def main():
    for scenario, md in CASES:
        try:
            diagnose(scenario, md)
        except Exception as exc:
            print(f"\n=== {scenario} ===\n  ERROR: {exc}")


if __name__ == "__main__":
    main()
