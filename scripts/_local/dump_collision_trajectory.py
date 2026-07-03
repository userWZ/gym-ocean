"""临时诊断：拉 path_following/stage1_basic collision episode 的状态轨迹。

打印每个 episode 的：
- termination reason
- z(t) 序列（每 50 步采样 + collision 前最后 20 步）
- pitch(t) 序列
- 起始状态
"""

import sys
from pathlib import Path

import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

import gym_ocean


SCENARIO = "path_following/curriculum_simple/stage1_basic"
MODEL_DIR = "algorithms/baseline/output/path_following/curriculum_simple/stage1_basic_ppo_20260525_194302"
N_EPISODES = 10
SEED = 42


def main():
    md = Path(MODEL_DIR)
    env = DummyVecEnv([lambda: gym_ocean.make(SCENARIO)])
    env = VecNormalize.load(str(md / "vec_normalize.pkl"), env)
    env.training = False
    env.norm_reward = False
    model = PPO.load(str(md / "best_model.zip"), env=env)

    for ep in range(N_EPISODES):
        env.seed(SEED + ep)
        obs = env.reset()
        done = False
        ep_len = 0
        z_traj = []
        pitch_traj = []
        last_info: dict = {}
        initial = None

        while not done:
            action, _ = model.predict(obs, deterministic=True)
            obs, reward, dones, infos = env.step(action)
            ep_len += 1
            last_info = infos[0]

            # 从 VecNormalize 拿原始 obs：obs[0:9] = [surge,sway,heave,roll,pitch,heading,p,q,r]
            raw_obs = env.get_original_obs()
            heave = float(raw_obs[0, 2])
            roll = float(raw_obs[0, 3])
            pitch = float(raw_obs[0, 4])
            heading = float(raw_obs[0, 5])
            pitch_traj.append(pitch)
            z_traj.append(heave)  # 这其实是 heave velocity 不是 z，但能反映下潜趋势
            if ep_len == 1:
                initial = {"heave": heave, "roll": roll, "pitch": pitch, "heading": heading}

            # 通过 VecNormalize 拿底层 env 的 vehicle.position（如果可访问）
            try:
                underlying = env.venv.envs[0]
                while hasattr(underlying, 'env'):
                    underlying = underlying.env
                vehicle_obj = getattr(underlying, 'vehicle', None) or getattr(underlying, 'vessel', None)
                if vehicle_obj is not None:
                    pos = getattr(vehicle_obj, 'position', None)
                    if pos is not None and len(pos) >= 3:
                        if ep_len == 1 and initial is not None:
                            initial["pos_z"] = float(pos[2])
                        # 记录真实 z
                        z_traj[-1] = float(pos[2])
            except Exception:
                pass

            done = bool(dones[0])

        term = last_info.get("termination", {})
        reason = term.get("reason", "unknown")

        print(f"\n=== Episode {ep + 1} (seed={SEED + ep}) ===")
        print(f"  termination: {reason}, ep_len={ep_len}")
        if initial is not None:
            def _fmt(x, spec=".3f"):
                if x is None:
                    return "N/A"
                try:
                    return format(x, spec)
                except (TypeError, ValueError):
                    return repr(x)
            init_str = ", ".join(f"{k}={_fmt(v)}" for k, v in initial.items())
            print(f"  initial: {init_str}")
        if z_traj:
            print(f"  z(t) summary: start={z_traj[0]:.2f}, min={min(z_traj):.2f}, max={max(z_traj):.2f}, end={z_traj[-1]:.2f}")
        if pitch_traj:
            print(
                f"  pitch(t) summary: start={pitch_traj[0]:.3f}, "
                f"min={min(pitch_traj):.3f}, max={max(pitch_traj):.3f}"
            )
        # 失败 episode 打印末段轨迹（最后 30 步，每 3 步采样一次）
        if reason != "success" and z_traj:
            tail = z_traj[-30::3]
            tail_pitch = pitch_traj[-30::3] if pitch_traj else []
            print(f"  z tail (last ~30 steps, every 3): {[f'{v:.2f}' for v in tail]}")
            if tail_pitch:
                print(f"  pitch tail: {[f'{v:.3f}' for v in tail_pitch]}")


if __name__ == "__main__":
    main()
