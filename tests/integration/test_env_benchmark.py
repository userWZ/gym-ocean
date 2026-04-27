"""
环境 Benchmark 集成测试。

对全部已注册的 Gym-Ocean 环境执行系统级验证：
1. Gymnasium check_env 合规性
2. 种子可复现性
3. 观测空间合规性
4. 奖励信号质量
5. Episode 生命周期完整性
6. 数值稳定性
7. 性能基线（informational）
"""

import time

import gymnasium as gym
import numpy as np
import pytest
from gymnasium.utils.env_checker import check_env

import gym_ocean

ALL_ENV_IDS = [
    "Ocean-PathFollowing-v0",
    "Ocean-Hover-v0",
    "Ocean-TrajectoryTracking-v0",
    "Ocean-Docking-v0",
    "Ocean-DataCollection-v0",
    "Ocean-TerrainFollowing-v0",
    "Ocean-TerrainFollowing-v2",
    "Ocean-TidalNav-v0",
    "Ocean-WaypointNav-v0",
    "Ocean-DepthTracking-v0",
    "Ocean-TargetTracking-v0",
]


@pytest.fixture(params=ALL_ENV_IDS)
def env_id(request):
    return request.param


@pytest.fixture
def env(env_id):
    """创建并在测试结束后自动关闭环境。"""
    e = gym.make(env_id)
    yield e
    e.close()


# ============================================================================
# 1. Gymnasium check_env 合规性
# ============================================================================

class TestCheckEnv:
    """调用 gymnasium.utils.env_checker.check_env 做标准合规检查。"""

    @pytest.mark.integration
    def test_check_env_passes(self, env):
        check_env(env.unwrapped, skip_render_check=True)


# ============================================================================
# 2. 种子可复现性
# ============================================================================

class TestReproducibility:
    """同种子 + 同动作序列必须产生完全一致的轨迹。"""

    @pytest.mark.integration
    def test_seed_determinism(self, env_id):
        env = gym.make(env_id)
        try:
            n_steps = 20
            seed = 42

            obs1, _ = env.reset(seed=seed)
            actions = [env.action_space.sample() for _ in range(n_steps)]
            trajectory1 = [obs1.copy()]
            rewards1 = []
            for a in actions:
                o, r, t, tr, _ = env.step(a)
                trajectory1.append(o.copy())
                rewards1.append(r)
                if t or tr:
                    break

            # 用 np_random 固定 action 序列；这里直接重放已采样的 actions
            env.reset(seed=seed)
            # 为了保证 action_space 的随机种子也一致，重新设定种子
            obs2, _ = env.reset(seed=seed)
            trajectory2 = [obs2.copy()]
            rewards2 = []
            for a in actions[:len(trajectory1) - 1]:
                o, r, t, tr, _ = env.step(a)
                trajectory2.append(o.copy())
                rewards2.append(r)
                if t or tr:
                    break

            assert len(trajectory1) == len(trajectory2), "轨迹长度不一致"
            for i, (o1, o2) in enumerate(zip(trajectory1, trajectory2)):
                np.testing.assert_allclose(
                    o1, o2, atol=1e-10,
                    err_msg=f"Step {i}: 观测不一致",
                )
            np.testing.assert_allclose(
                rewards1, rewards2, atol=1e-10,
                err_msg="奖励序列不一致",
            )
        finally:
            env.close()


# ============================================================================
# 3. 观测空间合规性
# ============================================================================

class TestObservationBounds:
    """多 episode 随机策略下，所有观测均应落在 observation_space 内。"""

    @pytest.mark.integration
    def test_obs_in_space(self, env_id):
        env = gym.make(env_id)
        try:
            n_episodes = 3
            max_steps = 100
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

            assert violations == 0, (
                f"观测越界 {violations}/{total} "
                f"({violations / total * 100:.1f}%)"
            )
        finally:
            env.close()


# ============================================================================
# 4. 奖励信号质量
# ============================================================================

class TestRewardQuality:
    """验证奖励信号的有效性和健康度。"""

    @pytest.mark.integration
    def test_reward_finite(self, env_id):
        """奖励不包含 NaN/Inf。"""
        env = gym.make(env_id)
        try:
            rewards = []
            for seed in range(3):
                env.reset(seed=seed)
                for _ in range(100):
                    action = env.action_space.sample()
                    _, r, term, trunc, _ = env.step(action)
                    rewards.append(r)
                    if term or trunc:
                        env.reset(seed=seed + 100)

            rewards_arr = np.array(rewards)
            assert np.all(np.isfinite(rewards_arr)), "奖励中包含 NaN 或 Inf"
        finally:
            env.close()

    @pytest.mark.integration
    def test_reward_nondegenerate(self, env_id):
        """奖励信号应具有非零方差（非退化）。"""
        env = gym.make(env_id)
        try:
            rewards = []
            env.reset(seed=0)
            for _ in range(200):
                action = env.action_space.sample()
                _, r, term, trunc, _ = env.step(action)
                rewards.append(r)
                if term or trunc:
                    env.reset(seed=len(rewards))

            std = np.std(rewards)
            assert std > 1e-8, f"奖励方差过低 ({std:.2e})，信号可能退化"
        finally:
            env.close()

    @pytest.mark.integration
    def test_reward_info_dict(self, env):
        """step 返回的 info 应包含奖励分解。"""
        env.reset(seed=42)
        action = env.action_space.sample()
        _, _, _, _, info = env.step(action)

        assert isinstance(info, dict)
        assert 'reward_terms' in info, "info 应包含 'reward_terms' 键以提供奖励分解"


# ============================================================================
# 5. Episode 生命周期完整性
# ============================================================================

class TestEpisodeLifecycle:
    """验证 episode 能正常开始、运行和结束。"""

    @pytest.mark.integration
    def test_episode_can_terminate(self, env_id):
        """至少运行到 terminated 或 truncated。"""
        env = gym.make(env_id, max_episode_steps=500)
        try:
            env.reset(seed=42)
            done = False
            for _ in range(500):
                action = env.action_space.sample()
                _, _, term, trunc, _ = env.step(action)
                if term or trunc:
                    done = True
                    break
            assert done, "500 步内未触发 terminated/truncated"
        finally:
            env.close()

    @pytest.mark.integration
    def test_reset_after_done(self, env_id):
        """终止后 reset 不崩溃，且返回合法观测。"""
        env = gym.make(env_id, max_episode_steps=200)
        try:
            env.reset(seed=42)
            for _ in range(200):
                action = env.action_space.sample()
                _, _, term, trunc, _ = env.step(action)
                if term or trunc:
                    break

            obs, info = env.reset(seed=43)
            assert obs is not None
            assert np.isfinite(obs).all()
            assert env.observation_space.contains(obs)
        finally:
            env.close()

    @pytest.mark.integration
    def test_consecutive_episodes(self, env_id):
        """连续运行 5 个 episode 不崩溃。"""
        env = gym.make(env_id, max_episode_steps=200)
        try:
            for ep in range(5):
                obs, _ = env.reset(seed=ep)
                assert np.isfinite(obs).all(), f"Episode {ep} reset 后观测包含 NaN/Inf"

                for step in range(200):
                    action = env.action_space.sample()
                    obs, r, term, trunc, _ = env.step(action)
                    if term or trunc:
                        break
        finally:
            env.close()


# ============================================================================
# 6. 数值稳定性
# ============================================================================

class TestNumericalStability:
    """长 episode 随机策略下的数值稳定性。"""

    @pytest.mark.integration
    def test_no_nan_inf_500_steps(self, env_id):
        """500 步随机策略，obs 和 reward 均无 NaN/Inf。"""
        env = gym.make(env_id)
        try:
            obs, _ = env.reset(seed=42)
            assert np.isfinite(obs).all(), "Reset 后观测包含 NaN/Inf"

            for step in range(500):
                action = env.action_space.sample()
                obs, reward, term, trunc, _ = env.step(action)

                assert np.isfinite(obs).all(), (
                    f"Step {step}: 观测包含 NaN/Inf"
                )
                assert np.isfinite(reward), (
                    f"Step {step}: 奖励为 {reward}"
                )

                if term or trunc:
                    obs, _ = env.reset(seed=42 + step)
                    assert np.isfinite(obs).all()
        finally:
            env.close()


# ============================================================================
# 7. 性能基线（informational，不做硬性断言）
# ============================================================================

class TestPerformanceBaseline:
    """记录每个环境的步进速度，用于性能回归检测。"""

    @pytest.mark.integration
    @pytest.mark.slow
    def test_steps_per_second(self, env_id):
        """测量并报告 steps/sec，仅做 > 0 断言。"""
        env = gym.make(env_id)
        try:
            env.reset(seed=42)
            n_steps = 500
            t0 = time.perf_counter()

            for _ in range(n_steps):
                action = env.action_space.sample()
                _, _, term, trunc, _ = env.step(action)
                if term or trunc:
                    env.reset(seed=0)

            elapsed = time.perf_counter() - t0
            sps = n_steps / elapsed
            print(f"\n  [{env_id}] {sps:.0f} steps/sec ({elapsed:.2f}s / {n_steps} steps)")
            assert sps > 0
        finally:
            env.close()


# ============================================================================
# 8. 环境元信息汇总（打印，不断言）
# ============================================================================

class TestEnvSummary:
    """打印每个环境的 obs/action 空间与基本统计。"""

    @pytest.mark.integration
    def test_print_env_summary(self, env_id):
        """打印环境空间信息（观测维度、动作维度、奖励范围）。"""
        env = gym.make(env_id)
        try:
            obs, _ = env.reset(seed=42)
            rewards = []
            for _ in range(100):
                action = env.action_space.sample()
                _, r, term, trunc, _ = env.step(action)
                rewards.append(r)
                if term or trunc:
                    env.reset(seed=len(rewards))

            r_arr = np.array(rewards)
            name = env_id.replace("Ocean-", "").replace("-v0", "")
            print(
                f"\n  [{name}] "
                f"obs={env.observation_space.shape} "
                f"act={env.action_space.shape} "
                f"reward: mean={r_arr.mean():.3f} std={r_arr.std():.3f} "
                f"min={r_arr.min():.3f} max={r_arr.max():.3f}"
            )
        finally:
            env.close()
