"""
Safe RL 向量化环境包装器

提供 Safe RL 算法所需的环境接口:
- SubprocSafeVecEnv: 多进程并行执行
- DummySafeVecEnv: 串行执行 (调试用)
- 批量返回 cost
- 约束统计
"""

from typing import List, Dict, Optional, Callable, Tuple, Union
import numpy as np
import gymnasium as gym
from multiprocessing import Process, Pipe
from multiprocessing.connection import Connection


def _worker(remote: Connection, parent_remote: Connection, env_fn_wrapper):
    """
    多进程工作函数

    Args:
        remote: 子进程端的管道
        parent_remote: 父进程端的管道 (需要关闭)
        env_fn_wrapper: 包装的环境创建函数
    """
    parent_remote.close()
    env = env_fn_wrapper.fn()

    while True:
        try:
            cmd, data = remote.recv()

            if cmd == 'step':
                obs, reward, terminated, truncated, info = env.step(data)
                done = terminated or truncated
                cost = info.get('cost', 0.0)
                remote.send((obs, reward, cost, done, info))

            elif cmd == 'reset':
                obs, info = env.reset(seed=data)
                remote.send((obs, info))

            elif cmd == 'get_spaces':
                remote.send((env.observation_space, env.action_space))

            elif cmd == 'close':
                env.close()
                remote.close()
                break

        except EOFError:
            break


class CloudpickleWrapper:
    """
    使用 cloudpickle 序列化函数，解决 lambda 不能 pickle 的问题
    """
    def __init__(self, fn: Callable):
        self.fn = fn

    def __getstate__(self):
        import cloudpickle
        return cloudpickle.dumps(self.fn)

    def __setstate__(self, fn_bytes):
        import pickle
        self.fn = pickle.loads(fn_bytes)


class SubprocSafeVecEnv:
    """
    多进程并行的 Safe RL 向量化环境

    真正的并行执行，适合训练。
    需要安装 cloudpickle: pip install cloudpickle

    Example:
        from gym_ocean import get_default_config, AUVEnv
        from gym_ocean.envs.wrappers import SubprocSafeVecEnv

        config = get_default_config()

        env = SubprocSafeVecEnv(
            env_fns=[lambda: AUVEnv(config=config) for _ in range(8)],
        )

        obs, _ = env.reset()
        obs, rewards, costs, dones, infos = env.step(actions)
    """

    def __init__(
        self,
        env_fns: List[Callable[[], gym.Env]],
        start_method: Optional[str] = None,
    ):
        """
        初始化多进程向量化环境

        Args:
            env_fns: 创建环境的函数列表
            start_method: multiprocessing 启动方法 ('fork', 'spawn', 'forkserver')
        """
        self.n_envs = len(env_fns)
        self.waiting = False
        self.closed = False

        # 设置启动方法
        if start_method is None:
            import sys
            # macOS 默认用 spawn，Linux 用 fork
            start_method = 'fork' if sys.platform == 'linux' else 'spawn'

        import multiprocessing as mp
        ctx = mp.get_context(start_method)

        # 创建管道和进程
        self.remotes, self.work_remotes = zip(*[ctx.Pipe() for _ in range(self.n_envs)])
        self.processes = []

        for work_remote, remote, env_fn in zip(self.work_remotes, self.remotes, env_fns):
            # 用 CloudpickleWrapper 包装函数
            wrapped_fn = CloudpickleWrapper(env_fn)
            process = ctx.Process(
                target=_worker,
                args=(work_remote, remote, wrapped_fn),
                daemon=True
            )
            process.start()
            self.processes.append(process)
            work_remote.close()

        # 获取空间信息
        self.remotes[0].send(('get_spaces', None))
        self.observation_space, self.action_space = self.remotes[0].recv()

        # 统计信息
        self._episode_costs: List[float] = [0.0] * self.n_envs
        self._episode_lengths: List[int] = [0] * self.n_envs
        self._episode_rewards: List[float] = [0.0] * self.n_envs
        self._completed_episodes: List[Dict] = []

    def step(self, actions: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, List[Dict]]:
        """
        并行执行动作

        Returns:
            obs, rewards, costs, dones, infos
        """
        # 异步发送所有动作
        for remote, action in zip(self.remotes, actions):
            remote.send(('step', action))

        # 收集所有结果
        results = [remote.recv() for remote in self.remotes]

        obs_list = []
        rewards = np.zeros(self.n_envs)
        costs = np.zeros(self.n_envs)
        dones = np.zeros(self.n_envs, dtype=bool)
        infos = []

        for i, (obs, reward, cost, done, info) in enumerate(results):
            obs_list.append(obs)
            rewards[i] = reward
            costs[i] = cost
            dones[i] = done
            infos.append(info)

            # 更新统计
            self._episode_costs[i] += cost
            self._episode_rewards[i] += reward
            self._episode_lengths[i] += 1

            # 回合结束
            if done:
                self._completed_episodes.append({
                    'episode_cost': self._episode_costs[i],
                    'episode_reward': self._episode_rewards[i],
                    'episode_length': self._episode_lengths[i],
                })

                # 异步重置
                self.remotes[i].send(('reset', None))
                new_obs, _ = self.remotes[i].recv()
                obs_list[i] = new_obs
                infos[i]['terminal_observation'] = obs

                self._episode_costs[i] = 0.0
                self._episode_rewards[i] = 0.0
                self._episode_lengths[i] = 0

        return np.stack(obs_list), rewards, costs, dones, infos

    def reset(self, seed: Optional[int] = None) -> Tuple[np.ndarray, List[Dict]]:
        """并行重置所有环境"""
        for i, remote in enumerate(self.remotes):
            env_seed = seed + i if seed is not None else None
            remote.send(('reset', env_seed))

        results = [remote.recv() for remote in self.remotes]
        obs_list = [r[0] for r in results]
        infos = [r[1] for r in results]

        self._episode_costs = [0.0] * self.n_envs
        self._episode_rewards = [0.0] * self.n_envs
        self._episode_lengths = [0] * self.n_envs
        self._completed_episodes = []

        return np.stack(obs_list), infos

    def get_episode_statistics(self) -> Dict[str, float]:
        """获取已完成回合的统计信息"""
        if not self._completed_episodes:
            return {
                'mean_episode_cost': 0.0,
                'mean_episode_reward': 0.0,
                'mean_episode_length': 0.0,
                'n_episodes': 0,
            }

        costs = [ep['episode_cost'] for ep in self._completed_episodes]
        rewards = [ep['episode_reward'] for ep in self._completed_episodes]
        lengths = [ep['episode_length'] for ep in self._completed_episodes]

        return {
            'mean_episode_cost': np.mean(costs),
            'std_episode_cost': np.std(costs),
            'mean_episode_reward': np.mean(rewards),
            'std_episode_reward': np.std(rewards),
            'mean_episode_length': np.mean(lengths),
            'n_episodes': len(self._completed_episodes),
        }

    def clear_episode_statistics(self):
        """清空回合统计"""
        self._completed_episodes = []

    def close(self):
        """关闭所有环境和进程"""
        if self.closed:
            return

        for remote in self.remotes:
            remote.send(('close', None))

        for process in self.processes:
            process.join(timeout=1)
            if process.is_alive():
                process.terminate()

        self.closed = True


class DummySafeVecEnv:
    """
    串行执行的 Safe RL 向量化环境

    适用于:
    - 调试和测试
    - 不需要真正并行的场景
    - 避免 multiprocessing 问题
    """

    def __init__(
        self,
        env_fns: List[Callable[[], gym.Env]],
        cost_key: str = 'cost',
    ):
        self.envs = [fn() for fn in env_fns]
        self.n_envs = len(self.envs)
        self.cost_key = cost_key

        self.observation_space = self.envs[0].observation_space
        self.action_space = self.envs[0].action_space

        self._episode_costs: List[float] = [0.0] * self.n_envs
        self._episode_lengths: List[int] = [0] * self.n_envs
        self._episode_rewards: List[float] = [0.0] * self.n_envs
        self._completed_episodes: List[Dict] = []

    def step(self, actions: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, List[Dict]]:
        obs_list = []
        rewards = np.zeros(self.n_envs)
        costs = np.zeros(self.n_envs)
        dones = np.zeros(self.n_envs, dtype=bool)
        infos = []

        for i, (env, action) in enumerate(zip(self.envs, actions)):
            obs, reward, terminated, truncated, info = env.step(action)
            done = terminated or truncated
            cost = info.get(self.cost_key, 0.0)

            obs_list.append(obs)
            rewards[i] = reward
            costs[i] = cost
            dones[i] = done
            infos.append(info)

            self._episode_costs[i] += cost
            self._episode_rewards[i] += reward
            self._episode_lengths[i] += 1

            if done:
                self._completed_episodes.append({
                    'episode_cost': self._episode_costs[i],
                    'episode_reward': self._episode_rewards[i],
                    'episode_length': self._episode_lengths[i],
                })

                new_obs, _ = env.reset()
                obs_list[i] = new_obs
                infos[i]['terminal_observation'] = obs

                self._episode_costs[i] = 0.0
                self._episode_rewards[i] = 0.0
                self._episode_lengths[i] = 0

        return np.stack(obs_list), rewards, costs, dones, infos

    def reset(self, seed: Optional[int] = None) -> Tuple[np.ndarray, List[Dict]]:
        obs_list = []
        infos = []

        for i, env in enumerate(self.envs):
            env_seed = seed + i if seed is not None else None
            obs, info = env.reset(seed=env_seed)
            obs_list.append(obs)
            infos.append(info)

        self._episode_costs = [0.0] * self.n_envs
        self._episode_rewards = [0.0] * self.n_envs
        self._episode_lengths = [0] * self.n_envs
        self._completed_episodes = []

        return np.stack(obs_list), infos

    def get_episode_statistics(self) -> Dict[str, float]:
        if not self._completed_episodes:
            return {
                'mean_episode_cost': 0.0,
                'mean_episode_reward': 0.0,
                'mean_episode_length': 0.0,
                'n_episodes': 0,
            }

        costs = [ep['episode_cost'] for ep in self._completed_episodes]
        rewards = [ep['episode_reward'] for ep in self._completed_episodes]
        lengths = [ep['episode_length'] for ep in self._completed_episodes]

        return {
            'mean_episode_cost': np.mean(costs),
            'std_episode_cost': np.std(costs),
            'mean_episode_reward': np.mean(rewards),
            'std_episode_reward': np.std(rewards),
            'mean_episode_length': np.mean(lengths),
            'n_episodes': len(self._completed_episodes),
        }

    def clear_episode_statistics(self):
        self._completed_episodes = []

    def close(self):
        for env in self.envs:
            env.close()


def make_safe_vec_env(
    env_fn: Callable[[], gym.Env],
    n_envs: int = 4,
    parallel: bool = True,
) -> Union[SubprocSafeVecEnv, DummySafeVecEnv]:
    """
    创建 Safe RL 向量化环境的便捷函数

    Args:
        env_fn: 创建单个环境的函数
        n_envs: 环境数量
        parallel: 是否使用多进程并行 (需要 cloudpickle)

    Returns:
        向量化环境实例

    Example:
        from gym_ocean import get_default_config, AUVEnv
        from gym_ocean.envs.wrappers import make_safe_vec_env

        config = get_default_config()
        env = make_safe_vec_env(
            lambda: AUVEnv(config=config),
            n_envs=8,
            parallel=True,  # 真正并行
        )
    """
    env_fns = [env_fn for _ in range(n_envs)]

    if parallel:
        try:
            import cloudpickle
            return SubprocSafeVecEnv(env_fns)
        except ImportError:
            print("Warning: cloudpickle not installed, falling back to serial execution.")
            print("Install with: pip install cloudpickle")
            return DummySafeVecEnv(env_fns)
    else:
        return DummySafeVecEnv(env_fns)


# 默认别名
SafeVecEnv = SubprocSafeVecEnv
