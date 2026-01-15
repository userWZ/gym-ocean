"""
PINN环境Wrapper

为RL环境添加PINN流场特征支持。

功能:
1. 将PINN预测的流场特征添加到观测空间
2. 支持Oracle模式（直接使用真实流速）
3. 支持在线适应（模拟传感器测量微调PINN）

用法:
    from gym_ocean.envs.wrappers.pinn_wrapper import PINNObservationWrapper
    
    env = TrajectoryTrackingEnv(...)
    wrapped_env = PINNObservationWrapper(
        env, 
        pinn_predictor=predictor,
        mode="pinn_full"  # "none", "oracle", "pinn_velocity", "pinn_full"
    )
"""

from typing import Optional, Literal, Dict, Any
import numpy as np
import gymnasium as gym
from gymnasium import spaces


class PINNObservationWrapper(gym.ObservationWrapper):
    """
    PINN流场特征观测Wrapper
    
    扩展观测空间，添加流场相关特征。
    
    模式:
    - none: 不添加流场特征（基线）
    - oracle: 使用真实流速（上界基线）
    - pinn_velocity: 使用PINN预测的流速（3维）
    - pinn_full: 使用PINN预测的完整特征（15维：流速+梯度+涡度）
    
    在线适应:
    - 设置 online_adapt=True 启用
    - 每 adapt_interval 步使用模拟传感器数据微调PINN
    """
    
    ModeType = Literal["none", "oracle", "pinn_velocity", "pinn_full"]
    
    def __init__(
        self,
        env: gym.Env,
        pinn_predictor=None,
        mode: ModeType = "pinn_full",
        online_adapt: bool = False,
        adapt_interval: int = 10,
        sensor_noise_std: float = 0.05,
    ):
        """
        Args:
            env: 原始环境
            pinn_predictor: OceanPredictor实例（mode为pinn时必需）
            mode: 流场特征模式
            online_adapt: 是否启用在线适应
            adapt_interval: 在线适应间隔（步数）
            sensor_noise_std: 模拟传感器噪声标准差
        """
        super().__init__(env)
        
        self.pinn_predictor = pinn_predictor
        self.mode = mode
        self.online_adapt = online_adapt
        self.adapt_interval = adapt_interval
        self.sensor_noise_std = sensor_noise_std
        
        # 验证参数
        if mode in ["pinn_velocity", "pinn_full"] and pinn_predictor is None:
            raise ValueError(f"mode='{mode}' requires pinn_predictor")
        
        # 计算额外特征维度
        self._flow_feature_dim = self._get_flow_feature_dim()
        
        # 扩展观测空间
        original_shape = env.observation_space.shape
        new_dim = original_shape[0] + self._flow_feature_dim
        
        self.observation_space = spaces.Box(
            low=-np.inf,
            high=np.inf,
            shape=(new_dim,),
            dtype=np.float32,
        )
        
        # 步数计数器（用于在线适应）
        self._step_count = 0
    
    def _get_flow_feature_dim(self) -> int:
        """获取流场特征维度"""
        if self.mode == "none":
            return 0
        elif self.mode == "oracle":
            return 3  # u, v, w
        elif self.mode == "pinn_velocity":
            return 3  # u, v, w
        elif self.mode == "pinn_full":
            return 15  # velocity(3) + gradient(9) + vorticity(3)
        else:
            raise ValueError(f"Unknown mode: {self.mode}")
    
    def reset(self, **kwargs):
        """重置环境"""
        obs, info = self.env.reset(**kwargs)
        self._step_count = 0
        
        # 重置PINN在线适应状态
        if self.online_adapt and self.pinn_predictor is not None:
            self.pinn_predictor.reset_adaptation()
        
        return self.observation(obs), info
    
    def step(self, action):
        """执行动作"""
        obs, reward, terminated, truncated, info = self.env.step(action)
        self._step_count += 1
        
        # 在线适应
        if self.online_adapt and self._step_count % self.adapt_interval == 0:
            self._perform_online_adaptation()
        
        return self.observation(obs), reward, terminated, truncated, info
    
    def observation(self, obs: np.ndarray) -> np.ndarray:
        """
        扩展观测向量
        
        Args:
            obs: 原始观测
        
        Returns:
            扩展后的观测（包含流场特征）
        """
        if self.mode == "none":
            return obs
        
        # 获取当前位置和时间
        position = self._get_current_position()
        time = self._get_current_time()
        
        # 获取流场特征
        flow_features = self._get_flow_features(position, time)
        
        # 拼接
        extended_obs = np.concatenate([obs, flow_features])
        
        return extended_obs.astype(np.float32)
    
    def _get_current_position(self) -> np.ndarray:
        """获取AUV当前位置"""
        # 从底层环境获取位置
        if hasattr(self.env, 'vehicle'):
            return self.env.vehicle.position.copy()
        elif hasattr(self.env, 'unwrapped') and hasattr(self.env.unwrapped, 'vehicle'):
            return self.env.unwrapped.vehicle.position.copy()
        else:
            raise RuntimeError("Cannot access vehicle position from environment")
    
    def _get_current_time(self) -> float:
        """获取当前仿真时间"""
        if hasattr(self.env, 'current_time'):
            return self.env.current_time
        elif hasattr(self.env, 'unwrapped') and hasattr(self.env.unwrapped, 'current_time'):
            return self.env.unwrapped.current_time
        else:
            # 使用步数估算时间
            dt = getattr(self.env, 'dt', 0.1)
            return self._step_count * dt
    
    def _get_flow_features(self, position: np.ndarray, time: float) -> np.ndarray:
        """
        获取流场特征
        
        Args:
            position: AUV位置
            time: 当前时间
        
        Returns:
            流场特征向量
        """
        if self.mode == "oracle":
            # 直接从仿真环境读取真实流速
            return self._get_oracle_flow(position, time)
        
        elif self.mode == "pinn_velocity":
            # PINN预测的流速（3维）
            return self.pinn_predictor.predict_velocity(position, time)
        
        elif self.mode == "pinn_full":
            # PINN预测的完整特征（15维）
            return self.pinn_predictor.get_flow_features(
                position, time, 
                include_gradient=True, 
                include_vorticity=True
            )
        
        else:
            return np.array([])
    
    def _get_oracle_flow(self, position: np.ndarray, time: float) -> np.ndarray:
        """获取真实流速（Oracle模式）"""
        # 从底层环境的ocean获取
        if hasattr(self.env, 'ocean') and self.env.ocean is not None:
            return self.env.ocean.get_velocity(position, time)
        elif hasattr(self.env, 'unwrapped'):
            unwrapped = self.env.unwrapped
            if hasattr(unwrapped, 'ocean') and unwrapped.ocean is not None:
                return unwrapped.ocean.get_velocity(position, time)
        
        # 无法获取时返回零
        return np.zeros(3)
    
    def _perform_online_adaptation(self) -> None:
        """执行PINN在线适应"""
        if self.pinn_predictor is None:
            return
        
        position = self._get_current_position()
        time = self._get_current_time()
        
        # 模拟传感器测量（DVL/ADCP）
        true_velocity = self._get_oracle_flow(position, time)
        noise = np.random.randn(3) * self.sensor_noise_std
        measured_velocity = true_velocity + noise
        
        # 微调PINN
        self.pinn_predictor.online_adapt(
            position=position,
            time=time,
            measured_velocity=measured_velocity,
            n_steps=1,
        )
    
    def get_flow_feature_dim(self) -> int:
        """返回流场特征维度"""
        return self._flow_feature_dim
    
    def __repr__(self) -> str:
        return (
            f"PINNObservationWrapper("
            f"mode={self.mode}, "
            f"flow_dim={self._flow_feature_dim}, "
            f"online_adapt={self.online_adapt})"
        )
