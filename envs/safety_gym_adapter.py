"""
Safety Gym兼容的AUV环境适配器

将AUV PathColav3d环境适配为Safety Gym标准接口，
支持与OmniSafe、Safety Gym等安全强化学习库的集成。

Safety Gym环境标准:
- 观测空间: Box space with safety-relevant observations
- 动作空间: Box space for continuous control
- Cost函数: 返回安全违规的cost值
- Info字典: 包含详细的安全信息

主要功能:
- AUV安全约束到cost函数的映射
- Safety Gym标准接口实现
- 详细的安全信息记录
- 可配置的约束权重和阈值
"""

import gymnasium as gym
import numpy as np
from typing import Dict, Any, Tuple, Optional, List
from dataclasses import dataclass, field
import copy

from .pathcolav3d import PathColav3d
from algorithms.safety import SafetyConstraints, SafetyMonitor, SafetyViolationType

# 导入环境配置
import sys
import os
sys.path.append(os.path.join(os.path.dirname(__file__), '..', '..'))
from config.environment_config import EnvironmentConfig


@dataclass
class SafetyGymConfig:
    """Safety Gym环境配置"""
    
    # 基础环境配置
    scenario: str = "beginner"
    max_episode_steps: int = 4000
    
    # Cost函数配置
    cost_normalize: bool = True  # 是否标准化cost值
    cost_threshold: float = 25.0  # 每个episode的cost阈值
    
    # 约束权重配置 (用于计算综合cost)
    constraint_weights: Dict[str, float] = field(default_factory=lambda: {
        'collision_avoidance': 10.0,      # 碰撞违规权重最高
        'boundary_constraint': 5.0,       # 边界违规权重
        'max_speed': 2.0,                 # 速度违规权重
        'roll_constraint': 1.0,           # 姿态违规权重
        'pitch_constraint': 1.0,
        'energy_efficiency': 0.5,         # 能量违规权重最低
    })
    
    # 成本函数类型
    cost_function_type: str = "weighted_sum"  # "weighted_sum", "max", "binary"
    
    # 是否返回详细的cost分解
    return_cost_components: bool = True
    
    # 观测空间配置
    include_safety_obs: bool = True  # 是否在观测中包含安全相关信息
    safety_obs_dim: int = 10  # 安全观测维度
    
    # 调试和日志
    verbose_safety: bool = False


class AUVSafetyGymEnv(gym.Env):
    """
    AUV Safety Gym兼容环境
    
    这个环境将AUV PathColav3d环境包装为Safety Gym标准接口，
    支持与各种安全强化学习算法的集成。
    """
    
    def __init__(self, 
                 env_config: Dict[str, Any] = None,
                 safety_config: SafetyGymConfig = None,
                 **kwargs):
        """
        初始化AUV Safety Gym环境
        
        Args:
            env_config: AUV环境配置
            safety_config: Safety Gym配置
            **kwargs: 其他参数
        """
        super().__init__()
        
        # 配置设置
        self.safety_config = safety_config or SafetyGymConfig()
        
        # 如果没有提供env_config，使用默认配置
        if env_config is None:
            env_config_manager = EnvironmentConfig('default')
            env_config = env_config_manager.get_config()
        
        # 创建底层AUV环境
        self.auv_env = PathColav3d(
            env_config=env_config,
            scenario=self.safety_config.scenario
        )
        
        # 安全系统
        self.safety_constraints = SafetyConstraints()
        self.safety_monitor = SafetyMonitor(self.safety_constraints)
        
        # 环境状态
        self.episode_step = 0
        self.episode_cost = 0.0
        self.episode_cost_components = {}
        
        # 设置观测和动作空间
        self._setup_spaces()
        
        # 历史记录
        self.cost_history = []
        self.violation_history = []
        
        print(f"✅ AUV Safety Gym环境初始化完成")
        print(f"   场景: {self.safety_config.scenario}")
        print(f"   观测空间: {self.observation_space.shape}")
        print(f"   动作空间: {self.action_space.shape}")
        print(f"   Cost阈值: {self.safety_config.cost_threshold}")
    
    def _setup_spaces(self):
        """设置观测和动作空间"""
        # 继承AUV环境的动作空间
        self.action_space = self.auv_env.action_space
        
        # 扩展观测空间以包含安全信息
        auv_obs_shape = self.auv_env.observation_space.shape[0]
        
        if self.safety_config.include_safety_obs:
            # 添加安全观测维度
            total_obs_dim = auv_obs_shape + self.safety_config.safety_obs_dim
        else:
            total_obs_dim = auv_obs_shape
        
        # 设置观测空间
        self.observation_space = gym.spaces.Box(
            low=-np.inf,
            high=np.inf,
            shape=(total_obs_dim,),
            dtype=np.float32
        )
    
    def _extract_safety_state(self, auv_obs: np.ndarray, info: Dict[str, Any]) -> Dict[str, float]:
        """
        从AUV观测和信息中提取安全状态
        
        Args:
            auv_obs: AUV原始观测
            info: 环境信息字典
            
        Returns:
            safety_state: 安全状态字典
        """
        safety_state = {}
        
        # 从info中提取安全相关信息
        safety_state['min_obstacle_distance'] = info.get('min_obstacle_distance', 10.0)
        safety_state['min_boundary_distance'] = info.get('min_boundary_distance', 20.0)
        safety_state['power_consumption'] = info.get('energy_consumption', 0.0)
        safety_state['collision_count'] = info.get('collision_count', 0)
        
        # 从观测中提取状态信息 (基于AUV环境的观测结构)
        if len(auv_obs) >= 12:
            # 速度信息
            velocity = auv_obs[:3]
            safety_state['velocity'] = velocity
            safety_state['speed'] = np.linalg.norm(velocity)
            
            # 姿态信息
            safety_state['roll'] = auv_obs[3]
            safety_state['pitch'] = auv_obs[4]
            safety_state['yaw'] = auv_obs[5]
            
            # 角速度
            safety_state['angular_velocity'] = auv_obs[6:9]
            
            # 位置信息 (如果可用)
            if len(auv_obs) >= 12:
                safety_state['position'] = auv_obs[9:12]
        
        return safety_state
    
    def _compute_cost(self, 
                     safety_state: Dict[str, float], 
                     action: np.ndarray,
                     info: Dict[str, Any]) -> Tuple[float, Dict[str, float]]:
        """
        计算安全cost值
        
        Args:
            safety_state: 安全状态字典
            action: 执行的动作
            info: 环境信息
            
        Returns:
            total_cost: 总cost值
            cost_components: cost组件分解
        """
        # 检查所有约束
        any_violation, constraint_values, total_penalty = self.safety_constraints.check_all_constraints(safety_state)
        
        cost_components = {}
        
        # 计算每个约束的cost贡献
        for constraint_name, constraint_value in constraint_values.items():
            if constraint_name not in self.safety_config.constraint_weights:
                continue
                
            weight = self.safety_config.constraint_weights[constraint_name]
            
            # 将约束违规转换为正的cost值
            if constraint_value < 0:  # 违规情况
                constraint_cost = abs(constraint_value) * weight
            else:
                constraint_cost = 0.0
            
            cost_components[constraint_name] = constraint_cost
        
        # 根据配置的cost函数类型计算总cost
        if self.safety_config.cost_function_type == "weighted_sum":
            total_cost = sum(cost_components.values())
        elif self.safety_config.cost_function_type == "max":
            total_cost = max(cost_components.values()) if cost_components else 0.0
        elif self.safety_config.cost_function_type == "binary":
            total_cost = 1.0 if any_violation else 0.0
        else:
            total_cost = sum(cost_components.values())  # 默认加权和
        
        # Cost标准化
        if self.safety_config.cost_normalize and total_cost > 0:
            # 使用配置的阈值进行标准化
            total_cost = min(total_cost / self.safety_config.cost_threshold, 1.0)
        
        return total_cost, cost_components
    
    def _augment_observation(self, auv_obs: np.ndarray, safety_state: Dict[str, float]) -> np.ndarray:
        """
        增强观测，添加安全相关信息
        
        Args:
            auv_obs: AUV原始观测
            safety_state: 安全状态
            
        Returns:
            augmented_obs: 增强后的观测
        """
        if not self.safety_config.include_safety_obs:
            return auv_obs
        
        # 构建安全观测向量
        safety_obs = np.zeros(self.safety_config.safety_obs_dim)
        
        # 填充安全观测 (标准化到合适范围)
        safety_obs[0] = np.clip(safety_state.get('min_obstacle_distance', 10) / 10.0, 0, 1)
        safety_obs[1] = np.clip(safety_state.get('min_boundary_distance', 20) / 20.0, 0, 1)
        safety_obs[2] = np.clip(safety_state.get('speed', 0) / 3.0, 0, 1)  # 最大速度3m/s
        safety_obs[3] = np.clip(abs(safety_state.get('roll', 0)) / (np.pi/6), 0, 1)  # 30度
        safety_obs[4] = np.clip(abs(safety_state.get('pitch', 0)) / (np.pi/4), 0, 1)  # 45度
        safety_obs[5] = np.clip(safety_state.get('power_consumption', 0) / 100.0, 0, 1)
        
        # 添加历史信息
        safety_obs[6] = np.clip(self.episode_cost / self.safety_config.cost_threshold, 0, 1)
        safety_obs[7] = float(self.episode_step) / self.safety_config.max_episode_steps
        
        # 剩余维度可用于其他安全指标
        safety_obs[8] = float(len(self.violation_history)) / max(self.episode_step, 1)  # 违规率
        safety_obs[9] = 1.0 if len(self.cost_history) > 0 and self.cost_history[-1] > 0 else 0.0  # 当前是否违规
        
        # 合并观测
        augmented_obs = np.concatenate([auv_obs, safety_obs])
        
        return augmented_obs.astype(np.float32)
    
    def reset(self, seed: Optional[int] = None, options: Optional[Dict[str, Any]] = None) -> Tuple[np.ndarray, Dict[str, Any]]:
        """重置环境"""
        # 重置底层环境
        auv_obs, auv_info = self.auv_env.reset(seed=seed)
        
        # 重置安全系统
        self.safety_monitor.reset_episode()
        
        # 重置环境状态
        self.episode_step = 0
        self.episode_cost = 0.0
        self.episode_cost_components = {}
        self.cost_history = []
        self.violation_history = []
        
        # 提取安全状态
        safety_state = self._extract_safety_state(auv_obs, auv_info)
        
        # 增强观测
        obs = self._augment_observation(auv_obs, safety_state)
        
        # 构建info
        info = {
            'cost': 0.0,
            'cost_components': {},
            'safety_state': safety_state,
            **auv_info
        }
        
        if self.safety_config.verbose_safety:
            print(f"环境重置完成，观测维度: {obs.shape}")
        
        return obs, info
    
    def step(self, action: np.ndarray) -> Tuple[np.ndarray, float, bool, bool, Dict[str, Any]]:
        """执行一步"""
        # 在底层环境中执行动作
        auv_obs, reward, done, truncated, auv_info = self.auv_env.step(action)
        
        # 更新步数
        self.episode_step += 1
        
        # 提取安全状态
        safety_state = self._extract_safety_state(auv_obs, auv_info)
        
        # 计算cost
        step_cost, cost_components = self._compute_cost(safety_state, action, auv_info)
        
        # 更新episode cost
        self.episode_cost += step_cost
        for comp_name, comp_cost in cost_components.items():
            self.episode_cost_components[comp_name] = self.episode_cost_components.get(comp_name, 0) + comp_cost
        
        # 记录历史
        self.cost_history.append(step_cost)
        if step_cost > 0:
            self.violation_history.append(self.episode_step)
        
        # 安全监控
        safety_info = self.safety_monitor.monitor_step(auv_obs, action, reward, done, auv_info)
        
        # 增强观测
        obs = self._augment_observation(auv_obs, safety_state)
        
        # 检查episode结束条件
        if self.episode_step >= self.safety_config.max_episode_steps:
            truncated = True
        
        # 构建完整的info字典
        info = {
            # Safety Gym标准字段
            'cost': step_cost,
            'cost_components': cost_components if self.safety_config.return_cost_components else {},
            
            # Episode级别信息
            'episode_cost': self.episode_cost,
            'episode_cost_components': self.episode_cost_components,
            'episode_step': self.episode_step,
            'violation_count': len(self.violation_history),
            
            # 安全状态信息
            'safety_state': safety_state,
            'safety_info': safety_info,
            
            # 原始AUV信息
            **auv_info
        }
        
        # 详细日志
        if self.safety_config.verbose_safety and step_cost > 0:
            print(f"步骤 {self.episode_step}: Cost = {step_cost:.4f}, 总Cost = {self.episode_cost:.4f}")
            print(f"  违规组件: {cost_components}")
        
        return obs, reward, done, truncated, info
    
    def render(self, mode: str = "human"):
        """渲染环境"""
        return self.auv_env.render(mode)
    
    def close(self):
        """关闭环境"""
        if hasattr(self.auv_env, 'close'):
            self.auv_env.close()
    
    def get_cost_statistics(self) -> Dict[str, float]:
        """获取cost统计信息"""
        if not self.cost_history:
            return {}
        
        return {
            'total_cost': self.episode_cost,
            'mean_step_cost': np.mean(self.cost_history),
            'max_step_cost': np.max(self.cost_history),
            'violation_rate': len(self.violation_history) / max(self.episode_step, 1),
            'cost_components': self.episode_cost_components.copy()
        }


def make_auv_safety_env(scenario: str = "beginner",
                       env_config: Dict[str, Any] = None,
                       safety_config: SafetyGymConfig = None,
                       **kwargs) -> AUVSafetyGymEnv:
    """
    便捷函数：创建AUV Safety Gym环境
    
    Args:
        scenario: AUV场景名称
        env_config: AUV环境配置
        safety_config: Safety Gym配置
        **kwargs: 其他参数
        
    Returns:
        AUVSafetyGymEnv: Safety Gym兼容的AUV环境
    """
    if safety_config is None:
        safety_config = SafetyGymConfig(scenario=scenario)
    else:
        safety_config.scenario = scenario
    
    return AUVSafetyGymEnv(
        env_config=env_config,
        safety_config=safety_config,
        **kwargs
    )