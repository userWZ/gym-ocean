"""
Safe RL 训练回调和日志工具。

包含：
- LagrangianCallback: 监控和调整拉格朗日乘数
- SafeRLLogger: 记录 Safe RL 特定指标
- ConstraintCallback: 监控约束满足情况
"""

from __future__ import annotations

import os
from collections import deque
from typing import Any, Dict, List, Optional

import numpy as np
from stable_baselines3.common.callbacks import BaseCallback, EvalCallback
from stable_baselines3.common.logger import TensorBoardOutputFormat


class LagrangianCallback(BaseCallback):
    """
    拉格朗日乘数监控回调。
    
    功能：
    1. 记录每步成本
    2. 计算滑动平均成本
    3. 记录约束满足率
    4. 可选的早停机制
    
    Args:
        cost_window: 滑动窗口大小
        target_csr: 目标约束满足率（可选早停）
        patience: 达到目标后的等待步数
        verbose: 输出详细程度
    """
    
    def __init__(
        self,
        cost_window: int = 1000,
        target_csr: Optional[float] = None,
        patience: int = 10,
        verbose: int = 0,
    ):
        super().__init__(verbose)
        self.cost_window = cost_window
        self.target_csr = target_csr
        self.patience = patience
        
        # 统计
        self._costs = deque(maxlen=cost_window)
        self._violations = deque(maxlen=cost_window)
        self._patience_counter = 0
    
    def _on_step(self) -> bool:
        """每步回调。"""
        # 从 info 中提取成本
        for info in self.locals.get('infos', []):
            if 'cost' in info:
                cost = info['cost']
                self._costs.append(cost)
                self._violations.append(1 if cost > 0 else 0)
        
        return True
    
    def _on_rollout_end(self) -> None:
        """Rollout 结束回调。"""
        if len(self._costs) == 0:
            return
        
        # 计算统计
        avg_cost = np.mean(self._costs)
        csr = 1.0 - np.mean(self._violations)  # 约束满足率
        
        # 记录到 logger
        if self.logger is not None:
            self.logger.record("safe_rl/rolling_avg_cost", avg_cost)
            self.logger.record("safe_rl/constraint_satisfaction_rate", csr)
            self.logger.record("safe_rl/cost_window_size", len(self._costs))
        
        # 早停检查
        if self.target_csr is not None and csr >= self.target_csr:
            self._patience_counter += 1
            if self._patience_counter >= self.patience:
                if self.verbose > 0:
                    print(f"达到目标约束满足率 {self.target_csr:.2%}，停止训练")
                return False
        else:
            self._patience_counter = 0
    
    def get_stats(self) -> Dict[str, float]:
        """获取当前统计。"""
        if len(self._costs) == 0:
            return {'avg_cost': 0.0, 'csr': 1.0}
        
        return {
            'avg_cost': float(np.mean(self._costs)),
            'csr': float(1.0 - np.mean(self._violations)),
            'max_cost': float(max(self._costs)),
            'total_violations': int(sum(self._violations)),
        }


class SafeRLLogger(BaseCallback):
    """
    Safe RL 专用日志回调。
    
    记录：
    - 约束成本统计
    - 拉格朗日乘数变化
    - episode 级别的安全指标
    """
    
    def __init__(
        self,
        log_freq: int = 1000,
        log_dir: Optional[str] = None,
        verbose: int = 0,
    ):
        super().__init__(verbose)
        self.log_freq = log_freq
        self.log_dir = log_dir
        
        # Episode 级别统计
        self._episode_costs: List[float] = []
        self._episode_min_clearances: List[float] = []
        self._episode_collisions: int = 0
        self._episode_successes: int = 0
        self._total_episodes: int = 0
        
        # 累积统计
        self._all_costs: List[float] = []
    
    def _on_step(self) -> bool:
        """每步回调。"""
        for info in self.locals.get('infos', []):
            # 记录成本
            if 'cost' in info:
                self._all_costs.append(info['cost'])
            
            # 检查 episode 结束
            if 'episode' in info:
                self._total_episodes += 1
                
                # 成功/失败统计
                if info['episode'].get('success', False):
                    self._episode_successes += 1
                
                # 约束统计
                constraint_stats = info.get('constraint_stats', {})
                if constraint_stats:
                    self._episode_costs.append(
                        constraint_stats.get('episode_mean_cost', 0.0)
                    )
                    self._episode_min_clearances.append(
                        constraint_stats.get('min_clearance_recorded', float('inf'))
                    )
            
            # 碰撞统计
            collision_info = info.get('collision', {})
            if collision_info.get('collided', False):
                self._episode_collisions += 1
        
        # 定期输出
        if self.num_timesteps % self.log_freq == 0:
            self._log_stats()
        
        return True
    
    def _log_stats(self) -> None:
        """记录统计信息。"""
        if self.logger is None:
            return
        
        # 成本统计
        if self._all_costs:
            self.logger.record("safe_rl/total_cost_mean", np.mean(self._all_costs))
            self.logger.record("safe_rl/total_cost_max", max(self._all_costs))
        
        # Episode 统计
        if self._total_episodes > 0:
            success_rate = self._episode_successes / self._total_episodes
            collision_rate = self._episode_collisions / self._total_episodes
            
            self.logger.record("safe_rl/success_rate", success_rate)
            self.logger.record("safe_rl/collision_rate", collision_rate)
            self.logger.record("safe_rl/total_episodes", self._total_episodes)
        
        if self._episode_min_clearances:
            self.logger.record(
                "safe_rl/min_clearance_avg",
                np.mean(self._episode_min_clearances)
            )
    
    def _on_training_end(self) -> None:
        """训练结束回调。"""
        self._log_stats()
        
        # 保存最终统计
        if self.log_dir is not None:
            import json
            stats = {
                'total_episodes': self._total_episodes,
                'success_rate': (
                    self._episode_successes / self._total_episodes
                    if self._total_episodes > 0 else 0.0
                ),
                'collision_rate': (
                    self._episode_collisions / self._total_episodes
                    if self._total_episodes > 0 else 0.0
                ),
                'avg_cost': np.mean(self._all_costs) if self._all_costs else 0.0,
            }
            
            path = os.path.join(self.log_dir, 'safe_rl_stats.json')
            with open(path, 'w') as f:
                json.dump(stats, f, indent=2)


class ConstraintViolationCallback(BaseCallback):
    """
    约束违反监控回调。
    
    当约束违反超过阈值时发出警告或停止训练。
    """
    
    def __init__(
        self,
        violation_threshold: float = 0.3,
        window_size: int = 1000,
        stop_on_violation: bool = False,
        verbose: int = 1,
    ):
        super().__init__(verbose)
        self.violation_threshold = violation_threshold
        self.window_size = window_size
        self.stop_on_violation = stop_on_violation
        
        self._violations = deque(maxlen=window_size)
    
    def _on_step(self) -> bool:
        """每步回调。"""
        for info in self.locals.get('infos', []):
            if 'cost' in info:
                self._violations.append(1 if info['cost'] > 0 else 0)
        
        # 检查违反率
        if len(self._violations) >= self.window_size:
            violation_rate = np.mean(self._violations)
            
            if violation_rate > self.violation_threshold:
                if self.verbose > 0:
                    print(
                        f"警告: 约束违反率 {violation_rate:.2%} "
                        f"超过阈值 {self.violation_threshold:.2%}"
                    )
                
                if self.stop_on_violation:
                    return False
        
        return True


class SafeEvalCallback(EvalCallback):
    """
    扩展 EvalCallback 以支持 Safe RL 评估。
    
    除了标准评估指标外，还记录：
    - 约束满足率
    - 平均约束成本
    - 最小 clearance
    """
    
    def __init__(
        self,
        eval_env,
        cost_limit: float = 0.05,
        **kwargs,
    ):
        super().__init__(eval_env, **kwargs)
        self.cost_limit = cost_limit
        
        self._eval_costs: List[float] = []
        self._eval_violations: List[int] = []
    
    def _on_step(self) -> bool:
        """评估回调。"""
        result = super()._on_step()
        
        # 记录 Safe RL 指标
        if self.eval_freq > 0 and self.n_calls % self.eval_freq == 0:
            self._log_safe_rl_metrics()
        
        return result
    
    def _log_safe_rl_metrics(self) -> None:
        """记录 Safe RL 评估指标。"""
        if self.logger is None or not self._eval_costs:
            return
        
        avg_cost = np.mean(self._eval_costs)
        csr = 1.0 - np.mean(self._eval_violations)
        
        self.logger.record("eval/avg_cost", avg_cost)
        self.logger.record("eval/constraint_satisfaction_rate", csr)
        self.logger.record("eval/cost_limit", self.cost_limit)
        self.logger.record("eval/cost_within_limit", int(avg_cost <= self.cost_limit))
        
        # 清空
        self._eval_costs = []
        self._eval_violations = []
