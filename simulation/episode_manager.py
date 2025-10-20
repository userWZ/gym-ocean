"""
Episode lifecycle management.

Handles episode initialization, termination conditions, and state tracking.
"""

from typing import Any, Dict, Optional

import numpy as np


class EpisodeManager:
    """
    Manages the lifecycle of training episodes.
    
    Responsibilities:
    - Episode initialization and reset
    - Step counting and time tracking
    - Termination condition checking
    - Episode statistics collection
    - History management
    """
    
    def __init__(self, config: Dict[str, Any]):
        """
        Initialize episode manager.
        
        Args:
            config: Configuration dictionary containing:
                - max_steps: Maximum steps per episode
                - min_reward: Minimum cumulative reward before truncation
                - history_size: Size of rolling history buffer (0 = unlimited)
        """
        self.max_steps = config.get('max_t_steps', 2000)
        self.min_reward = config.get('min_reward', -50.0)
        self.history_size = config.get('history_size', 0)  # 0 means unlimited
        
        # Episode state
        self.step_count = 0
        self.cumulative_reward = 0.0
        self.episode_count = 0
        
        # History tracking
        self.state_history = []
        self.action_history = []
        self.reward_history = []
        self.observation_history = []
        
        # Episode statistics
        self.episode_rewards = []
        self.episode_lengths = []
        self.success_count = 0
        
    def reset(self) -> Dict[str, Any]:
        """
        Reset episode manager for a new episode.
        
        Returns:
            Episode initialization info
        """
        self.step_count = 0
        self.cumulative_reward = 0.0
        self.episode_count += 1
        
        # Clear or manage history
        if self.history_size > 0:
            # Use circular buffer (not implemented yet, just clear for now)
            self.state_history = []
            self.action_history = []
            self.reward_history = []
            self.observation_history = []
        else:
            # Unlimited history - clear each episode
            self.state_history = []
            self.action_history = []
            self.reward_history = []
            self.observation_history = []
        
        return {
            'episode': self.episode_count,
            'step': self.step_count,
        }
    
    def step(
        self,
        state: np.ndarray,
        action: np.ndarray,
        reward: float,
        observation: np.ndarray
    ) -> Dict[str, Any]:
        """
        Record a single step.
        
        Args:
            state: Vehicle state vector
            action: Action taken
            reward: Reward received
            observation: Observation vector
            
        Returns:
            Step information dictionary
        """
        self.step_count += 1
        self.cumulative_reward += reward
        
        # Store history
        self.state_history.append(state.copy())
        self.action_history.append(action.copy())
        self.reward_history.append(reward)
        self.observation_history.append(observation.copy())
        
        return {
            'step': self.step_count,
            'cumulative_reward': self.cumulative_reward,
        }
    
    def check_truncation(self) -> bool:
        """
        Check if episode should be truncated.
        
        Returns:
            True if episode should be truncated
        """
        # Check maximum steps
        if self.step_count >= self.max_steps:
            return True
        
        # Check minimum reward threshold
        if self.cumulative_reward < self.min_reward:
            return True
        
        return False
    
    def finalize_episode(self, success: bool) -> Dict[str, Any]:
        """
        Finalize episode and collect statistics.
        
        Args:
            success: Whether episode ended successfully
            
        Returns:
            Episode summary statistics
        """
        self.episode_rewards.append(self.cumulative_reward)
        self.episode_lengths.append(self.step_count)
        
        if success:
            self.success_count += 1
        
        return {
            'episode': self.episode_count,
            'steps': self.step_count,
            'reward': self.cumulative_reward,
            'success': success,
            'success_rate': self.success_count / self.episode_count,
        }
    
    def get_history(self) -> Dict[str, np.ndarray]:
        """
        Get episode history.
        
        Returns:
            Dictionary containing history arrays
        """
        return {
            'states': np.array(self.state_history),
            'actions': np.array(self.action_history),
            'rewards': np.array(self.reward_history),
            'observations': np.array(self.observation_history),
        }
    
    def get_statistics(self) -> Dict[str, Any]:
        """
        Get episode statistics.
        
        Returns:
            Statistics dictionary
        """
        if len(self.episode_rewards) == 0:
            return {
                'episode_count': 0,
                'mean_reward': 0.0,
                'mean_length': 0.0,
                'success_rate': 0.0,
            }
        
        return {
            'episode_count': self.episode_count,
            'mean_reward': np.mean(self.episode_rewards),
            'std_reward': np.std(self.episode_rewards),
            'mean_length': np.mean(self.episode_lengths),
            'std_length': np.std(self.episode_lengths),
            'success_rate': self.success_count / self.episode_count,
            'last_reward': self.episode_rewards[-1] if self.episode_rewards else 0.0,
        }

