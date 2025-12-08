"""
Coverage reward component for Area Coverage task.

Rewards the agent for discovering new areas and penalizes
excessive revisiting of already covered areas.
"""

from typing import Any, Dict, List, Optional, Set

import numpy as np

from ....envs.rewards.reward_component import RewardComponent


class CoverageReward(RewardComponent):
    """
    Reward component for area coverage task.
    
    Provides rewards for:
    - Discovering new (uncovered) grid cells
    - Reaching coverage milestones
    - Completing full coverage
    
    Provides penalties for:
    - Revisiting already covered cells (optional)
    - Moving away from uncovered areas (optional)
    
    Configuration:
        - new_cell_reward: Reward per newly covered cell
        - revisit_penalty: Penalty per revisited cell
        - milestone_reward: Reward for reaching coverage milestones
        - completion_reward: Bonus reward for full coverage
        - direction_reward_weight: Weight for moving towards uncovered areas
        - coverage_milestones: List of milestone thresholds
    
    Example:
        reward = CoverageReward({
            'new_cell_reward': 1.0,
            'revisit_penalty': 0.1,
            'milestone_reward': 10.0,
            'completion_reward': 100.0,
        })
    """
    
    name = 'coverage'
    default_weight = 1.0
    description = "Rewards discovering new areas and coverage milestones"
    
    def _setup(self) -> None:
        # Core reward/penalty values
        self.new_cell_reward: float = self.config.get('new_cell_reward', 1.0)
        self.revisit_penalty: float = self.config.get('revisit_penalty', 0.1)
        
        # Milestone rewards
        self.milestone_reward: float = self.config.get('milestone_reward', 10.0)
        self.completion_reward: float = self.config.get('completion_reward', 100.0)
        self.target_coverage: float = self.config.get('target_coverage', 0.95)
        
        # Coverage milestones
        self.coverage_milestones: List[float] = self.config.get(
            'coverage_milestones', [0.25, 0.50, 0.75, 0.90]
        )
        
        # Direction-based reward (encourages moving towards uncovered)
        self.direction_reward_weight: float = self.config.get('direction_reward_weight', 0.2)
        
        # Progress-based shaping
        self.use_progress_shaping: bool = self.config.get('use_progress_shaping', True)
        self.progress_shaping_weight: float = self.config.get('progress_shaping_weight', 0.5)
        
        # Tracking state
        self.achieved_milestones: Set[float] = set()
        self.last_coverage_rate: float = 0.0
        self.completion_achieved: bool = False
    
    def reset(self) -> None:
        """Reset episode state."""
        self.achieved_milestones.clear()
        self.last_coverage_rate = 0.0
        self.completion_achieved = False
    
    def compute(
        self,
        state: Dict[str, Any],
        action: np.ndarray,
        next_state: Dict[str, Any]
    ) -> float:
        """
        Compute coverage reward.
        
        Expected next_state keys:
            - coverage_rate: Current coverage rate (0 to 1)
            - new_covered: Number of newly covered cells this step
            - revisited: Number of revisited cells this step
            - uncovered_direction: Direction to nearest uncovered area
            - velocity: AUV velocity (for direction reward)
        """
        reward = 0.0
        
        # Get coverage info
        current_coverage = next_state.get('coverage_rate', 0.0)
        new_covered = next_state.get('new_covered', 0)
        revisited = next_state.get('revisited', 0)
        
        # 1. Reward for newly covered cells
        reward += self.new_cell_reward * new_covered
        
        # 2. Penalty for revisiting (optional)
        if self.revisit_penalty > 0 and revisited > 0:
            reward -= self.revisit_penalty * revisited
        
        # 3. Milestone rewards
        for milestone in self.coverage_milestones:
            if milestone not in self.achieved_milestones and current_coverage >= milestone:
                self.achieved_milestones.add(milestone)
                reward += self.milestone_reward
        
        # 4. Completion reward
        if not self.completion_achieved and current_coverage >= self.target_coverage:
            self.completion_achieved = True
            reward += self.completion_reward
        
        # 5. Direction-based reward (moving towards uncovered areas)
        if self.direction_reward_weight > 0:
            direction_reward = self._compute_direction_reward(next_state)
            reward += self.direction_reward_weight * direction_reward
        
        # 6. Progress-based shaping (incremental coverage reward)
        if self.use_progress_shaping:
            coverage_gain = current_coverage - self.last_coverage_rate
            reward += self.progress_shaping_weight * coverage_gain * 100  # Scale up
        
        # Update tracking
        self.last_coverage_rate = current_coverage
        
        return reward
    
    def _compute_direction_reward(self, next_state: Dict[str, Any]) -> float:
        """
        Compute reward for moving towards uncovered areas.
        
        Returns positive reward when AUV moves towards uncovered areas,
        negative when moving away.
        """
        uncovered_dir = next_state.get('uncovered_direction', np.zeros(2))
        
        if np.linalg.norm(uncovered_dir) < 1e-6:
            return 0.0  # No uncovered areas or already at one
        
        # Get velocity direction
        velocity = next_state.get('velocity', np.zeros(6))
        if len(velocity) >= 2:
            vel_xy = velocity[:2]
            vel_norm = np.linalg.norm(vel_xy)
            
            if vel_norm > 0.1:  # Only reward if actually moving
                vel_direction = vel_xy / vel_norm
                # Dot product: 1 if aligned, -1 if opposite
                alignment = np.dot(vel_direction, uncovered_dir)
                return alignment
        
        return 0.0
    
    def get_info(self, next_state: Dict[str, Any]) -> Dict[str, Any]:
        """Get reward component info."""
        return {
            'coverage_rate': next_state.get('coverage_rate', 0.0),
            'new_covered': next_state.get('new_covered', 0),
            'revisited': next_state.get('revisited', 0),
            'achieved_milestones': list(self.achieved_milestones),
            'completion_achieved': self.completion_achieved,
        }
