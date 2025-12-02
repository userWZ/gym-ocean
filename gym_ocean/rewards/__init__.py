"""
Reward components for gym-ocean environments.

This module provides composable reward components that can be combined
to create task-specific reward functions.

Reward Components:
    - TrackingReward: Path following accuracy
    - PositionTrackingReward: Station-keeping (hover)
    - TrajectoryTrackingReward: Time-parameterized tracking
    - ObstacleAvoidanceReward: Proximity penalty
    - SeafloorAvoidanceReward: Terrain avoidance
    - EnergyReward: Energy efficiency
    - EnergyEfficiencyReward: Progress-per-energy
    - SmoothnessReward: Control smoothness
    - ActionPenaltyReward: Control effort penalty
    - AngularVelocityReward: Angular stability
    - SafetyReward: Operational limits

Cost Components (for Safe RL):
    - CollisionCost: Collision constraint
    - EnergyCost: Energy constraint
    - VelocityCost: Velocity constraint
    - AttitudeCost: Attitude constraint
    - DepthCost: Depth constraint

Example:
    from gym_ocean.rewards import (
        TrackingReward,
        ObstacleAvoidanceReward,
        EnergyReward,
        RewardComposer
    )

    # Create reward composer with multiple components
    composer = RewardComposer([
        (TrackingReward(), 1.0),
        (ObstacleAvoidanceReward(), 0.5),
        (EnergyReward(), 0.1),
    ])

    # Use in environment step
    reward, info = composer.compute(state, action, next_state)
"""

# Re-export base classes from core
from ..core.reward_component import (
    RewardComponent,
    RewardComposer,
    CostComponent,
    CostComposer,
    RewardComponentConfig,
)

# Tracking rewards
from .tracking import (
    TrackingReward,
    PositionTrackingReward,
    TrajectoryTrackingReward,
)

# Obstacle avoidance
from .obstacle_avoidance import (
    ObstacleAvoidanceReward,
    CollisionCost,
    SeafloorAvoidanceReward,
)

# Energy rewards
from .energy import (
    EnergyReward,
    EnergyCost,
    EnergyEfficiencyReward,
)

# Smoothness rewards
from .smoothness import (
    SmoothnessReward,
    ActionPenaltyReward,
    AngularVelocityReward,
    RollStabilityReward,
    RudderUsageReward,
    ElevatorUsageReward,
    ControlUsageReward,
)

# Safety rewards
from .safety import (
    SafetyReward,
    VelocityCost,
    AttitudeCost,
    DepthCost,
)

# Registry of all available components
REWARD_COMPONENTS = {
    'tracking': TrackingReward,
    'position_tracking': PositionTrackingReward,
    'trajectory_tracking': TrajectoryTrackingReward,
    'obstacle_avoidance': ObstacleAvoidanceReward,
    'seafloor_avoidance': SeafloorAvoidanceReward,
    'energy': EnergyReward,
    'energy_efficiency': EnergyEfficiencyReward,
    'smoothness': SmoothnessReward,
    'action_penalty': ActionPenaltyReward,
    'angular_velocity': AngularVelocityReward,
    'roll_stability': RollStabilityReward,
    'rudder_usage': RudderUsageReward,
    'elevator_usage': ElevatorUsageReward,
    'control_usage': ControlUsageReward,
    'safety': SafetyReward,
}

COST_COMPONENTS = {
    'collision': CollisionCost,
    'energy': EnergyCost,
    'velocity': VelocityCost,
    'attitude': AttitudeCost,
    'depth': DepthCost,
}


def get_reward_component(name: str, config: dict = None) -> RewardComponent:
    """
    Get a reward component by name.

    Args:
        name: Component name
        config: Component configuration

    Returns:
        RewardComponent instance

    Raises:
        ValueError: If component not found
    """
    if name not in REWARD_COMPONENTS:
        available = list(REWARD_COMPONENTS.keys())
        raise ValueError(f"Unknown reward component: {name}. Available: {available}")

    return REWARD_COMPONENTS[name](config)


def get_cost_component(name: str, config: dict = None) -> CostComponent:
    """
    Get a cost component by name.

    Args:
        name: Component name
        config: Component configuration

    Returns:
        CostComponent instance

    Raises:
        ValueError: If component not found
    """
    if name not in COST_COMPONENTS:
        available = list(COST_COMPONENTS.keys())
        raise ValueError(f"Unknown cost component: {name}. Available: {available}")

    return COST_COMPONENTS[name](config)


def create_reward_composer(
    components: list,
    weights: dict = None,
    configs: dict = None
) -> RewardComposer:
    """
    Create a RewardComposer from component names.

    Args:
        components: List of component names
        weights: Dict of name -> weight (optional)
        configs: Dict of name -> config (optional)

    Returns:
        RewardComposer instance

    Example:
        composer = create_reward_composer(
            components=['tracking', 'obstacle_avoidance', 'energy'],
            weights={'tracking': 1.0, 'obstacle_avoidance': 0.5, 'energy': 0.1}
        )
    """
    weights = weights or {}
    configs = configs or {}

    composer = RewardComposer()

    for name in components:
        config = configs.get(name, {})
        component = get_reward_component(name, config)
        weight = weights.get(name, component.default_weight)
        composer.add_component(component, weight)

    return composer


def create_cost_composer(
    components: list,
    configs: dict = None
) -> CostComposer:
    """
    Create a CostComposer from component names.

    Args:
        components: List of component names
        configs: Dict of name -> config (optional)

    Returns:
        CostComposer instance
    """
    configs = configs or {}
    composer = CostComposer()

    for name in components:
        config = configs.get(name, {})
        component = get_cost_component(name, config)
        composer.add_component(component)

    return composer


__all__ = [
    # Base classes
    'RewardComponent',
    'RewardComposer',
    'CostComponent',
    'CostComposer',
    'RewardComponentConfig',

    # Tracking
    'TrackingReward',
    'PositionTrackingReward',
    'TrajectoryTrackingReward',

    # Obstacle avoidance
    'ObstacleAvoidanceReward',
    'CollisionCost',
    'SeafloorAvoidanceReward',

    # Energy
    'EnergyReward',
    'EnergyCost',
    'EnergyEfficiencyReward',

    # Smoothness
    'SmoothnessReward',
    'ActionPenaltyReward',
    'AngularVelocityReward',
    'RollStabilityReward',
    'RudderUsageReward',
    'ElevatorUsageReward',
    'ControlUsageReward',

    # Safety
    'SafetyReward',
    'VelocityCost',
    'AttitudeCost',
    'DepthCost',

    # Registries
    'REWARD_COMPONENTS',
    'COST_COMPONENTS',

    # Factory functions
    'get_reward_component',
    'get_cost_component',
    'create_reward_composer',
    'create_cost_composer',
]
