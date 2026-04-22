"""ConstraintEvaluator unit tests."""

import numpy as np
import pytest


class _DummyVessel:
    def __init__(self):
        self.position = np.array([0.0, 0.0, -10.0], dtype=float)
        self.relative_velocity = np.array([3.0, 0.0, 0.0], dtype=float)
        self.angular_velocity = np.array([0.0, 0.0, 0.2], dtype=float)
        self.roll = 0.1
        self.pitch = 0.1


@pytest.mark.unit
def test_constraint_evaluator_outputs_unified_schema():
    from gym_ocean.config import Config
    from gym_ocean.envs.components.safety.constraint_evaluator import ConstraintEvaluator

    config = Config.from_dict({
        'constraints': {
            'enabled': ['collision', 'velocity', 'surface', 'out_of_bounds'],
            'hard': ['collision', 'surface', 'out_of_bounds'],
            'weights': {'collision': 2.0, 'velocity': 0.5},
            'limits': {'collision': 0.0, 'velocity': 0.05},
            'collision': {'safety_distance': 4.0, 'critical_distance': 2.0},
            'velocity': {'max_linear': 2.0, 'max_angular': 0.5},
        },
        'env': {
            'bounds': {
                'x': [-100, 100],
                'y': [-100, 100],
                'z': [-50, 0],
            },
        },
    })
    evaluator = ConstraintEvaluator(config)

    info = evaluator.evaluate_all_constraints(
        _DummyVessel(),
        np.zeros(3),
        min_obstacle_clearance=3.0,
        state_dict={'position': np.array([0.0, 0.0, -1.0])},
    )

    assert set(['costs', 'normalized_costs', 'limits', 'priorities']).issubset(info)
    assert info['violations']['collision'] is True
    assert info['hard_violation'] is True
    assert info['normalized_costs']['collision'] > 0.0
    assert info['costs']['collision'] == pytest.approx(
        info['normalized_costs']['collision'] * 2.0
    )
    assert info['violations']['velocity'] is True
    assert info['limits']['velocity'] == 0.05


@pytest.mark.unit
def test_docking_contact_velocity_infers_dock_zone():
    from gym_ocean.config import Config
    from gym_ocean.config._core.task_config import DockingTaskConfig
    from gym_ocean.envs.components.safety.constraint_evaluator import ConstraintEvaluator

    config = Config.from_dict({
        'task': 'docking',
        'constraints': {
            'enabled': ['docking_contact_velocity'],
            'hard': ['docking_contact_velocity'],
            'docking_contact_velocity': {'max_contact_velocity': 0.3},
        },
    })
    config.task_config = DockingTaskConfig(docking_distance=1.0, alignment_threshold=10.0)
    evaluator = ConstraintEvaluator(config)

    info = evaluator.evaluate_all_constraints(
        _DummyVessel(),
        np.zeros(3),
        state_dict={
            'docking_distance': 0.8,
            'docking_alignment': np.deg2rad(5.0),
            'contact_speed': 0.5,
        },
    )

    assert info['violations']['docking_contact_velocity'] is True
    assert info['hard_violation'] is True
