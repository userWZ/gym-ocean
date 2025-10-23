# Scenario Module Structure

This directory contains all scenario definitions for the gym-ocean environment, organized by category for better maintainability.

## Structure

```
scenarios/
├── __init__.py                 # Main exports
├── base.py                     # Base classes and utilities
├── training_scenarios.py       # Progressive difficulty training scenarios
├── moving_obstacles_scenarios.py # Scenarios with dynamic obstacles
├── special_mission_scenarios.py  # Real-world mission scenarios
├── test_scenarios.py           # Testing and debugging scenarios
└── scenario_generator.py       # Main generator integrating all scenarios
```

## Available Scenarios

### Training Scenarios
Progressive difficulty levels for learning:
- `beginner`: Basic path following, no obstacles
- `intermediate`: Path with some obstacles
- `proficient`: More obstacles, increased difficulty
- `advanced`: Random obstacle distribution
- `expert`: Maximum difficulty with ocean currents

### Moving Obstacles Scenarios
Dynamic obstacle patterns:
- `moving_linear`: Obstacles moving in straight lines
- `moving_circular`: Circular motion patterns
- `moving_random`: Random walk obstacles
- `moving_mixed`: Combination of movement patterns

### Special Mission Scenarios
Real-world inspired tasks:
- `energy_efficient`: Minimize energy consumption
- `time_critical`: Time-constrained missions
- `precision_tracking`: High-accuracy path following
- `search_and_rescue`: Area search patterns
- `inspection_task`: Close proximity inspection
- `emergency_surface`: Emergency ascent from depth

### Test Scenarios
For development and debugging:
- `test_path`: Simple predefined path
- `test_path_current`: Path with currents
- `test`: Path with single obstacle
- `test_current`: Full test with currents
- `horizontal`: Horizontal obstacle avoidance
- `vertical`: Vertical obstacle avoidance
- `deadend`: Complex 3D obstacle field

## Usage

```python
from gym_ocean.envs.scenarios import ScenarioGenerator

# Create generator with environment config
generator = ScenarioGenerator(env_config)

# Generate a specific scenario
scenario = generator.generate_scenario('intermediate')

# Get available scenarios
all_scenarios = generator.get_available_scenarios()

# Get scenarios by category
training_scenarios = generator.get_scenarios_by_category('Training')
```

## Adding New Scenarios

To add a new scenario:

1. Choose the appropriate category file or create a new one
2. Inherit from `BaseScenario` if creating a new category
3. Implement your scenario method returning a `ScenarioConfig`
4. Register it in `scenario_generator.py`

Example:
```python
def scenario_custom(self):
    config = self.create_basic_scenario()
    # Add your custom configuration
    return config
```