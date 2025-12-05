"""
Utility modules for gym-ocean AUV simulation.

Submodules:
    - visualization: 3D environment rendering, real-time monitoring
    - geomutils: Coordinate transformations and rotation matrices
    - QPMI: Path interpolation
    - controllers: PID controllers
    - energy_analysis: Energy consumption analysis

Note: Terrain functionality has been moved to gym_ocean.environment.terrain
"""

from .geomutils import ssa, Rzyx, Tzyx, J, S_skew, move_to_CO
from .QPMI import QPMI
from .controllers import PI, PID


__all__ = [
    'ssa', 'Rzyx', 'Tzyx', 'J', 'S_skew', 'move_to_CO',
    'PI', 'PID', 'QPMI'
]
