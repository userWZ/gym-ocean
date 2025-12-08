"""
TT-OA AUV implementation adapted for gym-ocean.

The model is based on the dynamics used in the TT_OA project and provides
an alternative vehicle option alongside NTNU and Remus100.
"""

from .tt_auv import TTAUV
from .tt_auv_config import TTAUVConfig
from .tt_auv_dynamics import TTAUVDynamics
from .tt_auv_actuators import TTAUVActuators

__all__ = [
    'TTAUV',
    'TTAUVConfig',
    'TTAUVDynamics',
    'TTAUVActuators',
]
