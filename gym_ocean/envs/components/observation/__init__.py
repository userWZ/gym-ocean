"""Observation building, sensors, and feature extraction."""

from ._base import BaseSensorConfig
from .forward_looking_sonar import ForwardLookingSonar, FLSConfig
from .acoustic_beacon import AcousticBeacon, AcousticBeaconConfig
from .dvl import DVL, DVLConfig
from .observation_utils import (
    NormalizationConfig,
    DEFAULT_NORM,
    normalize_vehicle_state,
    normalize_current_velocity,
    normalize_heading_errors,
    normalize_energy_state,
)

__all__ = [
    'BaseSensorConfig',
    'ForwardLookingSonar',
    'FLSConfig',
    'AcousticBeacon',
    'AcousticBeaconConfig',
    'DVL',
    'DVLConfig',
    'NormalizationConfig',
    'DEFAULT_NORM',
    'normalize_vehicle_state',
    'normalize_current_velocity',
    'normalize_heading_errors',
    'normalize_energy_state',
]
