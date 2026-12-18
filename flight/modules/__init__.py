"""FLIGHT neural modules subpackage."""

from flight.modules.dynamics import (
    FlyVisRetinotopicStem,
    HeterogeneousMultiTimescaleDynamics,
    LesionConfig,
)
from flight.modules.flight_net import FLIGHTNetwork
from flight.modules.plasticity import DopaminergicEligibilityPlasticity

__all__ = [
    "DopaminergicEligibilityPlasticity",
    "FLIGHTNetwork",
    "FlyVisRetinotopicStem",
    "HeterogeneousMultiTimescaleDynamics",
    "LesionConfig",
]
