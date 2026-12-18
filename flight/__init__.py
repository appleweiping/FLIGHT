"""FLIGHT: Fly-Connectome Inhibition-Gated Heterogeneous Timescale Networks.

Compiles empirical Drosophila melanogaster connectomes (FlyWire v783 whole-brain
and FlyVis retinotopic optic lobe) with neurotransmitter Dale polarity (DSCC),
neuropil-stratified heterogeneous multi-timescale dynamics (HMTD), and
dopaminergic three-factor eligibility plasticity (DTEP).
"""

__version__ = "1.0.0"

from flight.connectome.compiler import ConnectomeSubstrate, DaleSignedConductanceCompiler
from flight.modules.dynamics import HeterogeneousMultiTimescaleDynamics
from flight.modules.plasticity import DopaminergicEligibilityPlasticity
from flight.modules.flight_net import FLIGHTNetwork

__all__ = [
    "ConnectomeSubstrate",
    "DaleSignedConductanceCompiler",
    "HeterogeneousMultiTimescaleDynamics",
    "DopaminergicEligibilityPlasticity",
    "FLIGHTNetwork",
]
