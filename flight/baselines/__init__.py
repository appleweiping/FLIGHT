"""Comparison baselines subpackage."""

from flight.baselines.connectome_competitors import (
    ConnectomeXBaseline,
    FlyGMGraphNet,
    FlyVisDMNBaseline,
    MaleCNSUnsignedRNN,
)
from flight.baselines.deep_bio_baselines import (
    BioESNBaseline,
    CfCLiquidBaseline,
    DeiTCompactBaseline,
    LIFSNNBaseline,
    ResNetCompactBaseline,
)

__all__ = [
    "BioESNBaseline",
    "CfCLiquidBaseline",
    "ConnectomeXBaseline",
    "DeiTCompactBaseline",
    "FlyGMGraphNet",
    "FlyVisDMNBaseline",
    "LIFSNNBaseline",
    "MaleCNSUnsignedRNN",
    "ResNetCompactBaseline",
]
