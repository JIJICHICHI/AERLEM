"""AERLEM: adaptive evidence routing and local expression modeling."""

from .model import AERLEM
from .losses import AERLEMLoss

__all__ = ["AERLEM", "AERLEMLoss"]
__version__ = "1.0.0"
