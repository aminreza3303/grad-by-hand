"""Scalar reverse-mode differentiation and a reproducible XOR experiment."""

from .engine import Scalar
from .xor import train

__all__ = ["Scalar", "train"]
