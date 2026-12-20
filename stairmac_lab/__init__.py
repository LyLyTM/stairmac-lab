"""Exact simulation of alternating pair product formulas for staircase
Macdonald polynomials (arXiv:2612.27794)."""

from .core import *  # noqa: F401,F403
from . import core as _core

__all__ = list(_core.__all__)
__version__ = "0.1.0"
