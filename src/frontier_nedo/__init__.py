# SPDX-License-Identifier: Apache-2.0
"""Neural Deformation Optimizer (NeDO) for Frontier.

A ~110K-parameter mesh graph network that minimises the incremental potential of implicit
Euler from gradients alone, trained without data. Physics comes from energy terms written
in PyTorch (:mod:`frontier_nedo.energy`, :mod:`frontier_nedo.contact`); a scenario combines
bodies, terms and controls into a :class:`Problem`.

    from frontier.solvers import solve, build_problem
    from frontier_nedo import NeDO
"""

from __future__ import annotations

from .mesh import Body, Scene
from .problem import Problem
from .solver import NeDO

__all__ = ["Body", "NeDO", "Problem", "Scene"]
__version__ = "0.1.0"
