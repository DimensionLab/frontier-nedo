# SPDX-License-Identifier: Apache-2.0
"""Rigid motions over time and obstacles that follow them (a door on its hinge, a rolling
engine, a sliding seat).

A :class:`RigidMotion` maps a point ``p`` at rest to ``R(t) p + s(t)``. A
:class:`MovingObstacle` evaluates its signed distance in its own moving frame, so any
obstacle kind can rotate; friction against it uses the surface motion at the contact point.
Pinned vertices and clips can follow the same motion (a connector on the door).
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass, field

import torch

from .contact import Obstacle
from .energy import StepContext

#: relative tolerance of a time looked up in :attr:`RigidMotion.given`
GIVEN_T_TOL = 1e-9


@dataclass
class RigidMotion:
    """A rigid motion over time ``p -> R(t) p + s(t)``; ``fn(t)`` returns ``(R, s)``
    in float64 on the CPU.

    A deployed step has no clock: its problem gives the pose at the step's start and end
    as inputs and sets them in ``given`` (time -> ``(R, s)``, tensors), which win over ``fn``
    at those times (see ``Problem.inputs``)."""

    fn: Callable[[float], tuple[torch.Tensor, torch.Tensor]]
    given: dict[float, tuple[torch.Tensor, torch.Tensor]] | None = field(
        default=None, repr=False, compare=False
    )

    def pose(self, t: float) -> tuple[torch.Tensor, torch.Tensor]:
        """``(R, s)`` at ``t``: given, else ``fn(t)``."""
        for key, value in (self.given or {}).items():
            if abs(key - t) <= GIVEN_T_TOL * max(1.0, abs(t)):
                return value
        return self.fn(t)

    def at(self, t: float, like: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        r, s = self.pose(t)
        # convert on the CPU first: some devices (Apple MPS) have no float64
        return r.to(like.dtype).to(like.device), s.to(like.dtype).to(like.device)

    def apply(self, p: torch.Tensor, t: float) -> torch.Tensor:
        r, s = self.at(t, p)
        return p @ r.T + s

    def inverse(self, p: torch.Tensor, t: float) -> torch.Tensor:
        r, s = self.at(t, p)
        return (p - s) @ r


def hinge(
    pivot: tuple[float, float, float],
    axis: tuple[float, float, float],
    angle: Callable[[float], float],
) -> RigidMotion:
    """Rotation by ``angle(t)`` (rad) about a fixed axis through ``pivot`` (Rodrigues)."""
    a = torch.tensor(axis, dtype=torch.float64)
    a = a / a.norm()
    c = torch.tensor(pivot, dtype=torch.float64)
    k = torch.tensor(
        [[0.0, -a[2], a[1]], [a[2], 0.0, -a[0]], [-a[1], a[0], 0.0]], dtype=torch.float64
    )

    def fn(t: float) -> tuple[torch.Tensor, torch.Tensor]:
        th = angle(t)
        r = torch.eye(3, dtype=torch.float64) + math.sin(th) * k + (1 - math.cos(th)) * (k @ k)
        return r, c - r @ c

    return RigidMotion(fn)


def slide(direction: tuple[float, float, float], distance: Callable[[float], float]) -> RigidMotion:
    """Translation by ``distance(t)`` (m) along a fixed direction."""
    d = torch.tensor(direction, dtype=torch.float64)
    d = d / d.norm()
    eye = torch.eye(3, dtype=torch.float64)
    return RigidMotion(lambda t: (eye, d * distance(t)))


def path(points: list[tuple[float, float, float]], timing: Callable[[float], float]) -> RigidMotion:
    """Translation along a polyline through ``points`` (relative to the first), with
    ``timing(t)`` in [0, 1] the fraction of the path length covered at time ``t``."""
    pts = torch.tensor(points, dtype=torch.float64)
    seg = (pts[1:] - pts[:-1]).norm(dim=-1)
    cum = torch.cat((seg.new_zeros(1), seg.cumsum(0)))
    total = float(cum[-1])
    eye = torch.eye(3, dtype=torch.float64)

    def fn(t: float) -> tuple[torch.Tensor, torch.Tensor]:
        s = min(max(timing(t), 0.0), 1.0) * total
        k = min(int(torch.searchsorted(cum, torch.tensor(s), right=True)) - 1, len(seg) - 1)
        k = max(k, 0)
        frac = (s - float(cum[k])) / max(float(seg[k]), 1e-30)
        return eye, pts[k] + frac * (pts[k + 1] - pts[k]) - pts[0]

    return RigidMotion(fn)


def cycle(period: float) -> Callable[[float], float]:
    """0 -> 1 -> 0 over one period, with zero rate at both ends."""
    return lambda t: 0.5 * (1.0 - math.cos(2.0 * math.pi * min(max(t / period, 0.0), 1.0)))


class MovingObstacle(Obstacle):
    """An obstacle carried by a rigid motion; ``params`` describe it at rest."""

    def __init__(
        self, name: str, kind: str, params: dict[str, torch.Tensor | float], motion: RigidMotion
    ) -> None:
        super().__init__(name, kind, params)
        self.motion = motion

    def sdf(
        self,
        p: torch.Tensor,
        ctx: StepContext,
        previous: bool = False,
        base: torch.Tensor | None = None,
    ) -> torch.Tensor:
        t = ctx.t - ctx.h if previous else ctx.t
        if base is not None:
            # displacements from float64 ``base``: the rotation mixes coordinates, so the
            # moving frame is evaluated in float64 and only the distance is cast back
            q = self.motion.inverse(base + p.to(base.dtype), t)
            return super().sdf(q, ctx, previous).to(p.dtype)
        return super().sdf(self.motion.inverse(p, t), ctx, previous)

    def displacement(self, p: torch.Tensor, ctx: StepContext) -> torch.Tensor:
        """Motion over the step of the surface material point that was at ``p`` at the start
        of the step (the friction reference of a vertex in contact)."""
        return self.motion.apply(self.motion.inverse(p, ctx.t - ctx.h), ctx.t) - p
