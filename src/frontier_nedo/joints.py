# SPDX-License-Identifier: Apache-2.0
"""Rigid bodies and joints on vertex unknowns: frames, ties, joint springs, dampers, limits.

NeDO's unknowns are vertex positions, so a rigid body is a *frame*: six vertices at
``c +- a_k r_k`` (centre of mass ``c``, principal axes ``r_k``) with mass ``m/6`` each. With
``a_k = sqrt(3 J_k / m)`` and ``J_k = tr(I)/2 - I_k`` the six point masses have exactly the
body's mass, centre of mass and inertia tensor ``I``. :class:`RigidFrames` keeps the 15
distances between them (a stiff spring each), so the frame moves rigidly.

Any point ``p`` fixed in the body is then a linear function of the frame vertices,
``p = sum_j w_j x_j`` with ``sum_j w_j = 1`` (:func:`frame_weights`): exact while the frame is
rigid. That makes most joint constraints *linear*: a collision vertex follows its frame, two
bodies share a point, a direction carried by one body equals one carried by the other.
:class:`LinearTies` holds such zero-sum combinations at their rest value with a quadratic
penalty. :class:`JointTerms` adds what is not linear: the joint coordinate (an angle about
the axis, a slide along it, a swing), its spring ``k/2 (q - q0)^2``, its implicit-Euler
damping potential ``c/(2h) (q - q_prev)^2`` (whose gradient is the force ``c (q - q_prev)/h``)
and cubic limit penalties ``k_l/3 max(0, q - upper)^3``, plus the prismatic joint's
perpendicular constraint. Every term reads displacements as well as positions.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from itertools import combinations

import torch

from .energy import StepContext, safe_norm, stretch

FRAME = 6
FRAME_PAIRS = torch.tensor(list(combinations(range(FRAME), 2)), dtype=torch.long)  # (15, 2)


def frame_layout(
    mass: float, inertia: torch.Tensor, min_half: float
) -> tuple[torch.Tensor, torch.Tensor]:
    """Principal axes (3, 3 columns) and half lengths (3,) of the frame of a rigid body of
    ``mass`` and ``inertia`` (3x3 about its centre of mass); half lengths below ``min_half``
    (a thin rod, a point mass) are raised to it, which adds inertia about those axes only."""
    inertia = 0.5 * (inertia.double() + inertia.double().T)
    moments, axes = torch.linalg.eigh(inertia)
    if torch.linalg.det(axes) < 0:
        axes[:, 2] = -axes[:, 2]
    second = (0.5 * moments.sum() - moments).clamp_min(0.0)  # J_k = int x_k^2 dm
    half = torch.sqrt(3.0 * second / max(mass, 1e-300)).clamp_min(min_half)
    return axes, half


def frame_points(com: torch.Tensor, axes: torch.Tensor, half: torch.Tensor) -> torch.Tensor:
    """The six frame vertices (6, 3) in the order +a0, -a0, +a1, -a1, +a2, -a2."""
    rows = []
    for k in range(3):
        d = half[k] * axes[:, k]
        rows += [com + d, com - d]
    return torch.stack(rows)


def frame_weights(
    points: torch.Tensor, com: torch.Tensor, axes: torch.Tensor, half: torch.Tensor
) -> torch.Tensor:
    """Weights (P, 6) with ``points = weights @ frame_points`` for points fixed in the body."""
    local = (points.double() - com.double()) @ axes.double()  # (P, 3) along the axes
    w = torch.full((points.shape[0], FRAME), 1.0 / FRAME, dtype=torch.float64)
    for k in range(3):
        w[:, 2 * k] += local[:, k] / (2.0 * half[k])
        w[:, 2 * k + 1] -= local[:, k] / (2.0 * half[k])
    return w


class RigidFrames:
    """Stiff springs on the 15 vertex pairs of each frame: ``k/2 (l - l0)^2`` per pair.

    ``frames`` (R, 6) vertex ids, ``stiffness`` (R,) N/m."""

    name = "rigid_frames"
    displacement = True

    def __init__(self, frames: torch.Tensor, rest: torch.Tensor, stiffness: torch.Tensor) -> None:
        self.frames = frames.long()
        pairs = self.frames[:, FRAME_PAIRS]  # (R, 15, 2)
        self.i, self.j = pairs[..., 0].reshape(-1), pairs[..., 1].reshape(-1)
        self.length0 = (rest[self.j].double() - rest[self.i].double()).norm(dim=-1)
        self.k = stiffness.double().repeat_interleave(FRAME_PAIRS.shape[0])

    def energy(self, x: torch.Tensor, ctx: StepContext) -> torch.Tensor:
        dl = stretch(x, ctx, self.i, self.j, self.length0.to(x.device))[1]
        return 0.5 * (self.k.to(x) * dl.square()).sum()

    def coupling_cells(self) -> list[torch.Tensor]:
        return [self.frames]


def combination(
    x: torch.Tensor, ctx: StepContext, index: torch.Tensor, weights: torch.Tensor
) -> torch.Tensor:
    """``sum_j w_j x_{index_j}`` as positions (C, 3); with an origin the rest part is summed
    in float64 first, so a zero-sum combination of 1 m coordinates keeps its precision."""
    w = weights.to(x)
    value = (w[..., None] * x[index]).sum(-2)
    if ctx.origin is None:
        return value
    rest = (weights.to(ctx.origin)[..., None] * ctx.origin[index]).sum(-2)
    return rest.to(x.dtype) + value


class LinearTies:
    """Zero-sum linear combinations of vertices held at their rest value:
    ``E = sum_c k_c/2 |sum_j w_cj x_{i_cj} - r_c|^2`` with ``r_c`` the rest value.

    A tie of a vertex to a frame has weights ``(1, -w_frame)``, two bodies sharing a point
    ``(w_A, -w_B)``. ``index`` (C, K) with ``weights`` (C, K), zero-padded; ``stiffness`` (C,)
    in N/m."""

    name = "ties"
    displacement = True

    def __init__(
        self,
        index: torch.Tensor,
        weights: torch.Tensor,
        stiffness: torch.Tensor,
        rest: torch.Tensor,
        label: str = "",
    ) -> None:
        self.index, self.weights = index.long(), weights.double()
        self.k = stiffness.double()
        self.value0 = (self.weights[..., None] * rest.double()[self.index]).sum(-2)
        if label:
            self.name = f"ties/{label}"

    def residual(self, x: torch.Tensor, ctx: StepContext) -> torch.Tensor:
        dev = x.device
        if ctx.origin is None:
            value = (self.weights.to(x)[..., None] * x[self.index.to(dev)]).sum(-2)
            return value - self.value0.to(x)
        # displacements: sum w (X + u) - sum w X = sum w u
        return (self.weights.to(x)[..., None] * x[self.index.to(dev)]).sum(-2)

    def energy(self, x: torch.Tensor, ctx: StepContext) -> torch.Tensor:
        r = self.residual(x, ctx)
        return 0.5 * (self.k.to(x) * r.square().sum(-1)).sum()

    def coupling_cells(self) -> list[torch.Tensor]:
        return [self.index]


@dataclass
class JointCoordinate:
    """One joint's coordinate and its spring, damper and limits, between frames A and B.

    ``kind``: ``revolute`` (angle about the axis carried by A), ``continuous`` (same, no
    limits), ``prismatic`` (slide of B's anchor along A's axis; also holds B on the axis) or
    ``spherical`` (a rotational spring on the relative rotation and a swing limit on the
    angle between the axes A and B carry). Direction vectors are zero-sum combinations of
    the 12 frame vertices ``index`` with weights (rows): ``axis_a``, ``axis_b``, ``ref_a``,
    ``ref_b``, ``ref2_a``, ``ref2_b`` (each ``P(o + L d) - P(o)`` of one frame) and
    ``offset`` (``P_B(o) - P_A(o)``)."""

    name: str
    kind: str
    index: torch.Tensor  # (12,)
    rows: dict[str, torch.Tensor]  # name -> (12,) weights
    length: float  # L: the lever of the direction vectors (m)
    stiffness: float = 0.0  # N m/rad or N/m
    damping: float = 0.0  # N m s/rad or N s/m
    rest: float = 0.0
    lower: float | None = None
    upper: float | None = None
    swing: float | None = None
    limit_stiffness: float = 0.0  # N m/rad^3 or N/m^3 (cubic penalty: E = k_l/3 d^3)
    constraint_stiffness: float = 0.0  # N/m, prismatic perpendicular offset
    control: str = ""  # control holding a target over time (driven joints)
    _w: torch.Tensor | None = field(default=None, repr=False)

    def vectors(self, x: torch.Tensor, ctx: StepContext) -> dict[str, torch.Tensor]:
        names = list(self.rows)
        if self._w is None:
            self._w = torch.stack([self.rows[n] for n in names])
        idx = self.index.to(x.device).expand(len(names), -1)
        out = combination(x, ctx, idx, self._w.to(x.device))
        return dict(zip(names, out.unbind(0), strict=True))

    def coordinate(self, x: torch.Tensor, ctx: StepContext) -> torch.Tensor:
        v = self.vectors(x, ctx)
        n = v["axis_a"] / safe_norm(v["axis_a"]).clamp_min(1e-30)
        if self.kind == "prismatic":
            return (v["offset"] * n).sum()
        if self.kind == "spherical":
            nb = v["axis_b"] / safe_norm(v["axis_b"]).clamp_min(1e-30)
            return torch.atan2(safe_norm(torch.linalg.cross(n, nb)), (n * nb).sum())
        ua = v["ref_a"] - (v["ref_a"] * n).sum() * n
        ub = v["ref_b"] - (v["ref_b"] * n).sum() * n
        return torch.atan2((torch.linalg.cross(ua, ub) * n).sum(), (ua * ub).sum())

    def _relative(self, v: dict[str, torch.Tensor]) -> torch.Tensor:
        """Differences of the directions B and A carry (3, 3): zero at rest."""
        return torch.stack(
            [v["axis_b"] - v["axis_a"], v["ref_b"] - v["ref_a"], v["ref2_b"] - v["ref2_a"]]
        )

    def energy(self, x: torch.Tensor, ctx: StepContext) -> torch.Tensor:
        e = x.new_zeros(())
        h = ctx.h
        if self.kind == "spherical":
            # isotropic rotational spring: sum over three directions |d_B - d_A|^2 / (4 L^2)
            # is |theta|^2 / 2 for a small relative rotation theta
            scale = 1.0 / (4.0 * self.length**2)
            rel = self._relative(self.vectors(x, ctx))
            if self.stiffness:
                e = e + self.stiffness * scale * rel.square().sum()
            if self.damping:
                rel0 = self._relative(self.vectors(ctx.x_prev.to(x), ctx)).detach()
                e = e + self.damping / h * scale * (rel - rel0).square().sum()
            if self.swing is not None and self.limit_stiffness:
                over = (self.coordinate(x, ctx) - self.swing).clamp_min(0.0)
                e = e + self.limit_stiffness / 3.0 * over**3
            return e
        q = self.coordinate(x, ctx)
        angular = self.kind in ("revolute", "continuous")
        target = ctx.controls.get(self.control, self.rest) if self.control else self.rest
        if self.stiffness:
            d = q - torch.as_tensor(target, dtype=x.dtype, device=x.device)
            if angular:
                d = torch.atan2(torch.sin(d), torch.cos(d))
            e = e + 0.5 * self.stiffness * d.square()
        if self.damping:
            dq = q - self.coordinate(ctx.x_prev.to(x), ctx).detach()
            if angular:
                dq = torch.atan2(torch.sin(dq), torch.cos(dq))
            e = e + 0.5 * self.damping / h * dq.square()
        if self.limit_stiffness and self.kind != "continuous":
            if self.upper is not None:
                e = e + self.limit_stiffness / 3.0 * (q - self.upper).clamp_min(0.0) ** 3
            if self.lower is not None:
                e = e + self.limit_stiffness / 3.0 * (self.lower - q).clamp_min(0.0) ** 3
        if self.kind == "prismatic" and self.constraint_stiffness:
            v = self.vectors(x, ctx)
            n = v["axis_a"] / safe_norm(v["axis_a"]).clamp_min(1e-30)
            perp = v["offset"] - (v["offset"] * n).sum() * n
            e = e + 0.5 * self.constraint_stiffness * perp.square().sum()
        return e


class JointTerms:
    """The joint coordinates of an articulated assembly (see :class:`JointCoordinate`)."""

    name = "joints"
    displacement = True

    def __init__(self, joints: list[JointCoordinate]) -> None:
        self.joints = joints

    def energy(self, x: torch.Tensor, ctx: StepContext) -> torch.Tensor:
        e = x.new_zeros(())
        for j in self.joints:
            e = e + j.energy(x, ctx)
        return e

    def coordinates(self, x: torch.Tensor, ctx: StepContext) -> dict[str, float]:
        """Joint coordinates in rad or m (swing for spherical joints)."""
        return {j.name: float(j.coordinate(x, ctx)) for j in self.joints}

    def coupling_cells(self) -> list[torch.Tensor]:
        if not self.joints:
            return []
        return [torch.stack([j.index for j in self.joints])]


def limit_stiffness(constraint_stiffness: float, length: float, angular: bool) -> float:
    """A cubic limit penalty as stiff, 0.01 rad (or 0.01 L) past the limit, as the joint's
    position constraint: ``k_l d^2 = k_c L^2 d`` at ``d = 0.01``."""
    if angular:
        return constraint_stiffness * length**2 / 0.01
    return constraint_stiffness / (0.01 * max(length, 1e-12))


def wrap(angle: float) -> float:
    return math.atan2(math.sin(angle), math.cos(angle))
