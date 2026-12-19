# SPDX-License-Identifier: Apache-2.0
"""Rod networks with per-element stiffness, clips and ties.

:class:`RodNetwork` is a discrete elastic rod (stretching and isotropic bending, no twist)
whose bends are explicit vertex triples, so several branches can leave one vertex and each
segment and bend has its own stiffness: a wire harness with a trunk and thinner branches,
a hose with a moulded shape, a cable bundle. :class:`Clips` hold rod vertices at anchors
and keep the rod tangent along the clip axis; anchors may follow a rigid motion.
:class:`Ties` join vertices of two rods (cable ties). All terms report their loads, so a
problem can expose reaction forces as signals.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import torch

from .energy import StepContext, _per_vertex, offset, rel, stretch
from .mesh import Scene
from .motion import RigidMotion


def chain_bends(chain: list[int]) -> list[tuple[int, int, int]]:
    """Bend triples ``(prev, mid, next)`` along a vertex chain."""
    return [(chain[i - 1], chain[i], chain[i + 1]) for i in range(1, len(chain) - 1)]


def binormal(x: torch.Tensor, bends: torch.Tensor, ctx: StepContext | None = None) -> torch.Tensor:
    """Curvature binormal ``kb = 2 e0 x e1 / (|e0||e1| + e0.e1)`` per bend; ``|kb| = 2
    tan(phi/2)`` for the turning angle ``phi``. With an origin in ``ctx``, from precise
    edge vectors (:func:`~frontier_nedo.energy.rel`)."""
    p, m, n = bends.T
    if ctx is not None and ctx.origin is not None:
        e0, e1 = rel(x, ctx, m, p), rel(x, ctx, n, m)
    else:
        e0, e1 = x[m] - x[p], x[n] - x[m]
    denom = e0.norm(dim=-1) * e1.norm(dim=-1) + (e0 * e1).sum(-1)
    return 2.0 * torch.linalg.cross(e0, e1) / denom.clamp_min(1e-12)[:, None]


class RodNetwork:
    """Discrete rod with per-segment ``EA`` and per-bend ``EI`` and rest curvature.

    ``E = sum_s 1/2 EA_s l0_s eps_s^2 + sum_b 1/2 EI_b (|kb_b| - |kb0_b|)^2 / lbar_b`` with
    Voronoi length ``lbar = (|e0| + |e1|) / 2``. For a circle of radius R this is ``1/2 EI /
    R^2`` per unit length (Bergou et al. 2008, eq. 3 with their ``l_i = 2 lbar``).

    ``ea_physical`` (N) is the real axial stiffness, used to report strain when the solve
    uses a reduced ``ea``; ``min_bend_radius`` (m) per bend is the allowed minimum (0: not
    checked, for example a breakout junction).
    """

    name = "rod_network"
    displacement = True

    def __init__(
        self,
        scene: Scene,
        segments: torch.Tensor,
        bends: torch.Tensor,
        ea: torch.Tensor,
        ei: torch.Tensor,
        rest_curvature: torch.Tensor | None = None,
        *,
        ea_physical: torch.Tensor | None = None,
        min_bend_radius: torch.Tensor | None = None,
    ) -> None:
        rest = scene.rest
        self.scene, self.segments, self.bends = scene, segments, bends
        self.length0 = (rest[segments[:, 1]] - rest[segments[:, 0]]).norm(dim=-1)
        self.ea, self.ei = ea, ei
        self.kappa0 = rest.new_zeros(bends.shape[0]) if rest_curvature is None else rest_curvature
        self.ea_physical = ea if ea_physical is None else ea_physical
        self.min_bend_radius = (
            rest.new_zeros(bends.shape[0]) if min_bend_radius is None else min_bend_radius
        )
        p, m, n = bends.T
        self.voronoi = 0.5 * ((rest[m] - rest[p]).norm(dim=-1) + (rest[n] - rest[m]).norm(dim=-1))

    def strain(self, x: torch.Tensor) -> torch.Tensor:
        s = self.segments
        return (x[s[:, 1]] - x[s[:, 0]]).norm(dim=-1) / self.length0.to(x.dtype) - 1.0

    def length(self, x: torch.Tensor) -> float:
        s = self.segments
        return float((x[s[:, 1]] - x[s[:, 0]]).norm(dim=-1).sum())

    def curvature(self, x: torch.Tensor) -> torch.Tensor:
        """Curvature per bend (1/m): turning angle over the Voronoi length."""
        kb = binormal(x, self.bends).norm(dim=-1)
        return 2.0 * torch.atan(0.5 * kb) / self.voronoi.to(x.dtype)

    def energy(self, x: torch.Tensor, ctx: StepContext) -> torch.Tensor:
        if ctx.origin is not None:
            s = self.segments
            dl = stretch(x, ctx, s[:, 0], s[:, 1], self.length0)[1]
            eps = dl / self.length0.to(x.dtype)
        else:
            eps = self.strain(x)
        e = 0.5 * (self.ea.to(x.dtype) * self.length0.to(x.dtype) * eps.square()).sum()
        if self.bends.numel():
            # (|kb| - k0)^2 expanded, so straight rest bends (k0 = 0) stay smooth at kb = 0
            kb2 = binormal(x, self.bends, ctx).square().sum(-1)
            k0 = self.kappa0.to(x.dtype)
            d2 = kb2 - 2.0 * k0 * (kb2 + 1e-30).sqrt() + k0.square()
            e = e + 0.5 * (self.ei.to(x.dtype) * d2 / self.voronoi.to(x.dtype)).sum()
        return e

    def axial_force(self, x: torch.Tensor) -> torch.Tensor:
        """Axial force per segment (N), tension positive."""
        return self.ea.to(x.dtype) * self.strain(x)

    def bend_radius_ratio(self, x: torch.Tensor) -> torch.Tensor:
        """Bend radius over the allowed minimum per checked bend (below 1 is a violation)."""
        checked = self.min_bend_radius > 0
        kappa = self.curvature(x)[checked]
        r_min = self.min_bend_radius[checked].to(x.dtype)
        return 1.0 / (kappa * r_min).clamp_min(1e-9)

    def min_bend_radius_ratio(self, x: torch.Tensor) -> float:
        ratio = self.bend_radius_ratio(x)
        return float(ratio.min()) if ratio.numel() else math.inf

    def smallest_bend_radius(self, x: torch.Tensor) -> float:
        """Smallest bend radius over the checked bends (m)."""
        checked = self.min_bend_radius > 0
        kappa = self.curvature(x)[checked]
        return float(1.0 / kappa.max().clamp_min(1e-9)) if kappa.numel() else math.inf

    def max_strain(self, x: torch.Tensor) -> float:
        return float((self.axial_force(x) / self.ea_physical.to(x.dtype)).abs().max())

    def fields(self, x: torch.Tensor, ctx: StepContext) -> dict[str, torch.Tensor]:
        force = self.axial_force(x)
        out = {
            "axial_force": _per_vertex(self.scene, self.segments, force),
            "axial_strain": _per_vertex(
                self.scene, self.segments, force / self.ea_physical.to(x.dtype)
            ),
        }
        if self.bends.numel():
            kappa = self.curvature(x)
            ratio = 1.0 / (kappa * self.min_bend_radius.to(x.dtype)).clamp_min(1e-6)
            ratio = torch.where(self.min_bend_radius > 0, ratio, torch.full_like(ratio, 1e6))
            curv = x.new_zeros(self.scene.vertex_count)
            curv.index_reduce_(0, self.bends[:, 1], kappa, "amax", include_self=False)
            rr = x.new_full((self.scene.vertex_count,), 1e6)
            rr.index_reduce_(0, self.bends[:, 1], ratio.clamp_max(1e6), "amin")
            out["curvature"] = curv
            out["bend_radius_ratio"] = rr.clamp_max(20.0)
        return out


@dataclass
class ClipSet:
    """Clips that hold rod vertices at anchors and align the rod with the clip axis.

    Per clip: the held vertex, its two neighbours along the rod, an anchor and an axis.
    ``k_hold`` (N/m) pulls the held vertex to the anchor; ``k_align`` (N/m) pulls the
    neighbours onto the axis line through the anchor, a rotational stiffness of about
    ``k_align l^2`` (N m/rad) for neighbour distance ``l``. With a ``motion`` the clips are
    mounted on a moving part.
    """

    name: str
    vertices: torch.Tensor  # (P,)
    neighbours: torch.Tensor  # (P, 2)
    anchors: torch.Tensor  # (P, 3) at t = 0
    axes: torch.Tensor  # (P, 3) at t = 0
    k_hold: float = 2.0e4
    k_align: float = 2.0e3
    motion: RigidMotion | None = None
    labels: list[str] = field(default_factory=list)

    def pose(self, t: float, like: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        a, ax = self.anchors.to(like), self.axes.to(like)
        if self.motion is None:
            return a, ax
        r, _ = self.motion.at(t, like)
        return self.motion.apply(a, t), ax @ r.T

    def parts(
        self, x: torch.Tensor, t: float, ctx: StepContext | None = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Hold offsets (P, 3) and lateral offsets of the neighbours (P, 2, 3); with an
        origin in ``ctx``, relative to the anchors in float64."""
        if ctx is not None and ctx.origin is not None:
            a, ax = self.pose(t, ctx.origin)
            ax = ax.to(x.dtype)
            hold = offset(x, ctx, self.vertices, a)
            rel = offset(x, ctx, self.neighbours, a[:, None])
        else:
            a, ax = self.pose(t, x)
            hold = x[self.vertices] - a
            rel = x[self.neighbours] - a[:, None]
        lateral = rel - (rel * ax[:, None]).sum(-1, keepdim=True) * ax[:, None]
        return hold, lateral

    def energy(self, x: torch.Tensor, ctx: StepContext) -> torch.Tensor:
        hold, lateral = self.parts(x, ctx.t, ctx)
        return 0.5 * self.k_hold * hold.square().sum() + 0.5 * self.k_align * lateral.square().sum()

    def reactions(self, x: torch.Tensor, t: float) -> torch.Tensor:
        """Force the rod puts on each clip (P, 3), N."""
        hold, lateral = self.parts(x, t)
        return self.k_hold * hold + self.k_align * lateral.sum(1)

    def loads(self, x: torch.Tensor, t: float) -> torch.Tensor:
        """Magnitude of the clip reaction per clip (N)."""
        return self.reactions(x, t).norm(dim=-1)


class Clips:
    """Energy term of one or more :class:`ClipSet`."""

    name = "clips"
    displacement = True

    def __init__(self, sets: list[ClipSet]) -> None:
        self.sets = sets

    def energy(self, x: torch.Tensor, ctx: StepContext) -> torch.Tensor:
        e = x.new_zeros(())
        for s in self.sets:
            e = e + s.energy(x, ctx)
        return e

    def loads(self, x: torch.Tensor, t: float) -> torch.Tensor:
        if not self.sets:
            return x.new_zeros(0)
        return torch.cat([s.loads(x, t) for s in self.sets])

    def labels(self) -> list[str]:
        out = []
        for s in self.sets:
            out += s.labels or [f"{s.name}/{i}" for i in range(int(s.vertices.numel()))]
        return out

    def fields(self, x: torch.Tensor, ctx: StepContext) -> dict[str, torch.Tensor]:
        out = x.new_zeros(x.shape[0])
        for s in self.sets:
            out[s.vertices] = s.loads(x, ctx.t)
        return {"clip_load": out}


class Ties:
    """Ties between rods: springs of finite rest length between vertex pairs."""

    name = "ties"
    displacement = True

    def __init__(self, pairs: torch.Tensor, rest_length: torch.Tensor, stiffness: float) -> None:
        self.pairs, self.l0, self.k = pairs, rest_length, stiffness

    def energy(self, x: torch.Tensor, ctx: StepContext) -> torch.Tensor:
        if not self.pairs.numel():
            return x.new_zeros(())
        if ctx.origin is not None:
            dl = stretch(x, ctx, self.pairs[:, 1], self.pairs[:, 0], self.l0)[1]
            return 0.5 * self.k * dl.square().sum()
        d = (x[self.pairs[:, 0]] - x[self.pairs[:, 1]]).norm(dim=-1)
        return 0.5 * self.k * (d - self.l0.to(x.dtype)).square().sum()

    def loads(self, x: torch.Tensor) -> torch.Tensor:
        d = (x[self.pairs[:, 0]] - x[self.pairs[:, 1]]).norm(dim=-1)
        return self.k * (d - self.l0.to(x.dtype)).abs()
