# SPDX-License-Identifier: Apache-2.0
"""Contact and attachment terms for instruments, channels and threads.

- :class:`LumenContact`: vertices kept inside a union of tubes (a vessel tree, a pipe network,
  a cable conduit). The free space is the union, so the clearance is the *largest* tube
  clearance; :class:`~frontier_nedo.contact.ObstacleContact` takes the smallest, which is right
  for solid obstacles.
- :class:`SurfaceSampleContact`: contact of points inside surface triangles with obstacles.
  Vertex contact misses an instrument thinner than the mesh spacing.
- :class:`GraspSprings`: zero-length springs that attach vertices to a moving obstacle (a
  grasper jaw, a gripper finger) while a control is above zero.
- :class:`SlidingStitch`: points through which a rod may slide (suture bites, cable guides):
  ``k/2 * min_s dist(p, segment_s)^2`` over the rod's segments.
- :func:`penalty_forces`: the normal contact force per vertex of a cubic penalty term (N).

Each contact term takes a ``name``; lagged friction is stored under it, so two terms in one
problem must have different names.
"""

from __future__ import annotations

import torch

from .contact import Obstacle, ObstacleContact
from .energy import StepContext, rel


class LumenContact(ObstacleContact):
    """Cubic penalty and lagged friction keeping vertices inside a union of ``tube`` obstacles.

    ``distances`` is ``max_i (R_i - dist_i)``: the clearance in the tube that holds the vertex
    best. The tubes are rigid; they may translate with ``obstacle_offset/<name>``.
    """

    displacement = True

    def __init__(
        self,
        tubes: list[Obstacle],
        vertices: torch.Tensor,
        *,
        radius: float,
        stiffness: float,
        friction: float = 0.0,
        friction_velocity: float = 1e-3,
        name: str = "lumen_contact",
    ) -> None:
        super().__init__(
            tubes,
            vertices,
            radius=radius,
            stiffness=stiffness,
            friction=friction,
            friction_velocity=friction_velocity,
        )
        self.name = name

    def distances(self, x: torch.Tensor, ctx: StepContext, previous: bool = False) -> torch.Tensor:
        p = x[self.vertices]
        if not self.obstacles:
            return p.new_full((p.shape[0],), float("inf"))
        base = self.base(ctx)
        return torch.stack([o.sdf(p, ctx, previous, base) for o in self.obstacles]).max(0).values

    def lag(self, x: torch.Tensor, ctx: StepContext) -> None:
        if self.mu <= 0 or not self.obstacles:
            return
        p = x[self.vertices].detach().requires_grad_(True)
        base = self.base(ctx)
        with torch.enable_grad():
            d = torch.stack([o.sdf(p, ctx, base=base) for o in self.obstacles]).max(0).values
            (n,) = torch.autograd.grad(d.sum(), p)
        d = d.detach()
        ctx.lagged[f"{self.name}/load"] = 3 * self.k * (self.r - d).clamp_min(0).square()
        ctx.lagged[f"{self.name}/normal"] = torch.nn.functional.normalize(n, dim=-1)
        ctx.lagged[f"{self.name}/motion"] = x.new_zeros(p.shape)

    def nearest_tube(self, x: torch.Tensor, ctx: StepContext) -> torch.Tensor:
        """Index of the tube whose lumen holds each vertex best."""
        p = x[self.vertices]
        base = self.base(ctx)
        return torch.stack([o.sdf(p, ctx, base=base) for o in self.obstacles]).argmax(0)


def triangle_samples(density: int) -> torch.Tensor:
    """Barycentric weights ``(S, 3)`` of a regular grid on a triangle, corners left out."""
    rows = []
    for i in range(density + 1):
        for j in range(density + 1 - i):
            k = density - i - j
            if max(i, j, k) < density:
                rows.append((i / density, j / density, k / density))
    return torch.tensor(rows)


class SurfaceSampleContact:
    """Frictionless cubic-penalty contact of points inside surface triangles with obstacles.

    The points are fixed barycentric combinations of the triangle corners, so the contact force
    goes to the triangle's vertices. Use it with a vertex :class:`ObstacleContact` for the same
    obstacles: that term carries friction and the step bound.
    """

    displacement = True

    def __init__(
        self,
        obstacles: list[Obstacle],
        triangles: torch.Tensor,
        *,
        radius: float,
        stiffness: float,
        density: int = 3,
        name: str = "surface_samples",
    ) -> None:
        self.obstacles, self.triangles = obstacles, triangles
        self.r, self.k, self.name = radius, stiffness, name
        self.weights = triangle_samples(density).to(triangles.device)

    def points(self, x: torch.Tensor) -> torch.Tensor:
        corners = x[self.triangles]  # (F, 3, 3)
        return torch.einsum("sk,fkd->fsd", self.weights.to(x.dtype), corners).reshape(-1, 3)

    def distances(self, x: torch.Tensor, ctx: StepContext) -> torch.Tensor:
        p = self.points(x)
        base = None if ctx.origin is None else self.points(ctx.origin)
        return torch.stack([o.sdf(p, ctx, base=base) for o in self.obstacles]).min(0).values

    def energy(self, x: torch.Tensor, ctx: StepContext) -> torch.Tensor:
        k = self.k * float(ctx.controls.get("contact_scale", 1.0))  # type: ignore[arg-type]
        return k * (self.r - self.distances(x, ctx)).clamp_min(0).pow(3).sum()

    def force(self, x: torch.Tensor, ctx: StepContext) -> torch.Tensor:
        """Total contact force on the surface (N, ``(3,)``)."""
        with torch.enable_grad():
            xr = x.detach().requires_grad_(True)
            e = self.k * (self.r - self.distances(xr, ctx)).clamp_min(0).pow(3).sum()
            (g,) = torch.autograd.grad(e, xr)
        return -g.sum(0).detach()


class GraspSprings:
    """Zero-length springs from vertices to a closed grasper jaw (or gripper finger).

    The springs capture the vertex positions when the control ``grasp/<jaw>`` first becomes
    positive and then follow the obstacle's ``obstacle_offset/<jaw>``. ``stiffness`` (N/m per
    vertex) stands for jaw pressure and grip; the control scales it (0 open, 1 closed).
    """

    displacement = True  # anchors are captured from x_prev, in the unknowns' own form

    def __init__(
        self, jaw: str, vertices: torch.Tensor, stiffness: float, name: str = "grasp"
    ) -> None:
        self.jaw, self.vertices, self.k, self.name = jaw, vertices, stiffness, name
        self.captured: torch.Tensor | None = None
        self.captured_offset: torch.Tensor | None = None

    def _offset(self, ctx: StepContext, key: str, like: torch.Tensor) -> torch.Tensor:
        v = ctx.controls.get(f"{key}/{self.jaw}", 0.0)
        return torch.as_tensor(v, dtype=like.dtype, device=like.device).expand(3)

    def closure(self, ctx: StepContext) -> float:
        return float(ctx.controls.get(f"grasp/{self.jaw}", 0.0))  # type: ignore[arg-type]

    def anchors(self, x: torch.Tensor, ctx: StepContext) -> torch.Tensor | None:
        if self.closure(ctx) <= 0.0:
            return None
        if self.captured is None or self.captured_offset is None:
            self.captured = ctx.x_prev[self.vertices].detach().clone()
            self.captured_offset = self._offset(ctx, "obstacle_offset_prev", self.captured)
        moved = self._offset(ctx, "obstacle_offset", x) - self.captured_offset.to(x.dtype)
        return self.captured.to(x.dtype) + moved

    def reset(self) -> None:
        """Release the grip (a new rollout of the same problem starts open)."""
        self.captured = self.captured_offset = None

    def energy(self, x: torch.Tensor, ctx: StepContext) -> torch.Tensor:
        anchors = self.anchors(x, ctx)
        if anchors is None:
            return x.new_zeros(())
        d = x[self.vertices] - anchors
        return 0.5 * self.k * self.closure(ctx) * d.square().sum()

    def force(self, x: torch.Tensor, ctx: StepContext) -> torch.Tensor:
        """Total force the jaw applies (N, vector)."""
        anchors = self.anchors(x, ctx)
        if anchors is None:
            return x.new_zeros(3)
        return -(self.k * self.closure(ctx) * (x[self.vertices] - anchors)).sum(0)


class SlidingStitch:
    """Points through which a rod slides (suture bites, cable guides, catheter valves).

    ``points`` (B,) are vertices of another body, ``segments`` (S, 2) the rod's segments. Each
    point pulls the nearest point of the rod polyline onto itself with stiffness ``k`` (N/m).
    Squared distances keep the energy smooth at zero.
    """

    displacement = True

    def __init__(
        self, points: torch.Tensor, segments: torch.Tensor, stiffness: float, name: str = "stitch"
    ) -> None:
        self.points, self.segments, self.k, self.name = points, segments, stiffness, name

    def squared_distances(self, x: torch.Tensor, ctx: StepContext | None = None) -> torch.Tensor:
        if ctx is not None and ctx.origin is not None:
            # segment ends relative to each point, with the rest part in float64
            pts = self.points[:, None]
            a = rel(x, ctx, self.segments[:, 0][None], pts)  # (B, S, 3)
            ab = rel(x, ctx, self.segments[:, 1][None], self.segments[:, 0][None])
            s = ((-a * ab).sum(-1) / ab.square().sum(-1).clamp_min(1e-30)).clamp(0, 1)
            return (a + s[..., None] * ab).square().sum(-1).min(-1).values
        p = x[self.points][:, None]  # (B, 1, 3)
        a, b = x[self.segments[:, 0]][None], x[self.segments[:, 1]][None]  # (1, S, 3)
        ab = b - a
        s = (((p - a) * ab).sum(-1) / ab.square().sum(-1).clamp_min(1e-30)).clamp(0, 1)
        return (p - a - s[..., None] * ab).square().sum(-1).min(-1).values

    def energy(self, x: torch.Tensor, ctx: StepContext) -> torch.Tensor:
        return 0.5 * self.k * self.squared_distances(x, ctx).sum()


def penalty_forces(contact: ObstacleContact, x: torch.Tensor, ctx: StepContext) -> torch.Tensor:
    """Normal contact force on each contact vertex from the cubic penalty (N, ``(V, 3)``).

    Friction is left out: it is a lagged, step-dependent dissipative force.
    """
    with torch.enable_grad():
        xr = x.detach().requires_grad_(True)
        d = contact.distances(xr, ctx)
        e = contact.k * (contact.r - d).clamp_min(0).pow(3).sum()
        (g,) = torch.autograd.grad(e, xr)
    return -g[contact.vertices].detach()
