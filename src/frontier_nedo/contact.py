# SPDX-License-Identifier: Apache-2.0
"""Contact: kinematic obstacles, body-body and self contact, friction, safe step bounds.

Contact is an energy like any other: a cubic penalty ``k (r - d)^3`` for every pair closer
than the activation distance ``r``, plus smoothed Coulomb friction with lagged normal loads.
The solver also asks for a per-vertex *step bound*: no vertex moves further than a fraction
of its clearance in one iteration, so surfaces that start apart cannot pass through each
other between detections (a conservative displacement bound).
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import torch

from .energy import StepContext, rel, safe_norm
from .mesh import Scene

# ---------------------------------------------------------------------------------------
# geometry primitives (all differentiable with torch autograd)


def closest_on_triangle(
    p: torch.Tensor, a: torch.Tensor, b: torch.Tensor, c: torch.Tensor
) -> torch.Tensor:
    """Closest point on triangles ``abc`` to points ``p`` (Ericson, region tests)."""
    ab, ac, ap = b - a, c - a, p - a
    d1, d2 = (ab * ap).sum(-1), (ac * ap).sum(-1)
    bp = p - b
    d3, d4 = (ab * bp).sum(-1), (ac * bp).sum(-1)
    cp = p - c
    d5, d6 = (ab * cp).sum(-1), (ac * cp).sum(-1)
    va = d3 * d6 - d5 * d4
    vb = d5 * d2 - d1 * d6
    vc = d1 * d4 - d3 * d2
    eps = 1e-30
    denom = va + vb + vc
    denom = torch.where(denom.abs() < eps, torch.full_like(denom, eps), denom)
    v_in, w_in = vb / denom, vc / denom
    q = a + ab * v_in[..., None] + ac * w_in[..., None]
    # edge regions
    v_ab = d1 / torch.where((d1 - d3).abs() < eps, torch.full_like(d1, eps), d1 - d3)
    q = torch.where(((vc <= 0) & (d1 >= 0) & (d3 <= 0))[..., None], a + ab * v_ab[..., None], q)
    w_ac = d2 / torch.where((d2 - d6).abs() < eps, torch.full_like(d2, eps), d2 - d6)
    q = torch.where(((vb <= 0) & (d2 >= 0) & (d6 <= 0))[..., None], a + ac * w_ac[..., None], q)
    num, den = d4 - d3, (d4 - d3) + (d5 - d6)
    w_bc = num / torch.where(den.abs() < eps, torch.full_like(den, eps), den)
    q = torch.where(
        ((va <= 0) & (num >= 0) & ((d5 - d6) >= 0))[..., None], b + (c - b) * w_bc[..., None], q
    )
    # vertex regions
    q = torch.where(((d1 <= 0) & (d2 <= 0))[..., None], a, q)
    q = torch.where(((d3 >= 0) & (d4 <= d3))[..., None], b, q)
    q = torch.where(((d6 >= 0) & (d5 <= d6))[..., None], c, q)
    return q


def segment_segment(p1, q1, p2, q2) -> tuple[torch.Tensor, torch.Tensor]:
    """Closest points between segments ``p1q1`` and ``p2q2`` (Ericson 5.1.9)."""
    d1, d2, r = q1 - p1, q2 - p2, p1 - p2
    a, e, f = (d1 * d1).sum(-1), (d2 * d2).sum(-1), (d2 * r).sum(-1)
    c, b = (d1 * r).sum(-1), (d1 * d2).sum(-1)
    denom = (a * e - b * b).clamp_min(1e-30)
    s = ((b * f - c * e) / denom).clamp(0, 1)
    t = (b * s + f) / e.clamp_min(1e-30)
    s = torch.where(t < 0, (-c / a.clamp_min(1e-30)).clamp(0, 1), s)
    s = torch.where(t > 1, ((b - c) / a.clamp_min(1e-30)).clamp(0, 1), s)
    t = t.clamp(0, 1)
    return p1 + d1 * s[..., None], p2 + d2 * t[..., None]


def _cells(points: torch.Tensor, size: float) -> torch.Tensor:
    return torch.floor(points / size).long()


def _key(cells: torch.Tensor) -> torch.Tensor:
    c = cells + (1 << 20)
    return (c[..., 0] << 42) | (c[..., 1] << 21) | c[..., 2]


def box_point_pairs(
    points: torch.Tensor, lo: torch.Tensor, hi: torch.Tensor, size: float, max_span: int = 6
) -> tuple[torch.Tensor, torch.Tensor]:
    """Pairs ``(point, box)`` with the point inside the axis-aligned box, by spatial hashing.

    Boxes spanning more than ``max_span`` cells along an axis are tested by brute force.
    """
    device = points.device
    clo, chi = _cells(lo, size), _cells(hi, size)
    span = chi - clo + 1
    big = (span > max_span).any(-1)
    small_ids = torch.nonzero(~big).flatten()
    pi_list, bi_list = [], []
    if small_ids.numel():
        sp = span[small_ids]
        count = sp.prod(-1)
        box_rep = small_ids.repeat_interleave(count)
        local = torch.arange(int(count.sum()), device=device) - torch.repeat_interleave(
            torch.cumsum(count, 0) - count, count
        )
        sp_rep = sp.repeat_interleave(count, 0)
        ix = local % sp_rep[:, 0]
        iy = (local // sp_rep[:, 0]) % sp_rep[:, 1]
        iz = local // (sp_rep[:, 0] * sp_rep[:, 1])
        cells = clo[box_rep] + torch.stack((ix, iy, iz), -1)
        keys = _key(cells)
        order = torch.argsort(keys)
        keys, box_rep = keys[order], box_rep[order]
        pkeys = _key(_cells(points, size))
        start = torch.searchsorted(keys, pkeys, side="left")
        stop = torch.searchsorted(keys, pkeys, side="right")
        n = stop - start
        p_rep = torch.arange(points.shape[0], device=device).repeat_interleave(n)
        offs = torch.arange(int(n.sum()), device=device) - torch.repeat_interleave(
            torch.cumsum(n, 0) - n, n
        )
        b_rep = box_rep[start.repeat_interleave(n) + offs]
        pi_list.append(p_rep)
        bi_list.append(b_rep)
    for b in torch.nonzero(big).flatten().tolist():
        inside = ((points >= lo[b]) & (points <= hi[b])).all(-1)
        idx = torch.nonzero(inside).flatten()
        pi_list.append(idx)
        bi_list.append(torch.full_like(idx, b))
    if not pi_list:
        e = torch.empty(0, dtype=torch.long, device=device)
        return e, e
    pi, bi = torch.cat(pi_list), torch.cat(bi_list)
    inside = ((points[pi] >= lo[bi]) & (points[pi] <= hi[bi])).all(-1)
    return pi[inside], bi[inside]


# ---------------------------------------------------------------------------------------
# kinematic obstacles: signed distance, positive outside the solid / inside the free space


def frictional(mu: float | torch.Tensor) -> bool:
    """Whether a contact has friction. A tensor coefficient (a runtime parameter of an
    exported step) is taken as on: its range is positive."""
    return isinstance(mu, torch.Tensor) or mu > 0


@dataclass
class Obstacle:
    """A rigid obstacle given by a signed distance field; it may translate over time.

    Kinds: ``plane`` (point, normal), ``sphere`` (center, radius), ``capsule`` (a, b, radius),
    ``box`` (center, half extents, optional rotation 3x3), ``tube`` (centerline points,
    radius: the free space is *inside* the tube, as in a vessel).
    The control ``obstacle_offset/<name>`` (3,) translates it at the current step.
    """

    name: str
    kind: str
    params: dict[str, torch.Tensor | float]

    def offset(self, ctx: StepContext, previous: bool = False) -> torch.Tensor | float:
        key = f"obstacle_offset{'_prev' if previous else ''}/{self.name}"
        return ctx.controls.get(key, 0.0)

    def displacement(self, p: torch.Tensor, ctx: StepContext) -> torch.Tensor:
        """How far the obstacle surface at points ``p`` moved over the step (P, 3): the
        reference for friction. A translating obstacle moves every point by its offset."""
        cur, prev = self.offset(ctx), self.offset(ctx, previous=True)
        if not (isinstance(cur, torch.Tensor) or isinstance(prev, torch.Tensor)):
            return p.new_zeros(p.shape)
        return (_t(cur, p) - _t(prev, p)).expand(p.shape).clone()

    def sdf(
        self,
        p: torch.Tensor,
        ctx: StepContext,
        previous: bool = False,
        base: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Signed distance at points ``p`` (P, 3). With ``base`` (P, 3, float64), ``p`` are
        displacements from ``base`` (:meth:`sdf_relative`)."""
        if base is not None:
            return self.sdf_relative(p, base, ctx, previous)
        p = p - self.offset(ctx, previous)
        k, q = self.kind, self.params
        if k == "plane":
            n = torch.nn.functional.normalize(_t(q["normal"], p), dim=-1)
            return ((p - _t(q["point"], p)) * n).sum(-1)
        if k == "sphere":
            return safe_norm(p - _t(q["center"], p)) - float(q["radius"])
        if k == "capsule":
            a, b = _t(q["a"], p), _t(q["b"], p)
            ab = b - a
            s = (((p - a) * ab).sum(-1) / (ab * ab).sum(-1).clamp_min(1e-30)).clamp(0, 1)
            return safe_norm(p - (a + s[:, None] * ab)) - float(q["radius"])
        if k == "box":
            local = p - _t(q["center"], p)
            if "rotation" in q:
                local = local @ _t(q["rotation"], p)
            d = local.abs() - _t(q["half"], p)
            outside = safe_norm(d.clamp_min(0))
            inside = d.max(-1).values.clamp_max(0)
            return outside + inside - float(q.get("rounding", 0.0))
        if k == "tube":
            line = _t(q["centerline"], p)  # (L, 3), or (P, L, 3) shifted per point
            a, b = line[..., :-1, :], line[..., 1:, :]
            ab = b - a
            ap = p[:, None, :] - a
            s = ((ap * ab).sum(-1) / (ab * ab).sum(-1).clamp_min(1e-30)).clamp(0, 1)
            dist = safe_norm(ap - s[..., None] * ab).min(-1).values
            return float(q["radius"]) - dist
        raise ValueError(f"unknown obstacle kind {k!r}")

    def sdf_relative(
        self, u: torch.Tensor, base: torch.Tensor, ctx: StepContext, previous: bool = False
    ) -> torch.Tensor:
        """:meth:`sdf` at ``base + u`` (``base`` float64, ``u`` small displacements).

        Every part that depends on ``base`` alone (the offset to a plane, a centre or the
        nearest point of a segment, and ``|q|^2 - R^2``) is computed in float64; ``u``
        enters in forms that never round a length of order 1 m: for a sphere
        ``|q| - R = (|q0|^2 - R^2 + 2 q0.u + |u|^2) / (|q| + R)``. The obstacle offset is
        a translation of the obstacle, so it is subtracted from ``u``."""
        f64, dt = base.dtype, u.dtype
        w = u - _t(self.offset(ctx, previous), u)
        k, q = self.kind, self.params

        def t64(v: torch.Tensor | float) -> torch.Tensor:
            return torch.as_tensor(v, device=base.device).to(f64)

        def beyond(q0: torch.Tensor, w: torch.Tensor, radius: float) -> torch.Tensor:
            # |q0 + w| - R with q0 (float64) cast once, |q0|^2 - R^2 in float64
            c = (q0.square().sum(-1) - radius * radius).to(dt)
            q0 = q0.to(dt)
            num = c + 2.0 * (q0 * w).sum(-1) + w.square().sum(-1)
            return num / (safe_norm(q0 + w) + radius)

        if k == "plane":
            n = torch.nn.functional.normalize(t64(q["normal"]), dim=-1)
            d0 = ((base - t64(q["point"])) * n).sum(-1)
            return d0.to(dt) + (w * n.to(dt)).sum(-1)
        if k == "sphere":
            return beyond(base - t64(q["center"]), w, float(q["radius"]))
        if k in ("capsule", "tube"):
            line = (
                torch.stack((t64(q["a"]), t64(q["b"]))) if k == "capsule" else t64(q["centerline"])
            )
            a, ab = line[:-1], line[1:] - line[:-1]  # (L, 3)
            len2 = ab.square().sum(-1).clamp_min(1e-30)
            rel0 = base[:, None, :] - a[None]  # (P, L, 3) float64
            s0 = (rel0 * ab).sum(-1) / len2  # parameter of the rest point, unclamped
            s0c = s0.clamp(0, 1)
            q0 = rel0 - s0c[..., None] * ab  # rest offset from the nearest segment point
            # the parameter moves by ds; clamped against float64 bounds, not s0 + ds
            ds = (w[:, None, :] * ab.to(dt)).sum(-1) / len2.to(dt)
            # clamp(s0 + ds) - clamp(s0) = clamp((s0 - clamp(s0)) + ds, -clamp(s0), 1 - clamp(s0))
            moved = (s0 - s0c).to(dt) + ds
            ds_c = torch.minimum(torch.maximum(moved, (-s0c).to(dt)), (1.0 - s0c).to(dt))
            wl = w[:, None, :] - ds_c[..., None] * ab.to(dt)
            dist_r = beyond(q0, wl, float(q["radius"]))  # dist - R per segment
            if k == "capsule":
                return dist_r.min(-1).values
            return -dist_r.min(-1).values  # free space inside: R - dist
        if k == "box":
            rot = (
                t64(q["rotation"])
                if "rotation" in q
                else torch.eye(3, dtype=f64, device=base.device)
            )
            local0 = (base - t64(q["center"])) @ rot
            sign = torch.where(local0 >= 0, 1.0, -1.0)
            d0 = (local0.abs() - t64(q["half"])).to(dt)  # per-axis gap at rest, float64
            d = d0 + sign.to(dt) * (w @ rot.to(dt))
            outside = safe_norm(d.clamp_min(0))
            inside = d.max(-1).values.clamp_max(0)
            return outside + inside - float(q.get("rounding", 0.0))
        raise ValueError(f"unknown obstacle kind {k!r}")


def _t(value: torch.Tensor | float, like: torch.Tensor) -> torch.Tensor:
    return torch.as_tensor(value, dtype=like.dtype, device=like.device)


def smooth_norm(s: torch.Tensor, eps: float) -> torch.Tensor:
    """C1 approximation of |u| near zero used by smoothed Coulomb friction."""
    return torch.where(s < eps, s.square() / eps - s**3 / (3 * eps**2), s - eps / 3)


#: distance, normal and nearest obstacle of points, for contacts whose points need no
#: derivative. An installed accelerator replaces it; None means: evaluate with tensors
Nearest = tuple[torch.Tensor, torch.Tensor, torch.Tensor]
nearest_obstacle: list[
    Callable[[ObstacleContact, torch.Tensor, StepContext], Nearest | None]
] = []


class ObstacleContact:
    """Cubic penalty and lagged friction between selected vertices and rigid obstacles.

    ``label`` makes the term's name unique (``obstacle_contact/<label>``), so several
    contact terms in one problem (one per rod radius) keep their own lagged friction data.
    """

    name = "obstacle_contact"
    displacement = True

    def __init__(
        self,
        obstacles: list[Obstacle],
        vertices: torch.Tensor,
        *,
        radius: float,
        stiffness: float,
        friction: float = 0.0,
        friction_velocity: float = 1e-3,
        label: str = "",
    ) -> None:
        self.obstacles, self.vertices = obstacles, vertices
        self.r, self.k, self.mu, self.v_eps = radius, stiffness, friction, friction_velocity
        if label:
            self.name = f"obstacle_contact/{label}"

    def base(self, ctx: StepContext) -> torch.Tensor | None:
        """Rest positions of the contact vertices when the unknowns are displacements."""
        return None if ctx.origin is None else ctx.origin[self.vertices]

    def nearest(self, p: torch.Tensor, ctx: StepContext) -> Nearest | None:
        """Distance, unit normal and index of the nearest obstacle for contact points ``p`` at
        the end of the step from an accelerator, or None when none takes them."""
        for find in nearest_obstacle:
            found = find(self, p, ctx)
            if found is not None:
                return found
        return None

    def distances(self, x: torch.Tensor, ctx: StepContext, previous: bool = False) -> torch.Tensor:
        p = x[self.vertices]
        if not self.obstacles:
            return p.new_full((p.shape[0],), float("inf"))
        if not previous and (found := self.nearest(p, ctx)) is not None:
            return found[0]
        base = self.base(ctx)
        return torch.stack([o.sdf(p, ctx, previous, base) for o in self.obstacles]).min(0).values

    def lag(self, x: torch.Tensor, ctx: StepContext) -> None:
        """Freeze normal loads and normals at ``x`` for this iteration window's friction."""
        if not frictional(self.mu) or not self.obstacles:
            return
        p = x[self.vertices].detach()
        base = self.base(ctx)
        found = self.nearest(p, ctx)
        if found is not None:
            dmin, n, nearest = found
        else:
            p.requires_grad_(True)
            with torch.enable_grad():
                d = torch.stack([o.sdf(p, ctx, base=base) for o in self.obstacles])
                nearest = d.argmin(0)
                dmin = d.gather(0, nearest[None]).squeeze(0)
                (n,) = torch.autograd.grad(dmin.sum(), p)
        load = 3 * self.k * (self.r - dmin.detach()).clamp_min(0).square()
        ctx.lagged[f"{self.name}/load"] = load
        ctx.lagged[f"{self.name}/normal"] = torch.nn.functional.normalize(n, dim=-1)
        q = p.detach()
        # obstacle motion is a function of the surface point's position
        at = q if base is None else base + q.to(base.dtype)
        # tensor-only selection so the step stays traceable for export
        motion = q.new_zeros(q.shape)
        for i, o in enumerate(self.obstacles):
            sel = (nearest == i)[:, None]
            motion = torch.where(sel, o.displacement(at, ctx).to(q.dtype), motion)
        ctx.lagged[f"{self.name}/motion"] = motion

    def energy(self, x: torch.Tensor, ctx: StepContext) -> torch.Tensor:
        d = self.distances(x, ctx)
        k = self.k * float(ctx.controls.get("contact_scale", 1.0))  # type: ignore[arg-type]
        e = k * (self.r - d).clamp_min(0).pow(3).sum()
        load = ctx.lagged.get(f"{self.name}/load")
        if frictional(self.mu) and load is not None:
            n = ctx.lagged[f"{self.name}/normal"].to(x.dtype)
            u = (x[self.vertices] - ctx.x_prev[self.vertices]) - ctx.lagged[
                f"{self.name}/motion"
            ].to(x.dtype)
            ut = u - (u * n).sum(-1, keepdim=True) * n
            s = safe_norm(ut)
            e = e + (self.mu * load.to(x.dtype) * smooth_norm(s, self.v_eps * ctx.h)).sum()
        return e

    def bound(self, x: torch.Tensor, ctx: StepContext) -> tuple[torch.Tensor, torch.Tensor]:
        """Vertices and their clearance to the obstacles (only the obstacle side moves none)."""
        return self.vertices, self.distances(x.detach(), ctx).clamp_min(0)

    def fields(self, x: torch.Tensor, ctx: StepContext) -> dict[str, torch.Tensor]:
        d = self.distances(x, ctx)
        # contact pressure proxy: penalty force per lumped vertex, N
        out = x.new_zeros(x.shape[0])
        out[self.vertices] = 3 * self.k * (self.r - d).clamp_min(0).square()
        return {"obstacle_contact_force": out}


class PairContact:
    """Vertex-triangle and segment-segment contact between and within deformable bodies.

    Candidate pairs within the query radius are found by spatial hashing at an *anchor*
    state and refreshed by the solver when any vertex has moved a quarter of the query
    radius. Pairs whose rest distance is below ``rest_exclusion`` belong to the same
    neighbourhood of one body and are ignored.
    """

    name = "pair_contact"
    displacement = True

    def __init__(
        self,
        scene: Scene,
        *,
        radius: float,
        query_radius: float,
        stiffness: float,
        friction: float = 0.0,
        friction_velocity: float = 1e-3,
        triangle_vertices: torch.Tensor | None = None,
        rest_exclusion: float | None = None,
    ) -> None:
        self.scene = scene
        self.triangles = scene.triangles
        self.segments = scene.segments
        tri_v = self.triangles.unique() if self.triangles.numel() else self.triangles.new_empty(0)
        self.points = tri_v if triangle_vertices is None else triangle_vertices
        if self.segments.numel():
            self.points = torch.cat((self.points, self.segments.unique())).unique()
        self.r, self.rq, self.k = radius, query_radius, stiffness
        self.mu, self.v_eps = friction, friction_velocity
        self.rest_exclusion = 2.0 * query_radius if rest_exclusion is None else rest_exclusion
        empty = torch.empty(0, dtype=torch.long, device=scene.rest.device)
        self.vt = (empty, empty)
        self.ss = (empty, empty)
        self.static = False
        # listed: an exported step gets its candidate pairs as inputs (``use_pairs``), padded
        # to a fixed capacity with ``*_valid`` marking real pairs; ``*_active`` are the pairs
        # within the query radius at the anchor (what ``detect`` would have found)
        self.listed = False
        self.vt_valid = self.vt_active = scene.rest.new_zeros(0)
        self.ss_valid = self.ss_active = scene.rest.new_zeros(0)

    def use_listed(self, vt_capacity: int, ss_capacity: int) -> None:
        """Take candidate pairs as inputs of fixed capacity (``use_pairs``) instead of
        detecting them: for exported steps whose runtime runs detection natively."""
        dev = self.scene.rest.device
        self.listed, self.static = True, False
        pad_v = self.points[:1].expand(vt_capacity).clone() if self.points.numel() else None
        zeros = torch.zeros(vt_capacity, dtype=torch.long, device=dev)
        self.vt = (pad_v if pad_v is not None else zeros, zeros.clone())
        z2 = torch.zeros(ss_capacity, dtype=torch.long, device=dev)
        self.ss = (z2, z2.clone())
        self.vt_valid = self.vt_active = self.scene.rest.new_zeros(vt_capacity)
        self.ss_valid = self.ss_active = self.scene.rest.new_zeros(ss_capacity)

    def use_pairs(
        self,
        vt: torch.Tensor,
        vt_valid: torch.Tensor,
        ss: torch.Tensor,
        ss_valid: torch.Tensor,
    ) -> None:
        """Candidate pairs for the following steps: ``vt`` (C, 2) vertex and triangle index,
        ``ss`` (C, 2) segment indices, each padded to its capacity, ``*_valid`` 1 for real
        pairs and 0 for padding."""
        if not self.listed:
            raise RuntimeError("use_pairs needs use_listed first")
        self.vt = (vt[:, 0].long(), vt[:, 1].long())
        self.ss = (ss[:, 0].long(), ss[:, 1].long())
        self.vt_valid, self.ss_valid = vt_valid, ss_valid

    def refresh(self, x: torch.Tensor, ctx: StepContext) -> None:
        """Listed pairs: mark those within the query radius at ``x`` active (``detect``)."""
        dvt, dss = self.pair_distances(x.detach(), ctx)
        self.vt_active = self.vt_valid.to(x.dtype) * (dvt < self.rq).to(x.dtype)
        self.ss_active = self.ss_valid.to(x.dtype) * (dss < self.rq).to(x.dtype)

    def candidate_count(self) -> int:
        """Pairs an exported step that keeps every candidate would hold: every point against
        every triangle and every pair of segments (before the rest-state exclusion)."""
        count = self.points.numel() * self.triangles.shape[0]
        if self.segments.numel():
            count += self.segments.shape[0] * (self.segments.shape[0] - 1) // 2
        return int(count)

    def use_all_candidates(self, limit: int) -> None:
        """Keep every pair that the rest-state exclusion allows as a fixed candidate set
        (for exported steps: no detection, pairs beyond the radius add nothing). Raises
        ``ValueError`` when there are more than ``limit`` candidates."""
        rest = self.scene.rest
        dev = rest.device
        empty = torch.empty(0, dtype=torch.long, device=dev)
        count = self.candidate_count()
        if count > limit:
            raise ValueError(
                f"pair contact has {count} candidate pairs (limit {limit}); an exported step "
                "keeps all of them, so this problem needs contact detection outside the "
                "graph, which the export does not do"
            )
        self.vt = self.ss = (empty, empty)
        if self.triangles.numel() and self.points.numel():
            f = self.triangles.shape[0]
            v = self.points.repeat_interleave(f)
            fi = torch.arange(f, device=dev).repeat(self.points.numel())
            keep = (self.triangles[fi] != v[:, None]).all(-1)
            v, fi = v[keep], fi[keep]
            q = closest_on_triangle(rest[v], *(rest[self.triangles[fi]].unbind(1)))
            same = self.scene.body_id[v] == self.scene.body_id[self.triangles[fi, 0]]
            keep = ~same | ((rest[v] - q).norm(dim=-1) > self.rest_exclusion)
            self.vt = (v[keep], fi[keep])
        if self.segments.numel() > 2:
            s = self.segments
            ai, bi = torch.triu_indices(s.shape[0], s.shape[0], 1, device=dev)
            shared = (s[ai][:, :, None] == s[bi][:, None, :]).any(-1).any(-1)
            ai, bi = ai[~shared], bi[~shared]
            pa, pb = segment_segment(rest[s[ai, 0]], rest[s[ai, 1]], rest[s[bi, 0]], rest[s[bi, 1]])
            same = self.scene.body_id[s[ai, 0]] == self.scene.body_id[s[bi, 0]]
            keep = ~same | ((pa - pb).norm(dim=-1) > self.rest_exclusion)
            self.ss = (ai[keep], bi[keep])
        self.static = True

    # -- detection ------------------------------------------------------------------
    def detect(self, x: torch.Tensor) -> None:
        x = x.detach()
        rest = self.scene.rest.to(x.dtype)
        if self.triangles.numel() and self.points.numel():
            c = x[self.triangles]
            lo, hi = c.min(1).values - self.rq, c.max(1).values + self.rq
            edge = (c.max(1).values - c.min(1).values).max().item()
            size = max(self.rq * 2, edge)
            pi, fi = box_point_pairs(x[self.points], lo, hi, size)
            v = self.points[pi]
            tri = self.triangles[fi]
            keep = (tri != v[:, None]).all(-1)
            v, fi = v[keep], fi[keep]
            q = closest_on_triangle(rest[v], *(rest[self.triangles[fi]].unbind(1)))
            same = self.scene.body_id[v] == self.scene.body_id[self.triangles[fi, 0]]
            keep = ~same | ((rest[v] - q).norm(dim=-1) > self.rest_exclusion)
            v, fi = v[keep], fi[keep]
            d = (x[v] - closest_on_triangle(x[v], *(x[self.triangles[fi]].unbind(1)))).norm(dim=-1)
            keep = d < self.rq
            self.vt = (v[keep], fi[keep])
        if self.segments.numel() > 2:
            s = self.segments
            mid = 0.5 * (x[s[:, 0]] + x[s[:, 1]])
            half = 0.5 * (x[s[:, 1]] - x[s[:, 0]]).abs() + self.rq
            seg_len = (x[s[:, 1]] - x[s[:, 0]]).norm(dim=-1).max().item()
            size = max(2 * self.rq, seg_len)
            ai, bi = box_point_pairs(mid, mid - half - seg_len, mid + half + seg_len, size)
            keep = ai < bi
            ai, bi = ai[keep], bi[keep]
            shared = (s[ai][:, :, None] == s[bi][:, None, :]).any(-1).any(-1)
            ai, bi = ai[~shared], bi[~shared]
            pa, pb = segment_segment(rest[s[ai, 0]], rest[s[ai, 1]], rest[s[bi, 0]], rest[s[bi, 1]])
            same = self.scene.body_id[s[ai, 0]] == self.scene.body_id[s[bi, 0]]
            keep = ~same | ((pa - pb).norm(dim=-1) > self.rest_exclusion)
            ai, bi = ai[keep], bi[keep]
            pa, pb = segment_segment(x[s[ai, 0]], x[s[ai, 1]], x[s[bi, 0]], x[s[bi, 1]])
            keep = (pa - pb).norm(dim=-1) < self.rq
            self.ss = (ai[keep], bi[keep])

    # -- energy ---------------------------------------------------------------------
    def pair_distances(
        self, x: torch.Tensor, ctx: StepContext | None = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Vertex-triangle and segment-segment distances. With an origin in ``ctx``, every
        pair is measured relative to one of its vertices with precise edge vectors."""
        if ctx is not None and ctx.origin is not None:
            return self._pair_distances_relative(x, ctx)
        v, f = self.vt
        if v.numel():
            q = closest_on_triangle(x[v], *(x[self.triangles[f]].unbind(1)))
            dvt = safe_norm(x[v] - q)
        else:
            dvt = x.new_zeros(0)
        a, b = self.ss
        if a.numel():
            s = self.segments
            pa, pb = segment_segment(x[s[a, 0]], x[s[a, 1]], x[s[b, 0]], x[s[b, 1]])
            dss = safe_norm(pa - pb)
        else:
            dss = x.new_zeros(0)
        return dvt, dss

    def _pair_distances_relative(
        self, x: torch.Tensor, ctx: StepContext
    ) -> tuple[torch.Tensor, torch.Tensor]:
        v, f = self.vt
        if v.numel():
            corners = [rel(x, ctx, c, v) for c in self.triangles[f].unbind(1)]
            dvt = safe_norm(closest_on_triangle(torch.zeros_like(corners[0]), *corners))
        else:
            dvt = x.new_zeros(0)
        a, b = self.ss
        if a.numel():
            s = self.segments
            o = s[a, 0]
            zero = x.new_zeros((a.numel(), 3))
            pa, pb = segment_segment(
                zero, rel(x, ctx, s[a, 1], o), rel(x, ctx, s[b, 0], o), rel(x, ctx, s[b, 1], o)
            )
            dss = safe_norm(pa - pb)
        else:
            dss = x.new_zeros(0)
        return dvt, dss

    def _vt_normal(self, x: torch.Tensor, ctx: StepContext) -> torch.Tensor:
        """Unit normals of the vertex-triangle pairs at ``x`` (from the closest point)."""
        v, f = self.vt
        if ctx.origin is not None:
            corners = [rel(x, ctx, c, v) for c in self.triangles[f].unbind(1)]
            q = closest_on_triangle(torch.zeros_like(corners[0]), *corners)
            return torch.nn.functional.normalize(-q, dim=-1)
        q = closest_on_triangle(x[v], *(x[self.triangles[f]].unbind(1)))
        return torch.nn.functional.normalize(x[v] - q, dim=-1)

    def lag(self, x: torch.Tensor, ctx: StepContext) -> None:
        """Freeze the normal loads and the vertex-triangle normals at ``x`` for friction: the
        friction potential then has exactly the gradient the solvers use."""
        if not frictional(self.mu):
            return
        x = x.detach()
        dvt, dss = self.pair_distances(x, ctx)
        vt_load = 3 * self.k * (self.r - dvt).clamp_min(0).square()
        ss_load = 3 * self.k * (self.r - dss).clamp_min(0).square()
        if self.listed:
            vt_load, ss_load = vt_load * self.vt_active, ss_load * self.ss_active
        ctx.lagged[f"{self.name}/vt_load"] = vt_load
        ctx.lagged[f"{self.name}/ss_load"] = ss_load
        ctx.lagged[f"{self.name}/vt_normal"] = self._vt_normal(x, ctx)

    def energy(self, x: torch.Tensor, ctx: StepContext) -> torch.Tensor:
        dvt, dss = self.pair_distances(x, ctx)
        k = self.k * float(ctx.controls.get("contact_scale", 1.0))  # type: ignore[arg-type]
        evt, ess = (self.r - dvt).clamp_min(0).pow(3), (self.r - dss).clamp_min(0).pow(3)
        if self.listed:
            evt, ess = evt * self.vt_active.to(x.dtype), ess * self.ss_active.to(x.dtype)
        e = k * (evt.sum() + ess.sum())
        if frictional(self.mu) and f"{self.name}/vt_load" in ctx.lagged:
            v, f = self.vt
            if v.numel():
                load = ctx.lagged[f"{self.name}/vt_load"]
                normal = ctx.lagged.get(f"{self.name}/vt_normal")
                if load.shape[0] == v.shape[0]:
                    du = x - ctx.x_prev
                    slip = du[v] - du[self.triangles[f]].mean(1)
                    # the normal is lagged with the load: one recomputed at x and detached
                    # would make the potential's gradient differ from its derivative
                    if normal is None or normal.shape[0] != v.shape[0]:
                        normal = self._vt_normal(x.detach(), ctx)
                    n = normal.to(x.dtype)
                    ut = slip - (slip * n).sum(-1, keepdim=True) * n
                    s = safe_norm(ut)
                    e = e + (self.mu * load.to(x.dtype) * smooth_norm(s, self.v_eps * ctx.h)).sum()
        return e

    def bound(self, x: torch.Tensor, ctx: StepContext) -> tuple[torch.Tensor, torch.Tensor]:
        """Half the pair distance for every vertex taking part in a candidate pair (with all
        candidates kept, only pairs within the query radius)."""
        dvt, dss = self.pair_distances(x.detach(), ctx)
        if self.listed:
            inf = torch.full_like(dvt, float("inf"))
            dvt = torch.where(self.vt_active > 0, dvt, inf)
            dss = torch.where(self.ss_active > 0, dss, torch.full_like(dss, float("inf")))
        if self.static:
            dvt = torch.where(dvt < self.rq, dvt, torch.full_like(dvt, float("inf")))
            dss = torch.where(dss < self.rq, dss, torch.full_like(dss, float("inf")))
        verts, clear = [], []
        v, f = self.vt
        if v.numel():
            verts += [v, self.triangles[f].reshape(-1)]
            clear += [dvt / 2, (dvt / 2).repeat_interleave(3)]
        a, b = self.ss
        if a.numel():
            s = self.segments
            verts += [s[a].reshape(-1), s[b].reshape(-1)]
            clear += [(dss / 2).repeat_interleave(2), (dss / 2).repeat_interleave(2)]
        if not verts:
            e = torch.empty(0, dtype=torch.long, device=x.device)
            return e, x.new_zeros(0)
        return torch.cat(verts), torch.cat(clear)

    def stats(self, x: torch.Tensor) -> dict[str, float]:
        dvt, dss = self.pair_distances(x.detach())
        d = torch.cat((dvt, dss))
        return {
            "pairs": float(d.numel()),
            "min_distance": float(d.min()) if d.numel() else float("inf"),
            "active": float((d < self.r).sum()),
            "touching": float((d < 0.05 * self.r).sum()),
        }
