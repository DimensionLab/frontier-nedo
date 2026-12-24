# SPDX-License-Identifier: Apache-2.0
"""Incremental potential of implicit Euler and the elastic, rod, gas and load terms.

Every step solves ``x_{t+1} = argmin_x G(x)`` with

    G(x) = 1/(2 h^2) ||x - y||_M^2 + sum_k E_k(x),     y = x_t + h v_t + h^2 g.

A term is an ``nn.Module``-free object with ``energy(x, ctx) -> scalar``. Terms are written
in PyTorch so the gradient the solver reads, and the loss the network trains on, come from
autograd. A new physics model only needs a new term. Optional ``fields(x, ctx)`` returns
per-vertex values for visualisation (strain energy density, pressure, damage, ...).

Displacement form. A problem with ``displacement=True`` has unknowns ``u = x - X`` (``X``
the rest positions) and passes ``ctx.origin = X`` in float64. Float32 positions of order 1 m
carry 6e-8 m of rounding, which a stiff plate (E t of 1e8 N/m) turns into forces far above
a converged residual; float32 displacements carry far less. A term that sets
``displacement = True`` reads ``u`` and builds edge vectors with :func:`rel`
(``(X_i - X_j) + (u_i - u_j)``, the rest part in float64) and strains in forms that never
round ``1 + small`` (:func:`stretch`, :func:`green_strain`). Any other term gets absolute
positions ``X + u`` from the problem, which is correct but keeps today's precision. With
``ctx.origin`` None every term computes exactly as before.

The flag is read from the term's own class (:func:`reads_displacements`): a subclass that
overrides how a term reads points declares it again, so one that reads ``x`` as positions
is never handed displacements.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, Protocol, TypeVar

import torch

from .mesh import Scene, rod_bends, triangle_hinges


@dataclass
class StepContext:
    """What one time step knows: the previous state, the inertial target and controls."""

    x_prev: torch.Tensor  # (N, 3) positions at t
    v_prev: torch.Tensor  # (N, 3) velocities at t
    y: torch.Tensor  # (N, 3) inertial prediction
    h: float
    t: float  # time at the end of the step
    controls: dict[str, torch.Tensor | float] = field(default_factory=dict)
    lagged: dict[str, torch.Tensor] = field(default_factory=dict)  # friction normal loads etc.
    # rest positions in float64 when the unknowns are displacements (x_prev, y are then too)
    origin: torch.Tensor | None = None
    # the problem's auxiliary state at the start of the step (``Problem.aux_state``)
    aux: dict[str, torch.Tensor] = field(default_factory=dict)


def reads_displacements(term: object) -> bool:
    """Whether ``term`` reads displacements: ``displacement = True`` on its own class, not
    only on a base class."""
    return vars(type(term)).get("displacement", False) is True


def positions(x: torch.Tensor, ctx: StepContext) -> torch.Tensor:
    """Absolute positions of unknowns ``x`` (they are the positions without an origin)."""
    if ctx.origin is None:
        return x
    return (ctx.origin + x.to(ctx.origin.dtype)).to(x.dtype)


def rel(x: torch.Tensor, ctx: StepContext, i: torch.Tensor, j: torch.Tensor) -> torch.Tensor:
    """``x_i - x_j`` as positions; with an origin the rest part is subtracted in float64."""
    d = x[i] - x[j]
    if ctx.origin is None:
        return d
    return (ctx.origin[i] - ctx.origin[j]).to(x.dtype) + d


def offset(
    x: torch.Tensor, ctx: StepContext, i: torch.Tensor, points: torch.Tensor
) -> torch.Tensor:
    """Position of vertices ``i`` minus fixed ``points`` (an anchor, a clip): with an origin
    the rest part is subtracted in float64."""
    if ctx.origin is None:
        return x[i] - points.to(x.dtype)
    return (ctx.origin[i] - points.to(ctx.origin.dtype)).to(x.dtype) + x[i]


def stretch(
    x: torch.Tensor,
    ctx: StepContext,
    i: torch.Tensor,
    j: torch.Tensor,
    length0: torch.Tensor | float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Length ``|x_j - x_i|`` and its change ``l - l0`` per pair.

    With an origin the change is ``(|E|^2 - l0^2 + 2 E.du + |du|^2) / (l + l0)`` with the rest
    edge ``E`` and ``|E|^2 - l0^2`` in float64, so a stiff spring's force does not carry the
    rounding of two lengths of order 1 m."""
    l0 = torch.as_tensor(length0, dtype=x.dtype, device=x.device)
    if ctx.origin is None:
        length = (x[j] - x[i]).norm(dim=-1)
        return length, length - l0
    e64 = ctx.origin[j] - ctx.origin[i]
    if isinstance(length0, torch.Tensor):
        l064 = length0.to(device=x.device, dtype=e64.dtype)
    else:
        l064 = torch.tensor(float(length0), dtype=e64.dtype, device=x.device)
    c = (e64.square().sum(-1) - l064.square()).to(x.dtype)
    e, du = e64.to(x.dtype), x[j] - x[i]
    length = safe_norm(e + du)
    return length, (c + 2.0 * (e * du).sum(-1) + du.square().sum(-1)) / (length + l0)


class Term(Protocol):
    """A potential term. A term with state that is not a position (a gas, a history
    variable) also has ``aux_state() -> dict[str, AuxSpec]``, ``aux_initial() -> dict[str,
    Tensor]`` and ``advance(aux, x, ctx, inputs) -> dict[str, Tensor]`` (its entries of the
    state after the step converged to ``x``); its energy reads them from ``ctx.aux``."""

    name: str

    def energy(self, x: torch.Tensor, ctx: StepContext) -> torch.Tensor: ...


T = TypeVar("T")


def cached(
    term: object, key: str, ctx: StepContext, dtype: torch.dtype, make: Callable[[], T]
) -> T:
    """A term's constant derived from the origin (rest edges, rest deformation), kept per
    origin and dtype so it is computed in float64 once."""
    assert ctx.origin is not None
    tag = (key, ctx.origin.data_ptr(), str(ctx.origin.device), dtype)
    store: dict[Any, Any] = term.__dict__.setdefault("_origin_cache", {})
    if tag not in store:
        store[tag] = make()
    return store[tag]


def safe_norm(v: torch.Tensor) -> torch.Tensor:
    """Euclidean norm over the last axis with a zero gradient at zero.

    Same values as ``norm``; written out so that a traced backward (exported graphs) does
    not divide by ``sqrt(0)``, as the decomposed backward of ``norm`` does for a point on
    the surface or inside a box, or for a straight rod joint.
    """
    sq = v.square().sum(-1)
    positive = sq > 0
    return torch.where(positive, torch.where(positive, sq, 1.0).sqrt(), 0.0)


def trace(m: torch.Tensor) -> torch.Tensor:
    """Trace of a batch of square matrices as an elementwise product with the identity: the
    backward of ``diagonal`` is an in-place copy that ``torch.export`` refuses."""
    n = m.shape[-1]
    return (m * torch.eye(n, dtype=m.dtype, device=m.device)).sum((-1, -2))


def log1p_tail(w: torch.Tensor) -> torch.Tensor:
    """``log1p(w) - w`` without cancellation: the series to ``w^13`` for ``|w| < 0.05``
    (truncation below 1e-14 relative)."""
    series = torch.zeros_like(w)
    for k in range(13, 1, -1):  # Horner: sum_k (-1)^(k+1) w^k / k
        series = (series + (-1.0) ** (k + 1) / k) * w
    series = series * w
    small = w.abs() < 0.05
    safe = torch.where(small, torch.zeros_like(w), w)
    return torch.where(small, series, torch.log1p(safe) - safe)


def expm1_tail(z: torch.Tensor) -> torch.Tensor:
    """``exp(z) - 1 - z`` without cancellation: a Taylor series for small ``|z|``."""
    series = z.square() * (0.5 + z * (1 / 6 + z * (1 / 24 + z * (1 / 120 + z * (1 / 720)))))
    small = z.abs() < 0.1
    return torch.where(small, series, torch.expm1(torch.where(small, 1.0, z)) - z)


def det2(m: torch.Tensor) -> torch.Tensor:
    """Determinant of (..., 2, 2) matrices in closed form (exports, unlike LU)."""
    return m[..., 0, 0] * m[..., 1, 1] - m[..., 0, 1] * m[..., 1, 0]


def det3(m: torch.Tensor) -> torch.Tensor:
    """Determinant of (..., 3, 3) matrices in closed form (exports, unlike LU)."""
    return (m[..., 0, :] * torch.linalg.cross(m[..., 1, :], m[..., 2, :])).sum(-1)


def _per_vertex(
    scene: Scene, cells: torch.Tensor, values: torch.Tensor, weights: torch.Tensor | None = None
) -> torch.Tensor:
    """Element values averaged to the vertices, weighted by ``weights`` (for example the
    elements' rest volumes; default: equal weights)."""
    w = torch.ones_like(values) if weights is None else weights.to(values.dtype)
    out = values.new_zeros(scene.vertex_count)
    total = values.new_zeros(scene.vertex_count)
    for k in range(cells.shape[1]):
        out.index_add_(0, cells[:, k], values * w)
        total.index_add_(0, cells[:, k], w)
    return out / total.clamp_min(torch.finfo(values.dtype).tiny)


def stable_lame(young: float, poisson: float, *, membrane: bool = False) -> tuple[float, float]:
    """``(mu, lam)`` for the stable Neo-Hookean terms from Young's modulus and Poisson ratio.

    Stable Neo-Hookean linearises to the Lamé pair ``(mu, lam - mu)``, so ``lam`` is the
    Lamé ``lambda`` plus ``mu``. Passing plain ``lambda`` makes a material too soft in bulk
    (about 35 % in area stiffness for a membrane at ``nu = 0.25``). ``membrane`` uses the
    plane-stress ``lambda`` (``young`` is then ``E t`` in N/m).
    """
    mu = young / (2.0 * (1.0 + poisson))
    if membrane:
        lam = young * poisson / (1.0 - poisson * poisson)
    else:
        lam = young * poisson / ((1.0 + poisson) * (1.0 - 2.0 * poisson))
    return mu, lam + mu


class Inertia:
    name = "inertia"
    displacement = True  # x - y is the same in either form

    def __init__(self, scene: Scene) -> None:
        self.mass = scene.mass

    def energy(self, x: torch.Tensor, ctx: StepContext) -> torch.Tensor:
        d = x - ctx.y
        return 0.5 / ctx.h**2 * (self.mass.to(x.dtype) * d.square().sum(-1)).sum()


class MembraneNeoHookean:
    """Stable Neo-Hookean membrane on triangles (Smith et al. 2018, no log term).

    ``mu``/``lam`` are in N/m (Young's modulus x thickness). The term linearises to the Lamé
    pair ``(mu, lam - mu)``: get them from Young's modulus with
    ``stable_lame(et, nu, membrane=True)``. The energy is zero at rest.
    """

    name = "membrane"
    displacement = True

    def __init__(self, scene: Scene, triangles: torch.Tensor, mu: float, lam: float) -> None:
        rest = scene.rest
        c = rest[triangles]
        e1, e2 = c[:, 1] - c[:, 0], c[:, 2] - c[:, 0]
        n = torch.linalg.cross(e1, e2)
        self.area = 0.5 * n.norm(dim=-1)
        b0 = torch.nn.functional.normalize(e1, dim=-1)
        b1 = torch.nn.functional.normalize(torch.linalg.cross(n, e1), dim=-1)
        dm = torch.stack(
            (
                torch.stack(((b0 * e1).sum(-1), (b0 * e2).sum(-1)), -1),
                torch.stack(((b1 * e1).sum(-1), (b1 * e2).sum(-1)), -1),
            ),
            dim=-2,
        )
        self.dm_inv = torch.linalg.inv(dm)
        self.rest_basis = torch.stack((b0, b1), dim=-2)  # rows: in-plane rest axes
        self.triangles = triangles
        self.mu, self.lam = mu, lam
        self.scene = scene

    def deformation(self, x: torch.Tensor) -> torch.Tensor:
        c = x[self.triangles]
        ds = torch.stack((c[:, 1] - c[:, 0], c[:, 2] - c[:, 0]), dim=-1)  # (F, 3, 2)
        return ds @ self.dm_inv.to(x.dtype)

    def density(self, x: torch.Tensor) -> torch.Tensor:
        f = self.deformation(x)
        c = f.transpose(1, 2) @ f
        ic = trace(c)
        j = det2(c).clamp_min(1e-20).sqrt()
        alpha = 1.0 + self.mu / self.lam
        # minus the rest value 0.5 mu^2 / lam: zero energy at rest, same forces
        rest = 0.5 * self.mu * self.mu / self.lam
        return 0.5 * self.mu * (ic - 2.0) + 0.5 * self.lam * (j - alpha).square() - rest

    def strain(self, x: torch.Tensor, ctx: StepContext) -> tuple[torch.Tensor, torch.Tensor]:
        """Displacement form: ``C - I`` per triangle (F, 2, 2) without forming ``1 + small``,
        and the deformation gradient ``F0 + G`` (F, 3, 2). ``F0`` and ``F0^T F0 - I`` (the
        rest deformation, identity up to rounding) come from the origin in float64."""
        t = self.triangles

        def rest() -> tuple[torch.Tensor, torch.Tensor]:
            assert ctx.origin is not None
            c = ctx.origin[t]
            ds = torch.stack((c[:, 1] - c[:, 0], c[:, 2] - c[:, 0]), dim=-1)
            f0 = ds @ self.dm_inv.to(c.dtype)
            eye = torch.eye(2, dtype=c.dtype, device=c.device)
            return f0.to(x.dtype), (f0.transpose(1, 2) @ f0 - eye).to(x.dtype)

        f0, d0 = cached(self, "rest", ctx, x.dtype, rest)
        c = x[t]
        g = torch.stack((c[:, 1] - c[:, 0], c[:, 2] - c[:, 0]), dim=-1) @ self.dm_inv.to(x.dtype)
        a = f0.transpose(1, 2) @ g
        return d0 + a + a.transpose(1, 2) + g.transpose(1, 2) @ g, f0 + g

    def density_of_strain(self, delta: torch.Tensor) -> torch.Tensor:
        """:meth:`density` from ``C - I``: with ``s = J - 1 = d / (1 + J)``, ``d = det C - 1``,
        ``psi = mu/2 (tr - 2 s) + lam/2 s^2`` and ``tr - 2 s = (tr s - 2 det) / (1 + J)``,
        the same function with every first-order part cancelled in closed form."""
        tr = trace(delta)
        dt = det2(delta)
        d = tr + dt
        j = (1.0 + d).clamp_min(1e-20).sqrt()
        s = d / (1.0 + j)
        return 0.5 * self.mu * (tr * s - 2.0 * dt) / (1.0 + j) + 0.5 * self.lam * s.square()

    def energy(self, x: torch.Tensor, ctx: StepContext) -> torch.Tensor:
        if ctx.origin is not None:
            psi = self.density_of_strain(self.strain(x, ctx)[0])
            return (self.area.to(x.dtype) * psi).sum()
        return (self.area.to(x.dtype) * self.density(x)).sum()

    def fields(self, x: torch.Tensor, ctx: StepContext) -> dict[str, torch.Tensor]:
        f = self.deformation(x)
        c = f.transpose(1, 2) @ f
        stretch = torch.linalg.eigvalsh(c).clamp_min(0).sqrt()
        return {
            "membrane_energy_density": _per_vertex(self.scene, self.triangles, self.density(x)),
            "max_stretch": _per_vertex(self.scene, self.triangles, stretch[:, -1]),
            "min_stretch": _per_vertex(self.scene, self.triangles, stretch[:, 0]),
        }


def fibre_energy(e: torch.Tensor, k_tension: float, k_compress: float, band: float) -> torch.Tensor:
    """Energy density of a fibre at strain ``e``: stiffness ``k_compress`` in compression and
    ``k_tension`` beyond strain ``band``, ramped linearly in between (``band`` 0: a jump at
    zero strain). The energy is the double integral of the stiffness from zero strain, so a
    slack fibre stores the same as without the band."""
    if band <= 0.0:
        k = torch.where(e > 0, torch.full_like(e, k_tension), torch.full_like(e, k_compress))
        return 0.5 * k * e.square()
    w = band
    # double integral of the ramp r(e) = clamp(e / w, 0, 1) from zero strain, piece by piece
    # (whole expressions per piece, so the gradient is exact on the piece boundaries too)
    beyond = w * w / 6.0 + 0.5 * w * (e - w) + 0.5 * (e - w).square()
    ramp = torch.where(
        e <= 0.0, torch.zeros_like(e), torch.where(e < w, e.pow(3) / (6.0 * w), beyond)
    )
    return 0.5 * k_compress * e.square() + (k_tension - k_compress) * ramp


class FabricAnisotropic:
    """Woven or unidirectional fabric: tension-only fibres, shear with locking.

    Fibre directions are angles in the triangle's rest frame (radians). Fibres resist
    stretching with ``k_fibre`` (N/m) and buckle freely in compression (``k_compress``).
    With ``transition`` > 0 the fibre stiffness ramps linearly from ``k_compress`` at zero
    strain to ``k_fibre`` at strain ``transition``, so the energy is twice continuously
    differentiable where fibres go slack (Newton does not chatter there) and slack fibres
    store what they did before; with 0 the stiffness jumps at zero strain.
    In-plane shear angle ``gamma`` costs ``k_shear`` and, beyond ``lock_angle``, a cubic
    locking term ``k_lock``. Outputs fibre strain and shear angle for wrinkle screening.
    """

    name = "fabric"
    displacement = True

    def __init__(
        self,
        membrane: MembraneNeoHookean,
        warp_angle: float,
        weft_angle: float,
        k_fibre: float,
        k_compress: float,
        k_shear: float,
        lock_angle: float,
        k_lock: float,
        transition: float = 0.0,
    ) -> None:
        self.m = membrane
        self.transition = transition
        dt = membrane.area.dtype
        self.a = torch.tensor([math.cos(warp_angle), math.sin(warp_angle)], dtype=dt)
        self.b = torch.tensor([math.cos(weft_angle), math.sin(weft_angle)], dtype=dt)
        self.a, self.b = self.a.to(membrane.area.device), self.b.to(membrane.area.device)
        self.rest_cos = float(self.a @ self.b)
        self.k_fibre, self.k_compress = k_fibre, k_compress
        self.k_shear, self.lock_angle, self.k_lock = k_shear, lock_angle, k_lock

    def kinematics(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        f = self.m.deformation(x)
        fa, fb = f @ self.a.to(x.dtype), f @ self.b.to(x.dtype)
        la, lb = fa.norm(dim=-1), fb.norm(dim=-1)
        cos = ((fa * fb).sum(-1) / (la * lb).clamp_min(1e-12)).clamp(-0.999999, 0.999999)
        gamma = torch.acos(cos) - math.acos(self.rest_cos)
        return la - 1.0, lb - 1.0, gamma

    def kinematics_of(
        self, x: torch.Tensor, ctx: StepContext
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """:meth:`kinematics` in either form; the displacement form gets fibre strains from
        ``|F a|^2 - 1 = a^T (C - I) a`` over ``|F a| + 1``."""
        if ctx.origin is None:
            return self.kinematics(x)
        delta, f = self.m.strain(x, ctx)
        a, b = self.a.to(x.dtype), self.b.to(x.dtype)
        fa, fb = f @ a, f @ b
        la, lb = fa.norm(dim=-1), fb.norm(dim=-1)
        ea = (delta @ a * a).sum(-1) / (la + 1.0)
        eb = (delta @ b * b).sum(-1) / (lb + 1.0)
        cos = ((fa * fb).sum(-1) / (la * lb).clamp_min(1e-12)).clamp(-0.999999, 0.999999)
        return ea, eb, torch.acos(cos) - math.acos(self.rest_cos)

    def density(self, x: torch.Tensor, ctx: StepContext | None = None) -> torch.Tensor:
        ea, eb, gamma = self.kinematics(x) if ctx is None else self.kinematics_of(x, ctx)

        def fibre(e: torch.Tensor) -> torch.Tensor:
            return fibre_energy(e, self.k_fibre, self.k_compress, self.transition)

        lock = (gamma.abs() - self.lock_angle).clamp_min(0)
        return fibre(ea) + fibre(eb) + 0.5 * self.k_shear * gamma.square() + self.k_lock * lock**3

    def energy(self, x: torch.Tensor, ctx: StepContext) -> torch.Tensor:
        return (self.m.area.to(x.dtype) * self.density(x, ctx)).sum()

    def fields(self, x: torch.Tensor, ctx: StepContext) -> dict[str, torch.Tensor]:
        ea, eb, gamma = self.kinematics(x)
        tri = self.m.triangles
        return {
            "warp_strain": _per_vertex(self.m.scene, tri, ea),
            "weft_strain": _per_vertex(self.m.scene, tri, eb),
            "shear_angle_deg": _per_vertex(self.m.scene, tri, gamma.rad2deg()),
            "fibre_compression": _per_vertex(
                self.m.scene, tri, (-torch.minimum(ea, eb)).clamp_min(0)
            ),
        }


class HingeBending:
    """Discrete-shell dihedral bending, ``k_b (theta - theta_0)^2 |e|^2 / (A_1 + A_2) * 3``."""

    name = "bending"
    displacement = True

    def __init__(self, scene: Scene, triangles: torch.Tensor, k_bend: float) -> None:
        self.hinges = triangle_hinges(triangles)
        rest = scene.rest
        self.theta0 = self.angle(rest)
        a, b, e0, e1 = self.hinges.T
        el = (rest[e1] - rest[e0]).norm(dim=-1)
        area1 = 0.5 * torch.linalg.cross(rest[e0] - rest[a], rest[e1] - rest[a]).norm(dim=-1)
        area2 = 0.5 * torch.linalg.cross(rest[e1] - rest[b], rest[e0] - rest[b]).norm(dim=-1)
        self.weight = 3.0 * k_bend * el.square() / (area1 + area2).clamp_min(1e-20)

    def angle(self, x: torch.Tensor, ctx: StepContext | None = None) -> torch.Tensor:
        """Dihedral angle per hinge; with an origin in ``ctx``, from precise edge vectors."""
        if self.hinges.numel() == 0:
            return x.new_zeros(0)
        a, b, e0, e1 = self.hinges.T
        if ctx is not None and ctx.origin is not None:
            e, ea, eb = rel(x, ctx, e1, e0), rel(x, ctx, a, e0), rel(x, ctx, b, e0)
        else:
            e, ea, eb = x[e1] - x[e0], x[a] - x[e0], x[b] - x[e0]
        n1 = torch.linalg.cross(e, ea)
        n2 = torch.linalg.cross(eb, e)
        en = e / safe_norm(e)[..., None].clamp_min(1e-20)
        sin = (torch.linalg.cross(n1, n2) * en).sum(-1)
        cos = (n1 * n2).sum(-1)
        return torch.atan2(sin, cos)

    def energy(self, x: torch.Tensor, ctx: StepContext) -> torch.Tensor:
        if self.hinges.numel() == 0:
            return x.new_zeros(())
        d = self.angle(x, ctx) - self.theta0.to(x.dtype)
        d = torch.atan2(torch.sin(d), torch.cos(d))
        return (self.weight.to(x.dtype) * d.square()).sum()


class SolidHyperelastic:
    """Tetrahedral hyperelasticity: stable Neo-Hookean or compressible Mooney-Rivlin.

    ``model='neo_hookean'``: Smith et al. 2018 with ``mu``, ``lam`` (Pa); it linearises to the
    Lamé pair ``(mu, lam - mu)``, so use ``stable_lame(young, nu)``. Zero energy at rest.
    ``model='mooney_rivlin'``: ``c10 (I1b - 3) + c01 (I2b - 3) + kappa/2 (J - 1)^2`` with
    isochoric invariants; ``mu = 2 (c10 + c01)``. ``scale`` (T,) multiplies stiffness per
    tet (stiffness grading, SIMP densities, damaged elements). ``stretch_limit``: the largest
    principal stretch the material is meant for; a rollout beyond it is refused
    (``Problem.refused``).
    """

    name = "solid"
    displacement = True

    def __init__(
        self,
        scene: Scene,
        tets: torch.Tensor,
        *,
        model: str = "neo_hookean",
        mu: float = 1e4,
        lam: float = 1e5,
        c10: float = 0.0,
        c01: float = 0.0,
        kappa: float = 0.0,
        scale: torch.Tensor | None = None,
        stretch_limit: float | None = None,
    ) -> None:
        self.stretch_limit = stretch_limit
        rest = scene.rest
        c = rest[tets]
        dm = (c[:, 1:] - c[:, :1]).transpose(1, 2)
        self.volume = torch.linalg.det(dm.cpu().double()).to(rest.device, rest.dtype) / 6.0
        if (self.volume <= 0).any():
            raise ValueError("rest tetrahedra must have positive volume")
        self.dm_inv = torch.linalg.inv(dm.cpu().double()).to(rest.device, rest.dtype)
        self.tets, self.scene, self.model = tets, scene, model
        self.mu, self.lam, self.c10, self.c01, self.kappa = mu, lam, c10, c01, kappa
        self.scale = torch.ones_like(self.volume) if scale is None else scale

    def deformation(self, x: torch.Tensor) -> torch.Tensor:
        c = x[self.tets]
        return (c[:, 1:] - c[:, :1]).transpose(1, 2) @ self.dm_inv.to(x.dtype)

    def density(self, x: torch.Tensor) -> torch.Tensor:
        f = self.deformation(x)
        j = det3(f)
        ic = f.square().sum((-1, -2))
        if self.model == "neo_hookean":
            alpha = 1.0 + self.mu / self.lam
            # minus the rest value 0.5 mu^2 / lam: zero energy at rest, same forces
            rest = 0.5 * self.mu * self.mu / self.lam
            psi = 0.5 * self.mu * (ic - 3.0) + 0.5 * self.lam * (j - alpha).square() - rest
        elif self.model == "mooney_rivlin":
            c = f.transpose(1, 2) @ f
            i2 = 0.5 * (ic.square() - c.square().sum((-1, -2)))
            js = j.abs().clamp_min(1e-6)
            i1b, i2b = ic * js ** (-2.0 / 3.0), i2 * js ** (-4.0 / 3.0)
            # a smooth inversion barrier keeps J > 0 reachable from inverted states
            psi = (
                self.c10 * (i1b - 3.0)
                + self.c01 * (i2b - 3.0)
                + 0.5 * self.kappa * (j - 1.0).square()
            )
            psi = psi + self.kappa * (0.05 - j).clamp_min(0) ** 3
        else:
            raise ValueError(f"unknown solid model {self.model!r}")
        return self.scale.to(x.dtype) * psi

    def strain(self, x: torch.Tensor, ctx: StepContext) -> torch.Tensor:
        """Displacement form: ``A = F - I`` per tet (T, 3, 3), with ``F0 - I`` (the rest
        deformation, identity up to rounding) from the origin in float64."""
        t = self.tets

        def rest() -> torch.Tensor:
            assert ctx.origin is not None
            c = ctx.origin[t]
            f0 = (c[:, 1:] - c[:, :1]).transpose(1, 2) @ self.dm_inv.to(c.dtype)
            return (f0 - torch.eye(3, dtype=c.dtype, device=c.device)).to(x.dtype)

        a0 = cached(self, "rest", ctx, x.dtype, rest)
        c = x[t]
        return a0 + (c[:, 1:] - c[:, :1]).transpose(1, 2) @ self.dm_inv.to(x.dtype)

    def density_of_strain(self, a: torch.Tensor) -> torch.Tensor:
        """:meth:`density` from ``A = F - I`` in closed forms that cancel the first-order
        parts: ``J - 1 = tr A + (tr^2 A - tr A^2) / 2 + det A`` and ``C - I = A + A^T + A^T A``."""
        tr = trace(a)
        tr_aa = (a * a.transpose(1, 2)).sum((-1, -2))
        s = tr + 0.5 * (tr.square() - tr_aa) + det3(a)  # J - 1
        if self.model == "neo_hookean":
            # mu/2 (ic - 3) + lam/2 (J - 1 - mu/lam)^2 - mu^2/(2 lam)
            #   = mu (|A|^2 + tr A^2 - tr^2 A) / 2 - mu det A + lam/2 s^2
            sq = a.square().sum((-1, -2))
            psi = (
                self.mu * (0.5 * (sq + tr_aa - tr.square()) - det3(a)) + 0.5 * self.lam * s.square()
            )
        elif self.model == "mooney_rivlin":
            # I1b - 3 = (3 + tr D) J^(-2/3) - 3 and I2b - 3 = (3 + i2) J^(-4/3) - 3 with
            # D = C - I, i2 = I2 - 3. Their first-order parts cancel; written as
            # (tr D - 2 s) + (3 w1 + 2 s) + tr D w1 (w1 = J^(-2/3) - 1, s = J - 1), every
            # bracket is second order and computed without cancellation (expm1_tail)
            delta = a + a.transpose(1, 2) + a.transpose(1, 2) @ a
            trd = trace(delta)
            sq = a.square().sum((-1, -2))
            trd_2s = sq + tr_aa - tr.square() - 2.0 * det3(a)  # tr D - 2 s, second order
            i2m3 = 2.0 * trd + 0.5 * (trd.square() - delta.square().sum((-1, -2)))
            i2m3_4s = 2.0 * trd_2s + 0.5 * (trd.square() - delta.square().sum((-1, -2)))
            ls = torch.log1p(s.clamp_min(1e-6 - 1.0))  # log J, J clamped as in density
            w1, w2 = torch.expm1(-2.0 / 3.0 * ls), torch.expm1(-4.0 / 3.0 * ls)
            g = expm1_tail
            lin1 = 3.0 * g(-2.0 / 3.0 * ls) + 2.0 * g(ls)  # 3 w1 + 2 s
            lin2 = 3.0 * g(-4.0 / 3.0 * ls) + 4.0 * g(ls)  # 3 w2 + 4 s
            i1b3 = trd_2s + lin1 + trd * w1  # I1b - 3
            i2b3 = i2m3_4s + lin2 + i2m3 * w2  # I2b - 3
            psi = self.c10 * i1b3 + self.c01 * i2b3 + 0.5 * self.kappa * s.square()
            psi = psi + self.kappa * (-0.95 - s).clamp_min(0) ** 3
        else:
            raise ValueError(f"unknown solid model {self.model!r}")
        return self.scale.to(a.dtype) * psi

    def energy(self, x: torch.Tensor, ctx: StepContext) -> torch.Tensor:
        if ctx.origin is not None:
            psi = self.density_of_strain(self.strain(x, ctx))
            return (self.volume.to(x.dtype) * psi).sum()
        return (self.volume.to(x.dtype) * self.density(x)).sum()

    def cauchy(self, x: torch.Tensor) -> torch.Tensor:
        """Cauchy stress per tet (T, 3, 3) in Pa, from the first Piola stress by autograd."""
        f = self.deformation(x.detach()).requires_grad_(True)
        j = det3(f)
        ic = f.square().sum((-1, -2))
        mu, lam = (
            (self.mu, self.lam)
            if self.model == "neo_hookean"
            else (2.0 * (self.c10 + self.c01), self.kappa)
        )
        alpha = 1.0 + mu / lam
        psi = self.scale.to(x.dtype) * (0.5 * mu * (ic - 3.0) + 0.5 * lam * (j - alpha).square())
        (p,) = torch.autograd.grad(psi.sum(), f)
        return p @ f.transpose(1, 2) / j.detach().abs().clamp_min(1e-9)[:, None, None]

    def von_mises(self, x: torch.Tensor) -> torch.Tensor:
        """Cauchy von Mises stress per tet (Pa)."""
        sigma = self.cauchy(x)
        dev = sigma - sigma.diagonal(dim1=1, dim2=2).mean(-1)[:, None, None] * torch.eye(
            3, dtype=x.dtype, device=x.device
        )
        return (1.5 * dev.square().sum((-1, -2))).sqrt()

    def fields(self, x: torch.Tensor, ctx: StepContext) -> dict[str, torch.Tensor]:
        """Per-vertex fields, element values averaged by rest volume: strain energy density
        (J/m^3), von Mises stress and hydrostatic pressure (Pa, positive in compression) and
        the volume ratio J."""
        j = det3(self.deformation(x))
        sigma = self.cauchy(x)
        trace_ = sigma.diagonal(dim1=1, dim2=2).sum(-1)
        dev = sigma - (trace_ / 3.0)[:, None, None] * torch.eye(3, dtype=x.dtype, device=x.device)
        mises = (1.5 * dev.square().sum((-1, -2))).sqrt()
        v = self.volume
        return {
            "strain_energy_density": _per_vertex(self.scene, self.tets, self.density(x), v),
            "von_mises": _per_vertex(self.scene, self.tets, mises, v),
            "hydrostatic_pressure": _per_vertex(self.scene, self.tets, -trace_ / 3.0, v),
            "volume_ratio": _per_vertex(self.scene, self.tets, j, v),
        }


class RodElastic:
    """Discrete elastic rod without twist: stretching and curvature-binormal bending.

    ``k_stretch`` = E A (N), ``k_bend`` = E I (N m^2). Rest curvature is taken from the rest
    polyline, so pre-bent cables and hoses keep their shape.
    """

    name = "rod"
    displacement = True

    def __init__(
        self, scene: Scene, segments: torch.Tensor, k_stretch: float, k_bend: float
    ) -> None:
        rest = scene.rest
        self.segments, self.bends, self.scene = segments, rod_bends(segments), scene
        self.length0 = (rest[segments[:, 1]] - rest[segments[:, 0]]).norm(dim=-1)
        self.k_stretch, self.k_bend = k_stretch, k_bend
        if self.bends.numel():
            p, m, n = self.bends.T
            self.voronoi = 0.5 * (
                (rest[m] - rest[p]).norm(dim=-1) + (rest[n] - rest[m]).norm(dim=-1)
            )
            self.kappa0 = self.curvature(rest).norm(dim=-1)
        else:
            self.voronoi = rest.new_zeros(0)
            self.kappa0 = rest.new_zeros(0)

    def curvature(self, x: torch.Tensor, ctx: StepContext | None = None) -> torch.Tensor:
        p, m, n = self.bends.T
        if ctx is not None and ctx.origin is not None:
            e0, e1 = rel(x, ctx, m, p), rel(x, ctx, n, m)
        else:
            e0, e1 = x[m] - x[p], x[n] - x[m]
        denom = e0.norm(dim=-1) * e1.norm(dim=-1) + (e0 * e1).sum(-1)
        return 2.0 * torch.linalg.cross(e0, e1) / denom.clamp_min(1e-12)[:, None]

    def energy(self, x: torch.Tensor, ctx: StepContext) -> torch.Tensor:
        s = self.segments
        if ctx.origin is not None:
            strain = stretch(x, ctx, s[:, 0], s[:, 1], self.length0)[1] / self.length0.to(x.dtype)
        else:
            length = (x[s[:, 1]] - x[s[:, 0]]).norm(dim=-1)
            strain = length / self.length0.to(x.dtype) - 1.0
        e = 0.5 * self.k_stretch * (self.length0.to(x.dtype) * strain.square()).sum()
        if self.bends.numel():
            c = self.curvature(x, ctx)
            k0 = self.kappa0.to(x.dtype)
            # (|kb| - k0)^2 written as |kb|^2 - 2 k0 |kb| + k0^2: same value, but a straight
            # joint keeps its bending stiffness (Hessian) and the traced gradient stays finite
            d2 = c.square().sum(-1) - 2 * k0 * safe_norm(c) + k0.square()
            # 1/2 EI kappa^2 over the Voronoi length lbar with kappa = |kb| / lbar (Bergou et
            # al. 2008, eq. 3, with their l_i = 2 lbar): a circle of radius R stores EI/(2R^2)
            e = e + 0.5 * (self.k_bend * d2 / self.voronoi.to(x.dtype)).sum()
        return e

    def fields(self, x: torch.Tensor, ctx: StepContext) -> dict[str, torch.Tensor]:
        s = self.segments
        strain = (x[s[:, 1]] - x[s[:, 0]]).norm(dim=-1) / self.length0.to(x.dtype) - 1.0
        out = {"axial_strain": _per_vertex(self.scene, s, strain)}
        if self.bends.numel():
            vals = x.new_zeros(self.scene.vertex_count)
            vals[self.bends[:, 1]] = safe_norm(self.curvature(x)) / self.voronoi.to(x.dtype)
            out["curvature"] = vals
        return out


class Springs:
    """Zero- or finite-length springs: cable ties, stitches, clips, sutures, joints.

    ``pairs`` (P, 2) vertex pairs, or ``anchors`` (P, 3) world points (or one shared point)
    for (P,) vertices; control ``control`` (default ``anchors``) moves the anchors over time.
    ``rest_length`` is one length or one per spring. ``stiffness`` is per spring (N/m).
    """

    name = "springs"
    displacement = True

    def __init__(
        self,
        pairs: torch.Tensor | None = None,
        anchors: torch.Tensor | None = None,
        anchor_vertices: torch.Tensor | None = None,
        stiffness: float = 1e3,
        rest_length: float | torch.Tensor = 0.0,
        control: str = "anchors",
    ) -> None:
        self.pairs, self.anchors, self.anchor_vertices = pairs, anchors, anchor_vertices
        self.k, self.l0, self.control = stiffness, rest_length, control

    def energy(self, x: torch.Tensor, ctx: StepContext) -> torch.Tensor:
        e = x.new_zeros(())
        if self.pairs is not None and self.pairs.numel():
            if ctx.origin is not None:
                l0 = self.l0 if isinstance(self.l0, torch.Tensor) else float(self.l0)
                dl = stretch(x, ctx, self.pairs[:, 1], self.pairs[:, 0], l0)[1]
            else:
                dl = safe_norm(x[self.pairs[:, 0]] - x[self.pairs[:, 1]]) - self._rest(x)
            e = e + 0.5 * self.k * dl.square().sum()
        if self.anchors is not None and self.anchor_vertices is not None:
            anchors = ctx.controls.get(self.control, self.anchors)
            if ctx.origin is not None:
                points = torch.as_tensor(anchors, device=x.device)
                d = offset(x, ctx, self.anchor_vertices, points)
                if not isinstance(self.l0, torch.Tensor) and float(self.l0) == 0.0:
                    return e + 0.5 * self.k * d.square().sum()  # zero length: smooth at 0
            else:
                anchors = torch.as_tensor(anchors, dtype=x.dtype, device=x.device)
                d = x[self.anchor_vertices] - anchors
                if not isinstance(self.l0, torch.Tensor) and float(self.l0) == 0.0:
                    return e + 0.5 * self.k * d.square().sum()  # zero length: smooth at 0
            e = e + 0.5 * self.k * (safe_norm(d) - self._rest(x)).square().sum()
        return e

    def _rest(self, x: torch.Tensor) -> torch.Tensor | float:
        return self.l0.to(x.dtype) if isinstance(self.l0, torch.Tensor) else self.l0


class FrameAcceleration:
    """Pseudo-force of an accelerating reference frame (a crash pulse, a shaker table).

    Simulating in a frame with acceleration ``a(t)`` adds ``-m a`` to every vertex. Control
    ``control`` (default ``frame_accel``) gives the magnitude in m/s^2 along ``direction``
    of the pseudo-force (or a 3-vector). The potential is measured from the start of the
    step, so it is zero at ``x_t``.
    """

    name = "frame_acceleration"
    displacement = True  # x - x_prev is the same in either form
    load = True

    def __init__(
        self,
        scene: Scene,
        direction: tuple[float, float, float] = (1.0, 0.0, 0.0),
        control: str = "frame_accel",
    ) -> None:
        self.mass = scene.mass
        d = torch.tensor(direction, dtype=scene.rest.dtype, device=scene.rest.device)
        self.direction = d / d.norm()
        self.control = control

    def energy(self, x: torch.Tensor, ctx: StepContext) -> torch.Tensor:
        a = ctx.controls.get(self.control, 0.0)
        acc = torch.as_tensor(a, dtype=x.dtype, device=x.device)
        if acc.ndim == 0:
            # a Python zero adds nothing; a tensor (an exported step's input) is not read
            if not isinstance(a, torch.Tensor) and float(a) == 0.0:
                return x.new_zeros(())
            acc = acc * self.direction.to(x.dtype)
        force = self.mass.to(x.dtype)[:, None] * acc
        return -((x - ctx.x_prev.to(x.dtype)) * force).sum()


class EnclosedGas:
    """Adiabatic gas in a closed triangle surface (airbags, balloons, seals' cavities).

    ``E(V) = K(t) V^(1-gamma) / (gamma - 1) + p_ambient V`` so ``-dE/dV = p(V) - p_ambient``
    with ``p = K V^-gamma``. ``K(t) = p_inflated * V_inflated^gamma * fill(t)`` follows an
    inflator mass-flow ramp, ``fill`` in [0, 1] supplied as control ``gas_fill``.
    """

    name = "gas"
    displacement = True
    load = True  # the gas pressure drives the cushion

    def __init__(
        self,
        triangles: torch.Tensor,
        p_inflated: float,
        v_inflated: float,
        gamma: float = 1.4,
        p_ambient: float = 101_325.0,
    ) -> None:
        self.triangles = triangles
        self.k_full = p_inflated * v_inflated**gamma
        self.gamma, self.p_ambient = gamma, p_ambient

    def volume(self, x: torch.Tensor, ctx: StepContext | None = None) -> torch.Tensor:
        """Enclosed volume; with an origin, from corners relative to the rest centroid (the
        sum is the same for a closed surface, without products of 1 m coordinates)."""
        if ctx is None or ctx.origin is None:
            c = x[self.triangles]
        else:

            def centred() -> torch.Tensor:
                assert ctx.origin is not None
                rest = ctx.origin[self.triangles]
                return (rest - rest.reshape(-1, 3).mean(0)).to(x.dtype)

            c = cached(self, "centred", ctx, x.dtype, centred) + x[self.triangles]
        return (c[:, 0] * torch.linalg.cross(c[:, 1], c[:, 2])).sum() / 6.0

    def pressure(self, x: torch.Tensor, ctx: StepContext) -> torch.Tensor:
        fill = float(ctx.controls.get("gas_fill", 1.0))  # type: ignore[arg-type]
        v = self.volume(x).clamp_min(1e-9)
        return fill * self.k_full * v ** (-self.gamma)

    def energy(self, x: torch.Tensor, ctx: StepContext) -> torch.Tensor:
        fill = float(ctx.controls.get("gas_fill", 1.0))  # type: ignore[arg-type]
        v = self.volume(x, ctx)
        vs = v.clamp_min(1e-9)
        gas = fill * self.k_full * vs ** (1.0 - self.gamma) / (self.gamma - 1.0)
        # below the clamp the potential continues linearly so the gradient stays finite. The
        # slope (~1e15) enters only where the clamp is active: written as (vs - v) * slope
        # everywhere, its +slope and -slope gradient paths cancelled only after the ~1e5 Pa
        # pressure terms were added, which left an exactly-zero float32 gradient
        slope = fill * self.k_full * 1e-9 ** (-self.gamma)
        below = torch.where(v < 1e-9, (vs - v) * slope, torch.zeros_like(v))
        return gas + below + self.p_ambient * v


class PointLoads:
    """External forces on vertices (weight is already in the inertial target ``y``)."""

    name = "loads"
    displacement = True  # linear: the gradient is the same in either form
    load = True  # an applied force: counts in the step's load scale

    def __init__(self, vertices: torch.Tensor, force: torch.Tensor) -> None:
        self.vertices, self.force = vertices, force  # force: (V, 3) N, or control 'loads'

    def energy(self, x: torch.Tensor, ctx: StepContext) -> torch.Tensor:
        force = ctx.controls.get("loads", self.force)
        assert isinstance(force, torch.Tensor)
        return -(x[self.vertices] * force.to(x.dtype)).sum()
