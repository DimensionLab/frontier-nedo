# SPDX-License-Identifier: Apache-2.0
"""Fluid pressure loads on surfaces, for one-way and two-way coupled structural solves.

The learned solver needs a potential, and a follower pressure (one that turns with the
surface) has none. :class:`SurfacePressureLoad` therefore freezes the load at a *load
shape* ``s`` within one solve: the force on each triangle is ``dp_f(s) A_f(s) n_f(s)``,
distributed equally to its three vertices, and the energy is ``-sum_v f_v . x_v``. The
shape ``s`` is, in order of precedence: the control ``load_shape`` (a partitioned coupling
loop sets it to the last structural iterate), the rest shape (one-way coupling,
``follow=False``), or the previous time step's positions (explicit coupling).

The pressure comes from a :class:`PressureModel`. Two exist:

- :class:`FlatPlatePressure`, an analytic quasi-steady model: ``dp = q C_N(alpha)`` with
  ``q = 1/2 rho U^2`` and the flat-plate normal-force coefficient
  ``C_N = C_D90 sin(alpha)`` (cross-flow model, Hoerner 1965, *Fluid-Dynamic Drag*, ch. 3),
  ``alpha`` the local angle between the wind and the surface. It has no wake, no shielding,
  no attached-flow lift at small angles and no unsteady terms.
- :class:`CallbackPressure`, which calls any function that maps face centroids, normals and
  the step's controls to pressure: a trained field surrogate, a panel method, a CFD
  solver's last result. This is the hook for partitioned fluid-structure coupling.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from typing import Any, Protocol

import torch

from .energy import StepContext, _per_vertex, positions
from .mesh import Scene


class PressureModel(Protocol):
    """Net pressure (Pa) on each face along its unit normal.

    A model that needs the whole surface (a panel method, a field surrogate that reads the
    vertices) may also define ``pressure_on(shape, triangles, ctx) -> (F,)``;
    :class:`SurfacePressureLoad` then calls that instead of ``pressure``. In an exported step a
    model gets its controls as 0-d tensors and may use tensor operations only; one that needs
    another form for that switches to it in ``prepare_export()``.
    """

    def pressure(
        self, centroids: torch.Tensor, normals: torch.Tensor, ctx: StepContext
    ) -> torch.Tensor:
        """Net pressure (Pa) on each face along its unit normal ``normals`` (F, 3)."""
        ...


def control_value(ctx: StepContext, key: str, default: float) -> Any:
    """A scalar control as a float, or as the 0-d tensor it was given as (an exported step
    reads its controls as graph inputs)."""
    v = ctx.controls.get(key, default)
    return v if isinstance(v, torch.Tensor) else float(v)


class FlatPlatePressure:
    """Quasi-steady flat-plate pressure: ``dp = 1/2 rho U^2 C_D90 sin(alpha) sign(n . u)``.

    ``wind`` is the unit wind direction; the speed ``U`` (m/s) comes from the control
    ``wind_speed`` (default ``speed``). ``rho`` = 1.225 kg/m^3 (ISA sea level).
    ``cd90`` = 1.17 is the drag coefficient of a square plate normal to the flow (Hoerner).
    The sign makes the load push the surface downwind whichever way its normal points.
    """

    def __init__(
        self,
        wind: tuple[float, float, float],
        *,
        speed: float = 10.0,
        rho: float = 1.225,
        cd90: float = 1.17,
    ) -> None:
        w = torch.tensor(wind, dtype=torch.float64)
        self.wind = w / w.norm()
        self.speed, self.rho, self.cd90 = speed, rho, cd90

    def pressure(
        self, centroids: torch.Tensor, normals: torch.Tensor, ctx: StepContext
    ) -> torch.Tensor:
        u = control_value(ctx, "wind_speed", self.speed)
        q = 0.5 * self.rho * u * u
        cos_n = normals @ self.wind.to(normals)  # = sin(alpha), signed
        return q * self.cd90 * cos_n.abs() * torch.sign(cos_n)


class CallbackPressure:
    """Pressure from any function: ``fn(centroids, normals, controls) -> dp (F,)``.

    ``fn`` receives face centroids and unit normals (float32 on ``device``) and the step's
    controls, and returns the net pressure on each face along its normal (Pa). Inputs are
    detached, so no gradient flows through ``fn``; the load is frozen within one solve.
    """

    def __init__(
        self,
        fn: Callable[[torch.Tensor, torch.Tensor, dict[str, Any]], torch.Tensor],
        *,
        device: torch.device | str = "cpu",
    ) -> None:
        self.fn, self.device = fn, torch.device(device)

    def pressure(
        self, centroids: torch.Tensor, normals: torch.Tensor, ctx: StepContext
    ) -> torch.Tensor:
        with torch.no_grad():
            p = self.fn(
                centroids.detach().float().to(self.device),
                normals.detach().float().to(self.device),
                ctx.controls,
            )
        return p.to(centroids)


def face_geometry(x: torch.Tensor, triangles: torch.Tensor) -> tuple[torch.Tensor, ...]:
    """Centroids (F, 3), unit normals (F, 3) and areas (F,) of triangles at ``x``."""
    c = x[triangles]
    n = torch.linalg.cross(c[:, 1] - c[:, 0], c[:, 2] - c[:, 0])
    area2 = n.norm(dim=-1).clamp_min(1e-30)
    return c.mean(1), n / area2[:, None], 0.5 * area2


class SurfacePressureLoad:
    """Pressure on triangles, frozen at a load shape so it has a potential (see module doc)."""

    name = "pressure"
    displacement = True  # -f . x: the gradient is the same in either form
    load = True  # an applied force: counts in the step's load scale

    def __init__(
        self,
        scene: Scene,
        triangles: torch.Tensor,
        model: PressureModel,
        *,
        follow: bool = True,
    ) -> None:
        self.scene, self.triangles, self.model, self.follow = scene, triangles, model, follow
        self._cache: tuple[torch.Tensor, tuple[Any, ...], torch.Tensor] | None = None
        self._frozen: tuple[StepContext, torch.Tensor] | None = None
        # the control holding a given face pressure (F,), set by the problem when the
        # pressure comes from outside (a deployed step, a co-simulation); None: the model
        self.field: str | None = None
        self._export = False

    def prepare_export(self) -> None:
        """Compute the pressure from tensors only: no comparison with the last load shape."""
        self._export = True
        prepare = getattr(self.model, "prepare_export", None)
        if prepare is not None:
            prepare()

    def face_pressure(self, s: torch.Tensor, ctx: StepContext) -> torch.Tensor:
        """Net pressure per face (Pa) on load shape ``s``. The last result is reused while
        the load shape and the scalar controls are unchanged: the shape is frozen during a
        solve, and a surrogate or panel method is far costlier than one gradient. A face
        pressure given in the control :attr:`field` is used as it is."""
        given = ctx.controls.get(self.field) if self.field else None
        if isinstance(given, torch.Tensor):
            return given.to(s)
        if self._export:  # one load shape per context, so each step computes its load once
            if self._frozen is None or self._frozen[0] is not ctx:
                self._frozen = (ctx, self._model_pressure(s, ctx))
            return self._frozen[1]
        key = tuple(
            sorted((k, float(v)) for k, v in ctx.controls.items() if isinstance(v, int | float))
        )
        if self._cache is not None:
            shape, ckey, dp = self._cache
            if ckey == key and shape.shape == s.shape and torch.equal(shape, s.to(shape)):
                return dp.to(s)
        dp = self._model_pressure(s, ctx)
        self._cache = (s.detach().clone(), key, dp)
        return dp

    def _model_pressure(self, s: torch.Tensor, ctx: StepContext) -> torch.Tensor:
        whole = getattr(self.model, "pressure_on", None)
        if whole is not None:
            return whole(s, self.triangles, ctx).detach()
        centroids, normals, _ = face_geometry(s, self.triangles)
        return self.model.pressure(centroids, normals, ctx).detach()

    def load_shape(self, x: torch.Tensor, ctx: StepContext) -> torch.Tensor:
        """Positions the load is frozen at. The control ``load_shape`` and ``x_prev`` are in
        the unknowns' form (displacements when the problem uses them)."""
        shape = ctx.controls.get("load_shape")
        if isinstance(shape, torch.Tensor):
            return positions(shape.to(x), ctx)
        return positions(ctx.x_prev.to(x), ctx) if self.follow else self.scene.rest.to(x)

    def nodal_forces(self, x: torch.Tensor, ctx: StepContext) -> torch.Tensor:
        """Vertex forces (N, 3) in newton from the pressure on the load shape."""
        s = self.load_shape(x, ctx).detach()
        _, normals, area = face_geometry(s, self.triangles)
        dp = self.face_pressure(s, ctx)
        ramp = control_value(ctx, "load_scale", 1.0)
        f_face = (ramp * dp * area)[:, None] * normals / 3.0
        f = x.new_zeros(x.shape)
        for k in range(3):
            f.index_add_(0, self.triangles[:, k], f_face)
        return f

    def energy(self, x: torch.Tensor, ctx: StepContext) -> torch.Tensor:
        return -(self.nodal_forces(x, ctx) * x).sum()

    def fields(self, x: torch.Tensor, ctx: StepContext) -> dict[str, torch.Tensor]:
        s = self.load_shape(x, ctx).detach()
        dp = self.face_pressure(s, ctx) * control_value(ctx, "load_scale", 1.0)
        return {"pressure": _per_vertex(self.scene, self.triangles, dp)}


def flat_plate_force(area: float, speed: float, alpha_deg: float, rho: float = 1.225) -> float:
    """Normal force (N) on a rigid flat plate of ``area`` m^2 at ``alpha_deg`` incidence."""
    return 0.5 * rho * speed**2 * 1.17 * math.sin(math.radians(alpha_deg)) * area
