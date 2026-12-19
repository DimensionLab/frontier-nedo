# SPDX-License-Identifier: Apache-2.0
"""Newton reference, rod bending against beam theory, and surface pressure loads."""

from __future__ import annotations

import math

import pytest
import torch
from frontier.solvers import reference

from frontier_nedo import Problem
from frontier_nedo.energy import PointLoads, RodElastic, SolidHyperelastic, StepContext
from frontier_nedo.mesh import Body, Scene
from frontier_nedo.newton import element_tangents
from frontier_nedo.pressure import (
    CallbackPressure,
    FlatPlatePressure,
    SurfacePressureLoad,
    flat_plate_force,
)
from frontier_nedo.shapes import box_tets, polyline

pytest.importorskip("scipy")

F64 = torch.float64


def cantilever_rod(n: int = 41, ei: float = 10.0, force: float = 1e-3) -> Problem:
    pts = torch.stack(
        [
            torch.linspace(0, 1.0, n, dtype=F64),
            torch.zeros(n, dtype=F64),
            torch.zeros(n, dtype=F64),
        ],
        -1,
    )
    pin = torch.zeros(n, dtype=torch.bool)
    pin[:2] = True
    scene = Scene([Body("r", pts, segments=polyline(pts), pinned=pin, density=1e-6)])
    terms = [
        RodElastic(scene, scene.segments, 1e6, ei),
        PointLoads(torch.tensor([n - 1]), torch.tensor([[0.0, 0.0, -force]], dtype=F64)),
    ]
    return Problem(
        "cantilever",
        scene,
        terms,
        dt=1.0,
        steps=1,
        gravity=(0.0, 0.0, 0.0),
        pinned_targets=lambda t: pts[pin],
        quasi_static=True,
        meta={"reference": "newton"},
    )


def test_rod_cantilever_matches_euler_bernoulli() -> None:
    """Rod bending stores 1/2 EI kappa^2 per length (it stored twice that before)."""
    n, ei, force = 41, 10.0, 1e-3
    p = cantilever_rod(n, ei, force)
    state, report = reference(p, p.initial())
    assert report.residual < 1e-6
    free_length = 1.0 - 1.0 / (n - 1)  # clamped by the first two vertices
    expected = force * free_length**3 / (3 * ei)
    assert math.isclose(-float(state.x[-1, 2]), expected, rel_tol=0.05)


def solid_cantilever() -> tuple[Problem, float]:
    length, side, load, young, nu = 0.1, 0.01, 5.0, 2e9, 0.3
    pts, tets = box_tets(13, 3, 3, (length, side, side), dtype=F64)
    pts = pts - pts.min(0).values
    pin = pts[:, 0] < 1e-9
    scene = Scene([Body("beam", pts, tets=tets, pinned=pin, density=1.0)])
    mu, lam = young / (2 * (1 + nu)), young * nu / ((1 + nu) * (1 - 2 * nu))
    tip = torch.nonzero(pts[:, 0] > length - 1e-9).flatten()
    force = torch.zeros(tip.numel(), 3, dtype=F64)
    force[:, 2] = -load / tip.numel()
    terms = [SolidHyperelastic(scene, tets, mu=mu, lam=lam + mu), PointLoads(tip, force)]
    p = Problem(
        "solid_cantilever",
        scene,
        terms,
        dt=1.0,
        steps=1,
        gravity=(0.0, 0.0, 0.0),
        pinned_targets=lambda t: pts[pin],
        quasi_static=True,
        meta={"reference": "newton"},
    )
    e_i = young * side**4 / 12
    return p, load * length**3 / (3 * e_i)


def test_newton_reference_converges_where_lbfgs_stalls() -> None:
    p, beam = solid_cantilever()
    solid = next(t for t in p.terms if isinstance(t, SolidHyperelastic))
    k = element_tangents(solid, p.scene.rest.double() + 1e-6)
    assert torch.allclose(k, k.transpose(1, 2), atol=1e-6 * float(k.abs().max()))
    newton_state, newton_report = reference(p, p.initial())
    assert newton_report.iterations < 30
    assert newton_report.residual < 1e-6 * newton_report.residual0
    # coarse linear tetrahedra lock in bending: same order as beam theory, stiffer
    tip = -float(newton_state.x[:, 2].min())
    assert 0.2 * beam < tip < 1.05 * beam
    p.meta["reference"] = "lbfgs"
    _, lbfgs_report = reference(p, p.initial(), max_iter=300)
    assert lbfgs_report.residual > 100 * newton_report.residual


def test_surface_pressure_load_and_flat_plate() -> None:
    pts = torch.tensor([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]], dtype=F64)
    tris = torch.tensor([[0, 1, 2], [0, 2, 3]])
    scene = Scene([Body("m", pts, triangles=tris)])
    ctx = StepContext(pts, torch.zeros_like(pts), pts.clone(), 1.0, 1.0, {})
    load = SurfacePressureLoad(scene, tris, FlatPlatePressure((0.0, 0.0, -1.0), speed=10.0))
    load.follow = False
    f = load.nodal_forces(pts, ctx)
    assert torch.allclose(f.sum(0)[2], torch.tensor(-flat_plate_force(1.0, 10.0, 90.0), dtype=F64))
    x = pts + 0.05 * torch.randn(pts.shape, generator=torch.Generator().manual_seed(0), dtype=F64)
    xr = x.clone().requires_grad_(True)
    (g,) = torch.autograd.grad(load.energy(xr, ctx), xr)
    assert torch.allclose(g, -f)  # frozen load: the gradient is minus the nodal forces
    seen: dict[str, object] = {}

    def callback(c: torch.Tensor, n: torch.Tensor, controls: dict) -> torch.Tensor:
        seen.update(controls)
        return torch.full((c.shape[0],), 2.0)

    load2 = SurfacePressureLoad(scene, tris, CallbackPressure(callback), follow=False)
    ctx.controls["wind_speed"] = 3.0
    assert math.isclose(float(load2.nodal_forces(pts, ctx).sum(0)[2]), 2.0, rel_tol=1e-9)
    assert seen["wind_speed"] == 3.0
