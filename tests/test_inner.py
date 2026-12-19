# SPDX-License-Identifier: Apache-2.0
"""The inner-solve hook of the Newton references."""

from __future__ import annotations

from typing import Any

import pytest
import torch
from frontier.solvers import State, reference

from frontier_nedo import Problem
from frontier_nedo.energy import PointLoads, SolidHyperelastic
from frontier_nedo.inner import NewtonSystem
from frontier_nedo.mesh import Body, Scene
from frontier_nedo.rods import RodNetwork, chain_bends
from frontier_nedo.shapes import box_tets

pytest.importorskip("scipy")

F64 = torch.float64


def _direct(system: NewtonSystem) -> tuple[torch.Tensor, dict[str, Any]]:
    import numpy as np
    import scipy.sparse.linalg as spla

    d = spla.spsolve(system.matrix().tocsc(), system.rhs.numpy())
    return torch.from_numpy(np.asarray(d)), {"solver": "direct"}


def _uphill(system: NewtonSystem) -> tuple[torch.Tensor, dict[str, Any]]:
    return -system.rhs, {"solver": "uphill"}


def _check_products(system: NewtonSystem) -> tuple[torch.Tensor, dict[str, Any]]:
    h = torch.from_numpy(system.matrix().toarray())
    v = torch.randn(system.rhs.numel(), 2, dtype=F64, generator=torch.Generator().manual_seed(0))
    hv = system.hvp(v.T).T
    err = float((hv - h @ v).norm() / (h @ v).norm())
    return _direct(system)[0], {"product_error": err}


def _solid() -> Problem:
    """A Neo-Hookean cantilever under a tip load (sparse element tangents)."""
    length, side, young, nu = 0.1, 0.01, 2e9, 0.3
    pts, tets = box_tets(9, 3, 3, (length, side, side), dtype=F64)
    pts = pts - pts.min(0).values
    pin = pts[:, 0] < 1e-9
    scene = Scene([Body("beam", pts, tets=tets, pinned=pin, density=1.0)])
    mu, lam = young / (2 * (1 + nu)), young * nu / ((1 + nu) * (1 - 2 * nu))
    tip = torch.nonzero(pts[:, 0] > length - 1e-9).flatten()
    force = torch.zeros(tip.numel(), 3, dtype=F64)
    force[:, 2] = -5.0 / tip.numel()
    terms = [SolidHyperelastic(scene, tets, mu=mu, lam=lam + mu), PointLoads(tip, force)]
    return Problem(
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


def _rod() -> Problem:
    """A clamped rod under its weight (the rod Newton with coloured products)."""
    n, length, ei = 21, 0.3, 0.05
    spacing = length / (n - 1)
    rest = torch.stack(
        (
            torch.arange(n, dtype=F64) * spacing,
            torch.zeros(n, dtype=F64),
            torch.zeros(n, dtype=F64),
        ),
        -1,
    )
    segs = torch.stack((torch.arange(n - 1), torch.arange(1, n)), 1)
    pinned = torch.zeros(n, dtype=torch.bool)
    pinned[:2] = True
    scene = Scene([Body("beam", rest, segments=segs, pinned=pinned, density=1.0 / 9.81)])
    rod = RodNetwork(
        scene,
        segs,
        torch.tensor(chain_bends(list(range(n)))),
        torch.full((n - 1,), 100 * ei / spacing**2),
        torch.full((n - 2,), ei),
    )
    return Problem(
        "cantilever", scene, [rod], dt=0.05, steps=1, quasi_static=True, newton_reference=True
    )


def _start(p: Problem) -> State:
    x = p.initial().x.double()
    return State(x, torch.zeros_like(x))


@pytest.mark.parametrize("make", [_solid, _rod])
def test_inner_direct_solve_matches_the_default(make) -> None:
    base = make()
    state = _start(base)
    ref, rep = reference(base, state)
    p = make()
    p.newton_inner, p.newton_stats = _direct, []
    out, rep2 = reference(p, state)
    assert rep2.residual <= max(1e-6 * rep2.residual0, 1e-9)
    assert torch.allclose(out.x, ref.x, atol=1e-9 * float(ref.x.abs().max()))
    assert len(p.newton_stats) == rep2.iterations
    assert all(s["solver"] == "direct" and not s["inner_rejected"] for s in p.newton_stats)
    assert all(s["assemblies"] == 1 for s in p.newton_stats)


@pytest.mark.parametrize("make", [_solid, _rod])
def test_uphill_directions_are_rejected_and_newton_still_converges(make) -> None:
    p = make()
    p.newton_inner, p.newton_stats = _uphill, []
    out, rep = reference(p, _start(p))
    assert rep.residual <= max(1e-6 * rep.residual0, 1e-9)
    assert p.newton_stats and all(s["inner_rejected"] for s in p.newton_stats)


@pytest.mark.parametrize("make", [_solid, _rod])
def test_hessian_vector_products_match_the_assembled_tangent(make) -> None:
    p = make()
    p.newton_inner, p.newton_stats = _check_products, []
    reference(p, _start(p))
    assert max(s["product_error"] for s in p.newton_stats) < 1e-8
    assert p.newton_stats[0]["hvps"] == 2


def _inexact(system: NewtonSystem) -> tuple[torch.Tensor, dict[str, Any]]:
    """The exact direction with a relative error of 1e-3, as an inexact Krylov solve has."""
    d = _direct(system)[0]
    noise = torch.randn(d.shape, dtype=F64, generator=torch.Generator().manual_seed(1))
    return d + 1e-3 * float(d.norm()) * noise / float(noise.norm()), {}


@pytest.mark.parametrize("make", [_solid, _rod])
def test_inexact_directions_converge_past_the_energy_round_off(make) -> None:
    p = make()
    p.newton_inner, p.newton_stats = _inexact, []
    _, rep = reference(p, _start(p))
    assert rep.residual <= 1e-7 * rep.residual0 or rep.residual <= 1e-9
    assert not any(s["inner_rejected"] for s in p.newton_stats)
