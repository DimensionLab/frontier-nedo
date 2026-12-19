# SPDX-License-Identifier: Apache-2.0
"""Newton-Krylov inner solves with classical preconditioners."""

from __future__ import annotations

from typing import Any

import pytest
import torch
from frontier.solvers import State, reference

from frontier_nedo import Problem
from frontier_nedo import krylov as K
from frontier_nedo.energy import MembraneNeoHookean, PointLoads
from frontier_nedo.mesh import Body, Scene
from frontier_nedo.shapes import grid_sheet

pytest.importorskip("scipy")

F64 = torch.float64


def _sheet(load: float = 0.5) -> Problem:
    """A membrane pinned on two edges with a point load in the middle (dense tangent)."""
    pts, tri = grid_sheet(7, 7, 0.2, 0.2, dtype=F64)
    pin = (pts[:, 0].abs() > 0.099) | (pts[:, 1].abs() > 0.099)
    pts = pts.clone()
    pts[:, :2] *= 1.02  # prestretched
    scene = Scene([Body("sheet", pts, triangles=tri, pinned=pin, density=1.0)])
    mid = torch.tensor([int((pts[:, :2].norm(dim=1)).argmin())])
    terms = [
        MembraneNeoHookean(scene, tri, mu=400.0, lam=800.0),
        PointLoads(mid, torch.tensor([[0.0, 0.0, -load]], dtype=F64)),
    ]
    return Problem(
        "sheet",
        scene,
        terms,
        dt=1.0,
        steps=2,
        gravity=(0.0, 0.0, 0.0),
        pinned_targets=lambda t: pts[pin],
        quasi_static=True,
        meta={"reference": "newton"},
    )


def _start(p: Problem) -> State:
    x = p.initial().x.double()
    return State(x, torch.zeros_like(x))


def _solve(p: Problem, inner):
    p.newton_inner, p.newton_stats = inner, []
    out, rep = reference(p, _start(p))
    return out, rep, p.newton_stats


@pytest.mark.parametrize(
    "pre",
    [K.Identity(), K.Jacobi(), K.BlockJacobi(), K.IncompleteCholesky()],
    ids=lambda p: p.name,
)
@pytest.mark.parametrize("matrix_free", [False, True])
def test_truncated_pcg_newton_reaches_the_reference(pre, matrix_free) -> None:
    ref, _ = reference(_sheet(), _start(_sheet()))
    out, rep, stats = _solve(_sheet(), K.krylov(pre, matrix_free=matrix_free))
    assert rep.residual <= 1e-6 * rep.residual0
    assert not any(s["inner_rejected"] for s in stats)
    assert torch.allclose(out.x, ref.x, atol=1e-8)
    if matrix_free and isinstance(pre, K.Identity):
        assert all(s["assemblies"] == 0 for s in stats)


def test_lagged_preconditioner_is_set_up_once_per_step() -> None:
    _, rep, stats = _solve(_sheet(), K.krylov(K.Jacobi(), matrix_free=True, lagged=True))
    assert rep.residual <= 1e-6 * rep.residual0
    assert sum(s["assemblies"] for s in stats) == 1  # one load step in this solve
    assert len(stats) > 1


def test_python_ichol0_is_exact_on_a_tridiagonal_matrix() -> None:
    import numpy as np
    import scipy.sparse as sp

    n = 30
    a = sp.csr_matrix(4 * np.eye(n) - np.eye(n, k=1) - np.eye(n, k=-1))
    lower = K.ichol0(a)
    assert lower is not None
    assert np.allclose((lower @ lower.T).toarray(), a.toarray())  # no fill-in to drop
    assert K.ichol0(sp.csr_matrix(np.diag(-np.ones(n)))) is None  # breakdown is reported


def test_indefinite_tangent_is_shifted_like_the_direct_solve() -> None:
    from frontier_nedo.inner import NewtonSystem

    a = torch.diag(torch.tensor([2.0, 2.0, 2.0, -5.0, -5.0, -5.0], dtype=torch.float64))
    rhs = torch.ones(6, dtype=torch.float64)
    step: Any = None  # the products below never look at the step
    system = NewtonSystem(
        None, torch.zeros(2, 3), step, torch.arange(6), rhs, 0, float(rhs.norm()),
        lambda v: a @ v, lambda: None,
    )  # fmt: skip
    d, info = K.krylov(K.Identity(), matrix_free=True)(system)
    assert info["negative_curvature"] and info["shift"] > 5.0  # past the most negative eigenvalue
    assert float(d @ rhs) > 0.0  # a descent direction
    shifted = a + info["shift"] * torch.eye(6, dtype=torch.float64)
    assert float((shifted @ d - rhs).norm()) <= 0.5 * float(rhs.norm())  # within the forcing
    _, plain = K.krylov(K.Identity(), matrix_free=True, shift=False)(system)
    assert plain["shift"] == 0.0
