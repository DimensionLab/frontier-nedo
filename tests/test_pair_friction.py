# SPDX-License-Identifier: Apache-2.0
"""Pair-contact friction: the potential's gradient is its derivative."""

from __future__ import annotations

import pytest
import torch
from frontier.solvers import State

from frontier_nedo import Problem
from frontier_nedo.contact import PairContact
from frontier_nedo.mesh import Body, Scene
from frontier_nedo.shapes import grid_sheet

F64 = torch.float64


def _two_sheets(displacement: bool) -> tuple[Problem, PairContact]:
    low, tri = grid_sheet(5, 5, 0.2, 0.2, dtype=F64)
    high, _ = grid_sheet(4, 4, 0.12, 0.12, z=0.008, dtype=F64)
    scene = Scene(
        [
            Body("low", low, triangles=tri, pinned=torch.zeros(len(low), dtype=torch.bool)),
            Body("high", high, triangles=grid_sheet(4, 4, 0.12, 0.12)[1]),
        ]
    )
    contact = PairContact(scene, radius=0.02, query_radius=0.04, stiffness=1e6, friction=0.5)
    problem = Problem(
        "sheets",
        scene,
        [contact],
        dt=1e-3,
        steps=1,
        gravity=(0.0, 0.0, 0.0),
        quasi_static=True,
    )
    return problem.use_displacement(displacement), contact


@pytest.mark.parametrize("displacement", [False, True])
def test_pair_friction_gradient_is_the_derivative_of_its_energy(displacement: bool) -> None:
    problem, contact = _two_sheets(displacement)
    x0 = problem.initial().x.double()
    step = problem.begin(State(x0, torch.zeros_like(x0)))
    x = step.start
    problem.moved(x, step)  # lag loads (and normals) here
    ctx = problem.context(step)
    assert contact.vt[0].numel() > 0  # vertex-triangle pairs in range
    # move away from the lag point: slide the upper sheet and tilt it, so the pair normals
    # at the new point differ from the lagged ones
    gen = torch.Generator().manual_seed(0)
    upper = torch.zeros(x.shape[0], dtype=torch.bool)
    upper[25:] = True
    pos = problem.positions(x)
    tilt = torch.zeros_like(x)
    tilt[upper, 2] = 0.02 * (pos[upper, 0] - pos[upper, 0].mean())
    tilt[upper, 0] = 0.003
    y = x + tilt + 1e-4 * torch.randn(x.shape, generator=gen, dtype=F64)

    def energy(z: torch.Tensor) -> torch.Tensor:
        return contact.energy(*problem._read(contact, z, ctx))

    yr = y.clone().requires_grad_(True)
    (g,) = torch.autograd.grad(energy(yr), yr)
    for _ in range(4):
        d = torch.randn(x.shape, generator=gen, dtype=F64)
        d = d / d.norm()
        h = 1e-6
        with torch.no_grad():
            fd = (float(energy(y + h * d)) - float(energy(y - h * d))) / (2 * h)
        ad = float((g * d).sum())
        assert abs(fd - ad) <= 1e-6 * max(abs(ad), 1e-3), (fd, ad)
