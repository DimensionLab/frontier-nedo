# SPDX-License-Identifier: Apache-2.0
"""Newton's stall rule: a residual plateau with falling energy is progress; a solve whose
line search only finds round-off still stops. And the line search itself: where the energy
cannot resolve a step, the residual decides."""

from __future__ import annotations

from typing import Any

import pytest
import torch
from frontier.solvers.fallback import ENERGY_ROUNDOFF, energy_rounding

from frontier_nedo import Problem
from frontier_nedo.energy import StepContext
from frontier_nedo.mesh import Body, Scene
from frontier_nedo.newton import newton
from frontier_nedo.rod_newton import newton as rod_newton

F64 = torch.float64


class _Wells:
    """Each vertex's height in a double well ``a (z^2 - 1)^2``, its plane position in a
    spring to the origin, and neighbouring heights coupled: indefinite near ``z = 0``."""

    name = "wells"

    def __init__(self, a: float = 1.0, coupling: float = 0.05) -> None:
        self.a, self.c = a, coupling

    def energy(self, x: torch.Tensor, ctx: StepContext) -> torch.Tensor:
        z = x[:, 2]
        wells = self.a * ((z * z - 1.0) ** 2).sum()
        return wells + 0.5 * (x[:, :2] ** 2).sum() + 0.5 * self.c * ((z[1:] - z[:-1]) ** 2).sum()


def _problem(term, heights: torch.Tensor) -> Problem:
    n = heights.numel()
    pts = torch.stack((torch.linspace(0.0, 1.0, n, dtype=F64), torch.zeros(n, dtype=F64),
                       heights), -1)  # fmt: skip
    scene = Scene([Body("points", pts, density=1e-6)])
    return Problem("wells", scene, [term], dt=1.0, steps=1, gravity=(0.0, 0.0, 0.0),
                   quasi_static=True, meta={"reference": "newton"})  # fmt: skip


def _run(term, heights: torch.Tensor, rtol: float, max_iter: int = 60):
    p = _problem(term, heights)
    step = p.begin(p.initial())
    x = step.start.double()
    r0 = float(p.gradient(x, step).norm())
    return newton(p, x, step, max_iter=max_iter, tolerance=rtol * r0), r0


def test_a_residual_plateau_with_falling_energy_converges() -> None:
    # from near the top of the wells the residual first rises (for about 20 iterations)
    # while the energy falls; the rule on the residual alone stopped after five
    heights = 0.05 * torch.linspace(0.0, 2.0, 8, dtype=F64)
    (x, used, trace), r0 = _run(_Wells(a=10.0), heights, rtol=1e-10)
    assert max(trace) > 5 * r0  # a real plateau: the residual rose well above the start
    assert trace[-1] <= 1e-10 * r0
    assert torch.allclose(x[:, 2].abs(), torch.ones(8, dtype=F64), atol=1e-8)


def test_newton_still_stops_at_the_round_off_floor() -> None:
    # tolerance zero: past convergence every step lowers the energy by round-off only, and
    # the residual sits at its floor, so the solve stops long before max_iter
    heights = 0.05 * torch.linspace(0.0, 2.0, 8, dtype=F64)
    (x, used, trace), r0 = _run(_Wells(a=10.0), heights, rtol=0.0, max_iter=500)
    assert used < 80
    assert trace[-1] <= 1e-12 * r0


class _TautChain:
    """Stiff prestretched springs between neighbours and a load, less ``stored``: with that
    set to nearly all of it, the net potential is small and its rounding that of large terms."""

    name = "taut"

    def __init__(self, rest: torch.Tensor, k: float = 1e10, stretch: float = 1e-3) -> None:
        length = (rest[1:] - rest[:-1]).norm(dim=-1)
        self.k, self.l0, self.stored = k, length / (1.0 + stretch), 0.0

    def energy(self, x: torch.Tensor, ctx: StepContext) -> torch.Tensor:
        stretch = (x[1:] - x[:-1]).norm(dim=-1) - self.l0
        return 0.5 * self.k * stretch.square().sum() - 1e4 * x[1:-1, 2].sum() - self.stored


@pytest.mark.parametrize("solver", [newton, rod_newton])
def test_the_residual_decides_where_the_energy_cannot(solver: Any) -> None:
    n = 12
    line = torch.linspace(0.0, 1.0, n, dtype=F64)
    pts = torch.stack((line, 0.3 * line, 0.1 * line), -1)
    pinned = torch.zeros(n, dtype=torch.bool)
    pinned[[0, -1]] = True
    chain = _TautChain(pts)
    scene = Scene([Body("chain", pts, pinned=pinned, density=1e-6)])
    p = Problem("taut", scene, [chain], dt=1.0, steps=1, gravity=(0.0, 0.0, 0.0),
                quasi_static=True, meta={"reference": "newton"})  # fmt: skip
    step = p.begin(p.initial())
    solution, _, _ = newton(p, step.start, step)
    chain.stored = float(p.energy(solution, step)) + 1e-3
    e0 = float(p.energy(solution, step))
    rounding = energy_rounding(lambda y: p.energy(y, step), solution, e0)
    assert rounding > 100 * ENERGY_ROUNDOFF * abs(e0)
    for seed in range(20):
        noise = torch.randn(n, 3, dtype=F64, generator=torch.Generator().manual_seed(seed))
        x = solution + 1e-11 * noise.masked_fill(pinned[:, None], 0.0)
        start = float(p.gradient(x, step).norm())
        # the full Newton step solves it; a line search on the energy cuts it at random
        _, used, trace = solver(p, x, step, tolerance=1e-2 * start)
        assert used == 1 and trace[-1] <= 1e-2 * start
