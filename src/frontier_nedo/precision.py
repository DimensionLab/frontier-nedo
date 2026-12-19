# SPDX-License-Identifier: Apache-2.0
"""Float32 precision of a problem's gradient at a converged float64 state.

A float32 solver cannot reach a residual below the float32 error of the gradient at the
solution. :func:`term_errors` measures that error per term, next to the *storage limit*: the
float64 gradient's change when only the inputs (unknowns, previous state, inertial target,
lagged friction data) are rounded to float32. A term computed well in float32 stays within a
small multiple of its storage limit; one that rounds coordinates of order 1 m does not.
:func:`floor` is the whole gradient's float32 norm over the step's start residual, the
number the round-3 scoreboard reports.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
from frontier.solvers import State, Step, reference

from .energy import StepContext, reads_displacements
from .problem import Problem


@dataclass
class Converged:
    """One step converged in float64: the step (from the float64 start) and its minimiser."""

    step: Step
    x: torch.Tensor
    r0: float


def converged(problem: Problem, *, steps: int = 1, rtol: float = 1e-10) -> Converged:
    """Run ``steps`` float64 reference steps from the initial state; returns the last one."""
    state = problem.initial()
    aux = None if state.aux is None else {k: a.double() for k, a in state.aux.items()}
    state = State(state.x.double(), None if state.v is None else state.v.double(), aux=aux)
    out: Converged | None = None
    for _ in range(steps):
        new, rep = reference(problem, state, rtol=rtol)
        step = problem.begin(state)
        x = new.x.double()
        problem.moved(step.start, step)
        problem.moved(x, step)
        out = Converged(step, x, rep.residual0)
        state = new
    assert out is not None
    return out


def _context(ctx: StepContext, dtype: torch.dtype, rounded: bool) -> StepContext:
    def cast(t: torch.Tensor) -> torch.Tensor:
        if not t.is_floating_point():
            return t
        return t.float().double() if rounded else t.to(dtype)

    return StepContext(
        cast(ctx.x_prev),
        cast(ctx.v_prev),
        cast(ctx.y),
        ctx.h,
        ctx.t,
        ctx.controls,
        {k: cast(v) for k, v in ctx.lagged.items()},
        ctx.origin,
        {k: cast(v) for k, v in ctx.aux.items()},
    )


def term_gradient(problem: Problem, term: Any, x: torch.Tensor, ctx: StepContext) -> torch.Tensor:
    """Gradient of one term over the free rows, as :meth:`Problem.energy` evaluates it."""
    with torch.enable_grad():
        xr = x.detach().requires_grad_(True)
        if ctx.origin is None or reads_displacements(term):
            e = term.energy(xr, ctx)
        else:
            e = term.energy(*problem.absolute(xr, ctx))
        if not e.requires_grad:
            return torch.zeros_like(x)
        (g,) = torch.autograd.grad(e, xr)
    return g.masked_fill(~problem.free[:, None].to(g.device), 0.0)


def term_errors(problem: Problem, c: Converged) -> list[dict[str, Any]]:
    """Per term (inertia first): the float32 gradient error ``error`` and the storage limit
    ``storage`` (2-norms over free rows, N), the float64 term force and ``r0`` of the step."""
    ctx64 = problem.context(c.step)
    ctx32 = _context(ctx64, torch.float32, rounded=False)
    ctxr = _context(ctx64, torch.float64, rounded=True)
    x64, x32 = c.x.double(), c.x.float()
    rows = []
    for term in [problem.inertia, *problem.terms]:
        g64 = term_gradient(problem, term, x64, ctx64)
        g32 = term_gradient(problem, term, x32, ctx32).double()
        gr = term_gradient(problem, term, x32.double(), ctxr)
        rows.append(
            {
                "term": getattr(term, "name", type(term).__name__),
                "kind": type(term).__name__,
                "error": float((g32 - g64).norm()),
                "storage": float((gr - g64).norm()),
                "force": float(g64.norm()),
                "r0": c.r0,
            }
        )
    return rows


def floor(problem: Problem, c: Converged) -> float:
    """Float32 gradient norm at the converged state over the step's start residual."""
    state = c.step.state
    v = None if state.v is None else state.v.float()
    step = problem.begin(State(state.x.float(), v, state.t, state.index, aux=state.aux))
    x = c.x.float()
    problem.moved(x, step)
    g = problem.gradient(x, step)
    return float(g.norm()) / c.r0 if c.r0 > 0 else 0.0
