# SPDX-License-Identifier: Apache-2.0
"""Converged float64 steps by Newton's method, for stiff problems where L-BFGS stalls.

Float64 L-BFGS stops short on stiff equilibria (a SIMP domain with a stiffness ratio of
1000, a thin bending blade, a busbar, a clamped rod): it meets its tolerance relative to a
large start residual, or reaches its iteration limit, with residuals 0.1 to 5 times the start
residual. :func:`newton` solves the same step with exact second derivatives:

- *sparse*, when every term is a Neo-Hookean :class:`~.energy.SolidHyperelastic`, a
  :class:`~.energy.PointLoads` or a term with ``element_hessians(x, ctx) -> (cells, H)``:
  element tangents come from ``torch.func`` and are assembled into a sparse matrix (any size);
- *dense* otherwise: the Hessian of the step potential from autograd, or from central
  differences of the exact gradient where autograd is not finite (rod bending at a straight
  rod), for problems up to ``dense_limit`` unknowns.

Indefinite tangents (snap-through, buckling, contact onset) are shifted by ``tau I`` until
the factorisation succeeds, and every Newton step takes an Armijo line search. A problem opts
in with ``meta["reference"] = "newton"``; :meth:`.problem.Problem.converge` then hands
:func:`frontier.solvers.reference` this solver (``newton_reference=True`` selects
:mod:`.rod_newton` instead). Needs SciPy (``frontier-nedo[reference]``).
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Any

import torch
from frontier.solvers import Step
from frontier.solvers.fallback import ENERGY_ROUNDOFF, EnergyFloor

from .energy import PointLoads, SolidHyperelastic
from .inner import InnerSolve, NewtonSystem, energy_products, run_inner

if TYPE_CHECKING:
    from .problem import Problem


#: the SDK's constant under its old name, which other packages import from here
ROUNDOFF = ENERGY_ROUNDOFF


def det3(f: torch.Tensor) -> torch.Tensor:
    """Determinant of a 3x3 matrix by cofactors (twice differentiable under ``torch.func``)."""
    return (
        f[0, 0] * (f[1, 1] * f[2, 2] - f[1, 2] * f[2, 1])
        - f[0, 1] * (f[1, 0] * f[2, 2] - f[1, 2] * f[2, 0])
        + f[0, 2] * (f[1, 0] * f[2, 1] - f[1, 1] * f[2, 0])
    )


def element_tangents(solid: SolidHyperelastic, x: torch.Tensor) -> torch.Tensor:
    """Exact element stiffness matrices (T, 12, 12) of the stable Neo-Hookean solid at ``x``."""
    from torch.func import hessian, vmap

    mu, lam = solid.mu, solid.lam
    alpha = 1.0 + mu / lam

    def psi(
        xe: torch.Tensor, dm_inv: torch.Tensor, vol: torch.Tensor, sc: torch.Tensor
    ) -> torch.Tensor:
        f = (xe[1:] - xe[:1]).T @ dm_inv
        j = det3(f)
        ic = f.square().sum()
        return vol * sc * (0.5 * mu * (ic - 3.0) + 0.5 * lam * (j - alpha) ** 2)

    xe = x[solid.tets].double()
    h = vmap(hessian(psi))(
        xe, solid.dm_inv.double(), solid.volume.double(), solid.scale.double().to(x.device)
    )
    return h.reshape(-1, 12, 12)


def sparse_ok(problem: Problem) -> bool:
    """True when every term has element tangents (the sparse path applies)."""
    return all(
        (isinstance(t, SolidHyperelastic) and t.model == "neo_hookean")
        or isinstance(t, PointLoads)
        or hasattr(t, "element_hessians")
        for t in problem.terms
    )


def _hessian_sparse(problem: Problem, x: torch.Tensor, step: Step) -> Any:
    import numpy as np
    import scipy.sparse as sp

    # element tangents read positions; the Hessian is the same for displacements
    x, ctx = problem.absolute(x, problem.context(step))
    n = x.shape[0]
    rows, cols, vals = [], [], []
    for term in problem.terms:
        if isinstance(term, SolidHyperelastic):
            cells, k = term.tets, element_tangents(term, x)
        elif hasattr(term, "element_hessians"):
            cells, k = term.element_hessians(x, ctx)  # type: ignore[attr-defined]
        else:
            continue
        size = 3 * cells.shape[1]
        dof = (cells[:, :, None] * 3 + torch.arange(3, device=cells.device)).reshape(-1, size)
        dof = dof.cpu().numpy()
        rows.append(np.repeat(dof, size, axis=1).ravel())
        cols.append(np.tile(dof, (1, size)).ravel())
        vals.append(k.detach().double().cpu().numpy().ravel())
    mass = problem.scene.mass.double().cpu().numpy() / step.h**2
    diag = np.arange(3 * n)
    rows.append(diag)
    cols.append(diag)
    vals.append(np.repeat(mass, 3))
    return sp.csr_matrix(
        (np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(3 * n, 3 * n)
    )


def _hessian_dense(problem: Problem, x: torch.Tensor, step: Step, free: Any) -> Any:
    import numpy as np

    shape = x.shape

    def fn(flat: torch.Tensor) -> torch.Tensor:
        return problem.energy(flat.reshape(shape), step)

    with torch.enable_grad():
        exact = torch.autograd.functional.hessian(fn, x.reshape(-1), vectorize=True)
    exact_np = exact.detach().cpu().numpy()[free][:, free]
    if np.isfinite(exact_np).all():
        return 0.5 * (exact_np + exact_np.T)
    rest = problem.scene.rest
    eps = 1e-7 * max(float((rest.max(0).values - rest.min(0).values).norm()), 1e-6)
    flat = x.reshape(-1)
    idx = np.nonzero(free)[0]
    out = np.zeros((idx.size, idx.size))
    for k, j in enumerate(idx):
        e = torch.zeros_like(flat)
        e[j] = eps
        gp = problem.gradient((flat + e).reshape(shape), step)
        gm = problem.gradient((flat - e).reshape(shape), step)
        out[:, k] = ((gp - gm).reshape(-1).cpu().numpy() / (2 * eps))[idx]
    return 0.5 * (out + out.T)


def _shifted_solve(hmat: Any, rhs: Any, dense: bool) -> Any:
    """Solve ``(H + tau I) d = rhs`` with the smallest tau that makes ``H + tau I`` positive."""
    import numpy as np
    import scipy.linalg as sla
    import scipy.sparse as sp
    import scipy.sparse.linalg as spla

    n = rhs.shape[0]
    scale = float(np.abs(hmat.diagonal()).max()) if n else 1.0
    tau = 0.0
    for _ in range(30):
        try:
            if dense:
                c = sla.cho_factor(hmat + tau * np.eye(n), lower=True, check_finite=False)
                return np.asarray(sla.cho_solve(c, rhs, check_finite=False))
            d = np.asarray(spla.spsolve((hmat + tau * sp.identity(n)).tocsc(), rhs))
            if tau > 0.0 or (np.isfinite(d).all() and float(d @ rhs) > 0):
                return d
            raise np.linalg.LinAlgError
        except (np.linalg.LinAlgError, ValueError):
            tau = max(1e-8 * scale, 10 * tau)
    raise np.linalg.LinAlgError("no diagonal shift made the tangent positive")


def _tangent(problem: Problem, x: torch.Tensor, step: Step, free: Any, sparse: bool) -> Any:
    """The tangent on the free unknowns as a SciPy CSR matrix."""
    import scipy.sparse as sp

    if sparse:
        return _hessian_sparse(problem, x, step)[free][:, free].tocsr()
    return sp.csr_matrix(_hessian_dense(problem, x, step, free))


# a window of iterations makes progress when it lowers the energy by more than this fraction
# of what the step has lowered it so far. Measured: past convergence the energy differences
# are round-off of about 1e-8 J that cancel over a window (tracker, 3e-8 of the step's
# drop); on a stiff-contact plateau of the airbag a four-iteration window still lowers the
# energy by at least 6e-6 of the drop
PROGRESS = 3e-7


def stalled(trace: list[float], gains: list[float], stall: int) -> bool:
    """Newton is stuck: the last ``stall`` iterations together lowered the energy by at most
    ``PROGRESS`` of what the step has lowered it so far (``gains``, one per iteration), and the
    best residual among them has not halved from the best before them.

    A residual that plateaus or rises while the energy still falls (a new load increment on a
    stiff structure, a nonconvex fold, a stiff contact, a loose inner solve far from the
    solution) is progress and does not count; at the finite-precision limit the line search
    only accepts steps whose energy changes are round-off, and those do."""
    if len(gains) < stall or len(trace) <= stall + 1:
        return False
    flat = sum(gains[-stall:]) <= PROGRESS * max(sum(gains), 0.0)
    return flat and min(trace[-stall:]) > 0.5 * min(trace[1:-stall])


def newton(
    problem: Problem,
    x: torch.Tensor,
    step: Step,
    *,
    max_iter: int = 60,
    tolerance: float = 0.0,
    stall: int = 4,
    dense_limit: int = 2400,
    inner: InnerSolve | None = None,
    stats: list[dict[str, Any]] | None = None,
) -> tuple[torch.Tensor, int, list[float]]:
    """Minimise one step from ``x`` (float64 advised) by damped Newton.

    Stops at ``tolerance`` (gradient norm), after ``max_iter`` iterations, or when it is
    stuck (:func:`stalled`): ``stall`` iterations in a row lowered the energy by no more than
    round-off and the residual did not halve over them. Returns the minimiser, the iterations
    used and the residual after each.
    ``inner`` replaces the factorised solve of each iteration (:mod:`.inner`); ``stats``
    collects one record per iteration when it does.
    """
    import numpy as np

    free = problem.free.repeat_interleave(3).cpu().numpy()
    sparse = sparse_ok(problem)
    if not sparse and 3 * x.shape[0] > dense_limit:
        raise ValueError(f"dense Newton is limited to {dense_limit} unknowns, got {3 * x.shape[0]}")
    grad = problem.gradient(x, step)
    trace = [float(grad.norm())]
    gains: list[float] = []  # energy lowered by each iteration's accepted step
    floor = EnergyFloor(lambda y: problem.energy(y, step))
    it = 0
    while it < max_iter:
        if trace[-1] <= tolerance:
            break
        if stalled(trace, gains, stall):
            break
        g = grad.reshape(-1).cpu().numpy()[free]
        d = np.zeros(free.shape[0])
        got = None
        if inner is not None:
            system = NewtonSystem(
                problem,
                x,
                step,
                torch.from_numpy(free),
                -torch.from_numpy(g).double(),
                it,
                trace[0],
                energy_products(
                    lambda y: problem.energy(y, step),
                    x,
                    torch.from_numpy(free).to(x.device),
                    lambda y: problem.gradient(y, step),
                ),
                lambda at=x: _tangent(problem, at, step, free, sparse),
            )
            got = run_inner(inner, system, stats)
        if got is not None:
            d[free] = got.numpy()
        else:
            if sparse:
                hmat = _hessian_sparse(problem, x, step)[free][:, free]
            else:
                hmat = _hessian_dense(problem, x, step, free)
            d[free] = _shifted_solve(hmat, -g, dense=not sparse)
        direction = torch.from_numpy(d).reshape(x.shape).to(x)
        with torch.no_grad():
            e0 = float(problem.energy(x, step))
            slope = float((grad * direction).sum())
            alpha = 1.0
            while alpha > 1e-8:
                trial = x + alpha * direction
                e1 = float(problem.energy(trial, step))
                if math.isfinite(e1) and e1 <= e0 + 1e-4 * alpha * min(slope, 0.0) + 1e-14 * abs(
                    e0
                ):
                    break

                def lowers(
                    at: torch.Tensor = trial,
                    back: torch.Tensor = x,
                    below: float = (1 - 1e-4 * alpha) * trace[-1],
                ) -> bool:
                    problem.moved(at, step)
                    residual = float(problem.gradient(at, step).norm())
                    problem.moved(back, step)
                    return residual < below

                # the energy refused it: the residual decides where rounding hides the change
                if math.isfinite(e1) and floor.accepts(alpha * slope, x, e0, sum(gains), lowers):
                    break
                alpha *= 0.5
            e1 = float(problem.energy(x + alpha * direction, step))
            gains.append(e0 - e1 if math.isfinite(e1) else 0.0)
        x = x + alpha * direction
        problem.moved(x, step)
        grad = problem.gradient(x, step)
        trace.append(float(grad.norm()))
        it += 1
    return x, it, trace[1:]
