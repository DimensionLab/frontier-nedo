# SPDX-License-Identifier: Apache-2.0
"""Newton's method for rod networks: a converged float64 reference for stiff rods.

L-BFGS meets a tolerance relative to the start residual on quasi-static steps of stiff rods
while the absolute residual is still far above the applied loads, so its "converged" step
can be centimetres from equilibrium. Newton's method with the Hessian converges to
round-off in a few iterations. The Hessian is regularised (``H + lambda I``) until Cholesky
succeeds and an Armijo line search keeps every step descending; contact candidates are
re-detected after each update (``problem.moved``).

For rods, clips, ties and contact the Hessian is sparse: a vertex couples only with its
neighbours along the rod and with its contact partners. :func:`coupling` lists those pairs
and the Hessian is then recovered from a few Hessian-vector products (one per colour of a
distance-2 colouring of the coupling graph, times three) instead of one per unknown. The
gradient is always exact, so a missed coupling can only slow convergence, not change the
converged result.
"""

from __future__ import annotations

import math
from typing import Any

import torch
from frontier.solvers import Problem, Step
from frontier.solvers.fallback import EnergyFloor

from .inner import InnerSolve, NewtonSystem, run_inner


def coupling(problem: Any) -> torch.Tensor | None:
    """Vertex pairs (2, E) that may share a Hessian block in ``problem``'s energy, or None
    when a term of unknown kind is present (then the dense Hessian is used). A term outside
    this module's list declares its own with ``coupling_cells() -> list[Tensor (C, k)]``."""
    from .contact import ObstacleContact, PairContact
    from .energy import (
        FrameAcceleration,
        HingeBending,
        MembraneNeoHookean,
        PointLoads,
        RodElastic,
        SolidHyperelastic,
        Springs,
    )
    from .pressure import SurfacePressureLoad
    from .rods import Clips, RodNetwork, Ties

    terms = getattr(problem, "terms", None)
    if terms is None:
        return None
    pairs: list[torch.Tensor] = []

    def cells(c: torch.Tensor) -> None:
        if c.numel():
            k = c.shape[1]
            for i in range(k):
                for j in range(i + 1, k):
                    pairs.append(torch.stack((c[:, i], c[:, j])))

    for t in terms:
        if isinstance(t, RodNetwork | RodElastic):
            cells(t.segments)
            cells(t.bends)
        elif isinstance(t, Clips):
            for s in t.sets:
                cells(torch.cat((s.vertices[:, None], s.neighbours), 1))
        elif isinstance(t, Ties):
            cells(t.pairs)
        elif isinstance(t, PairContact):
            v, f = t.vt
            if v.numel():
                cells(torch.cat((v[:, None], t.triangles[f]), 1))
            a, b = t.ss
            if a.numel():
                cells(torch.cat((t.segments[a], t.segments[b]), 1))
        elif isinstance(t, SolidHyperelastic):
            cells(t.tets)
        elif isinstance(t, MembraneNeoHookean):
            cells(t.triangles)
        elif isinstance(t, HingeBending):
            cells(t.hinges)
        elif isinstance(t, Springs):
            if t.pairs is not None:
                cells(t.pairs)
        elif callable(getattr(t, "coupling_cells", None)):
            for c in t.coupling_cells():
                cells(c)
        elif isinstance(t, ObstacleContact | PointLoads | FrameAcceleration | SurfacePressureLoad):
            continue  # per-vertex or linear (pressure frozen within a solve): no coupling
        else:
            return None
    if not pairs:
        return torch.empty((2, 0), dtype=torch.long)
    return torch.cat(pairs, 1).cpu()


def _colours(count: int, pairs: torch.Tensor) -> list[list[int]]:
    """Greedy distance-2 colouring: vertices of one colour share no neighbour."""
    nbrs: list[set[int]] = [{i} for i in range(count)]
    for a, b in pairs.T.tolist():
        nbrs[a].add(b)
        nbrs[b].add(a)
    colour = [-1] * count
    groups: list[list[int]] = []
    for u in sorted(range(count), key=lambda i: -len(nbrs[i])):
        taken = {colour[w] for n in nbrs[u] for w in nbrs[n] if colour[w] >= 0}
        c = next(k for k in range(len(groups) + 1) if k not in taken)
        if c == len(groups):
            groups.append([])
        groups[c].append(u)
        colour[u] = c
    return groups


class _SparseHessian:
    """Hessian of a function of the free unknowns from coloured Hessian-vector products."""

    def __init__(self, free: torch.Tensor, pairs: torch.Tensor, dim: int) -> None:
        free_ids = torch.nonzero(free.cpu()).flatten()
        index = torch.full((free.shape[0],), -1, dtype=torch.long)
        index[free_ids] = torch.arange(free_ids.numel())
        a, b = index[pairs[0]], index[pairs[1]]
        keep = (a >= 0) & (b >= 0)
        local = torch.stack((a[keep], b[keep]))
        n = free_ids.numel()
        self.n, self.dim = n, dim
        groups = _colours(n, local)
        colour = torch.empty(n, dtype=torch.long)
        for c, g in enumerate(groups):
            colour[g] = c
        # every (row vertex, column vertex) block that may be non-zero, both directions
        self_pairs = torch.arange(n).repeat(2, 1)
        blocks = torch.cat((self_pairs, local, local.flip(0)), 1).unique(dim=1)
        self.rows, self.cols = blocks[0], blocks[1]
        self.colour_of_col = colour[self.cols]
        self.groups = len(groups)
        directions = torch.zeros(self.groups * dim, n, dim)
        for c, g in enumerate(groups):
            for k in range(dim):
                directions[c * dim + k, g, k] = 1.0
        self.directions = directions.reshape(self.groups * dim, n * dim)

    def __call__(self, grad_fn: Any, v: torch.Tensor) -> torch.Tensor:
        d = self.directions.to(v)
        with torch.enable_grad():
            vr = v.detach().requires_grad_(True)
            g = grad_fn(vr)
            (hd,) = torch.autograd.grad(g, vr, d, is_grads_batched=True)
        hd = hd.reshape(
            self.groups, self.dim, self.n, self.dim
        )  # colour, column comp, row, row comp
        h = v.new_zeros(self.n, self.dim, self.n, self.dim)
        # block (row r, col u): H[r, j, u, k] = (H d_{colour(u), k})[r, j]
        values = hd[self.colour_of_col, :, self.rows, :]  # (B, col comp k, row comp j)
        h[self.rows, :, self.cols, :] = values.transpose(1, 2)
        h = h.reshape(self.n * self.dim, self.n * self.dim)
        return 0.5 * (h + h.T)


def newton(
    problem: Problem,
    x: torch.Tensor,
    step: Step,
    *,
    tolerance: float,
    max_iter: int = 60,
    sparse: bool = True,
    inner: InnerSolve | None = None,
    stats: list[dict[str, Any]] | None = None,
) -> tuple[torch.Tensor, int, list[float]]:
    """Minimise the step's potential from ``x``; stops at ``|grad| <= tolerance`` (absolute).

    Returns the minimiser, the Newton iterations used and the residual after each one.
    With ``sparse`` the Hessian comes from coloured products when :func:`coupling` knows
    the problem's terms; otherwise it is the dense Hessian. ``inner`` replaces the
    factorised solve of each iteration (:mod:`.inner`); ``stats`` collects one record per
    iteration when it does.
    """
    free = problem.free
    base = x.detach().clone()
    dim = x.shape[1]

    def assemble(v: torch.Tensor) -> torch.Tensor:
        y = base.clone()
        y[free] = v.view(-1, dim)
        return y

    def potential(v: torch.Tensor) -> torch.Tensor:
        return problem.energy(assemble(v), step)

    def grad_fn(v: torch.Tensor) -> torch.Tensor:
        with torch.enable_grad():
            vr = v if v.requires_grad else v.detach().requires_grad_(True)
            (g,) = torch.autograd.grad(potential(vr), vr, create_graph=v.requires_grad)
        return g

    def products(v: torch.Tensor) -> Any:
        vr = v.detach().requires_grad_(True)
        with torch.enable_grad():
            g = grad_fn(vr)

        def product(w: torch.Tensor) -> torch.Tensor:
            batched = w.dim() == 2
            ww = (w if batched else w[None]).to(v.device, v.dtype)
            with torch.enable_grad():
                (hw,) = torch.autograd.grad(g, vr, ww, retain_graph=True, is_grads_batched=True)
            out = hw.detach().cpu().double()
            return out if batched else out[0]

        return product

    def matrix(v: torch.Tensor) -> Any:
        import scipy.sparse as sp

        h = hessian(v).detach().cpu().double().numpy()
        return sp.csr_matrix(h)

    def hessian(v: torch.Tensor) -> torch.Tensor:
        pairs = coupling(problem) if sparse else None
        if pairs is None:
            h = torch.autograd.functional.hessian(potential, v, vectorize=True)
            assert isinstance(h, torch.Tensor)
            return h
        return _SparseHessian(free, pairs, dim)(grad_fn, v)

    v = base[free].reshape(-1).clone()
    # the inertial prediction can stretch a rod next to its clamps far more than staying at
    # the previous positions does: start from whichever has the lower potential
    previous = step.state.x.detach().to(base.dtype)[free].reshape(-1)
    if previous.shape == v.shape and float(potential(previous)) < float(potential(v)):
        v = previous.clone()
        problem.moved(assemble(v), step)
    g = grad_fn(v)
    trace = [float(g.norm())]
    eye = torch.eye(v.numel(), dtype=v.dtype, device=v.device)
    used, stalled = 0, 0
    floor = EnergyFloor(potential)
    first: float | None = None  # the energy at the start of the solve
    while used < max_iter and trace[-1] > tolerance:
        used += 1
        d = None
        if inner is not None:
            system = NewtonSystem(
                problem,
                assemble(v),
                step,
                free.repeat_interleave(dim).cpu(),
                -g.detach().cpu().double(),
                used - 1,
                trace[0],
                products(v),
                lambda at=v: matrix(at),
            )
            got = run_inner(inner, system, stats)
            d = None if got is None else got.to(v.device, v.dtype)
        if d is None:
            h = hessian(v)
            scale = max(float(h.diagonal().abs().max()), 1e-30)
            lam = 0.0
            while d is None:
                chol, info = torch.linalg.cholesky_ex(h + lam * eye)
                if int(info) == 0:
                    d = torch.cholesky_solve(-g[:, None], chol)[:, 0]
                else:
                    lam = max(1e-8 * scale, 10.0 * lam)
        e0, slope, a = float(potential(v)), float(g @ d), 1.0
        first = e0 if first is None else first
        while not (e1 := float(potential(v + a * d))) <= e0 + 1e-4 * a * slope and a > 1e-12:

            def lowers(
                at: torch.Tensor = v + a * d,
                back: torch.Tensor = v,
                below: float = (1 - 1e-4 * a) * trace[-1],
            ) -> bool:
                problem.moved(assemble(at), step)
                residual = float(grad_fn(at).norm())
                problem.moved(assemble(back), step)
                return residual < below

            # the energy refused it: the residual decides where rounding hides the change
            if math.isfinite(e1) and floor.accepts(a * slope, v, e0, first - e0, lowers):
                break
            a *= 0.5
        if a <= 1e-12:  # no descent left at this precision
            break
        v = v + a * d
        problem.moved(assemble(v), step)
        g = grad_fn(v)
        trace.append(float(g.norm()))
        # at the round-off floor the potential stops falling: three such iterations end it
        gain = e0 - float(potential(v))
        stalled = stalled + 1 if gain <= 1e-13 * max(abs(e0), 1.0) else 0
        if stalled >= 3:
            break
    return assemble(v), used, trace
