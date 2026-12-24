# SPDX-License-Identifier: Apache-2.0
"""Newton-Krylov inner solves: truncated preconditioned conjugate gradients.

:func:`krylov` turns a preconditioner into an :data:`~.inner.InnerSolve` for the Newton
references. Each Newton iteration runs PCG on ``H d = -g`` to the Eisenstat-Walker forcing
tolerance ``|r| <= eta |g|`` with ``eta = min(0.5, (|g| / |g0|) ** power)``, so early
iterations solve loosely and the last ones tightly. The default ``power = 1`` keeps Newton's
quadratic convergence: with ``power = 0.5`` (superlinear) the iterates linger where the
energy line search is at round-off and Newton stalls around ``1e-6 |g0|``. PCG stops at the first
direction of non-positive curvature and returns the iterate so far, or the preconditioned
gradient when that is the first one; with a symmetric positive definite preconditioner every
returned direction descends, so the Newton line search always makes progress. This is the
classical truncated Newton method. A preconditioner changes how many products it takes, and
where a problem has several equilibria it can change which one the steps lead to.

Preconditioners (``setup(system) -> apply``, ``apply`` symmetric positive definite):

- :class:`Identity`: plain CG.
- :class:`Jacobi`: the diagonal of the tangent; :class:`BlockJacobi` its 3x3 vertex blocks.
- :class:`IncompleteCholesky`: IC(0) through ``ilupp`` (optional dependency), with a diagonal
  shift when the factorisation breaks down.
- :class:`AlgebraicMultigrid`: a smoothed-aggregation V-cycle through ``pyamg`` (optional),
  with the three translations as near-null space.

Another package can add one: see :mod:`.newton_krylov`.
"""

from __future__ import annotations

import math
import time
from collections.abc import Callable
from typing import Any, Protocol

import torch

from .inner import InnerSolve, NewtonSystem

Apply = Callable[[torch.Tensor], torch.Tensor]


class Preconditioner(Protocol):
    name: str

    def setup(self, system: NewtonSystem) -> Apply: ...


def _csr(system: NewtonSystem) -> Any:
    return system.matrix()


def _diagonal(system: NewtonSystem) -> torch.Tensor:
    d = torch.from_numpy(_csr(system).diagonal().copy()).double()
    floor = 1e-12 * float(d.abs().max()) if d.numel() else 1.0
    return d.abs().clamp_min(max(floor, 1e-300))


class Identity:
    name = "none"

    def setup(self, system: NewtonSystem) -> Apply:
        return lambda r: r


class Jacobi:
    name = "jacobi"

    def setup(self, system: NewtonSystem) -> Apply:
        inv = 1.0 / _diagonal(system)
        return lambda r: inv * r


class BlockJacobi:
    """Inverse of the 3x3 diagonal blocks (shifted to positive where they are not)."""

    name = "block-jacobi"

    def setup(self, system: NewtonSystem) -> Apply:
        a = _csr(system)
        n = a.shape[0]
        if n % 3:
            return Jacobi().setup(system)
        blocks = torch.zeros(n // 3, 3, 3, dtype=torch.float64)
        coo = a.tocoo()
        rows, cols = torch.from_numpy(coo.row), torch.from_numpy(coo.col)
        keep = rows // 3 == cols // 3
        blocks[rows[keep] // 3, rows[keep] % 3, cols[keep] % 3] = torch.from_numpy(coo.data)[keep]
        blocks = 0.5 * (blocks + blocks.transpose(1, 2))
        evals, evecs = torch.linalg.eigh(blocks)
        floor = 1e-12 * float(evals.abs().max())
        inv = evecs @ torch.diag_embed(1.0 / evals.abs().clamp_min(floor)) @ evecs.transpose(1, 2)
        return lambda r: (inv @ r.view(-1, 3, 1)).reshape(-1)


def ichol0(a: Any) -> Any | None:
    """Zero fill-in incomplete Cholesky of a symmetric CSR matrix: the lower factor ``L`` on
    the pattern of ``tril(a)`` (CSR), or None on breakdown. Plain Python, for where ``ilupp``
    is not installed: the same factor, a slower set-up."""
    import math as _m

    import numpy as np
    import scipy.sparse as sp

    low: Any = sp.tril(a).tocsr()
    low.sort_indices()
    n = int(low.shape[0])
    rows: list[dict[int, float]] = []
    for i in range(n):
        lo, hi = low.indptr[i], low.indptr[i + 1]
        cols, vals = low.indices[lo:hi].tolist(), low.data[lo:hi].tolist()
        row: dict[int, float] = {}
        for k, v in zip(cols, vals, strict=True):
            if k < i:
                rk = rows[k]
                acc = v - sum(x * rk[j] for j, x in row.items() if j in rk)
                row[k] = acc / rk[k]
            else:
                d = v - sum(x * x for x in row.values())
                if not d > 0 or not _m.isfinite(d):
                    return None
                row[i] = _m.sqrt(d)
        if i not in row:
            return None
        rows.append(row)
    r = [i for i, row in enumerate(rows) for _ in row]
    c = [k for row in rows for k in row]
    v = [x for row in rows for x in row.values()]
    return sp.csr_matrix((np.asarray(v), (np.asarray(r), np.asarray(c))), shape=(n, n))


def _triangular(lower: Any) -> Apply:
    """``r -> (L L^T)^-1 r`` for a sparse lower-triangular CSR ``L``."""
    import scipy.sparse.linalg as spla

    upper = lower.T.tocsr()

    def apply(r: torch.Tensor) -> torch.Tensor:
        y = spla.spsolve_triangular(lower, r.numpy(), lower=True)
        return torch.from_numpy(spla.spsolve_triangular(upper, y, lower=False)).double()

    return apply


class IncompleteCholesky:
    """IC(0) of the tangent; on breakdown, of ``H + tau diag(H)`` with growing ``tau``.
    Through ``ilupp`` when it is installed, else :func:`ichol0`."""

    name = "ic0"

    def setup(self, system: NewtonSystem) -> Apply:
        import numpy as np
        import scipy.sparse as sp

        a = _csr(system).astype(np.float64)
        a = (0.5 * (a + a.T)).tocsr()
        a.sort_indices()
        diag = sp.diags(np.abs(a.diagonal()))
        try:
            import ilupp  # pyright: ignore[reportMissingImports]
        except ImportError:
            ilupp = None
        tau = 0.0
        for _ in range(12):
            shifted = (a + tau * diag).tocsr()
            if ilupp is None:
                lower = ichol0(shifted)
                if lower is not None:
                    self.shift = tau
                    return _triangular(lower)
            else:
                try:
                    m = ilupp.IChol0Preconditioner(shifted)
                    probe = m.dot(np.ones(a.shape[0]))
                    if np.isfinite(probe).all():
                        self.shift = tau
                        return lambda r: torch.from_numpy(m.dot(r.numpy().copy())).double()
                except Exception:  # noqa: BLE001 - ilupp raises plain errors on breakdown
                    pass
            tau = max(1e-4, 10 * tau)
        return Jacobi().setup(system)


class AlgebraicMultigrid:
    """One smoothed-aggregation V-cycle (symmetric Gauss-Seidel smoothing)."""

    name = "amg"

    def setup(self, system: NewtonSystem) -> Apply:
        import numpy as np
        import pyamg  # pyright: ignore[reportMissingImports]

        a = _csr(system)
        a = (0.5 * (a + a.T)).tocsr()
        n = a.shape[0]
        if n % 3 == 0:
            b = np.kron(np.ones((n // 3, 1)), np.eye(3))
            ml = pyamg.smoothed_aggregation_solver(
                a,
                B=b,
                strength=("symmetric", {"theta": 0.0}),
                presmoother=("gauss_seidel", {"sweep": "symmetric"}),
                postsmoother=("gauss_seidel", {"sweep": "symmetric"}),
            )
        else:
            ml = pyamg.smoothed_aggregation_solver(a)
        m = ml.aspreconditioner(cycle="V")
        return lambda r: torch.from_numpy(np.asarray(m @ r.numpy())).double()


def pcg(
    matvec: Apply,
    rhs: torch.Tensor,
    apply: Apply,
    *,
    tolerance: float,
    max_iter: int,
) -> tuple[torch.Tensor, dict[str, Any]]:
    """Truncated PCG on ``H d = rhs`` from ``d = 0``; stops at ``|r| <= tolerance``,
    ``max_iter`` or the first direction of non-positive curvature."""
    d = torch.zeros_like(rhs)
    r = rhs.clone()
    z = apply(r)
    p = z.clone()
    rz = float(r @ z)
    it, curvature, rayleigh, largest = 0, False, 0.0, 0.0
    while it < max_iter and float(r.norm()) > tolerance:
        hp = matvec(p)
        php = float(p @ hp)
        rayleigh = php / max(float(p @ p), 1e-300)
        largest = max(largest, abs(rayleigh)) if math.isfinite(rayleigh) else largest
        if not php > 0.0 or not math.isfinite(php):
            curvature = True
            if it == 0:
                d = z  # the preconditioned gradient: downhill whenever M is SPD
            break
        alpha = rz / php
        d = d + alpha * p
        r = r - alpha * hp
        it += 1
        z = apply(r)
        rz_new = float(r @ z)
        p = z + (rz_new / rz) * p
        rz = rz_new
    return d, {
        "pcg_iterations": it,
        "negative_curvature": curvature,
        "pcg_residual": float(r.norm()),
        "rayleigh": rayleigh,
        "rayleigh_max": largest,
    }


def krylov(
    preconditioner: Preconditioner,
    *,
    max_iter: int = 1000,
    forcing: float = 0.5,
    power: float = 1.0,
    matrix_free: bool = False,
    lagged: bool = False,
    shift: bool = True,
) -> InnerSolve:
    """An inner solve running truncated PCG with ``preconditioner``.

    The products are those of the assembled tangent, or Hessian-vector products of the
    energy with ``matrix_free`` (the tangent is then only assembled if the preconditioner
    asks for it). ``lagged`` sets the preconditioner up at the first Newton iteration of a
    load step and keeps it for the others (it stays SPD, so convergence is unaffected).
    With ``shift``, a solve that meets non-positive curvature is repeated on ``H + tau I``
    with ``tau`` raised past the curvature found (at least tenfold each time), as the
    direct Newton solve shifts an indefinite tangent; the iterations of every attempt
    count."""
    held: dict[str, Any] = {}

    def solve(system: NewtonSystem) -> tuple[torch.Tensor, dict[str, Any]]:
        t0 = time.perf_counter()
        if lagged and held.get("step") is system.step and "apply" in held:
            apply = held["apply"]
        else:
            apply = preconditioner.setup(system)
            held.update(step=system.step, apply=apply)
        setup = time.perf_counter() - t0
        if matrix_free:
            matvec = system.hvp
        else:
            a = system.matrix()

            def matvec(v: torch.Tensor) -> torch.Tensor:
                return torch.from_numpy(a @ v.numpy()).double()

        g = float(system.rhs.norm())
        eta = min(forcing, (g / max(system.residual0, 1e-300)) ** power)
        t1 = time.perf_counter()
        d, info = pcg(matvec, system.rhs, apply, tolerance=eta * g, max_iter=max_iter)
        tau, total, curved = 0.0, info["pcg_iterations"], info["negative_curvature"]
        for _ in range(30 if shift else 0):
            if not info["negative_curvature"]:
                break
            tau = max(10.0 * tau, 2.0 * abs(info["rayleigh"]), 1e-8 * info["rayleigh_max"], 1e-300)

            def shifted(v: torch.Tensor, t: float = tau) -> torch.Tensor:
                return matvec(v) + t * v

            d, info = pcg(shifted, system.rhs, apply, tolerance=eta * g, max_iter=max_iter)
            total += info["pcg_iterations"]
        info = {**info, "pcg_iterations": total, "negative_curvature": curved, "shift": tau}
        return d, {
            "solver": f"pcg-{preconditioner.name}" + ("-lagged" if lagged else ""),
            "setup_seconds": setup,
            "pcg_seconds": time.perf_counter() - t1,
            "forcing": eta,
            **info,
        }

    # a step this solve leaves above the tolerance is finished by the direct solve
    solve.finish = True  # type: ignore[attr-defined]
    return solve
