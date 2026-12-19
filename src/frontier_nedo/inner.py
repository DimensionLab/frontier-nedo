# SPDX-License-Identifier: Apache-2.0
"""The inner linear solve of the Newton references, as a hook.

Every Newton iteration of :mod:`.newton` and :mod:`.rod_newton` solves ``H d = -g`` on the
free unknowns. By default the tangent is assembled and factorised (with a diagonal shift when
it is not positive). An :data:`InnerSolve` replaces that solve: it receives a
:class:`NewtonSystem`, which offers Hessian-vector products and, on request, the assembled
tangent, and returns a direction with its own counters (Krylov iterations, preconditioner
set-up time). Newton keeps its line search. A direction that is not finite or does not
descend is replaced by the default solve and counted as ``inner_rejected``, so an inner solve
can make Newton faster or slower but never stop it converging.

A problem opts in with ``problem.newton_inner = solve``; ``problem.newton_stats = []``
collects one record per Newton iteration.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import torch
from frontier.solvers import Step

InnerSolve = Callable[["NewtonSystem"], tuple[torch.Tensor, dict[str, Any]]]


@dataclass(eq=False)
class NewtonSystem:
    """``H d = rhs`` for one Newton iteration, on the free unknowns (CPU, float64).

    ``hvp(v)`` multiplies by the tangent without forming it; ``matrix()`` assembles it once
    (a SciPy CSR matrix) the way the Newton solver would. Both are counted, so a solver's
    cost can be reported in products as well as seconds."""

    problem: Any
    x: torch.Tensor
    step: Step
    free: torch.Tensor
    rhs: torch.Tensor
    iteration: int
    residual0: float
    product: Callable[[torch.Tensor], torch.Tensor]
    assemble: Callable[[], Any]
    hvps: int = 0
    assemblies: int = 0
    assembly_seconds: float = 0.0
    _matrix: Any = field(default=None, repr=False)

    def hvp(self, v: torch.Tensor) -> torch.Tensor:
        """``H v`` for a vector (or a batch of rows) over the free unknowns."""
        self.hvps += 1 if v.dim() == 1 else v.shape[0]
        return self.product(v)

    def matrix(self) -> Any:
        """The assembled tangent on the free unknowns (SciPy CSR), built on first use."""
        if self._matrix is None:
            t0 = time.perf_counter()
            self._matrix = self.assemble()
            self.assemblies += 1
            self.assembly_seconds += time.perf_counter() - t0
        return self._matrix


def energy_products(
    energy: Callable[[torch.Tensor], torch.Tensor],
    x: torch.Tensor,
    free: torch.Tensor,
    gradient: Callable[[torch.Tensor], torch.Tensor] | None = None,
) -> Callable[[torch.Tensor], torch.Tensor]:
    """Hessian-vector products of ``energy`` at ``x`` over the free unknowns of the flattened
    positions, by double back-propagation through one retained gradient graph. Where that is
    not finite (rod bending at a straight rod) a central difference of ``gradient`` is used.
    """
    flat_free = free.reshape(-1)
    xr = x.detach().clone().requires_grad_(True)
    cache: dict[str, torch.Tensor] = {}

    def full(v: torch.Tensor) -> torch.Tensor:
        out = torch.zeros(v.shape[:-1] + (flat_free.numel(),), dtype=x.dtype, device=x.device)
        out[..., flat_free] = v.to(x.device, x.dtype)
        return out.reshape(v.shape[:-1] + x.shape)

    def product(v: torch.Tensor) -> torch.Tensor:
        batched = v.dim() == 2
        vv = full(v if batched else v[None])
        if "g" not in cache:
            with torch.enable_grad():
                (cache["g"],) = torch.autograd.grad(energy(xr), xr, create_graph=True)
        with torch.enable_grad():
            (hv,) = torch.autograd.grad(
                cache["g"], xr, vv, retain_graph=True, is_grads_batched=True
            )
        hv = hv.reshape(vv.shape[0], -1)
        if not bool(torch.isfinite(hv).all()) and gradient is not None:
            rows = []
            for k in range(vv.shape[0]):
                eps = 1e-7 * max(float(x.abs().max()), 1e-3) / max(float(vv[k].norm()), 1e-30)
                gp = gradient(x + eps * vv[k]).reshape(-1)
                gm = gradient(x - eps * vv[k]).reshape(-1)
                rows.append((gp - gm) / (2 * eps))
            hv = torch.stack(rows)
        out = hv[:, flat_free].detach().cpu().double()
        return out if batched else out[0]

    return product


def descends(d: torch.Tensor, rhs: torch.Tensor) -> bool:
    """A usable Newton direction: finite and downhill (``rhs = -g``, so ``rhs . d > 0``)."""
    return bool(torch.isfinite(d).all()) and float(rhs @ d) > 0.0


def run_inner(
    inner: InnerSolve, system: NewtonSystem, stats: list[dict[str, Any]] | None
) -> torch.Tensor | None:
    """Call ``inner`` and record it; None when its direction is not usable."""
    t0 = time.perf_counter()
    d, info = inner(system)
    d = d.detach().cpu().double()
    ok = descends(d, system.rhs)
    if stats is not None:
        stats.append(
            {
                "iteration": system.iteration,
                "residual": float(system.rhs.norm()),
                "hvps": system.hvps,
                "assemblies": system.assemblies,
                "assembly_seconds": system.assembly_seconds,
                "inner_seconds": time.perf_counter() - t0,
                "inner_rejected": not ok,
                **info,
            }
        )
    return d if ok else None
