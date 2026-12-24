# SPDX-License-Identifier: Apache-2.0
"""Newton-Krylov as a scenario option: how the float64 reference solves its linear systems.

A scenario whose reference is a Newton solve (``newton_reference`` or
``meta["reference"] = "newton"``) factorises each tangent directly. That is the default and the
right choice for small problems. With the parameter ``newton_krylov`` it iterates instead,
by preconditioned conjugate gradients (:mod:`.krylov`)::

    newton_krylov:
      preconditioner: ic0   # ic0, block-jacobi, jacobi, amg or learned
      setup: step           # set the preconditioner up once per load step, or every iteration
      forcing: 0.5          # stop at forcing * |g| (tightened as Newton converges)
      max_iter: 1000        # iterations per linear solve

``learned`` comes from a separate package (:data:`ACCESS`), found through the entry-point group
``frontier.preconditioners``; keys other than the ones above are handed to it. Without that
package, or on a Frontier server where it is not installed for the user, the option raises
:class:`MissingPreconditioner`: nothing else is used in its place.

A direction the Newton rejects is replaced by the direct solve and counted (``fallbacks``). A step
that gets stuck above the tolerance goes on with direct solves and is counted
(``finished_direct``), and once more (``unconverged``) if it stays above. A step above the
tolerance at the rounding of its forces, which no solver gets below, is kept and counted
(``kept_at_rounding``). Where a problem has several equilibria, the path, and so the end state,
can differ. :func:`lineage` gives the settings and the running counts for the run's
verification report.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from importlib.metadata import entry_points
from typing import Any

from .krylov import (
    AlgebraicMultigrid,
    BlockJacobi,
    IncompleteCholesky,
    Jacobi,
    krylov,
)

GROUP = "frontier.preconditioners"
ACCESS = (
    "The learned preconditioner is a separate package. Write to hello@dimensionlab.org for access."
)
CLASSICAL: dict[str, Callable[[], Any]] = {
    "ic0": IncompleteCholesky,
    "block-jacobi": BlockJacobi,
    "jacobi": Jacobi,
    "amg": AlgebraicMultigrid,
}
LEARNED = "learned"
SETUPS = ("step", "iteration")


class MissingPreconditioner(ImportError):
    """The chosen preconditioner comes from a package that is not installed."""


@dataclass(frozen=True)
class NewtonKrylov:
    """Settings of the ``newton_krylov`` scenario parameter. ``options`` are the keys meant for
    the package that provides a ``learned`` preconditioner."""

    preconditioner: str = "ic0"
    setup: str = "step"
    forcing: float = 0.5
    max_iter: int = 1000
    options: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def parse(cls, value: Any) -> NewtonKrylov:
        """``True``, the name of a preconditioner, or a mapping. A mapping with ``factor``, or
        the path of a checkpoint, means the learned one."""
        if value is True:
            value = {}
        if isinstance(value, str):
            named = value in CLASSICAL or value == LEARNED
            value = {"preconditioner": value} if named else {"factor": value}
        if not isinstance(value, dict):
            raise ValueError("newton_krylov is a mapping, or the name of a preconditioner")
        known = {"preconditioner", "setup", "forcing", "max_iter"}
        options = {k: v for k, v in value.items() if k not in known}
        settings = {k: v for k, v in value.items() if k in known}
        settings.setdefault("preconditioner", LEARNED if "factor" in options else "ic0")
        spec = cls(**settings, options=options)
        if spec.preconditioner not in (*CLASSICAL, LEARNED):
            raise ValueError(
                f"newton_krylov.preconditioner: {spec.preconditioner!r} is not one of"
                f" {[*CLASSICAL, LEARNED]}"
            )
        if options and spec.preconditioner != LEARNED:
            raise ValueError(
                f"newton_krylov: unknown keys {sorted(options)}; known: {sorted(known)}"
            )
        if spec.setup not in SETUPS:
            raise ValueError(f"newton_krylov.setup must be one of {SETUPS}, got {spec.setup!r}")
        if spec.max_iter < 1 or not 0.0 < spec.forcing < 1.0:
            raise ValueError("newton_krylov: max_iter >= 1, 0 < forcing < 1")
        return spec


def learned(options: dict[str, Any]) -> Any:
    """The preconditioner of the installed package that registers ``learned`` in the entry-point
    group ``frontier.preconditioners``: a function from the options to an object with ``name``,
    ``setup(system)`` (:class:`.krylov.Preconditioner`), ``lineage()`` (what a report records)
    and optionally ``graphs(problem)`` and ``runtime(problem)`` (for a deployed bundle)."""
    found = [e for e in entry_points(group=GROUP) if e.name == LEARNED and _granted(e)]
    if not found:
        raise MissingPreconditioner(ACCESS)
    return found[0].load()(dict(options))


def _granted(point: Any) -> bool:
    """Whether this process may use an installed package: on a Frontier server only when the
    extension is installed for the person, their team or organisation."""
    try:
        from frontier_plugins.extension_set import refusal
    except ImportError:  # nothing decides here
        return True
    return refusal(point) is None


class Tally(list[dict[str, Any]]):
    """Newton statistics that keep running totals instead of one record per iteration, so a
    long rollout does not grow memory."""

    def __init__(self) -> None:
        super().__init__()
        self.totals = {
            "newton_iterations": 0,
            "pcg_iterations": 0,
            "hessian_vector_products": 0,
            "fallbacks": 0,
            "finished_direct": 0,
            "unconverged": 0,
            "kept_at_rounding": 0,
            "negative_curvature": 0,
            "shifted": 0,
            "setup_seconds": 0.0,
            "pcg_seconds": 0.0,
        }

    def append(self, record: dict[str, Any]) -> None:  # noqa: D102 - list API
        t = self.totals
        if "kept_at_rounding" in record:  # a step, not an iteration
            t["kept_at_rounding"] += 1
            return
        if "finished_direct" in record:  # also a step
            t["finished_direct"] += 1
            t["unconverged"] += bool(record["unconverged"])
            return
        t["newton_iterations"] += 1
        t["pcg_iterations"] += int(record.get("pcg_iterations") or 0)
        t["hessian_vector_products"] += int(record.get("hvps") or 0)
        t["fallbacks"] += bool(record.get("inner_rejected"))
        t["negative_curvature"] += bool(record.get("negative_curvature"))
        t["shifted"] += float(record.get("shift") or 0.0) > 0.0
        t["setup_seconds"] += float(record.get("setup_seconds") or 0.0)
        t["pcg_seconds"] += float(record.get("pcg_seconds") or 0.0)


def has_newton_reference(problem: Any) -> bool:
    return bool(getattr(problem, "newton_reference", False)) or (
        getattr(problem, "meta", {}).get("reference") == "newton"
    )


def attach(problem: Any, value: Any) -> dict[str, Any]:
    """Make ``problem``'s Newton reference solve its linear systems as ``value`` says (see the
    module docstring); returns the lineage, also kept in ``problem.meta["reference_solver"]``."""
    spec = NewtonKrylov.parse(value)
    if not has_newton_reference(problem):
        raise ValueError(
            f"newton_krylov: scenario {problem.meta.get('scenario', problem.name)!r} has no"
            " Newton reference to precondition"
        )
    is_learned = spec.preconditioner == LEARNED
    pre = learned(spec.options) if is_learned else CLASSICAL[spec.preconditioner]()
    problem.newton_inner = krylov(
        pre,
        matrix_free=is_learned,  # the classical ones read the assembled tangent anyway
        lagged=spec.setup == "step",
        forcing=spec.forcing,
        max_iter=spec.max_iter,
    )
    problem.__dict__["_reference_preconditioner"] = pre
    problem.newton_stats = Tally()
    record = {
        "method": "newton-krylov",
        "preconditioner": pre.name,
        **(pre.lineage() if is_learned else {}),
        "setup": spec.setup,
        "pcg": {"forcing": spec.forcing, "max_iter": spec.max_iter, "matrix_free": is_learned},
        # the rod Newton stops at its own absolute tolerance too; otherwise only the caller's
        "newton": (
            {"absolute_tolerance": float(problem.newton_tolerance)}
            if getattr(problem, "newton_reference", False)
            else {}
        ),
        "negative_curvature": "shift H + tau I, as the direct solve",
    }
    problem.meta["reference_solver"] = record
    return record


def lineage(problem: Any) -> dict[str, Any]:
    """The reference solver's lineage with the counts so far; empty without the option."""
    record = getattr(problem, "meta", {}).get("reference_solver")
    if not record:
        return {}
    stats = getattr(problem, "newton_stats", None)
    totals = dict(stats.totals) if isinstance(stats, Tally) else {}
    return {**record, "counts": totals}


def graphs(problem: Any) -> list[dict[str, Any]]:
    """What the preconditioner adds to a deployed bundle (``reference_graphs``), if anything."""
    export = getattr(problem.__dict__.get("_reference_preconditioner"), "graphs", None)
    return export(problem) if export else []


def runtime(problem: Any) -> dict[str, Any]:
    """What a runner outside PyTorch needs for this reference (``reference_runtime``): given by
    the preconditioner, empty when it cannot be deployed."""
    export = getattr(problem.__dict__.get("_reference_preconditioner"), "runtime", None)
    return export(problem) if export else {}
