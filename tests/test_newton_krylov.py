# SPDX-License-Identifier: Apache-2.0
"""The ``newton_krylov`` scenario option: classical preconditioners, and the learned one with and
without the package that provides it."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest
import torch
from frontier.solvers import State, reference

from frontier_nedo import Problem, newton_krylov
from frontier_nedo.energy import MembraneNeoHookean, PointLoads
from frontier_nedo.krylov import BlockJacobi
from frontier_nedo.mesh import Body, Scene
from frontier_nedo.newton_krylov import MissingPreconditioner, NewtonKrylov, attach
from frontier_nedo.scenarios import Collection
from frontier_nedo.shapes import grid_sheet

pytest.importorskip("scipy")

F64 = torch.float64


def _sheet(params: dict[str, Any], gen: torch.Generator) -> Problem:
    """A prestretched membrane pinned on its edges under a point load (Newton reference)."""
    pts, tri = grid_sheet(7, 7, 0.2, 0.2, dtype=F64)
    pin = (pts[:, 0].abs() > 0.099) | (pts[:, 1].abs() > 0.099)
    pts = pts.clone()
    pts[:, :2] *= 1.02
    scene = Scene([Body("sheet", pts, triangles=tri, pinned=pin, density=1.0)])
    mid = torch.tensor([int((pts[:, :2].norm(dim=1)).argmin())])
    terms = [
        MembraneNeoHookean(scene, tri, mu=400.0, lam=800.0),
        PointLoads(mid, torch.tensor([[0.0, 0.0, -0.5]], dtype=F64)),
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
        meta={} if params.get("no_newton") else {"reference": "newton"},
    )


COLLECTION = Collection()
COLLECTION.register("sheet")(_sheet)


class _Point:
    """An installed package's entry point."""

    def __init__(self, target: Any, name: str = "learned") -> None:
        self.target, self.name = target, name

    def load(self) -> Any:
        return self.target


class _Stub:
    """Stands in for the separate package: any SPD preconditioner behind the same interface."""

    name = "stub"

    def __init__(self, options: dict[str, Any]) -> None:
        self.options, self.setups, self.inner = options, 0, BlockJacobi()

    def setup(self, system: Any) -> Any:
        self.setups += 1
        return self.inner.setup(system)

    def lineage(self) -> dict[str, Any]:
        return {"factor": {"name": self.options["factor"]}}

    def graphs(self, problem: Any) -> list[dict[str, Any]]:
        return [{"name": "factor"}]

    def runtime(self, problem: Any) -> dict[str, Any]:
        return {"method": "newton-krylov"}


def _installed(monkeypatch, *points: _Point) -> None:
    def found(group: str) -> list[_Point]:
        assert group == "frontier.preconditioners"
        return list(points)

    monkeypatch.setattr(newton_krylov, "entry_points", found)


def _start(p: Problem) -> State:
    x = p.initial().x.double()
    return State(x, torch.zeros_like(x))


def _reference() -> torch.Tensor:
    plain = COLLECTION["sheet"]({}, torch.Generator())
    assert plain.newton_inner is None and plain.reference_lineage() == {}  # the direct solve
    assert plain.reference_graphs() == [] and plain.reference_runtime() == {}
    return reference(plain, _start(plain))[0].x


@pytest.mark.parametrize("value", [True, {}, "ic0", {"preconditioner": "block-jacobi"}, "jacobi"])
def test_a_classical_preconditioner_needs_no_other_package(monkeypatch, value) -> None:
    _installed(monkeypatch)
    problem = COLLECTION["sheet"]({"newton_krylov": value}, torch.Generator())
    out, rep = reference(problem, _start(problem))
    assert rep.residual <= 1e-6 * rep.residual0
    assert torch.allclose(out.x, _reference(), atol=1e-8)
    lin = problem.reference_lineage()
    named = value["preconditioner"] if isinstance(value, dict) and value else value
    assert lin["preconditioner"] == (named if isinstance(named, str) else "ic0")
    assert lin["counts"]["pcg_iterations"] > 0 and lin["counts"]["fallbacks"] == 0
    assert problem.reference_graphs() == [] and problem.reference_runtime() == {}
    assert problem.newton_stats == []  # totals only, no per-iteration records


@pytest.mark.parametrize("value", ["learned", {"preconditioner": "learned"}, {"factor": "f.pt"}])
def test_the_learned_one_without_its_package_says_where_to_get_it(monkeypatch, value) -> None:
    _installed(monkeypatch, _Point(_Stub, name="another"))
    with pytest.raises(MissingPreconditioner) as error:
        COLLECTION["sheet"]({"newton_krylov": value}, torch.Generator())
    assert str(error.value) == (
        "The learned preconditioner is a separate package."
        " Write to hello@dimensionlab.org for access."
    )
    problem = _sheet({}, torch.Generator())
    with pytest.raises(MissingPreconditioner):
        attach(problem, value)
    assert problem.newton_inner is None  # nothing was put in its place


def test_an_installed_package_is_refused_to_a_user_who_does_not_have_it(monkeypatch) -> None:
    extension_set = pytest.importorskip("frontier_plugins.extension_set")

    class Dist:
        version = "1.0.0"
        metadata = {"Name": "acme-preconditioner"}
        entry_points = [SimpleNamespace(group="frontier.plugins", name="acme-preconditioner")]

    point = _Point(_Stub)
    point.dist = Dist()  # type: ignore[attr-defined]
    _installed(monkeypatch, point)
    option = {"preconditioner": "learned", "factor": "f.pt"}

    def job(*rows: Any) -> None:
        given = extension_set.ExtensionSet(rows, frozenset())
        monkeypatch.setenv(extension_set.ENV, extension_set.dump(given))

    job()
    with pytest.raises(MissingPreconditioner, match="hello@dimensionlab.org"):
        COLLECTION["sheet"]({"newton_krylov": option}, torch.Generator())
    job(extension_set.Extension("acme-preconditioner", "acme-preconditioner", "1.0.0"))
    problem = COLLECTION["sheet"]({"newton_krylov": option}, torch.Generator())
    assert problem.reference_lineage()["preconditioner"] == "stub"


def test_the_learned_one_with_a_package_is_used_and_recorded(monkeypatch) -> None:
    _installed(monkeypatch, _Point(_Stub))
    option = {"preconditioner": "learned", "factor": "f.pt", "size": 3, "setup": "iteration"}
    problem = COLLECTION["sheet"]({"newton_krylov": option}, torch.Generator())
    out, rep = reference(problem, _start(problem))
    assert rep.residual <= 1e-6 * rep.residual0
    assert torch.allclose(out.x, _reference(), atol=1e-8)
    used = problem.__dict__["_reference_preconditioner"]
    assert used.options == {"factor": "f.pt", "size": 3} and used.setups > 1
    lin = problem.reference_lineage()
    assert lin["preconditioner"] == "stub" and lin["factor"] == {"name": "f.pt"}
    assert lin["pcg"]["matrix_free"] is True and lin["setup"] == "iteration"
    assert problem.reference_graphs() == [{"name": "factor"}]
    assert problem.reference_runtime() == {"method": "newton-krylov"}


def test_a_step_that_gets_stuck_is_finished_by_the_direct_solve_and_counted() -> None:
    def tiny(system: Any) -> tuple[torch.Tensor, dict[str, Any]]:
        return 1e-12 * system.rhs, {}  # downhill, and never there

    problem = COLLECTION["sheet"]({"newton_krylov": "ic0"}, torch.Generator())
    problem.newton_inner = tiny
    _, rep = reference(problem, _start(problem))
    assert rep.residual > 1e-2 * rep.residual0  # an inner solve of its own is left alone
    assert problem.reference_lineage()["counts"]["finished_direct"] == 0

    tiny.finish = True  # type: ignore[attr-defined]  # what `krylov` sets
    out, rep = reference(problem, _start(problem))
    assert rep.residual <= 1e-6 * rep.residual0
    assert torch.allclose(out.x, _reference(), atol=1e-8)
    counts = problem.reference_lineage()["counts"]
    assert counts["finished_direct"] == 1 and counts["unconverged"] == 0


def test_a_step_nothing_can_finish_is_counted_as_unconverged(monkeypatch) -> None:
    problem = COLLECTION["sheet"]({"newton_krylov": "ic0"}, torch.Generator())
    s = _start(problem)
    step = problem.begin(s)
    problem.converge(step.start, step, max_iter=1, tolerance=1e-300)
    counts = problem.reference_lineage()["counts"]
    assert counts["finished_direct"] == 1 and counts["unconverged"] == 1


def test_a_step_at_the_rounding_of_its_forces_is_kept_and_counted() -> None:
    from frontier.solvers.fallback import at_rounding, rounding

    problem = COLLECTION["sheet"]({"newton_krylov": "ic0"}, torch.Generator())
    s = _start(problem)
    step = problem.begin(s)
    out = problem.converge(step.start, step, max_iter=60, tolerance=1e-300)  # out of reach
    assert out is not None
    x, _, trace = out
    assert trace[-1] > 1e-300 and at_rounding(trace[-1], rounding(problem, x, step))
    counts = problem.reference_lineage()["counts"]
    assert counts["kept_at_rounding"] == 1
    assert counts["finished_direct"] == 0 and counts["unconverged"] == 0
    assert torch.allclose(x, _reference(), atol=1e-8)


def test_settings_are_checked() -> None:
    assert NewtonKrylov.parse(True) == NewtonKrylov("ic0")
    for value, match in (
        ({"tolerance": 1e-3}, "unknown keys"),
        ({"setup": "never"}, "setup"),
        ({"preconditioner": "best"}, "not one of"),
        ({"forcing": 1.5}, "forcing"),
        (3, "mapping"),
    ):
        with pytest.raises(ValueError, match=match):
            NewtonKrylov.parse(value)
    with pytest.raises(ValueError, match="no Newton reference"):
        COLLECTION["sheet"]({"no_newton": True, "newton_krylov": "ic0"}, torch.Generator())
