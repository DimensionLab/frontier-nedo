# SPDX-License-Identifier: Apache-2.0
"""An example's distance to its reference: over the whole run, and only its first part when it
says so."""

from __future__ import annotations

import math
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
import torch
from frontier.examples import ExampleSpec, Level, ModelRef
from frontier.examples.capture import Out
from frontier.solvers import build_problem, reference, registry

from frontier_nedo import accuracy
from frontier_nedo.accuracy import Bound, Recorder, measure, reference_run
from frontier_nedo.examples import plan_of, run_problem
from frontier_nedo.scenarios import PROBLEMS

registry.register(registry.PROBLEMS, "nedo", PROBLEMS)  # also before installation


def _run(gaps_mm: list[float]) -> tuple[np.ndarray, np.ndarray]:
    ref = np.zeros((len(gaps_mm), 4, 3))
    run = ref.copy()
    run[:, 2, 1] = [1e-3 * g for g in gaps_mm]
    return run, ref


def test_the_largest_distance_of_the_whole_run_counts() -> None:
    run, ref = _run([0.0, 0.1, 3.0, 0.2])
    found = measure(run, ref, Bound(1.0))
    assert found["error_mm"] == pytest.approx(3.0) and found["bound_mm"] == 1.0
    assert "until_s" not in found and "note" not in found
    # only what is drawn
    assert measure(run, ref, Bound(1.0), points=[0, 1, 3])["error_mm"] == 0.0


def test_a_bound_for_the_first_part_says_so() -> None:
    run, ref = _run([0.0, 0.1, 0.2, 9.0])
    bound = Bound(1.0, until_s=0.2, note="Folds differ.")
    problem = SimpleNamespace(steps=3, dt=0.1)
    assert bound.steps(problem) == 2 and Bound(1.0).steps(problem) == 3  # type: ignore[arg-type]
    found = measure(run, ref[:3], bound)
    assert found["error_mm"] == pytest.approx(0.2)
    assert found["until_s"] == 0.2 and found["note"] == "Folds differ."


def test_a_run_that_broke_off_is_infinitely_far_away() -> None:
    run, ref = _run([0.0, 0.1, 0.2, 0.3])
    assert measure(run[:3], ref, Bound(1.0))["error_mm"] == math.inf
    run[3, 0, 0] = np.nan
    assert measure(run, ref, Bound(1.0))["error_mm"] == math.inf


VALUES = {"length": 0.4, "segments": 8, "steps": 3}


def test_the_reference_is_kept_per_case(tmp_path: Path, monkeypatch: Any) -> None:
    monkeypatch.setenv(accuracy.REFERENCES_VAR, str(tmp_path))
    problem = build_problem("nedo/cable_hang", VALUES, torch.Generator().manual_seed(0))
    first = reference_run(problem, "nedo/cable_hang", VALUES)
    assert first.shape[0] == problem.steps + 1 and len(list(tmp_path.glob("*.npy"))) == 1
    monkeypatch.setattr(accuracy, "reference", None)  # solved once: read from here on
    np.testing.assert_array_equal(reference_run(problem, "nedo/cable_hang", VALUES), first)
    with pytest.raises(TypeError):  # the first part of a run is another case
        reference_run(problem, "nedo/cable_hang", VALUES, steps=2)
    with pytest.raises(TypeError):
        reference_run(problem, "nedo/cable_hang", {**VALUES, "steps": 4})


def test_an_example_measures_itself_only_when_asked(monkeypatch: Any) -> None:
    def runner(spec: Any, params: Any, level: Any, progress: Any) -> Any:
        return run_problem(
            spec, params, level, progress,
            problem="nedo/cable_hang", problem_params=VALUES,
            stepper=lambda _model: reference, bound=Bound(0.01),
            fields=[Out("displacement", "mm", scale=1e3)], signals=[],
        )  # fmt: skip

    spec = ExampleSpec(
        id="cable", title="A cable", summary="A cable hangs.", description="", params=(),
        levels=(Level("coarse", "Coarse", {}, 1.0),), default_level="coarse",
        fields=("displacement",), signals=(), look={}, runner=runner,
        model=ModelRef("frontier_nedo", "models/deformables.pt"),
    )  # fmt: skip
    monkeypatch.setenv("FRONTIER_EXAMPLES_DEVICE", "cpu")
    assert plan_of(spec, {}, spec.level("coarse")).options["bound"] == Bound(0.01)
    assert "accuracy" not in spec.run(None, "coarse", lambda _f: None).meta
    monkeypatch.setenv(accuracy.MEASURE_VAR, "1")
    found = spec.run(None, "coarse", lambda _f: None).meta["accuracy"]
    assert found["error_mm"] < 0.01 and found["bound_mm"] == 0.01 and found["measured_in_s"] > 0


def test_the_recorder_keeps_every_step() -> None:
    problem = build_problem("nedo/cable_hang", VALUES, torch.Generator().manual_seed(0))
    recorder, state = Recorder(reference, problem), problem.initial()
    for _ in range(2):
        state, _report = recorder(problem, state)
    assert measure(recorder.run, np.stack(recorder.run), Bound(1.0))["error_mm"] == 0.0
    assert len(recorder.run) == 3 and recorder.run[2].shape == recorder.run[0].shape
