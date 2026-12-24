# SPDX-License-Identifier: Apache-2.0
"""How far a whole run of an example is from its reference.

A learned step can be accurate and a run of it wrong: small errors add up from step to step.
So an example is judged over its whole run, against the float64 reference trajectory of the
same problem from the same start (:func:`reference_run`). Every example states how far it may be
away (:class:`Bound`); ``python -m frontier.examples bake`` measures the saved run and the
browser's step, refuses what is over the bound and writes the number for the page (the SDK's
``frontier.examples.accuracy``).

A reference takes minutes. ``FRONTIER_EXAMPLES_REFERENCES=<folder>`` keeps the trajectories, under
a name made of the problem, its parameters and its start. Empty it when a problem's code changes.
"""

from __future__ import annotations

import hashlib
import json
import os
import sys
import time
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from frontier.solvers import Problem, reference

#: set by ``bake`` (``frontier.examples.accuracy.MEASURE_VAR``)
MEASURE_VAR = "FRONTIER_EXAMPLES_MEASURE"
REFERENCES_VAR = "FRONTIER_EXAMPLES_REFERENCES"


@dataclass(frozen=True)
class Bound:
    """How far an example's run may be from its reference: ``mm`` at any drawn point, over the
    whole run or until ``until_s`` (s), and one line for the page (``note``) that says why when
    it is not the whole run."""

    mm: float
    until_s: float | None = None
    note: str = ""

    def steps(self, problem: Problem) -> int:
        """How many steps of ``problem`` the bound covers."""
        total = int(problem.steps)
        if self.until_s is None:
            return total
        return min(total, int(round(self.until_s / float(problem.dt))))


def asked() -> bool:
    """Whether the run in progress is to be measured."""
    return bool(os.environ.get(MEASURE_VAR))


def _positions(problem: Problem, state: Any) -> np.ndarray:
    x = problem.positions(state.x)
    return x.detach().to("cpu", torch.float64).numpy().copy()


def _file(problem: Problem, name: str, values: dict[str, Any], state: Any) -> Path | None:
    folder = os.environ.get(REFERENCES_VAR)
    if not folder:
        return None
    key = hashlib.sha256(_positions(problem, state).round(9).tobytes())
    key.update(json.dumps([name, values, problem.steps, problem.dt], default=str).encode())
    return Path(folder) / f"{name.replace('/', '-')}-{key.hexdigest()[:16]}.npy"


def reference_run(
    problem: Problem,
    name: str,
    values: dict[str, Any],
    start: Any = None,
    steps: int | None = None,
) -> np.ndarray:
    """The reference trajectory of ``problem`` from ``start`` (default: its own start) over its
    first ``steps`` (default: all): positions (steps + 1, points, 3) in metres."""
    state = problem.initial() if start is None else start
    total = int(problem.steps) if steps is None else steps
    file = _file(problem, name, {**values, "until": total} if steps else values, state)
    if file is not None and file.is_file():
        return np.load(file)
    out = [_positions(problem, state)]
    t0 = time.perf_counter()
    for k in range(total):
        state, _ = reference(problem, state)
        out.append(_positions(problem, state))
        if k % 10 == 9:
            print(
                f"  reference of {name}: step {k + 1}/{total}, {time.perf_counter() - t0:.0f} s",
                file=sys.stderr,
                flush=True,
            )
    run = np.stack(out)
    if file is not None:
        file.parent.mkdir(parents=True, exist_ok=True)
        np.save(file, run)
    return run


class Recorder:
    """A stepper that also keeps the positions of every step."""

    def __init__(self, stepper: Any, problem: Problem, start: Any = None) -> None:
        self.stepper = stepper
        self.run = [_positions(problem, problem.initial() if start is None else start)]

    def __call__(self, problem: Problem, state: Any) -> Any:
        state, report = self.stepper(problem, state)
        self.run.append(_positions(problem, state))
        return state, report


def browser_run(bundle: Path, steps: int) -> np.ndarray:
    """The run of an exported bundle at its default inputs, looped as the page loops it."""
    from frontier_deploy.solver_runner import StepRunner

    runner = StepRunner(bundle)
    out = [np.array(runner.positions, dtype=np.float64)]
    for _ in range(steps):
        runner.step()
        out.append(np.array(runner.positions, dtype=np.float64))
    return np.stack(out)


def measure(
    run: np.ndarray | Sequence[np.ndarray],
    against: np.ndarray,
    bound: Bound,
    points: Sequence[int] | None = None,
) -> dict[str, Any]:
    """The ``accuracy`` entry of ``run`` (steps + 1, points, 3): the largest distance of a drawn
    point (``points``, default all) from the trajectory ``against`` over the length of the latter.
    A run that ended before it or is not finite counts as infinitely far away."""
    run = np.asarray(run)
    last = len(against) - 1
    if len(run) <= last or not np.isfinite(run[: last + 1]).all():
        error = float("inf")
    else:
        rows = slice(None) if points is None else np.asarray(points, dtype=np.int64)
        gap = run[: last + 1][:, rows] - against[: last + 1][:, rows]
        error = 1e3 * float(np.linalg.norm(gap, axis=-1).max())
    return {
        "error_mm": error,
        "bound_mm": bound.mm,
        **({"until_s": bound.until_s} if bound.until_s is not None else {}),
        **({"note": bound.note} if bound.note else {}),
    }
