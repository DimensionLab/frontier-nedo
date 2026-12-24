# SPDX-License-Identifier: Apache-2.0
"""Scenarios: a scenario turns parameters and a random generator into a :class:`Problem`.

Training samples scenarios with randomised materials, sizes and loads; evaluation and
inference call them with fixed parameters. ``@register("name")`` adds one to ``PROBLEMS``,
which the package exposes as the ``frontier.problems`` collection ``nedo`` (so scenario
``sheet_drape`` is ``nedo/sheet_drape``). Another package does the same with its own
collection name and its own ``PROBLEMS`` mapping.

Every scenario accepts ``episode``, the loading program of a training episode
(:func:`episode_clock`): ``slow`` (a factor or a ``[low, high]`` range, drawn log-uniform)
runs the schedule that many times slower, ``hold`` (a probability) holds the load from a
time drawn over the schedule's duration, and ``steps`` (a count or a range) sets the
episode's length, by default the schedule's steps times the slow-down. Held loads, slow
ramps and long horizons are what long rollouts meet and short training episodes miss.

Every scenario accepts ``displacement: true``: the problem's unknowns become displacements
from the rest positions (:meth:`Problem.use_displacement`), which keeps float32 precision on
stiff materials. ``double: true`` starts the states in float64 (:attr:`Problem.double`).
"""

from __future__ import annotations

import math
from collections.abc import Callable
from typing import Any

import torch

from ..problem import Problem

Scenario = Callable[[dict[str, Any], torch.Generator], Problem]


class Collection(dict[str, Callable[..., Problem]]):
    """Problem factories of one package: ``factory(params, generator, device)``."""

    def __init__(self) -> None:
        super().__init__()
        self.descriptions: dict[str, str] = {}

    def register(self, name: str, description: str = "") -> Callable[[Scenario], Scenario]:
        def wrap(fn: Scenario) -> Scenario:
            def factory(
                params: dict[str, Any],
                generator: torch.Generator,
                device: torch.device | str = "cpu",
            ) -> Problem:
                values = dict(params)
                values["_device"] = str(device)
                problem = fn(values, generator)
                if values.get("episode"):
                    apply_episode(problem, values["episode"], generator)
                if values.get("displacement"):
                    problem.use_displacement()
                if values.get("double"):
                    problem.double = True
                # every scenario with a Newton reference takes `newton_krylov` (see that module)
                if values.get("newton_krylov") not in (None, False):
                    from ..newton_krylov import attach

                    attach(problem, values["newton_krylov"])
                problem.meta.setdefault("scenario", name)
                problem.meta.setdefault(
                    "parameters", {k: v for k, v in values.items() if not k.startswith("_")}
                )
                return problem

            factory.__doc__ = description or fn.__doc__
            self[name] = factory
            self.descriptions[name] = description or (fn.__doc__ or "").strip().split("\n")[0]
            return fn

        return wrap


PROBLEMS = Collection()
register = PROBLEMS.register


def _draw(value: Any, gen: torch.Generator, log: bool = False) -> float:
    """A number, or one drawn from a ``[low, high]`` range."""
    if isinstance(value, list | tuple):
        low, high = float(value[0]), float(value[1])
        return log_uniform(gen, low, high) if log and low > 0 else uniform(gen, low, high)
    return float(value)


def episode_clock(slow: float, hold_at: float | None) -> Callable[[float], float]:
    """The schedule time at time ``t``: ``t / slow``, held at ``hold_at`` from then on."""
    if slow <= 0:
        raise ValueError(f"episode slow-down must be positive, got {slow}")

    def clock(t: float) -> float:
        s = t / slow
        return s if hold_at is None else min(s, hold_at)

    return clock


def apply_episode(problem: Problem, spec: dict[str, Any], gen: torch.Generator) -> Problem:
    """Retime ``problem`` for one training episode drawn from ``spec`` (see the module doc);
    the drawn values go to ``problem.meta["episode"]``."""
    unknown = set(spec) - {"slow", "hold", "steps"}
    if unknown:
        raise ValueError(f"episode: unknown keys {sorted(unknown)} (slow, hold, steps)")
    duration = problem.steps * problem.dt
    slow = _draw(spec.get("slow", 1.0), gen, log=True)
    hold_at = None
    if float(torch.rand((), generator=gen)) < float(spec.get("hold", 0.0)):
        hold_at = uniform(gen, 0.0, duration)
    steps = spec.get("steps")
    problem.steps = (
        max(1, round(_draw(steps, gen)))
        if steps is not None
        else max(1, round(problem.steps * slow))
    )
    if slow != 1.0 or hold_at is not None:
        problem.retime(episode_clock(slow, hold_at))
    problem.meta["episode"] = {"slow": slow, "hold_at": hold_at, "steps": problem.steps}
    return problem


def device_of(params: dict[str, Any]) -> torch.device:
    return torch.device(params.get("_device", "cpu"))


def uniform(gen: torch.Generator, low: float, high: float) -> float:
    return low + (high - low) * float(torch.rand((), generator=gen))


def log_uniform(gen: torch.Generator, low: float, high: float) -> float:
    return math.exp(uniform(gen, math.log(low), math.log(high)))


def pick(
    params: dict[str, Any],
    key: str,
    gen: torch.Generator,
    low: float,
    high: float,
    *,
    log: bool = False,
) -> float:
    """``params[key]`` when given (inference), else a random draw in [low, high] (training)."""
    if key in params:
        return float(params[key])
    return log_uniform(gen, low, high) if log else uniform(gen, low, high)


from . import basic, scene  # noqa: E402,F401  (registers the general and scene scenarios)
