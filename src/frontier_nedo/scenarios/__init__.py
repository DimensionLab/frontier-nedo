# SPDX-License-Identifier: Apache-2.0
"""Scenarios: a scenario turns parameters and a random generator into a :class:`Problem`.

Training samples scenarios with randomised materials, sizes and loads; evaluation and
inference call them with fixed parameters. ``@register("name")`` adds one to ``PROBLEMS``,
which the package exposes as the ``frontier.problems`` collection ``nedo`` (so scenario
``sheet_drape`` is ``nedo/sheet_drape``). Another package does the same with its own
collection name and its own ``PROBLEMS`` mapping.

Every scenario accepts ``displacement: true``: the problem's unknowns become displacements
from the rest positions (:meth:`Problem.use_displacement`), which keeps float32 precision on
stiff materials. Every scenario with a Newton reference accepts ``newton_krylov``
(:mod:`..newton_krylov`).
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
                if values.get("displacement"):
                    problem.use_displacement()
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
