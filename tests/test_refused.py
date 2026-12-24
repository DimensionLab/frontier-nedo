# SPDX-License-Identifier: Apache-2.0
"""A state with crushed or inverted solid elements is refused, whatever its forces."""

from __future__ import annotations

import torch
from frontier.solvers import build_problem, registry

from frontier_nedo.energy import SolidHyperelastic, det3
from frontier_nedo.problem import CRUSHED
from frontier_nedo.scenarios import PROBLEMS

registry.register(registry.PROBLEMS, "nedo", PROBLEMS)


def test_crushed_and_inverted_elements_are_refused() -> None:
    problem = build_problem("nedo/beam_sag", {}, torch.Generator().manual_seed(0))
    solid = next(t for t in problem.terms if isinstance(t, SolidHyperelastic))
    x = problem.initial().x.double()
    assert problem.refused(x) == ""
    # a vertex moved toward the opposite face of its element, then through it
    a, *rest = solid.tets[0].tolist()
    middle = x[rest].mean(0)
    for left, refused in ((0.5, False), (0.5 * CRUSHED, True), (-0.5, True)):
        y = x.clone()
        y[a] = middle + left * (x[a] - middle)
        assert abs(float(det3(solid.deformation(y))[0]) - left) < 1e-5
        reason = problem.refused(y)
        assert ("crushed or inverted" in reason) or not refused, (left, reason)
    y[a] = float("nan")
    assert problem.refused(y) == "diverged"


def test_a_solid_past_its_stretch_limit_is_refused() -> None:
    problem = build_problem("nedo/beam_sag", {}, torch.Generator().manual_seed(0))
    solid = next(t for t in problem.terms if isinstance(t, SolidHyperelastic))
    # drawn out along x at constant volume: no element is crushed
    x = problem.initial().x.double() * torch.tensor([1.6, 1.6**-0.5, 1.6**-0.5])
    assert problem.refused(x) == ""
    solid.stretch_limit = 1.5
    assert "stretched to 1.60 times" in problem.refused(x)
