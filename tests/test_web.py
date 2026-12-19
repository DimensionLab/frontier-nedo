# SPDX-License-Identifier: Apache-2.0
"""Examples in the browser: runtime parameters reach the terms, and given poses win."""

from __future__ import annotations

import torch
from frontier.examples import get_example, register

from frontier_nedo import examples as nedo_examples
from frontier_nedo.contact import frictional
from frontier_nedo.examples import plan_of
from frontier_nedo.motion import RigidMotion


def _sheet():
    register("frontier_nedo.examples", nedo_examples.examples)
    return get_example("sheet-drape")


def test_sheet_drape_declares_its_browser_inputs() -> None:
    spec = _sheet()
    assert spec.web is not None
    assert spec.web.levels == ("coarse", "medium")
    assert set(spec.web.params) == {"stiffness", "friction"}
    # every browser input is one of the example's inputs
    assert set(spec.web.params) <= {p.name for p in spec.params}


def test_runtime_parameters_reach_the_terms_as_tensors() -> None:
    spec = _sheet()
    level = next(lvl for lvl in spec.levels if lvl.name == "coarse")
    problem = plan_of(spec, spec.defaults(), level).build()
    terms = {t.name: t for t in problem.terms}
    nedo_examples._drape_friction(problem, torch.tensor(0.25))
    nedo_examples._drape_stiffness(problem, torch.tensor(20.0))
    assert float(terms["obstacle_contact"].mu) == float(terms["pair_contact"].mu) == 0.25
    assert float(terms["membrane"].mu) == 20.0 and float(terms["membrane"].lam) == 40.0
    # a tensor coefficient stays a frictional contact whatever its value at trace time
    assert frictional(terms["obstacle_contact"].mu) and frictional(torch.tensor(0.0))
    assert not frictional(0.0)


def test_given_poses_win_over_the_motion_at_their_time() -> None:
    def fn(t: float) -> tuple[torch.Tensor, torch.Tensor]:
        return torch.eye(3, dtype=torch.float64), torch.tensor([t, 0.0, 0.0], dtype=torch.float64)

    motion = RigidMotion(fn)
    r = torch.eye(3, dtype=torch.float64)
    motion.given = {0.5: (r, torch.tensor([9.0, 0.0, 0.0], dtype=torch.float64))}
    p = torch.zeros(1, 3, dtype=torch.float64)
    assert float(motion.apply(p, 0.5)[0, 0]) == 9.0
    assert float(motion.apply(p, 0.5 * (1 + 1e-12))[0, 0]) == 9.0  # within the tolerance
    assert float(motion.apply(p, 0.25)[0, 0]) == 0.25  # other times: the motion itself
