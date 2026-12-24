# SPDX-License-Identifier: Apache-2.0
"""Force-balance acceptance on NeDO problems, training episodes on another clock, memory
re-seeding and the network's defaults."""

from __future__ import annotations

import pytest
import torch
from frontier.solvers import Acceptance, State, build_problem, solve

from frontier_nedo import NeDO
from frontier_nedo.motion import RigidMotion
from frontier_nedo.network import History
from frontier_nedo.precision import converged, floor
from frontier_nedo.scenarios import apply_episode, episode_clock

MEMBRANE = {"resolution": 8}


def _start(problem, state: State):
    step = problem.begin(state)
    problem.moved(step.start, step)
    return step


@pytest.mark.parametrize(
    "name, params, steps",
    [
        ("nedo/cable_hang", {}, 3),
        ("nedo/beam_sag", {"resolution": 6}, 3),
        ("nedo/beam_sag", {"resolution": 6, "displacement": True}, 3),
    ],
)
def test_precision_floor_is_a_few_times_the_float32_floor(name, params, steps):
    """The floor estimate (one perturbed gradient) is within 1 to 6 times the float32
    gradient at the converged float64 state; zero in float64."""
    p = build_problem(name, params, torch.Generator().manual_seed(0))
    c = converged(p, steps=steps)
    actual = floor(p, c) * c.r0
    st = c.step.state
    v = None if st.v is None else st.v.float()
    step = p.begin(State(st.x.float(), v, st.t, st.index, aux=st.aux))
    x = c.x.float()
    p.moved(x, step)
    estimate = p.precision_floor(x, step)
    assert actual <= estimate <= 6.0 * actual
    assert p.precision_floor(c.x.double(), c.step) == 0.0


def test_load_scale_is_the_weight_and_the_applied_loads():
    cable = build_problem("nedo/cable_hang", {}, torch.Generator().manual_seed(0))
    step = _start(cable, cable.initial())
    free = cable.free
    weight = 9.81 * float(cable.scene.mass.double()[free].square().sum().sqrt())
    assert cable.load_scale(step.start, step) == pytest.approx(weight, rel=1e-6)
    # a body without gravity or loads has no load scale: r0 alone is the scale
    cable.gravity = (0.0, 0.0, 0.0)
    assert cable.load_scale(step.start, step) is None


def test_a_held_step_passes_by_force_balance_where_the_relative_test_fails():
    """A beam that has settled under its weight: the next step starts balanced, r0 is the
    float32 rounding noise and no update can divide it by 20; measured against the weight
    the step passes."""
    p = build_problem("nedo/beam_sag", {"resolution": 6}, torch.Generator().manual_seed(0))
    p.quasi_static = True
    c = converged(p, steps=4)
    state = State(c.x.float(), torch.zeros_like(c.x).float(), c.step.t)
    net = NeDO(width=16, depth=1, pool=False)
    _, rel = solve(net, p, state, iterations=3, acceptance=Acceptance(mode="relative"))
    _, force = solve(net, p, state, iterations=3)
    assert rel.passed is False and force.passed is True
    assert force.scale > 20 * force.residual0


def test_episode_clock_slows_and_holds_the_schedule():
    clock = episode_clock(4.0, hold_at=0.5)
    assert clock(1.0) == 0.25 and clock(10.0) == 0.5
    with pytest.raises(ValueError):
        episode_clock(0.0, None)


def test_retime_moves_controls_pins_and_motions_once():
    p = build_problem("nedo/beam_sag", {"resolution": 4})
    motion = RigidMotion(lambda t: (torch.eye(3, dtype=torch.float64), torch.tensor([t, 0, 0.0])))
    p.__dict__["_motions"] = {"door": motion}
    p.pinned_targets = lambda t: motion.pose(t)[1]  # pins that follow the motion
    p.controls = lambda t: {"value": t}
    p.retime(lambda t: t / 2)
    assert float(motion.pose(1.0)[1][0]) == 0.5
    assert float(p.pinned_targets(1.0)[0]) == 0.5  # not 0.25
    assert p.controls(1.0)["value"] == 0.5


def test_episode_parameters_draw_a_long_held_program():
    params = {"resolution": 4, "episode": {"slow": [2.0, 2.0], "hold": 1.0, "steps": [50, 50]}}
    p = build_problem("nedo/beam_sag", params, torch.Generator().manual_seed(0))
    ep = p.meta["episode"]
    assert p.steps == 50 and ep["slow"] == pytest.approx(2.0) and ep["hold_at"] is not None
    q = build_problem("nedo/beam_sag", {"resolution": 4}, torch.Generator().manual_seed(0))
    apply_episode(q, {"slow": 3.0}, torch.Generator().manual_seed(0))
    assert q.steps == 3 * build_problem("nedo/beam_sag", {"resolution": 4}).steps
    with pytest.raises(ValueError, match="unknown keys"):
        apply_episode(q, {"speed": 2}, torch.Generator())


def test_reseed_clears_the_history_and_keeps_the_step_length():
    net = NeDO(width=16, depth=1, pool=False, history=2)
    memory = History(torch.ones(2, 5, 3), torch.ones(2, 5, 3), torch.tensor([-7.0]))
    seeded = net.reseed(memory)
    assert seeded is not None
    assert not seeded.gradients.any() and not seeded.updates.any()
    assert torch.equal(seeded.log_scale, memory.log_scale)
