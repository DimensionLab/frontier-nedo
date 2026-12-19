# SPDX-License-Identifier: Apache-2.0
"""Listed pair contact (``prepare_export(pair_capacity=...)``): given every pair within the
query radius plus a margin at the step start, the step keeps the eager re-detection rule."""

from __future__ import annotations

import torch
from frontier.solvers import State

from frontier_nedo import Problem
from frontier_nedo.contact import PairContact
from frontier_nedo.mesh import Body, Scene
from frontier_nedo.shapes import grid_sheet

F64 = torch.float64
RQ, MARGIN, CAPACITY = 0.02, 0.02, 600


def _stacked() -> tuple[Problem, PairContact]:
    low, t1 = grid_sheet(6, 6, 0.2, 0.2, dtype=F64)
    high, t2 = grid_sheet(5, 5, 0.12, 0.12, z=0.05, dtype=F64)
    pts = torch.cat([low, high])
    pinned = torch.zeros(len(pts), dtype=torch.bool)
    pinned[: len(low)] = True
    scene = Scene([Body("stack", pts, triangles=torch.cat([t1, t2 + len(low)]), pinned=pinned)])
    contact = PairContact(scene, radius=0.01, query_radius=RQ, stiffness=1e7)
    problem = Problem("stacked", scene, [contact], dt=5e-3, steps=30, gravity=(0, 0, -10.0))
    return problem, contact


def _candidates(problem: Problem, contact: PairContact, x: torch.Tensor) -> list[torch.Tensor]:
    """Every pair within RQ + MARGIN at ``x``, padded to CAPACITY (as a runtime finds them)."""
    wide = PairContact(
        problem.scene, radius=contact.r, query_radius=RQ + MARGIN, stiffness=contact.k,
        rest_exclusion=contact.rest_exclusion,
    )  # fmt: skip
    wide.detect(problem.positions(x))
    v, f = wide.vt
    n = v.numel()
    assert 0 < n <= CAPACITY or n == 0
    vt = torch.zeros(CAPACITY, 2, dtype=torch.long)
    vt[:n, 0], vt[:n, 1] = v, f
    vt[n:, 0] = contact.points[0]
    valid = torch.zeros(CAPACITY, dtype=F64)
    valid[:n] = 1.0
    return [vt, valid, torch.zeros(0, 2, dtype=torch.long), torch.zeros(0, dtype=F64)]


def _descend(problem: Problem, state: State, iterations: int) -> State:
    """Plain projected descent with Barzilai-Borwein steps (enough to settle the contact)."""
    step = problem.begin(state)
    x = step.start
    problem.moved(x, step)
    g = problem.gradient(x, step)
    alpha = torch.tensor(1e-6, dtype=F64)
    s_prev = g_prev = None
    for _ in range(iterations):
        if s_prev is not None:
            sy = (s_prev * (g - g_prev)).sum()
            if sy > 0:
                alpha = ((s_prev * s_prev).sum() / sy).clamp(1e-9, 1e-3)
        applied = problem.limit_update(x, -alpha * g, step)[0]
        x = x + applied
        problem.moved(x, step)
        s_prev, g_prev = applied, g
        g = problem.gradient(x, step)
    return problem.end(step, x)


def test_listed_step_matches_the_eager_step() -> None:
    eager, contact_e = _stacked()
    listed, contact_l = _stacked()
    listed.prepare_export(pair_capacity=[(CAPACITY, 0)])
    se, sl = eager.initial(), listed.initial()
    se, sl = State(se.x.double(), se.v.double()), State(sl.x.double(), sl.v.double())
    in_contact = 0
    with torch.no_grad():
        for _ in range(30):
            pairs = _candidates(listed, contact_l, sl.x)
            listed.use_pairs([pairs])
            start = sl.x.clone()
            se, sl = _descend(eager, se, 20), _descend(listed, sl, 20)
            assert float((sl.x - start).norm(dim=-1).max()) < MARGIN / 2  # within the margin
            # the same pairs summed in another order (padding adds zeros): round-off only
            assert float((se.x - sl.x).abs().max()) < 1e-12
            # the listed active set is the eager one after its last re-detection
            in_contact = max(in_contact, contact_e.vt[0].numel())
            assert int(contact_l.vt_active.sum()) == contact_e.vt[0].numel()
    assert in_contact > 100
