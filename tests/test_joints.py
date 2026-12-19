# SPDX-License-Identifier: Apache-2.0
"""Rigid frames, linear ties and joint terms (frontier_nedo.joints)."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch

from frontier_nedo import joints as jt
from frontier_nedo.energy import StepContext


def _rot(axis: list[float], angle: float) -> torch.Tensor:
    a = torch.tensor(axis, dtype=torch.float64)
    a = a / a.norm()
    k = torch.tensor([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]], dtype=torch.float64)
    return torch.eye(3, dtype=torch.float64) + math.sin(angle) * k + (1 - math.cos(angle)) * k @ k


def _ctx(x: torch.Tensor, h: float = 0.01, origin: torch.Tensor | None = None) -> StepContext:
    return StepContext(
        x.detach().clone(), torch.zeros_like(x), x.detach().clone(), h, h, origin=origin
    )


def test_frame_carries_mass_centre_and_inertia() -> None:
    r = _rot([1, 2, 3], 0.7)
    inertia = r @ torch.diag(torch.tensor([0.2, 0.5, 0.6], dtype=torch.float64)) @ r.T
    mass, com = 3.0, torch.tensor([0.1, -0.2, 0.3], dtype=torch.float64)
    axes, half = jt.frame_layout(mass, inertia, 1e-4)
    pts = jt.frame_points(com, axes, half)
    m = torch.full((6,), mass / 6, dtype=torch.float64)
    assert torch.allclose((m[:, None] * pts).sum(0) / mass, com)
    d = pts - com
    got = (
        m[:, None, None]
        * (
            (d * d).sum(-1)[:, None, None] * torch.eye(3, dtype=torch.float64)
            - d[:, :, None] * d[:, None, :]
        )
    ).sum(0)
    assert torch.allclose(got, inertia, atol=1e-12)


def test_frame_weights_follow_rigid_motion() -> None:
    com = torch.tensor([0.0, 0.0, 1.0], dtype=torch.float64)
    axes, half = jt.frame_layout(2.0, torch.diag(torch.tensor([0.1, 0.2, 0.25])).double(), 1e-3)
    frame = jt.frame_points(com, axes, half)
    pts = torch.randn(10, 3, dtype=torch.float64)
    w = jt.frame_weights(pts, com, axes, half)
    assert torch.allclose(w.sum(1), torch.ones(10, dtype=torch.float64))
    assert torch.allclose(w @ frame, pts)
    r, t = _rot([0, 1, 1], 1.1), torch.tensor([0.3, -1.0, 2.0], dtype=torch.float64)
    assert torch.allclose(w @ (frame @ r.T + t), pts @ r.T + t)


def _two_links() -> tuple[torch.Tensor, list[torch.Tensor], dict[str, torch.Tensor]]:
    """Two frames sharing a joint at the origin with axis z; returns rest positions,
    frame ids and the joint rows (as the scene builder makes them)."""
    inertia = torch.diag(torch.tensor([0.02, 0.02, 0.01])).double()
    pa, pb = torch.tensor([0, 0, 0.2]).double(), torch.tensor([0.3, 0, 0]).double()
    axes_a, half_a = jt.frame_layout(1.0, inertia, 1e-3)
    axes_b, half_b = jt.frame_layout(1.0, inertia, 1e-3)
    rest = torch.cat((jt.frame_points(pa, axes_a, half_a), jt.frame_points(pb, axes_b, half_b)))
    o = torch.zeros(3, dtype=torch.float64)
    n, m1, m2 = torch.eye(3, dtype=torch.float64)[[2, 0, 1]]
    length = 0.1
    pts = torch.stack((o, o + length * n, o + length * m1, o + length * m2))
    wa = jt.frame_weights(pts, pa, axes_a, half_a)
    wb = jt.frame_weights(pts, pb, axes_b, half_b)
    z = torch.zeros(6, dtype=torch.float64)

    def row(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        return torch.cat((a, b)) / length

    rows = {
        "axis_a": row(wa[1] - wa[0], z),
        "axis_b": row(z, wb[1] - wb[0]),
        "ref_a": row(wa[2] - wa[0], z),
        "ref_b": row(z, wb[2] - wb[0]),
        "ref2_a": row(wa[3] - wa[0], z),
        "ref2_b": row(z, wb[3] - wb[0]),
        "offset": torch.cat((-wa[0], wb[0])),
    }
    return rest, [torch.arange(6), torch.arange(6, 12)], rows


def _move_b(rest: torch.Tensor, r: torch.Tensor, t: torch.Tensor | None = None) -> torch.Tensor:
    x = rest.clone()
    x[6:] = rest[6:] @ r.T + (0 if t is None else t)
    return x


@pytest.mark.parametrize("angle", [-2.5, -0.4, 0.0, 0.3, 1.7, 3.0])
def test_revolute_coordinate_is_the_rotation_angle(angle: float) -> None:
    rest, _, rows = _two_links()
    j = jt.JointCoordinate("hinge", "revolute", torch.arange(12), rows, 1.0)
    x = _move_b(rest, _rot([0, 0, 1], angle))
    assert float(j.coordinate(x, _ctx(rest))) == pytest.approx(angle, abs=1e-9)


def test_prismatic_and_spherical_coordinates() -> None:
    rest, _, rows = _two_links()
    j = jt.JointCoordinate("slide", "prismatic", torch.arange(12), rows, 1.0)
    x = _move_b(rest, torch.eye(3, dtype=torch.float64), torch.tensor([0, 0, 0.07]).double())
    assert float(j.coordinate(x, _ctx(rest))) == pytest.approx(0.07, abs=1e-8)
    s = jt.JointCoordinate("ball", "spherical", torch.arange(12), rows, 1.0)
    x = _move_b(rest, _rot([1, 0, 0], 0.5))
    assert float(s.coordinate(x, _ctx(rest))) == pytest.approx(0.5, abs=1e-9)
    x = _move_b(rest, _rot([0, 0, 1], 0.9))  # a twist about the axis is no swing
    assert float(s.coordinate(x, _ctx(rest))) == pytest.approx(0.0, abs=1e-6)


@pytest.mark.parametrize("kind", ["revolute", "prismatic", "spherical", "continuous"])
def test_joint_energy_gradient_matches_finite_differences(kind: str) -> None:
    rest, _, rows = _two_links()
    j = jt.JointCoordinate(
        kind,
        kind,
        torch.arange(12),
        rows,
        1.0,
        stiffness=3.0,
        damping=0.5,
        rest=0.1,
        lower=-0.2,
        upper=0.05,
        swing=0.1,
        limit_stiffness=50.0,
        constraint_stiffness=200.0,
    )
    g = torch.Generator().manual_seed(1)
    x = _move_b(rest, _rot([0.2, 0.3, 1.0], 0.35), torch.tensor([0.01, -0.02, 0.04]).double())
    x = x + 0.01 * torch.randn(x.shape, generator=g, dtype=torch.float64)
    ctx = _ctx(rest)
    term = jt.JointTerms([j])
    assert torch.autograd.gradcheck(lambda y: term.energy(y, ctx), (x.requires_grad_(),))


def test_ties_are_zero_at_rest_and_exact_in_displacement_form() -> None:
    rest, frames, rows = _two_links()
    idx = torch.arange(12)[None].repeat(3, 1)
    w = torch.stack(
        (rows["offset"], rows["axis_a"] - rows["axis_b"], rows["ref_a"] - rows["ref_b"])
    )
    ties = jt.LinearTies(idx, w, torch.tensor([1e3, 2e3, 3e3]).double(), rest)
    ctx = _ctx(rest)
    assert float(ties.energy(rest, ctx)) == pytest.approx(0.0, abs=1e-20)
    x = _move_b(rest, _rot([1, 0, 0], 0.2))
    e = ties.energy(x, ctx)
    u = x - rest
    e_disp = ties.energy(u, _ctx(u, origin=rest))
    assert float(e) > 0
    assert float(e_disp) == pytest.approx(float(e), rel=1e-10)
    assert torch.autograd.gradcheck(lambda y: ties.energy(y, ctx), (x.clone().requires_grad_(),))
    frames_t = jt.RigidFrames(torch.stack(frames), rest, torch.tensor([10.0, 20.0]).double())
    assert float(frames_t.energy(_move_b(rest, _rot([1, 1, 0], 0.4)), ctx)) == pytest.approx(
        0.0, abs=1e-20
    )  # a rigid motion stretches no strut
    assert torch.autograd.gradcheck(
        lambda y: frames_t.energy(y, ctx), (x.clone().requires_grad_(),)
    )


def test_limit_stiffness_matches_constraint_at_one_hundredth() -> None:
    k = jt.limit_stiffness(1e4, 0.2, angular=True)
    assert k * 0.01**2 == pytest.approx(1e4 * 0.2**2 * 0.01)


# -- whole problems: a pendulum from a scene, solved by Newton --------------------------------


def _pendulum(kind: str = "revolute", **joint: Any) -> Any:
    from frontier_nedo.scene import Joint, Link, Scene, build_problem_from_scene

    length, mass = 0.5, 1.0
    com = np.array([length, 0.0, 1.0])
    inertia = np.diag([1e-4, mass * 0.05**2, mass * 0.05**2])
    link = Link("pend/arm", mass, com, inertia, np.eye(4), assembly="pend")
    j = Joint(
        "pend/pivot",
        kind,
        None,
        "pend/arm",
        np.array([0.0, 0.0, 1.0]),
        np.array([0.0, 1.0, 0.0]),
        **joint,
    )
    scene = Scene("pendulum", Path("pendulum.yaml"), links=[link], joints=[j], dt=0.005, steps=40)
    return build_problem_from_scene(scene, dtype=torch.float64)


def _run(problem: Any, steps: int) -> tuple[list[torch.Tensor], list[Any]]:
    from frontier.solvers import reference

    p = problem
    s = p.initial()
    xs, reps = [p.positions(s.x)], []
    for _ in range(steps):
        s, rep = reference(p, s)
        xs.append(p.positions(s.x))
        reps.append(rep)
    return xs, reps


def _angle(problem: Any, x: torch.Tensor) -> float:
    rig = problem.__dict__["rigids"]["pend/arm"]
    c = x[rig.frame].mean(0)
    return math.atan2(-float(c[2] - 1.0), float(c[0]))  # 0 horizontal, positive down


def test_pendulum_newton_converges_and_keeps_the_pivot() -> None:
    pytest.importorskip("scipy")
    p = _pendulum()
    xs, reps = _run(p, 30)
    for r in reps:
        assert r.residual <= max(1e-6, 1e-9 * r.residual0)
        assert r.iterations <= 12
    rig = p.__dict__["rigids"]["pend/arm"]
    w = rig.weights(np.zeros((1, 3)) + [0.0, 0.0, 1.0])[0].to(xs[-1])
    pivot = w @ xs[-1][rig.frame]
    assert torch.allclose(pivot, torch.tensor([0.0, 0.0, 1.0], dtype=pivot.dtype), atol=1e-5)
    # it swings down: after 0.15 s a point mass falls by g t^2 / 2 ~ 0.11 m at the tip
    assert _angle(p, xs[-1]) > 0.2
    # the arm stays rigid: centre of mass at the arm's length from the pivot
    c = xs[-1][rig.frame].mean(0)
    assert float((c - torch.tensor([0.0, 0.0, 1.0]).to(c)).norm()) == pytest.approx(0.5, rel=1e-4)


def test_pendulum_limit_stops_the_swing() -> None:
    pytest.importorskip("scipy")
    p = _pendulum(upper=0.3)  # rotation about +y: the arm falling (x down) is positive
    xs, _ = _run(p, 60)
    assert max(_angle(p, x) for x in xs) < 0.36


def test_pendulum_spring_holds_it_near_rest() -> None:
    pytest.importorskip("scipy")
    # m g L = 4.9 N m; k = 100 N m/rad sags by about 0.05 rad
    p = _pendulum(stiffness=100.0, damping=5.0)
    xs, _ = _run(p, 60)
    assert _angle(p, xs[-1]) == pytest.approx(9.81 * 0.5 / 100.0, rel=0.15)
