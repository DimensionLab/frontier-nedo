# SPDX-License-Identifier: Apache-2.0
"""Rod networks, clips, ties, moving obstacles and the Newton reference."""

from __future__ import annotations

import math

import pytest
import torch
from frontier.solvers import State

from frontier_nedo import Problem
from frontier_nedo.contact import Obstacle, ObstacleContact
from frontier_nedo.energy import RodElastic, StepContext
from frontier_nedo.mesh import Body, Scene
from frontier_nedo.motion import MovingObstacle, hinge, path, slide
from frontier_nedo.rod_newton import newton
from frontier_nedo.rods import Clips, ClipSet, RodNetwork, Ties, binormal, chain_bends


def _ctx(x: torch.Tensor, t: float = 0.0, h: float = 0.01) -> StepContext:
    return StepContext(x, torch.zeros_like(x), x, h, t)


def _circle(radius: float, n: int = 400) -> torch.Tensor:
    th = torch.linspace(0, 2 * math.pi, n + 1, dtype=torch.float64)[:-1]
    return torch.stack((radius * th.cos(), radius * th.sin(), torch.zeros_like(th)), -1)


def _straight(n: int, spacing: float) -> torch.Tensor:
    return torch.stack(
        (torch.arange(n, dtype=torch.float64) * spacing, torch.zeros(n), torch.zeros(n)), -1
    ).double()


def test_rod_elastic_bending_energy_matches_a_circle() -> None:
    # a straight rest rod bent into a circle: 1/2 EI / R^2 per unit length
    r, n, ei = 0.2, 400, 0.05
    rest = _straight(n + 1, 2 * math.pi * r / n)
    scene = Scene(
        [Body("rod", rest, segments=torch.stack((torch.arange(n), torch.arange(1, n + 1)), 1))]
    )
    term = RodElastic(scene, scene.segments, k_stretch=0.0, k_bend=ei)
    bent = torch.cat((_circle(r, n), _circle(r, n)[:1]))
    energy = float(term.energy(bent, _ctx(bent)))
    # an open chain closed on itself has n - 1 interior bends of the n around the circle
    expected = 0.5 * ei / r**2 * (2 * math.pi * r) * (n - 1) / n
    assert energy == pytest.approx(expected, rel=2e-3)


def test_rod_network_bending_energy_matches_a_circle() -> None:
    r, n, ei = 0.15, 300, 0.02
    pts = _circle(r, n)
    chain = list(range(n)) + [0, 1]
    bends = torch.tensor(chain_bends(chain))
    segs = torch.tensor([(i, (i + 1) % n) for i in range(n)])
    scene = Scene([Body("ring", _straight(n, 2 * math.pi * r / n), segments=segs[:-1])])
    term = RodNetwork(
        scene, segs, bends, torch.zeros(n, dtype=torch.float64), torch.full((n,), ei).double()
    )
    term.voronoi = torch.full((n,), 2 * math.pi * r / n, dtype=torch.float64)
    term.length0 = torch.full((n,), 2 * math.pi * r / n, dtype=torch.float64)
    energy = float(term.energy(pts, _ctx(pts)))
    assert energy == pytest.approx(0.5 * ei / r**2 * 2 * math.pi * r, rel=2e-3)
    kappa = term.curvature(pts)
    assert float(kappa.mean()) == pytest.approx(1 / r, rel=1e-4)


def test_rod_network_rest_curvature_is_stress_free_and_gradient_matches() -> None:
    pts = _circle(0.1, 40)[:20]
    chain = list(range(20))
    bends = torch.tensor(chain_bends(chain))
    segs = torch.tensor([(i, i + 1) for i in range(19)])
    scene = Scene([Body("arc", pts, segments=segs)])
    k0 = binormal(pts, bends).norm(dim=-1)
    term = RodNetwork(
        scene,
        segs,
        bends,
        torch.full((19,), 100.0, dtype=torch.float64),
        torch.full((18,), 0.01, dtype=torch.float64),
        k0,
        min_bend_radius=torch.full((18,), 0.05, dtype=torch.float64),
    )
    assert float(term.energy(pts, _ctx(pts))) == pytest.approx(0.0, abs=1e-12)
    assert term.min_bend_radius_ratio(pts) == pytest.approx(2.0, rel=5e-3)
    x = (pts + 0.003 * torch.randn_like(pts)).requires_grad_(True)
    assert torch.autograd.gradcheck(lambda y: term.energy(y, _ctx(pts)), (x,), eps=1e-7)


def test_clip_reaction_balances_an_applied_load() -> None:
    # one free vertex between two pinned neighbours, held by a clip: the clip carries the load
    rest = _straight(3, 0.05)
    clips = ClipSet(
        "c",
        torch.tensor([1]),
        torch.tensor([[0, 2]]),
        rest[1:2].clone(),
        torch.tensor([[1.0, 0.0, 0.0]], dtype=torch.float64),
        k_hold=1e4,
        k_align=1e3,
    )
    load = torch.tensor([0.0, 0.0, -5.0], dtype=torch.float64)
    x = rest.clone()
    x[1] += load / 1e4  # equilibrium of the hold spring
    assert float(clips.loads(x, 0.0)[0]) == pytest.approx(5.0, rel=1e-9)
    term = Clips([clips])
    assert term.labels() == ["c/0"]
    assert float(term.fields(x, _ctx(x))["clip_load"][1]) == pytest.approx(5.0)


def test_moving_clips_follow_their_motion() -> None:
    door = hinge((0.0, 0.0, 0.0), (0.0, 0.0, 1.0), lambda t: t)
    anchors = torch.tensor([[1.0, 0.0, 0.0]], dtype=torch.float64)
    clips = ClipSet(
        "door",
        torch.tensor([0]),
        torch.tensor([[1, 1]]),
        anchors,
        torch.tensor([[1.0, 0.0, 0.0]], dtype=torch.float64),
        motion=door,
    )
    a, ax = clips.pose(math.pi / 2, anchors)
    assert torch.allclose(a, torch.tensor([[0.0, 1.0, 0.0]], dtype=torch.float64), atol=1e-12)
    assert torch.allclose(ax, torch.tensor([[0.0, 1.0, 0.0]], dtype=torch.float64), atol=1e-12)


def test_ties_load() -> None:
    pairs = torch.tensor([[0, 1]])
    ties = Ties(pairs, torch.tensor([0.02], dtype=torch.float64), 1e3)
    x = torch.tensor([[0.0, 0, 0], [0.03, 0, 0]], dtype=torch.float64)
    assert float(ties.loads(x)[0]) == pytest.approx(10.0)
    assert float(ties.energy(x, _ctx(x))) == pytest.approx(0.5 * 1e3 * 0.01**2)


def test_moving_obstacle_distance_and_surface_motion() -> None:
    door = hinge((0.0, 0.0, 0.0), (0.0, 0.0, 1.0), lambda t: math.pi / 2 * t)
    panel = MovingObstacle(
        "panel",
        "box",
        {"center": torch.tensor([0.5, 0.0, 0.0]), "half": torch.tensor([0.5, 0.01, 0.5])},
        door,
    )
    p = torch.tensor([[0.0, 0.5, 0.0]], dtype=torch.float64)
    ctx = StepContext(p, p, p, 1.0, 1.0)  # t = 1: rotated by 90 degrees, t - h = 0
    assert float(panel.sdf(p, ctx)) == pytest.approx(-0.01, abs=1e-6)
    # the material point at (0, 0.5) at the start of the step turns 90 degrees to (-0.5, 0)
    assert torch.allclose(
        panel.displacement(p, ctx), torch.tensor([[-0.5, -0.5, 0.0]], dtype=torch.float64)
    )
    sliding = MovingObstacle(
        "s", "sphere", {"center": torch.zeros(3), "radius": 0.1}, slide((1, 0, 0), lambda t: t)
    )
    assert torch.allclose(sliding.displacement(p, ctx), torch.tensor([[1.0, 0, 0]]).double())
    carried = path([(0, 0, 0), (1, 0, 0), (1, 1, 0)], lambda t: t)
    assert torch.allclose(carried.fn(0.75)[1], torch.tensor([1.0, 0.5, 0.0], dtype=torch.float64))


def test_labelled_obstacle_contacts_keep_their_own_friction_data() -> None:
    floor = Obstacle(
        "floor", "plane", {"point": torch.zeros(3), "normal": torch.tensor([0, 0, 1.0])}
    )
    x = torch.tensor([[0.0, 0, 0.001], [0.1, 0, 0.002], [0.2, 0, 0.001]], dtype=torch.float64)
    ctx = _ctx(x)
    a = ObstacleContact(
        [floor], torch.tensor([0]), radius=0.005, stiffness=1e6, friction=0.3, label="a"
    )
    b = ObstacleContact(
        [floor], torch.tensor([1, 2]), radius=0.004, stiffness=1e6, friction=0.3, label="b"
    )
    a.lag(x, ctx)
    b.lag(x, ctx)
    assert ctx.lagged["obstacle_contact/a/load"].shape == (1,)
    assert ctx.lagged["obstacle_contact/b/load"].shape == (2,)
    total = a.energy(x, ctx) + b.energy(x, ctx)
    assert math.isfinite(float(total))


def _cantilever(n: int = 31, length: float = 0.3, ei: float = 0.05, w: float = 1.0) -> Problem:
    rest = _straight(n, length / (n - 1)).float()
    segs = torch.stack((torch.arange(n - 1), torch.arange(1, n)), 1)
    pinned = torch.zeros(n, dtype=torch.bool)
    pinned[:2] = True  # clamped: the first two vertices
    body = Body("beam", rest, segments=segs, pinned=pinned, density=w / 9.81)
    scene = Scene([body])
    spacing = length / (n - 1)
    rod = RodNetwork(
        scene,
        segs,
        torch.tensor(chain_bends(list(range(n)))),
        torch.full((n - 1,), 100 * ei / spacing**2),
        torch.full((n - 2,), ei),
    )
    return Problem(
        "cantilever", scene, [rod], dt=0.05, steps=40, quasi_static=True, newton_reference=True
    )


def test_newton_matches_euler_bernoulli() -> None:
    p = _cantilever()
    s = p.initial()
    state = State(s.x.double(), torch.zeros_like(s.x).double())
    trace: list[float] = []
    for _ in range(40):  # load steps: the inertia term relaxes toward static equilibrium
        step = p.begin(state)
        x, _, trace = newton(p, step.start, step, tolerance=1e-9)
        state = p.end(step, x)
    tip = -float(state.x[-1, 2])
    # w L^4 / (8 EI) = 18.93 mm; the clamp is the segment between the two pinned vertices,
    # so the free length is 0.3 m less half a segment
    expected = 1.0 * (0.3 - 0.005) ** 4 / (8 * 0.05)
    assert tip == pytest.approx(expected, rel=0.01)
    assert trace[-1] < 1e-7


def test_problem_converge_uses_newton_when_asked() -> None:
    p = _cantilever()
    s = p.initial()
    state = State(s.x.double(), torch.zeros_like(s.x).double())
    step = p.begin(state)
    out = p.converge(step.start, step, max_iter=200, tolerance=1.0)
    assert out is not None and out[2][-1] <= p.newton_tolerance
    p.newton_reference = False
    assert p.converge(step.start, step, max_iter=200, tolerance=1.0) is None


def test_newton_converges_where_the_step_is_stiff() -> None:
    p = _cantilever()
    s = p.initial()
    s = State(s.x.double(), s.v.double() if s.v is not None else None)
    step = p.begin(s)
    x, used, trace = newton(p, step.start, step, tolerance=1e-9)
    assert trace[-1] <= 1e-7
    assert used < 40


def test_sparse_hessian_equals_the_dense_one() -> None:
    from frontier_nedo.rod_newton import _SparseHessian, coupling

    p = _cantilever(n=12)
    rest = p.scene.rest.double()
    clips = ClipSet(
        "c",
        torch.tensor([6]),
        torch.tensor([[5, 7]]),
        rest[6:7].clone(),
        torch.tensor([[1.0, 0.0, 0.0]], dtype=torch.float64),
    )
    p.terms = [*p.terms, Clips([clips]), Ties(torch.tensor([[3, 9]]), rest[3:4, 0] * 0 + 0.17, 1e3)]
    s = p.initial()
    state = State(s.x.double(), torch.zeros_like(s.x).double())
    step = p.begin(state)
    free = p.free
    base = step.start.clone()

    def potential(v: torch.Tensor) -> torch.Tensor:
        y = base.clone()
        y[free] = v.view(-1, 3)
        return p.energy(y, step)

    def grad_fn(v: torch.Tensor) -> torch.Tensor:
        (g,) = torch.autograd.grad(potential(v), v, create_graph=True)
        return g

    v = base[free].reshape(-1) + 1e-3 * torch.randn(int(free.sum()) * 3, dtype=torch.float64)
    dense = torch.autograd.functional.hessian(potential, v)
    pairs = coupling(p)
    assert pairs is not None
    sparse = _SparseHessian(free, pairs, 3)
    assert sparse.groups < 10
    assert isinstance(dense, torch.Tensor)
    assert torch.allclose(
        sparse(grad_fn, v), dense, rtol=1e-9, atol=1e-9 * float(dense.abs().max())
    )
