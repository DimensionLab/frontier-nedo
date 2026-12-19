# SPDX-License-Identifier: Apache-2.0
"""The displacement form: same float64 solutions, float32 gradients at the storage limit.

Three small problems placed about 1.8 m from the origin (where float32 positions carry 1e-7 m
of rounding) use every term of frontier_nedo between them: a stiff glass-like shell under
wind on a sphere, a solid (both material models) with an enclosed gas, and two rods with
clips, ties, springs, a stitch and contact. Each is converged in float64; at the solution
every term's float32 gradient must stay within twice its float32 storage limit (the error
from rounding only the inputs to float32), plus 1e-6 of the step's start residual.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from typing import Any

import pytest
import torch

from frontier_nedo import Problem
from frontier_nedo.constraints import (
    GraspSprings,
    LumenContact,
    SlidingStitch,
    SurfaceSampleContact,
)
from frontier_nedo.contact import Obstacle, ObstacleContact, PairContact
from frontier_nedo.energy import (
    EnclosedGas,
    FabricAnisotropic,
    FrameAcceleration,
    HingeBending,
    MembraneNeoHookean,
    PointLoads,
    RodElastic,
    SolidHyperelastic,
    Springs,
    StepContext,
    Term,
    stable_lame,
)
from frontier_nedo.mesh import Body, Scene, boundary_faces, rod_bends
from frontier_nedo.precision import converged, floor, term_errors
from frontier_nedo.pressure import FlatPlatePressure, SurfacePressureLoad
from frontier_nedo.rods import Clips, ClipSet, RodNetwork, Ties
from frontier_nedo.shapes import box_tets, grid_sheet, polyline

ORIGIN = torch.tensor([1.3, -0.7, 0.9])


def shell(friction: float = 0.3) -> Problem:
    pts, tris = grid_sheet(9, 9, 0.8, 0.8)
    pts = pts + ORIGIN
    pinned = (pts[:, 0] - ORIGIN[0]).abs() > 0.4 - 1e-6
    scene = Scene([Body("plate", pts, triangles=tris, pinned=pinned, density=12.0)])
    mu, lam = stable_lame(4.5e8, 0.23, membrane=True)
    membrane = MembraneNeoHookean(scene, scene.triangles, mu, lam)
    centre = int(((pts - ORIGIN).norm(dim=-1)).argmin())
    sphere = Obstacle(
        "dome",
        "sphere",
        {"center": (ORIGIN + torch.tensor([0.0, 0.0, -0.1017])).double(), "radius": 0.1},
    )
    corner = torch.tensor(
        [int(((pts - ORIGIN - torch.tensor([0.3, 0.3, 0.0])).norm(dim=-1)).argmin())]
    )
    terms = [
        membrane,
        HingeBending(scene, scene.triangles, 1600.0),
        FabricAnisotropic(membrane, 0.0, math.pi / 2, 1e6, 1e3, 1e3, 0.3, 1e4),
        SurfacePressureLoad(
            scene, scene.triangles, FlatPlatePressure((0.3, 0.0, -1.0), speed=40.0)
        ),
        PointLoads(torch.tensor([centre]), torch.tensor([[0.0, 0.0, -50.0]])),
        FrameAcceleration(scene, (1.0, 0.0, 0.0)),
        Springs(anchors=pts[corner] - 0.002, anchor_vertices=corner, stiffness=5e4),
        ObstacleContact(
            [sphere], torch.arange(pts.shape[0]), radius=0.002, stiffness=1e9, friction=friction
        ),
        SurfaceSampleContact([sphere], scene.triangles, radius=0.002, stiffness=1e8),
        GraspSprings("jaw", corner, 1e3),
    ]
    return Problem(
        "shell",
        scene,
        terms,
        dt=1.0,
        steps=2,
        gravity=(0.0, 0.0, 0.0),  # a quasi-static step of 1 s would move it 9.81 m
        controls=lambda t: {"frame_accel": 2.0, "grasp/jaw": 1.0},
        quasi_static=True,
        meta={"reference": "newton"},
    )


def solid(model: str, friction: float = 0.0, gas: bool = True) -> Problem:
    pts, tets = box_tets(4, 4, 4, (0.3, 0.3, 0.3), origin=tuple(ORIGIN.tolist()))
    pinned = pts[:, 2] < ORIGIN[2] + 1e-6
    scene = Scene([Body("block", pts, tets=tets, pinned=pinned, density=2000.0)])
    faces = boundary_faces(scene.tets)
    cavity = EnclosedGas(faces, 1.2e5, 1.0)
    if float(cavity.volume(scene.rest.double())) < 0:
        cavity = EnclosedGas(faces.flip(1), 1.2e5, 1.0)
    cavity.k_full = 1.05e5 * float(cavity.volume(scene.rest.double())) ** cavity.gamma
    top = torch.nonzero(pts[:, 2] > ORIGIN[2] + 0.3 - 1e-6).flatten()
    if model == "neo_hookean":
        mu, lam = stable_lame(5e7, 0.3)
        body = SolidHyperelastic(scene, scene.tets, mu=mu, lam=lam)
    else:
        body = SolidHyperelastic(
            scene, scene.tets, model="mooney_rivlin", c10=8e6, c01=2e6, kappa=2e8
        )
    loads = PointLoads(top, torch.tensor([[2e3, 0.0, -4e3]]).expand(top.numel(), 3))
    return Problem(
        f"solid_{model}",
        scene,
        [body, cavity, loads] if gas else [body, loads],
        dt=1.0,
        steps=1,
        gravity=(0.0, 0.0, 0.0),
        quasi_static=True,
        meta={"reference": "newton"},
    )


def rods(friction: float = 0.2) -> Problem:
    n = 13
    s = torch.linspace(0.0, 0.6, n)
    a = torch.stack((s, torch.zeros(n), torch.zeros(n)), -1) + ORIGIN
    b = a + torch.tensor([0.0, 0.02, 0.0])
    ends = torch.zeros(n, dtype=torch.bool)
    ends[[0, -1]] = True
    scene = Scene(
        [
            Body("a", a, segments=polyline(a), pinned=ends, density=0.5),
            Body("b", b, segments=polyline(b), pinned=ends.clone(), density=0.5),
        ]
    )
    sa, sb = scene.segments[: n - 1], scene.segments[n - 1 :]
    bends = rod_bends(sa)
    network = RodNetwork(
        scene, sa, bends, torch.full((n - 1,), 1e6), torch.full((bends.shape[0],), 0.5)
    )
    clip = ClipSet(
        "clip",
        torch.tensor([4]),
        torch.tensor([[3, 5]]),
        a[[4]].clone(),
        torch.tensor([[1.0, 0.0, 0.0]]),
    )
    capsule = Obstacle(
        "bar",
        "capsule",
        {
            "a": (ORIGIN + torch.tensor([0.3, -0.05, -0.0062])).double(),
            "b": (ORIGIN + torch.tensor([0.3, 0.005, -0.0062])).double(),
            "radius": 0.002,
        },
    )
    lumen = Obstacle("duct", "tube", {"centerline": b[[0, -1]].double(), "radius": 0.004})
    tip = torch.tensor([[8, n + 8]])
    return Problem(
        "rods",
        scene,
        [
            network,
            RodElastic(scene, sb, 1e6, 0.5),
            Clips([clip]),
            Ties(torch.tensor([[6, n + 6]]), torch.tensor([0.02]), 1e4),
            Springs(pairs=tip, stiffness=1e3, rest_length=0.025),
            ObstacleContact(
                [capsule], torch.arange(n), radius=0.001, stiffness=1e9, friction=friction
            ),
            LumenContact([lumen], torch.arange(n, 2 * n), radius=0.001, stiffness=1e9),
            PairContact(scene, radius=0.025, query_radius=0.05, stiffness=1e7, friction=friction),
            PointLoads(torch.arange(2 * n), torch.tensor([[0.0, 0.0, -0.4]]).expand(2 * n, 3)),
        ],
        dt=1.0,
        steps=1,
        gravity=(0.0, 0.0, 0.0),
        quasi_static=True,
        meta={"reference": "newton"},
    )


def stitch(friction: float = 0.0) -> Problem:
    n = 13
    s = torch.linspace(0.0, 0.6, n)
    a = torch.stack((s, torch.zeros(n), torch.zeros(n)), -1) + ORIGIN
    ends = torch.zeros(n, dtype=torch.bool)
    ends[[0, -1]] = True
    guide = (ORIGIN + torch.tensor([0.27, 0.004, 0.003]))[None]
    scene = Scene(
        [
            Body("thread", a, segments=polyline(a), pinned=ends, density=0.5),
            Body("guide", guide, pinned=torch.ones(1, dtype=torch.bool)),
        ]
    )
    sa = scene.segments
    return Problem(
        "stitch",
        scene,
        [
            RodElastic(scene, sa, 1e6, 0.5),
            SlidingStitch(torch.tensor([n]), sa, 1e4),
            PointLoads(torch.arange(n), torch.tensor([[0.0, 0.0, -0.2]]).expand(n, 3)),
        ],
        dt=1.0,
        steps=1,
        gravity=(0.0, 0.0, 0.0),
        quasi_static=True,
        meta={"reference": "newton"},
    )


CASES: dict[str, Callable[..., Problem]] = {
    "stitch": stitch,
    "shell": shell,
    "solid_neo_hookean": lambda **k: solid("neo_hookean", **k),
    "solid_mooney_rivlin": lambda **k: solid("mooney_rivlin", **k),
    "rods": rods,
}


@pytest.fixture(scope="module", params=sorted(CASES))
def pair(request: pytest.FixtureRequest):
    torch.set_num_threads(2)
    build = CASES[request.param]
    absolute = build()
    shifted = build().use_displacement()
    return request.param, absolute, shifted, converged(absolute), converged(shifted)


@pytest.mark.parametrize("name", sorted(CASES))
def test_float64_solutions_are_the_same_in_both_forms(name: str) -> None:
    # without friction: lagged friction data depend on the iterates a solve visits
    kw: dict[str, Any] = {"friction": 0.0}
    absolute, shifted = CASES[name](**kw), CASES[name](**kw).use_displacement()
    ca, cd = converged(absolute), converged(shifted)
    xa, xd = ca.x, shifted.positions(cd.x)
    moved = float((xa - absolute.scene.rest.double()).norm(dim=-1).max())
    assert moved > 1e-4  # the load did something
    assert cd.r0 == pytest.approx(ca.r0, rel=1e-9)
    # both converged; the absolute form's float64 floor can sit above 1e-10 r0 (stiff plate)
    floor_a = float(absolute.gradient(xa, ca.step).norm())
    assert floor_a <= 1e-8 * ca.r0
    assert float(shifted.gradient(cd.x, cd.step).norm()) <= 1e-8 * cd.r0
    # each form's solution solves the other form's step as well as the other's own does
    ga = float(absolute.gradient(xd, ca.step).norm())
    assert ga <= 2.0 * max(floor_a, 1e-10 * ca.r0)
    assert float((xa - xd).norm(dim=-1).max()) <= 1e-9 * moved


def test_every_term_is_within_twice_its_float32_storage_limit(pair) -> None:
    name, _, shifted, _, cd = pair
    rows = term_errors(shifted, cd)
    assert {r["kind"] for r in rows} >= {"Inertia"}
    for r in rows:
        allowed = 2.0 * r["storage"] + 1e-6 * r["r0"]
        assert r["error"] <= allowed, (name, r)


def test_the_float32_floor_drops(pair) -> None:
    name, absolute, shifted, ca, cd = pair
    fa, fd = floor(absolute, ca), floor(shifted, cd)
    assert fd < fa, (name, fa, fd)
    if name == "shell":  # the stiff plate: at least two orders of magnitude
        assert fd < fa / 100.0, (fa, fd)


def test_fields_and_signals_read_positions(pair) -> None:
    _, absolute, shifted, ca, cd = pair
    fa = absolute.fields(ca.x, ca.step)
    fd = shifted.fields(cd.x, cd.step)
    assert fa.keys() == fd.keys()
    for k in fa:
        assert torch.allclose(fa[k], fd[k], rtol=1e-6, atol=1e-6), k
    sa, sd = absolute.signals(ca.x, ca.step), shifted.signals(cd.x, cd.step)
    # relative to the largest signal: a reaction component near zero is a difference of
    # large forces
    scale = max(1.0, *(abs(v) for v in sa.values()))
    for k in sa:
        assert sd[k] == pytest.approx(sa[k], rel=1e-6, abs=1e-6 * scale), k


def test_scenarios_take_the_displacement_parameter() -> None:
    from frontier_nedo.scenarios import PROBLEMS

    name = sorted(PROBLEMS)[0]
    p = PROBLEMS[name]({"displacement": True}, torch.Generator().manual_seed(0))
    assert p.displacement
    s = p.initial()
    assert torch.allclose(
        p.positions(s.x), p.scene.rest if p.initial_positions is None else p.initial_positions
    )


def test_gas_force_survives_float32() -> None:
    """The gas force in float32, 1.8 m from the origin: within 1e-5 of float64 in the
    displacement form (the absolute form rounds the volume's 1 m coordinates)."""
    absolute, shifted = solid("neo_hookean"), solid("neo_hookean").use_displacement()
    gas_a, gas_d = absolute.terms[1], shifted.terms[1]
    u = 1e-3 * torch.sin(7.0 * absolute.scene.rest.double())
    x = absolute.scene.rest.double() + u
    ctx_a = StepContext(x, x, x, 1.0, 1.0)
    ctx_d = StepContext(u, u, u, 1.0, 1.0, origin=shifted.origin)

    def grad(term: Term, z: torch.Tensor, ctx: StepContext) -> torch.Tensor:
        zr = z.detach().requires_grad_(True)
        (g,) = torch.autograd.grad(term.energy(zr, ctx), zr)
        return g.double()

    reference = grad(gas_d, u, ctx_d)
    assert float(reference.norm()) > 10.0
    assert float(grad(gas_a, x.float(), ctx_a).norm()) > 0.0  # fixed in both forms
    ctx32 = StepContext(u.float(), u.float(), u.float(), 1.0, 1.0, origin=shifted.origin)
    error = float((grad(gas_d, u.float(), ctx32) - reference).norm())
    assert error <= 1e-5 * float(reference.norm())


@pytest.mark.parametrize("kind", ["plane", "sphere", "capsule", "tube", "box", "moving"])
def test_relative_distances_match_absolute(kind: str) -> None:
    from frontier_nedo.motion import MovingObstacle, hinge

    params: dict[str, dict[str, torch.Tensor | float]] = {
        "plane": {"point": ORIGIN.double(), "normal": torch.tensor([0.2, 0.1, 1.0]).double()},
        "sphere": {"center": ORIGIN.double(), "radius": 0.05},
        "capsule": {"a": ORIGIN.double(), "b": (ORIGIN + 0.1).double(), "radius": 0.01},
        "tube": {
            "centerline": torch.stack((ORIGIN, ORIGIN + 0.1, ORIGIN + 0.3)).double(),
            "radius": 0.04,
        },
        "box": {"center": ORIGIN.double(), "half": torch.tensor([0.05, 0.03, 0.02]).double()},
    }
    if kind == "moving":
        door = hinge((0.0, 0.0, 1.0), tuple(ORIGIN.tolist()), lambda t: 0.3 * t)
        obstacle: Obstacle = MovingObstacle("door", "sphere", params["sphere"], door)
    else:
        obstacle = Obstacle(kind, kind, params[kind])
    gen = torch.Generator().manual_seed(1)
    base = ORIGIN.double() + 0.1 * torch.randn(64, 3, generator=gen, dtype=torch.float64)
    u = 1e-3 * torch.randn(64, 3, generator=gen, dtype=torch.float64)
    ctx = StepContext(u, u, u, 0.5, 0.5)
    expected = obstacle.sdf(base + u, ctx)
    got = obstacle.sdf(u, ctx, base=base)
    assert torch.allclose(got, expected, rtol=0.0, atol=1e-12)


class PositionContact(ObstacleContact):
    """An extension-style contact: reads ``x`` as positions in every method."""

    def distances(self, x, ctx, previous=False):
        p = x[self.vertices]
        return torch.stack([o.sdf(p, ctx, previous) for o in self.obstacles]).min(0).values

    def lag(self, x, ctx):
        assert float(x[self.vertices].abs().max()) > 0.5  # positions, not displacements
        super().lag(x, ctx)

    def bound(self, x, ctx):
        assert float(x[self.vertices].abs().max()) > 0.5
        return super().bound(x, ctx)


def test_a_contact_that_reads_positions_solves_the_same_in_both_forms() -> None:
    def build() -> Problem:
        p = rods(friction=0.0)
        old = next(t for t in p.terms if type(t) is ObstacleContact)
        new = PositionContact(old.obstacles, old.vertices, radius=old.r, stiffness=old.k)
        p.terms = [new if t is old else t for t in p.terms]
        p.__post_init__()
        return p

    absolute, shifted = build(), build().use_displacement()
    ca, cd = converged(absolute), converged(shifted)
    moved = float((ca.x - absolute.scene.rest.double()).norm(dim=-1).max())
    assert float((ca.x - shifted.positions(cd.x)).norm(dim=-1).max()) <= 1e-9 * moved


def test_a_subclass_that_reads_positions_gets_positions() -> None:
    from frontier_nedo.energy import reads_displacements

    class Shifted(ObstacleContact):  # overrides how points are read, declares nothing
        def distances(self, x, ctx, previous=False):
            return super().distances(x, ctx, previous)

    sphere = Obstacle("s", "sphere", {"center": ORIGIN.double(), "radius": 0.1})
    assert reads_displacements(
        ObstacleContact([sphere], torch.arange(2), radius=1e-3, stiffness=1.0)
    )
    assert not reads_displacements(Shifted([sphere], torch.arange(2), radius=1e-3, stiffness=1.0))


@pytest.mark.parametrize("model", ["neo_hookean", "mooney_rivlin"])
def test_displacement_solid_gradient_traces_to_aten(model: str) -> None:
    """frontier-deploy traces a step's gradients to ATen operations with ``make_fx`` and then
    exports them with ``torch.export``, which refuses the in-place copy that the backward of
    ``diagonal`` leaves. The displacement form's ``tr A`` must not use ``diagonal``."""
    from torch._decomp import core_aten_decompositions
    from torch.fx.experimental.proxy_tensor import make_fx

    problem = solid(model, gas=False).use_displacement()
    body = problem.terms[0]
    u = 1e-3 * torch.sin(7.0 * problem.scene.rest.double()).float()
    ctx = StepContext(u, u, u, 1.0, 1.0, origin=problem.origin)

    def gradient(z: torch.Tensor) -> torch.Tensor:
        with torch.enable_grad():
            zr = z.detach().requires_grad_(True)
            (g,) = torch.autograd.grad(body.energy(zr, ctx), zr)
        return g

    eager = gradient(u)  # fills the rest cache outside the trace
    table: Any = core_aten_decompositions()
    with torch.no_grad():
        traced = make_fx(gradient, decomposition_table=table)(u)
    ops = {str(n.target) for n in traced.graph.nodes if n.op == "call_function"}
    assert not any("copy_" in op or "diagonal" in op for op in ops), ops
    assert torch.allclose(traced(u), eager, rtol=1e-5, atol=1e-5 * float(eager.abs().max()))
