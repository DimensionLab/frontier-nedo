# SPDX-License-Identifier: Apache-2.0
"""NeDO: energy gradients, contact geometry, scenarios, solver steps and training."""

from __future__ import annotations

import math
from collections.abc import Callable

import pytest
import torch
from frontier.solvers import TrainSettings, build_problem, reference, registry, solve, train

from frontier_nedo import NeDO, Problem
from frontier_nedo.contact import (
    Obstacle,
    ObstacleContact,
    PairContact,
    box_point_pairs,
    closest_on_triangle,
    segment_segment,
)
from frontier_nedo.energy import (
    EnclosedGas,
    FabricAnisotropic,
    FrameAcceleration,
    HingeBending,
    MembraneNeoHookean,
    RodElastic,
    SolidHyperelastic,
    Springs,
    StepContext,
    stable_lame,
)
from frontier_nedo.mesh import Body, Scene
from frontier_nedo.network import LearnedOptimizer, MeshGraph, voxel_clusters
from frontier_nedo.scenarios import PROBLEMS
from frontier_nedo.shapes import (
    box_tets,
    grid_sheet,
    icosphere,
    polyline,
    resample_curve,
)

registry.register(registry.PROBLEMS, "nedo", PROBLEMS)  # also works before installation

F64 = torch.float64


def make_ctx(
    x: torch.Tensor, controls: dict[str, torch.Tensor | float] | None = None
) -> StepContext:
    return StepContext(x, torch.zeros_like(x), x.clone(), 0.01, 0.01, dict(controls or {}))


def check_gradient(
    energy: Callable[[torch.Tensor], torch.Tensor],
    x: torch.Tensor,
    *,
    directions: int = 6,
    h: float = 1e-6,
    rtol: float = 1e-5,
) -> None:
    """Autograd gradient against central differences along random directions."""
    xr = x.clone().requires_grad_(True)
    (grad,) = torch.autograd.grad(energy(xr), xr)
    assert torch.isfinite(grad).all()
    gen = torch.Generator().manual_seed(3)
    scale = float(grad.abs().max())
    assert scale > 0, "the test point has no force, so it checks nothing"
    for _ in range(directions):
        d = torch.randn(x.shape, generator=gen, dtype=x.dtype)
        d = d / d.norm()
        with torch.no_grad():
            fd = (energy(x + h * d) - energy(x - h * d)) / (2 * h)
        analytic = float((grad * d).sum())
        assert math.isclose(analytic, float(fd), rel_tol=rtol, abs_tol=rtol * scale), (
            analytic,
            float(fd),
        )


def perturbed(x: torch.Tensor, amplitude: float, seed: int = 1) -> torch.Tensor:
    gen = torch.Generator().manual_seed(seed)
    return x + amplitude * torch.randn(x.shape, generator=gen, dtype=x.dtype)


def curved_sheet() -> tuple[Scene, torch.Tensor]:
    pts, tris = grid_sheet(4, 4, 0.3, 0.3, dtype=F64)
    pts[:, 2] = 0.5 * pts[:, 0] ** 2 + 0.3 * pts[:, 1] * pts[:, 0]
    return Scene([Body("sheet", pts, triangles=tris)]), tris


def small_solid() -> Scene:
    pts, tets = box_tets(3, 3, 3, (0.2, 0.2, 0.2), dtype=F64)
    return Scene([Body("block", pts, tets=tets)])


def curved_rod() -> Scene:
    ctrl = torch.tensor(
        [[0, 0, 0], [0.2, 0.05, 0.02], [0.4, 0.0, 0.08], [0.6, -0.05, 0.0]], dtype=F64
    )
    pts = resample_curve(ctrl, 0.07)
    return Scene([Body("rod", pts, segments=polyline(pts))])


# ---------------------------------------------------------------------------------------
# energies


def test_membrane_gradient_and_rest_state():
    scene, tris = curved_sheet()
    term = MembraneNeoHookean(scene, tris, mu=20.0, lam=40.0)
    ctx = make_ctx(scene.rest)
    check_gradient(lambda x: term.energy(x, ctx), perturbed(scene.rest, 0.01))
    xr = scene.rest.clone().requires_grad_(True)
    (grad,) = torch.autograd.grad(term.energy(xr, ctx), xr)
    assert float(grad.abs().max()) < 1e-9


def test_stable_neo_hookean_is_zero_at_rest_and_matches_young():
    # uniaxial plane stress: stretch eps along x, lateral strain -nu eps along y
    et, nu, eps = 5e4, 0.25, 1e-4
    pts, tris = grid_sheet(4, 4, 0.2, 0.2, z=0.0)
    scene = Scene([Body("s", pts.double(), triangles=tris)])
    term = MembraneNeoHookean(scene, scene.triangles, *stable_lame(et, nu, membrane=True))
    ctx = make_ctx(scene.rest)
    assert abs(float(term.energy(scene.rest, ctx))) < 1e-12
    x = scene.rest * torch.tensor([1 + eps, 1 - nu * eps, 1.0], dtype=F64)
    area = float(term.area.sum())
    assert float(term.energy(x, ctx)) / area == pytest.approx(0.5 * et * eps**2, rel=1e-3)
    # solid: uniaxial stress, lateral strain -nu eps on both sides
    young = 1e5
    p3, t3 = box_tets(3, 3, 3, (0.1, 0.1, 0.1))
    solid_scene = Scene([Body("b", p3.double(), tets=t3)])
    mu, lam = stable_lame(young, nu)
    solid = SolidHyperelastic(solid_scene, solid_scene.tets, mu=mu, lam=lam)
    sctx = make_ctx(solid_scene.rest)
    assert abs(float(solid.energy(solid_scene.rest, sctx))) < 1e-12
    xs = solid_scene.rest * torch.tensor([1 + eps, 1 - nu * eps, 1 - nu * eps], dtype=F64)
    vol = float(solid.volume.sum())
    assert float(solid.energy(xs, sctx)) / vol == pytest.approx(0.5 * young * eps**2, rel=1e-3)


def test_springs_per_spring_rest_length_and_moving_anchor():
    x = torch.tensor([[1.0, 0, 0], [0, 2.0, 0]], dtype=F64)
    term = Springs(
        anchors=torch.zeros(3, dtype=F64),
        anchor_vertices=torch.tensor([0, 1]),
        stiffness=10.0,
        rest_length=torch.tensor([1.0, 2.0], dtype=F64),
        control="pivot",
    )
    assert float(term.energy(x, make_ctx(x))) == pytest.approx(0.0)
    moved = make_ctx(x, {"pivot": torch.tensor([0.5, 0.0, 0.0], dtype=F64)})
    check_gradient(lambda y: term.energy(y, moved), x + 0.01)


def test_frame_acceleration_is_a_uniform_pseudo_force():
    pts, tris = grid_sheet(3, 3, 0.1, 0.1, z=0.0)
    scene = Scene([Body("s", pts.double(), triangles=tris, density=0.2)])
    term = FrameAcceleration(scene, (1.0, 0.0, 0.0))
    ctx = make_ctx(scene.rest, {"frame_accel": 300.0})
    xr = scene.rest.clone().requires_grad_(True)
    energy = term.energy(xr, ctx)
    assert float(energy) == pytest.approx(0.0)
    (grad,) = torch.autograd.grad(energy, xr)
    expected = torch.zeros_like(grad)
    expected[:, 0] = -300.0 * scene.mass
    assert torch.allclose(grad, expected)


def test_frame_acceleration_traces_with_a_tensor_control():
    """An exported step gets the control as a tensor input: no decision on its value."""
    from torch.fx.experimental.proxy_tensor import make_fx

    pts, tris = grid_sheet(3, 3, 0.1, 0.1, z=0.0)
    scene = Scene([Body("s", pts.double(), triangles=tris, density=0.2)])
    term = FrameAcceleration(scene, (1.0, 0.0, 0.0))

    def energy(x: torch.Tensor, accel: torch.Tensor) -> torch.Tensor:
        return term.energy(x, make_ctx(scene.rest, {"frame_accel": accel}))

    graph = make_fx(energy)(scene.rest.clone(), torch.tensor(0.0, dtype=F64))
    x = scene.rest + 0.01
    for a in (0.0, 300.0):
        want = term.energy(x, make_ctx(scene.rest, {"frame_accel": a}))
        assert torch.allclose(graph(x, torch.tensor(a, dtype=F64)), want)


def test_hinge_bending_gradient_and_rest_state():
    scene, tris = curved_sheet()
    term = HingeBending(scene, tris, k_bend=1e-3)
    ctx = make_ctx(scene.rest)
    check_gradient(lambda x: term.energy(x, ctx), perturbed(scene.rest, 0.01), rtol=1e-4)
    xr = scene.rest.clone().requires_grad_(True)
    (grad,) = torch.autograd.grad(term.energy(xr, ctx), xr)
    assert float(grad.abs().max()) < 1e-9


SOLID_MODELS = [
    pytest.param({"model": "neo_hookean", "mu": 1e3, "lam": 4e3}, id="neo_hookean"),
    pytest.param({"model": "mooney_rivlin", "c10": 300.0, "c01": 100.0, "kappa": 5e3}, id="mr"),
]


@pytest.mark.parametrize("options", [p.values[0] for p in SOLID_MODELS], ids=["neo_hookean", "mr"])
def test_solid_gradient(options):
    scene = small_solid()
    term = SolidHyperelastic(scene, scene.tets, **options)
    ctx = make_ctx(scene.rest)
    check_gradient(lambda x: term.energy(x, ctx), perturbed(scene.rest, 0.01))


@pytest.mark.parametrize("options", SOLID_MODELS)
def test_solid_rest_state_is_stress_free(options):
    scene = small_solid()
    term = SolidHyperelastic(scene, scene.tets, **options)
    ctx = make_ctx(scene.rest)
    xr = scene.rest.clone().requires_grad_(True)
    (grad,) = torch.autograd.grad(term.energy(xr, ctx), xr)
    assert float(grad.abs().max()) < 1e-6


def test_rod_gradient_and_rest_state():
    scene = curved_rod()
    term = RodElastic(scene, scene.segments, k_stretch=50.0, k_bend=0.01)
    ctx = make_ctx(scene.rest)
    check_gradient(lambda x: term.energy(x, ctx), perturbed(scene.rest, 0.01), rtol=1e-4)
    xr = scene.rest.clone().requires_grad_(True)
    (grad,) = torch.autograd.grad(term.energy(xr, ctx), xr)
    assert float(grad.abs().max()) < 1e-8


def test_enclosed_gas_gradient():
    pts, tris = icosphere(1, 0.1, dtype=F64)
    term = EnclosedGas(tris, p_inflated=2e5, v_inflated=4e-3)
    ctx = make_ctx(pts, {"gas_fill": 0.7})
    check_gradient(lambda x: term.energy(x, ctx), perturbed(pts, 0.005))
    assert float(term.volume(pts)) > 0


def test_enclosed_gas_gradient_survives_float32():
    """Regression: the continuation below the volume clamp (slope ~1e15) used to enter the
    backward pass everywhere and cancel the gas force to exactly zero in float32."""
    pts, tris = icosphere(1, 0.1, dtype=F64)
    term = EnclosedGas(tris, p_inflated=2e5, v_inflated=4e-3)
    ctx = make_ctx(pts, {"gas_fill": 0.7})

    def grad(x: torch.Tensor) -> torch.Tensor:
        xr = x.detach().requires_grad_(True)
        (g,) = torch.autograd.grad(term.energy(xr, ctx), xr)
        return g.double()

    inflated = perturbed(pts, 0.005)
    g64 = grad(inflated)
    assert float(g64.norm()) > 1.0
    assert float((grad(inflated.float()) - g64).norm()) <= 1e-5 * float(g64.norm())
    # below the clamp (the surface turned inside out): the linear continuation, finite
    flat = -inflated
    below = grad(flat)
    assert float(term.volume(flat)) < 1e-9
    assert bool(torch.isfinite(below).all()) and float(below.norm()) > 0
    assert float((grad(flat.float()) - below).norm()) <= 1e-5 * float(below.norm())


def test_fabric_gradient():
    scene, tris = curved_sheet()
    membrane = MembraneNeoHookean(scene, tris, mu=20.0, lam=40.0)
    term = FabricAnisotropic(
        membrane,
        warp_angle=0.0,
        weft_angle=math.pi / 2,
        k_fibre=500.0,
        k_compress=5.0,
        k_shear=20.0,
        lock_angle=0.05,
        k_lock=2e3,
    )
    ctx = make_ctx(scene.rest)
    x = perturbed(scene.rest, 0.01)
    ea, eb, gamma = term.kinematics(x)
    assert float(gamma.abs().max()) > 0.05  # the locking branch is active somewhere
    check_gradient(lambda y: term.energy(y, ctx), x, rtol=1e-4)


# ---------------------------------------------------------------------------------------
# contact


def surface_points(directions: torch.Tensor, radius: float) -> torch.Tensor:
    return torch.nn.functional.normalize(directions, dim=-1) * radius


@pytest.mark.parametrize("kind", ["sphere", "box", "tube"])
def test_obstacle_contact_gradient(kind):
    if kind == "sphere":
        obstacle = Obstacle(
            "o", "sphere", {"center": torch.tensor([0.0, 0.0, 0.0], dtype=F64), "radius": 0.5}
        )
        dirs = torch.tensor(
            [[1, 0.2, 0.1], [-0.3, 1, 0.2], [0.1, -0.4, 1], [0.7, 0.7, 0.2]], dtype=F64
        )
        pts = surface_points(dirs, 0.52)
    elif kind == "box":
        obstacle = Obstacle(
            "o",
            "box",
            {"center": torch.zeros(3, dtype=F64), "half": torch.tensor([0.3, 0.3, 0.3], dtype=F64)},
        )
        pts = torch.tensor(
            [[0.31, 0.05, 0.02], [-0.32, 0.1, -0.05], [0.04, 0.33, 0.1], [0.0, -0.1, -0.31]],
            dtype=F64,
        )
    else:
        line = torch.stack(
            [
                torch.linspace(-1, 1, 9, dtype=F64),
                torch.zeros(9, dtype=F64),
                torch.zeros(9, dtype=F64),
            ],
            -1,
        )
        obstacle = Obstacle("o", "tube", {"centerline": line, "radius": 0.3})
        pts = torch.tensor(
            [[0.1, 0.28, 0.02], [-0.3, -0.05, 0.27], [0.4, -0.27, -0.05], [0.0, 0.02, -0.29]],
            dtype=F64,
        )
    term = ObstacleContact([obstacle], torch.arange(pts.shape[0]), radius=0.05, stiffness=1e4)
    ctx = make_ctx(pts)
    assert (term.distances(pts, ctx) < 0.05).all()  # every point is in the penalty zone
    check_gradient(lambda x: term.energy(x, ctx), perturbed(pts, 0.002))


def test_pair_contact_vertex_triangle_gradient():
    pts, tris = grid_sheet(4, 4, 0.3, 0.3, dtype=F64)
    upper = pts.clone()
    upper[:, 2] = 0.03
    scene = Scene([Body("lower", pts, triangles=tris), Body("upper", upper, triangles=tris)])
    term = PairContact(scene, radius=0.05, query_radius=0.1, stiffness=1e3)
    x = perturbed(scene.rest, 0.003)
    term.detect(x)
    assert term.vt[0].numel() > 0
    ctx = make_ctx(x)
    check_gradient(lambda y: term.energy(y, ctx), x, rtol=1e-4)


def test_pair_contact_segment_segment_gradient():
    a = torch.stack(
        [
            torch.linspace(-0.2, 0.2, 4, dtype=F64),
            torch.zeros(4, dtype=F64),
            torch.zeros(4, dtype=F64),
        ],
        -1,
    )
    b = torch.stack(
        [
            torch.zeros(4, dtype=F64),
            torch.linspace(-0.2, 0.2, 4, dtype=F64),
            torch.full((4,), 0.02, dtype=F64),
        ],
        -1,
    )
    scene = Scene([Body("a", a, segments=polyline(a)), Body("b", b, segments=polyline(b))])
    term = PairContact(scene, radius=0.05, query_radius=0.1, stiffness=1e3)
    x = perturbed(scene.rest, 0.002)
    term.detect(x)
    assert term.ss[0].numel() > 0
    ctx = make_ctx(x)
    check_gradient(lambda y: term.energy(y, ctx), x, rtol=1e-4)


def test_closest_on_triangle_matches_brute_force():
    gen = torch.Generator().manual_seed(5)
    tri = torch.randn(3, 3, generator=gen, dtype=F64) * 0.5
    a, b, c = tri
    points = torch.randn(60, 3, generator=gen, dtype=F64)
    exact = closest_on_triangle(points, a.expand(60, 3), b.expand(60, 3), c.expand(60, 3))
    n = 240
    u, v = torch.meshgrid(
        torch.linspace(0, 1, n + 1, dtype=F64),
        torch.linspace(0, 1, n + 1, dtype=F64),
        indexing="ij",
    )
    keep = (u + v) <= 1 + 1e-12
    u, v = u[keep], v[keep]
    grid = a + u[:, None] * (b - a) + v[:, None] * (c - a)
    brute = torch.cdist(points, grid).min(1).values
    got = (points - exact).norm(dim=-1)
    assert (got <= brute + 1e-9).all()
    assert float((brute - got).max()) < 5e-3
    # the returned point lies on the triangle: its barycentric coordinates are valid
    m = torch.stack((b - a, c - a), -1)
    coords = torch.linalg.lstsq(m.expand(60, 3, 2), (exact - a)[..., None]).solution[..., 0]
    assert (coords >= -1e-9).all() and (coords.sum(-1) <= 1 + 1e-9).all()


def test_segment_segment_matches_brute_force():
    gen = torch.Generator().manual_seed(6)
    n = 40
    p1, q1, p2, q2 = (torch.randn(n, 3, generator=gen, dtype=F64) for _ in range(4))
    ca, cb = segment_segment(p1, q1, p2, q2)
    got = (ca - cb).norm(dim=-1)
    s = torch.linspace(0, 1, 201, dtype=F64)
    pa = p1[:, None, :] + s[None, :, None] * (q1 - p1)[:, None, :]
    pb = p2[:, None, :] + s[None, :, None] * (q2 - p2)[:, None, :]
    brute = (pa[:, :, None, :] - pb[:, None, :, :]).norm(dim=-1).flatten(1).min(1).values
    assert (got <= brute + 1e-9).all()
    assert float((brute - got).max()) < 1e-2
    on_a = ((ca - p1) * (q1 - p1)).sum(-1) / (q1 - p1).square().sum(-1)
    assert (on_a >= -1e-9).all() and (on_a <= 1 + 1e-9).all()


def test_box_point_pairs_equals_brute_force():
    gen = torch.Generator().manual_seed(7)
    points = torch.rand(300, 3, generator=gen, dtype=F64)
    centres = torch.rand(40, 3, generator=gen, dtype=F64)
    half = torch.rand(40, 3, generator=gen, dtype=F64) * 0.12 + 0.01
    lo, hi = centres - half, centres + half
    lo[0], hi[0] = (
        torch.full((3,), -0.5, dtype=F64),
        torch.full((3,), 1.5, dtype=F64),
    )  # spans many cells
    pi, bi = box_point_pairs(points, lo, hi, size=0.1)
    got = set(zip(pi.tolist(), bi.tolist(), strict=True))
    assert len(got) == pi.numel()  # no duplicates
    inside = ((points[:, None, :] >= lo[None]) & (points[:, None, :] <= hi[None])).all(-1)
    want = {(int(i), int(j)) for i, j in inside.nonzero().tolist()}
    assert got == want
    assert len(want) > 300  # the broad box alone contains every point


# ---------------------------------------------------------------------------------------
# scenarios, solver, network


def test_network_default_parameter_count():
    assert sum(p.numel() for p in LearnedOptimizer().parameters()) == 113380


@pytest.mark.parametrize(
    ("name", "params"),
    [
        ("sheet_drape", {"resolution": 6}),
        ("beam_sag", {"resolution": 6}),
        ("cable_hang", {"spacing": 0.05}),
    ],
)
def test_scenarios_build(name, params):
    problem = build_problem(f"nedo/{name}", params)
    assert isinstance(problem, Problem)
    assert problem.name == name
    assert problem.meta["scenario"] == name
    assert problem.scene.vertex_count > 0
    state = problem.initial()
    step = problem.begin(state)
    grad = problem.gradient(step.start, step)
    assert torch.isfinite(grad).all() and torch.isfinite(problem.energy(step.start, step))
    assert {"nedo/sheet_drape", "nedo/beam_sag", "nedo/cable_hang"} <= set(registry.problems())
    geometry = problem.geometry()
    assert geometry is not None
    assert geometry.cells.shape[0] == geometry.cell_types.shape[0] > 0
    with pytest.raises(KeyError):
        build_problem("nedo/no_such_scenario")


def test_parameter_counts():
    # the network of the shipped models (one block, no pooling) and the default since
    assert NeDO(depth=1, pool=False).parameter_count() == 113380
    assert NeDO().parameter_count() == 234532


def test_untrained_step_is_finite():
    problem = build_problem("nedo/beam_sag", {"resolution": 6})
    torch.manual_seed(0)
    state, report = solve(NeDO().eval(), problem, problem.initial(), iterations=3)
    assert state.v is not None
    assert torch.isfinite(state.x).all() and torch.isfinite(state.v).all()
    assert state.index == 1 and state.memory is not None
    assert math.isfinite(report.residual) and math.isfinite(report.potential)
    assert len(report.residuals) == 4


def test_a_long_drift_of_the_step_length_stays_finite():
    # a body with no free vertex: its update is zero, nothing cuts its step, and its log
    # step length rises every iteration; at float32's exp limit (88.7) the update was
    # inf * 0 = NaN, after about 2000 iterations (airbag dummy, substep 130)
    from frontier_nedo.network import MAX_LOG_SCALE, History, LearnedOptimizer, MeshGraph

    torch.manual_seed(0)
    net = LearnedOptimizer().eval()
    n = 4
    body = torch.tensor([0, 0, 1, 1])
    free = torch.tensor([True, True, False, False])
    graph = MeshGraph(torch.tensor([[0, 1, 2, 3], [1, 0, 3, 2]]), n)
    history = net.initial_history(n, 2, torch.zeros(n, 3))
    history = History(history.gradients, history.updates, torch.tensor([-10.0, 100.0]))
    with torch.no_grad():
        update, log_scale = net(torch.randn(n, 3), history, free, body, 2, graph)
    assert torch.isfinite(update).all() and torch.isfinite(log_scale).all()
    assert float(log_scale[1]) <= MAX_LOG_SCALE
    assert torch.equal(update[2:], torch.zeros(2, 3))


def test_reference_step_converges():
    problem = build_problem("nedo/beam_sag", {"resolution": 6})
    state, report = reference(problem, problem.initial())
    assert report.residual0 > 0
    assert report.residual < report.residual0 / 100
    assert state.x.dtype == torch.float64


def test_old_checkpoints_load():
    """State dicts saved from the bare network (before the solver wrapper) still load."""
    bare = LearnedOptimizer().state_dict()
    solver = NeDO()
    solver.load_state_dict(bare)
    assert torch.equal(solver.state_dict()["net.encoder.0.weight"], bare["encoder.0.weight"])


def test_short_training_reduces_the_residual():
    torch.manual_seed(0)
    solver = NeDO(width=32, depth=1, pool=False)
    problem = build_problem("nedo/beam_sag", {"resolution": 6})

    def ratio() -> float:
        _, r = solve(solver, problem, problem.initial(), iterations=5)
        return r.ratio

    before = ratio()
    settings = TrainSettings(
        steps=80,
        batch_size=2,
        pool_size=3,
        lr=3e-3,
        warmup_steps=5,
        optimizer="adamw",
        iteration_budgets=[5],
        horizons=[1, 2],
        log_every=1000,
    )
    train(solver, lambda g: build_problem("nedo/beam_sag", {"resolution": 6}, g), settings)
    assert ratio() < before


def test_describe_names_inputs_stages_and_outputs():
    d = NeDO(history=2).describe()
    assert [r["name"] for r in d["inputs"]][:2] == ["gradient", "gradient t-1"]
    assert d["input_width"] == 15 and len(d["inputs"]) == 5
    modules = dict(NeDO().named_modules())
    assert all(path in modules for path in [*d["stages"], *d["order"], *d["parallel"]])


# ---------------------------------------------------------------------------------------
# coarse pooling


def test_pooled_network_parameter_count():
    """At width 89 the pooled network is within 0.3 % of the default parameter count."""
    assert NeDO(width=89, depth=1, pool=True).parameter_count() == 113657
    assert NeDO(depth=1, pool=True).config() == {
        "width": 96, "depth": 1, "history": 1, "initial_scale": 1e-4, "pool": True, "cells": 6,
    }  # fmt: skip


def test_new_networks_pool_with_two_blocks_and_old_specs_rebuild_as_trained():
    net = NeDO()
    assert net.config()["depth"] == 2 and net.config()["pool"] is True
    # the spec every card had before the defaults changed: initial_scale named, pool not
    old = {"width": 96, "depth": 1, "history": 1, "initial_scale": 1e-4}
    legacy = NeDO(**old)
    assert legacy.config()["pool"] is False and legacy.parameter_count() < net.parameter_count()
    # a checkpoint of another architecture loads into a default instance
    fresh = NeDO()
    fresh.load_state_dict(legacy.state_dict())
    assert fresh.config() == legacy.config()
    for a, b in zip(fresh.parameters(), legacy.parameters(), strict=True):
        assert torch.equal(a, b)


def test_voxel_clusters_split_each_body():
    x = torch.tensor([[0.0, 0, 0], [0.9, 0, 0], [1.0, 1, 1], [5.0, 5, 5], [6.0, 6, 6]])
    body = torch.tensor([0, 0, 0, 1, 1])
    cluster, clusters = voxel_clusters(x, body, 2, cells=2)
    assert clusters == 5  # three voxels in body 0, two in body 1
    assert cluster[0] != cluster[1] and cluster[1] != cluster[2]
    assert (
        cluster[3] != cluster[4] and len(set(cluster[:3].tolist()) & set(cluster[3:].tolist())) == 0
    )
    one, count = voxel_clusters(x, body, 2, cells=1)
    assert count == 2 and torch.equal(one, body)


def test_pooled_step_is_finite_and_needs_levels():
    problem = build_problem("nedo/beam_sag", {"resolution": 6})
    torch.manual_seed(0)
    solver = NeDO(width=32, pool=True).eval()
    state, report = solve(solver, problem, problem.initial(), iterations=3)
    assert torch.isfinite(state.x).all() and math.isfinite(report.residual)
    graph = solver._graph(problem)
    assert graph.levels is not None and 1 < graph.levels.clusters <= 6**3
    s = problem.structure()
    with pytest.raises(RuntimeError, match="levels"):
        solver.net.blocks[0](torch.zeros(s.count, 32), MeshGraph(s.edges, s.count))
    d = solver.describe()
    assert "voxel" in d["message_passing"] and "cluster" in d["stages"]["net.blocks"]


def test_pooled_short_training_reduces_the_residual():
    torch.manual_seed(0)
    solver = NeDO(width=32, depth=1, pool=True)
    problem = build_problem("nedo/beam_sag", {"resolution": 6})

    def ratio() -> float:
        _, r = solve(solver, problem, problem.initial(), iterations=5)
        return r.ratio

    before = ratio()
    settings = TrainSettings(
        steps=80,
        batch_size=2,
        pool_size=3,
        lr=3e-3,
        warmup_steps=5,
        optimizer="adamw",
        iteration_budgets=[5],
        horizons=[1, 2],
        log_every=1000,
    )
    train(solver, lambda g: build_problem("nedo/beam_sag", {"resolution": 6}, g), settings)
    assert ratio() < before


def test_fibre_energy_is_smooth_through_the_slack_band():
    from frontier_nedo.energy import fibre_energy

    kt, kc, w = 5e4, 5.0, 0.01
    e = torch.linspace(-0.05, 0.05, 2001, dtype=torch.float64, requires_grad=True)
    energy = fibre_energy(e, kt, kc, w)
    (grad,) = torch.autograd.grad(energy.sum(), e, create_graph=True)
    (curv,) = torch.autograd.grad(grad.sum(), e)
    energy, grad, curv, e = energy.detach(), grad.detach(), curv.detach(), e.detach()
    # compression: exactly the slack law; beyond the band: the full fibre stiffness
    slack = e <= 0
    assert torch.allclose(energy[slack], 0.5 * kc * e[slack].square())
    assert float(curv[-1]) == pytest.approx(kt)
    # continuity: no jumps in energy, force or stiffness between neighbouring strains
    step = float(e[1] - e[0])
    assert float(energy.diff().abs().max()) <= kt * 0.05 * step * 1.01
    assert float(grad.diff().abs().max()) <= kt * step * 1.01
    assert float(curv.diff().abs().max()) <= (kt - kc) * step / w * 1.01
    # band 0 keeps the old law
    plain = fibre_energy(e, kt, kc, 0.0)
    assert torch.equal(plain, torch.where(e > 0, kt, kc) * 0.5 * e.square())
