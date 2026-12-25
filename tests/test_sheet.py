# SPDX-License-Identifier: Apache-2.0
"""The learned sheet solver: its fixed layers, the network's compliance and the loop."""

from __future__ import annotations

import dataclasses

import pytest
import torch
from frontier.solvers import Trainer, TrainSettings, build_solver, registry, solve

from frontier_nedo import Body, Problem, Scene
from frontier_nedo.energy import HingeBending, MembraneNeoHookean, PointLoads, Springs
from frontier_nedo.shapes import grid_sheet
from frontier_nedo.sheet import (
    SHAPES,
    ConstantSheetSolver,
    OutsideTraining,
    SheetLayers,
    SheetLevel,
    SheetSolver,
    SmallDenseSheetSolver,
    layers_of,
    next_move,
)

NC, NS, CHORD, SPAN = 9, 13, 2.0, 3.0


def table(load: float = 150.0, bending: float = 1600.0, **params: bool) -> Problem:
    """A glass table free to turn about its mid-chord line, pushed down at its leading edge."""
    pts, tris = grid_sheet(NC, NS, CHORD, SPAN)
    grid = torch.arange(NC * NS).reshape(NC, NS)
    pinned = torch.zeros(NC * NS, dtype=torch.bool)
    pinned[grid[NC // 2]] = True
    scene = Scene([Body("table", pts, triangles=tris, pinned=pinned, density=12.0)])
    et, nu, drive = 4.5e8, 0.23, 3.0e4
    mu, lam = et / (2 * (1 + nu)), et * nu / (1 - nu * nu)
    edges = torch.cat((grid[0], grid[-1]))
    forces = torch.zeros(NS, 3)
    forces[:, 2] = -load / NS
    problem = Problem(
        "table",
        scene,
        [
            MembraneNeoHookean(scene, scene.triangles, mu, lam + mu),
            HingeBending(scene, scene.triangles, bending),
            Springs(
                anchors=pts[edges].clone(),
                anchor_vertices=edges,
                stiffness=2.0 * drive / (NS * CHORD**2),
            ),
            PointLoads(grid[0], forces),
        ],
        dt=1.0,
        steps=2,
        gravity=(0.0, 0.0, 0.0),
        pinned_targets=lambda t: pts[pinned],
        quasi_static=True,
        meta={"reference": "newton"},
        double=True,
        sheet=SheetLevel(grid, CHORD, SPAN, bending, et, drive),
    )
    return problem.use_displacement()


def layers(**changes: float) -> SheetLayers:
    p = table()
    assert p.sheet is not None
    s = p.scene
    return SheetLayers(s.rest, s.triangles, s.pinned, dataclasses.replace(p.sheet, **changes))


def largest_strain(at: SheetLayers, u: torch.Tensor) -> float:
    f = at.f0 + torch.einsum("fak,fai->fki", u[at.triangles], at.grad)
    c = f.transpose(1, 2) @ f - torch.eye(2, dtype=u.dtype)
    return 0.5 * float(c.abs().max())


def test_shapes_come_from_the_geometry_only() -> None:
    a, b = layers(), layers(bending=300.0, tensile=1e7, drive=1e6)
    assert a.shapes.shape == (NC * NS, SHAPES)
    torch.testing.assert_close(a.shapes, b.shapes)
    torch.testing.assert_close(a.smooth, b.smooth)
    held = table().scene.pinned
    assert float(a.shapes[held].abs().max()) == 0.0
    gram = a.shapes.T @ a.shapes / a.free.shape[0]
    torch.testing.assert_close(gram, torch.eye(SHAPES, dtype=gram.dtype), atol=1e-9, rtol=0)


def test_plate_layer_is_the_bending_energy_of_the_problem() -> None:
    p, at = table(), layers()
    w = 1e-6 * at.shapes[:, 3]
    step = p.begin(p.initial())
    bending = next(t for t in p.terms if isinstance(t, HingeBending))
    energy = float(bending.energy(w[:, None] * at.normal, p.context(step)))
    expected = 0.5e-12 * 1600.0 * float(at.plate[3, 3])
    assert energy == pytest.approx(expected, rel=0.03)


def test_turn_does_not_stretch_the_sheet() -> None:
    at = layers()
    c = torch.zeros(SHAPES, dtype=torch.float64)
    c[0] = 0.05  # the free turn: about 5 degrees
    u = torch.zeros(NC * NS, 3, dtype=torch.float64)
    straight = (at.shapes @ c)[:, None] * at.normal
    turned = at.turn(u, c)
    assert float(turned.norm(dim=1).max()) == pytest.approx(
        float(straight.norm(dim=1).max()), rel=0.02
    )
    assert largest_strain(at, straight) > 1e-3
    assert largest_strain(at, turned) < 1e-9


def test_pull_is_the_derivative_of_the_energy_along_the_shapes() -> None:
    p = table()
    at, step = layers_of(p), p.begin(p.initial())
    u = at.turn(step.start, 1e-3 * torch.ones(SHAPES, dtype=torch.float64))
    f = at.pull(u, p.gradient(u, step))
    for k in (0, 4):
        c = torch.zeros(SHAPES, dtype=torch.float64)
        c[k] = 1e-6
        slope = float(p.energy(u + at.turn(u, c), step) - p.energy(u + at.turn(u, -c), step))
        assert float(f[k]) == pytest.approx(slope / 2e-6, rel=1e-4)


def test_learned_compliance_is_positive_and_even() -> None:
    torch.manual_seed(0)
    net, at = SheetSolver(width=32), layers()
    torch.nn.init.normal_(net.compliance[-1].weight, std=0.1)  # type: ignore[arg-type]
    u = at.turn(torch.zeros(NC * NS, 3, dtype=torch.float64), 1e-2 * torch.ones(SHAPES).double())
    f = torch.randn(SHAPES, dtype=torch.float64)
    lower = net.factor(at, u, f)
    assert float(torch.linalg.eigvalsh(lower @ lower.T).min()) > 0
    mirrored = u - 2.0 * (u @ at.normal)[:, None] * at.normal
    torch.testing.assert_close(net.factor(at, mirrored, -f), lower)
    assert float(net.coefficients(at, u, f) @ f) < 0  # downhill


def test_bend_leaves_out_the_turn_of_the_whole_sheet() -> None:
    at = layers()
    u = torch.zeros(NC * NS, 3, dtype=torch.float64)
    turn = torch.zeros(SHAPES, dtype=torch.float64)
    turn[0] = 0.1
    for _ in range(4):
        u = u + at.turn(u, turn)
    bend = at.bend(u)
    assert float(bend[0]) > 0.3  # the turn stands in the first number
    assert float(bend[1:].abs().max()) < 1e-6


def test_moves_are_cut_to_a_tenth_of_the_chord() -> None:
    at = layers()
    cut = at.cut(10.0 * torch.ones(SHAPES, dtype=torch.float64))
    assert float((at.shapes @ cut).abs().max()) == pytest.approx(0.1 * CHORD)


def test_controls_reach_the_newton_shape() -> None:
    from frontier.solvers import reference

    p = table()
    truth, _ = reference(p, p.initial())
    assert float(truth.x.norm(dim=1).max()) > 5e-3
    for control, iterations in ((SmallDenseSheetSolver(), 4), (ConstantSheetSolver(), 20)):
        state, report = solve(control, p, p.initial(), iterations=iterations)
        assert report.fallback_iterations == 0
        assert float((state.x - truth.x).norm(dim=1).max()) < 5e-4


def test_trains_on_the_energy_and_rebuilds_from_its_config() -> None:
    torch.manual_seed(0)
    net = SheetSolver(width=32)
    settings = TrainSettings(
        steps=4, batch_size=2, pool_size=2, iteration_budgets=[2], horizons=[1], optimizer="adamw"
    )
    before = net.compliance[-1].bias.clone()  # type: ignore[union-attr]
    stats = Trainer(net, lambda gen: table(), settings).run()
    assert stats["train/accepted"] == 2
    assert not torch.equal(before, net.compliance[-1].bias)  # type: ignore[arg-type]
    if "nedo-sheet" not in registry.solvers():
        registry.register("frontier.solvers", "nedo-sheet", SheetSolver)
    again = build_solver("nedo-sheet", net.config())
    again.load_state_dict(net.state_dict())


def test_needs_a_sheet_in_displacement_form() -> None:
    p = table()
    p.sheet = None
    with pytest.raises(ValueError, match="does not describe a sheet"):
        solve(ConstantSheetSolver(), p, p.initial(), iterations=1)
    p = table().use_displacement(False)
    with pytest.raises(ValueError, match="displacement form"):
        solve(ConstantSheetSolver(), p, p.initial(), iterations=1)


def test_refuses_what_it_was_not_trained_for() -> None:
    p = table()
    at = layers_of(p)
    step = p.begin(p.initial())
    load = at.load(at.pull(step.start, p.gradient(step.start, step)))
    fits = {"drive_ratio": [1.0, 100.0], "aspect": [1.0, 4.0], "chord_nodes": [9, 13]}
    solve(SheetSolver(32, {**fits, "load": 2 * load}), p, p.initial(), iterations=1)
    for change, reason in (
        ({"aspect": [2.0, 4.0]}, "span over chord 1.5 "),
        ({"load": 0.5 * load}, "load in plate thicknesses"),
        ({"chord_nodes": [11, 13]}, "mesh nodes along the chord 9"),
    ):
        with pytest.raises(OutsideTraining, match=reason):
            solve(SheetSolver(32, {**fits, **change}), p, p.initial(), iterations=1)
    assert SheetSolver(32, fits).config() == {"width": 32, "limits": fits}


def test_next_move_tells_settled_updates_from_others() -> None:
    p, control = table(), ConstantSheetSolver()
    early, _ = solve(control, p, p.initial(), iterations=2)
    late, _ = solve(control, p, p.initial(), iterations=20)
    assert next_move(control, p, early) > 1e-4 > 1e-5 > next_move(control, p, late)
    with pytest.raises(ValueError, match="sheet solver"):
        next_move(control, p, p.initial())


def test_nearest_rotation_is_the_svd_one() -> None:
    from frontier_nedo.sheet import _rotation

    gen = torch.Generator().manual_seed(0)
    q = torch.linalg.qr(torch.randn(3, 3, dtype=torch.float64, generator=gen))[0]
    q = q * torch.sign(torch.linalg.det(q))
    stretch = torch.diag(torch.tensor([1.0, 0.6, 0.05], dtype=torch.float64))
    for m in (q, q @ stretch, 0.9 * torch.eye(3, dtype=torch.float64) + 0.02 * q):
        a, _, b = torch.linalg.svd(m)
        torch.testing.assert_close(_rotation(m), a @ b, rtol=0, atol=1e-13)


def test_a_deployed_step_checks_instead_of_raising() -> None:
    p = table()
    at, step = layers_of(p), p.begin(p.initial())
    grad = p.gradient(step.start, step)
    load = at.load(at.pull(step.start, grad))
    solver = SheetSolver(32, {"aspect": [1.0, 4.0], "load": 0.5 * load})
    guards = {g.name: g for g in solver.guards(p)}
    assert guards["load"].refuse and not guards["next_move"].refuse
    exported = solver.for_export()
    memory = exported.start(p, step, step.start)
    with pytest.raises(OutsideTraining):
        solver.propose(grad, memory, p, step)
    update, aux = exported.propose(grad, memory, p, step)
    memory = exported.remember(memory, grad, update, update, aux)
    values = exported.guard_values(p, step, grad, p.gradient(memory.u, step), memory)
    assert float(values["load"]) == pytest.approx(load) and load > guards["load"].high
    after = dataclasses.replace(p.end(step, memory.u), memory=memory)
    assert float(values["next_move"]) == pytest.approx(next_move(exported, p, after))
    # a sheet the network was not trained for has no deployed step at all
    with pytest.raises(OutsideTraining, match="span over chord"):
        SheetSolver(32, {"aspect": [2.0, 4.0]}).guards(p)
