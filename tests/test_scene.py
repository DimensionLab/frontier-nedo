# SPDX-License-Identifier: Apache-2.0
"""Scene files: units, materials, selections, roles, articulated assemblies, examples."""

from __future__ import annotations

import json
import math
import textwrap
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch

trimesh = pytest.importorskip("trimesh")

from frontier_nedo.scene import (  # noqa: E402
    SceneError,
    build_problem_from_scene,
    load,
    material,
    visual_frames,
)
from frontier_nedo.scene.signals import motion, signal  # noqa: E402
from frontier_nedo.scene.units import UnitError, quantity  # noqa: E402

EXAMPLES = Path(__file__).parents[1] / "src" / "frontier_nedo" / "scene" / "examples"


def _write(tmp: Path, text: str, name: str = "scene.yaml") -> Path:
    path = tmp / name
    path.write_text(textwrap.dedent(text))
    return path


def test_units_and_materials() -> None:
    assert quantity("1.2 MPa", "pressure") == pytest.approx(1.2e6)
    assert quantity("1.1 g/cm^3", "density") == pytest.approx(1100.0)
    assert quantity("35 deg", "angle") == pytest.approx(math.radians(35))
    assert quantity("20 N*m/rad", "rotational_stiffness") == 20.0
    assert quantity(4, "length", length_scale=1e-3) == pytest.approx(4e-3)
    with pytest.raises(UnitError):
        quantity("3 MPa", "density")
    with pytest.raises(UnitError):
        quantity("3 parsecs")
    m = material({"base": "rubber", "young": "2 MPa"})
    assert (m.young, m.poisson, m.density) == (2e6, 0.45, 1100.0)
    assert material("cloth").thickness == pytest.approx(5e-4)
    with pytest.raises(ValueError):
        material("unobtainium")
    with pytest.raises(ValueError):
        material({"young": 1e6, "poisson": 0.5})


def test_motion_keyframes_and_signals() -> None:
    m = motion(
        {
            "keyframes": [
                {"t": 0, "translate": [0, 0, 0]},
                {"t": 1, "translate": [10, 0, 0], "rotate": {"axis": [0, 0, 1], "angle": 90}},
            ]
        },
        1e-3,
        np.zeros(3),
    )
    assert m is not None
    half = m.at(0.5)
    assert half[:3, 3][0] == pytest.approx(5e-3)
    assert np.allclose(m.at(2.0)[:3, :3] @ [1, 0, 0], [0, 1, 0], atol=1e-12)
    s = signal({"keyframes": [[0, "0 kPa"], [1, "10 kPa"]]}, "pressure")
    assert s.at(0.25) == pytest.approx(2500.0)
    assert signal({"signal": "half_sine_pulse", "params": {"peak": 2.0, "duration": 1.0}}, None).at(
        0.5
    ) == pytest.approx(2.0)


def _box(tmp: Path, name: str = "box.stl", extents: tuple[float, ...] = (40, 20, 10)) -> None:
    trimesh.creation.box(extents).export(tmp / name)


def test_selections_units_and_scale_warning(tmp_path: Path) -> None:
    pytest.importorskip("pytetwild")
    _box(tmp_path)
    path = _write(
        tmp_path,
        """
        units: mm
        bodies:
          - name: block
            mesh: box.stl
            role: solid
            target_edge: 5
            material: rubber
            fixed:
              - plane: {point: [-20, 0, 0], normal: [1, 0, 0], below: 0.5}
            pinned:
              - box: {min: [19, -11, -6], max: [21, 11, 6]}
            motion: {keyframes: [{t: 0, translate: [0, 0, 0]}, {t: 1, translate: [5, 0, 0]}]}
    """,
    )
    scene = load(path)
    b = scene.body("block")
    assert b.points[:, 0].max() == pytest.approx(0.02, abs=1e-6)  # mm -> m
    assert b.fixed.any() and b.pinned.any()
    assert (b.points[b.fixed, 0] < -0.0195).all()
    assert b.report["tets"]["inverted"] == 0
    assert not scene.warnings
    p = build_problem_from_scene(scene, steps=1)
    assert p.pinned_targets is not None
    target = p.pinned_targets(1.0)
    moved = target - p.scene.rest[p.scene.pinned]
    fixed_rows = torch.as_tensor(b.fixed[b.pinned | b.fixed])
    assert torch.allclose(moved[fixed_rows], torch.zeros(1))  # fixed stays at rest
    assert torch.allclose(moved[~fixed_rows][:, 0], torch.full((1,), 5e-3))

    wrong = _write(
        tmp_path,
        """
        units: m
        bodies:
          - {name: block, mesh: box.stl, role: shell, material: cloth}
    """,
        "wrong.yaml",
    )
    assert any("mm" in w for w in load(wrong).warnings)


def test_errors_name_the_entry(tmp_path: Path) -> None:
    _box(tmp_path)
    bad = _write(
        tmp_path,
        """
        bodies:
          - {name: a, mesh: box.stl, role: jelly}
    """,
    )
    with pytest.raises(SceneError, match=r"bodies\[0\] \(a\).*jelly"):
        load(bad)
    bad = _write(
        tmp_path,
        """
        bodies:
          - {name: a, mesh: box.stl, role: shell, material: cloth, fixed: [{group: clamp}]}
    """,
    )
    with pytest.raises(SceneError, match="no group 'clamp'"):
        load(bad)
    bad = _write(tmp_path, "bodies: []\nwind: 3\n")
    with pytest.raises(SceneError, match="unknown keys"):
        load(bad)


def test_roles_map_onto_terms(tmp_path: Path) -> None:
    _box(tmp_path, "plate.stl", (100, 100, 2))
    (tmp_path / "cable.obj").write_text("v 0 0 50\nv 10 0 50\nv 20 0 50\nv 30 0 50\nl 1 2 3 4\n")
    trimesh.creation.icosphere(1, radius=10).export(tmp_path / "rock.stl")
    path = _write(
        tmp_path,
        """
        units: mm
        dt: 0.002
        bodies:
          - {name: plate, mesh: plate.stl, role: shell, material: paper}
          - {name: cable, mesh: cable.obj, role: rod, material: cable_copper,
             fixed: [{vertices: [0]}]}
          - {name: rock, mesh: rock.stl, role: rigid, material: steel,
             transform: {translate: [0, 0, 30]}}
          - {name: wall, mesh: rock.stl, role: obstacle, transform: {translate: [80, 0, 0]}}
          - {name: floor, role: obstacle, shape: {plane: {point: [0, 0, -5], normal: [0, 0, 1]}}}
        loads:
          frame_acceleration: [{direction: [1, 0, 0], value: 2.0}]
          point: [{body: cable, select: {vertices: [3]}, force: [0, 0, -1]}]
          pressure: [{body: plate, value: 100 Pa}]
    """,
    )
    scene = load(path)
    rock = scene.body("rock")
    assert rock.mass == pytest.approx(
        7850 * abs(trimesh.load(tmp_path / "rock.stl").volume) * 1e-9, rel=1e-6
    )
    p = build_problem_from_scene(scene)
    names = [t.name for t in p.terms]
    for expected in (
        "membrane",
        "bending",
        "rod",
        "rigid_frames",
        "ties",
        "obstacle_contact",
        "frame_acceleration",
        "pressure",
    ):
        assert expected in names, names
    assert any(n.startswith("pair_contact/") for n in names)
    assert any(n.startswith("loads/") for n in names)
    # the rigid body's six frame vertices carry its mass (99 %), its surface the rest
    rid = [b.name for b in p.scene.bodies].index("rock")
    sl = p.scene.body_slice(rid)
    assert float(p.scene.mass[sl].sum()) == pytest.approx(rock.mass, rel=1e-5)
    # the rigid surface is tied to the frame: a rigid motion of both costs nothing
    from frontier.solvers import Step

    s = p.initial()
    step = p.begin(s)
    x = p.scene.rest.clone().double()
    ties = next(t for t in p.terms if t.name == "ties")
    frames = next(t for t in p.terms if t.name == "rigid_frames")
    ctx = step.data["ctx"]
    (c,) = torch.tensor([[0.0, 0.0, 0.03]]).double()
    r = torch.tensor([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]]).double()
    x[sl] = (x[sl] - c) @ r.T + c
    assert float(ties.energy(x, ctx)) < 1e-8  # float32 rest positions
    assert float(frames.energy(x, ctx)) < 1e-8
    assert isinstance(step, Step)


def test_visual_mesh_follows_the_simulation(tmp_path: Path) -> None:
    pytest.importorskip("fast_simplification")
    trimesh.creation.icosphere(4, radius=0.1).export(tmp_path / "ball.stl")
    path = _write(
        tmp_path,
        """
        bodies:
          - {name: shell, mesh: ball.stl, role: shell, material: cloth, decimate: 300}
    """,
    )
    scene = load(path)
    b = scene.body("shell")
    assert b.visual is not None and len(b.triangles) <= 330
    assert b.report["decimated"]["from"] == 5120
    p = build_problem_from_scene(scene)
    x0 = p.scene.rest.double()
    frames = [x0, 2.0 * x0]
    vis = visual_frames(p, frames)["shell"]
    assert vis.shape == (2, b.visual.points.shape[0], 3)
    assert np.abs(vis[0] - b.visual.points).max() < 1e-6
    # a uniform scaling of the carrier scales the visual mesh's in-plane positions with it
    r0 = np.linalg.norm(vis[0], axis=1).mean()
    r1 = np.linalg.norm(vis[1], axis=1).mean()
    assert r1 / r0 == pytest.approx(2.0, rel=0.02)


URDF = """
<robot name="arm">
  <link name="base">
    <inertial><mass value="2"/>
      <inertia ixx="0.02" iyy="0.02" izz="0.02" ixy="0" ixz="0" iyz="0"/></inertial>
    <collision><geometry><box size="0.2 0.2 0.2"/></geometry></collision>
  </link>
  <link name="upper">
    <inertial><origin xyz="0 0 -0.25"/><mass value="1"/>
      <inertia ixx="0.02" iyy="0.02" izz="0.001" ixy="0" ixz="0" iyz="0"/></inertial>
    <collision><origin xyz="0 0 -0.25"/><geometry><box size="0.05 0.05 0.4"/></geometry></collision>
  </link>
  <link name="head">
    <inertial><mass value="0.5"/>
      <inertia ixx="0.002" iyy="0.002" izz="0.002" ixy="0" ixz="0" iyz="0"/></inertial>
  </link>
  <joint name="shoulder" type="revolute">
    <parent link="base"/><child link="upper"/><origin xyz="0 0 -0.1"/><axis xyz="0 1 0"/>
    <limit lower="-1" upper="1.5" effort="10" velocity="1"/><dynamics damping="0.3"/>
    <frontier stiffness="5"/>
  </joint>
  <joint name="neck" type="fixed">
    <parent link="base"/><child link="head"/><origin xyz="0 0 0.2"/>
    <frontier type="spherical" stiffness="2" damping="0.1" swing="0.5"/>
  </joint>
</robot>
"""


def test_urdf_through_newton(tmp_path: Path) -> None:
    pytest.importorskip("newton")
    (tmp_path / "arm.urdf").write_text(URDF)
    (tmp_path / "joints.yaml").write_text("joints:\n  shoulder: {damping: 0.7, upper: 60 deg}\n")
    path = _write(
        tmp_path,
        """
        articulated:
          - {source: arm.urdf, joints: joints.yaml, base: fixed}
    """,
    )
    scene = load(path)
    names = {k.name for k in scene.links}
    assert names == {"arm/base", "arm/upper", "arm/head"}
    joints = {j.name: j for j in scene.joints}
    sh = joints["arm/shoulder"]
    assert sh.type == "revolute" and sh.stiffness == 5.0
    assert sh.damping == 0.7  # the sidecar wins over URDF and <frontier>
    assert sh.upper == pytest.approx(math.radians(60))
    assert sh.lower == pytest.approx(-1.0)
    assert np.allclose(sh.origin, [0, 0, -0.1]) and np.allclose(np.abs(sh.axis), [0, 1, 0])
    neck = joints["arm/neck"]
    assert neck.type == "spherical" and neck.swing == 0.5
    upper = next(k for k in scene.links if k.name == "arm/upper")
    assert np.allclose(upper.com, [0, 0, -0.35], atol=1e-6)
    assert next(k for k in scene.links if k.name == "arm/base").fixed
    p = build_problem_from_scene(scene, steps=2)
    assert "joints" in [t.name for t in p.terms]


def test_scene_scenario_and_cli(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    from frontier.solvers import build_problem

    from frontier_nedo.scene.__main__ import main

    problem: Any = build_problem(
        "nedo/scene", {"scene": str(EXAMPLES / "sheet_drape" / "scene.yaml"), "steps": 3}
    )
    assert problem.steps == 3 and problem.meta["scenario"] == "scene"
    assert (
        main(
            [
                "check",
                str(EXAMPLES / "sheet_drape" / "scene.yaml"),
                "--json",
                str(tmp_path / "r.json"),
            ]
        )
        == 0
    )
    rep = json.loads((tmp_path / "r.json").read_text())
    assert rep["problem"]["unknowns"] == 3 * 400
    assert (
        main(
            [
                "run",
                str(EXAMPLES / "sheet_drape" / "scene.yaml"),
                "--steps",
                "2",
                "--out",
                str(tmp_path / "run"),
                "--quiet",
            ]
        )
        == 0
    )
    data = np.load(tmp_path / "run" / "rollout.npz")
    assert data["positions"].shape == (3, 562, 3)
    summary = json.loads((tmp_path / "run" / "summary.json").read_text())
    assert summary["steps"] == 2 and summary["failed"] is None
    capsys.readouterr()
