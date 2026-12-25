# SPDX-License-Identifier: Apache-2.0
"""Articulated assemblies from URDF, MJCF and USD, read by NVIDIA Newton.

``newton.ModelBuilder.add_urdf`` / ``add_mjcf`` / ``add_usd`` parse the file (links with mass,
centre of mass and inertia; joints with frames, axes, limits, stiffness and damping; collision
and visual shapes). This module turns the builder's arrays into :class:`~.model.Link` and
:class:`~.model.Joint` in world coordinates at rest, and applies Frontier's own additions:
the ``<frontier>`` element of a URDF joint and the ``joints.yaml`` sidecar.

Install with ``pip install frontier-nedo[articulated]`` (Newton and Warp, Apache-2.0; USD
also needs ``usd-core`` and ``newton-usd-schemas``).
"""

from __future__ import annotations

import fnmatch
import xml.etree.ElementTree as ET  # noqa: N817
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np

from .model import Joint, Link, SceneError, Shape
from .signals import motion, quat_matrix, signal, transform
from .units import quantity

JOINT_FIELDS = {
    "type",
    "stiffness",
    "damping",
    "lower",
    "upper",
    "swing",
    "rest",
    "target",
}
ANGULAR = ("revolute", "continuous", "spherical")


def _newton() -> Any:
    try:
        import newton  # type: ignore[import-not-found]
        import warp  # type: ignore[import-not-found]
    except ImportError as exc:
        raise SceneError(
            "articulated assemblies are read by NVIDIA Newton: "
            "pip install 'frontier-nedo[articulated]', or for a run on a rented machine "
            "`frontier run ... --on cloud --extra articulated`"
        ) from exc
    warp.config.quiet = True
    return newton


def _pose(t: Any) -> np.ndarray:
    """4x4 from a Warp transform (px, py, pz, qx, qy, qz, qw)."""
    v = np.asarray(t, np.float64).reshape(-1)
    out = np.eye(4)
    out[:3, :3] = quat_matrix(v[3:7])
    out[:3, 3] = v[:3]
    return out


def _inverse(m: np.ndarray) -> np.ndarray:
    out = np.eye(4)
    out[:3, :3] = m[:3, :3].T
    out[:3, 3] = -m[:3, :3].T @ m[:3, 3]
    return out


def _short(label: str) -> str:
    return str(label).rstrip("/").split("/")[-1]


def load_assembly(
    entry: Mapping[str, Any], base: Path, length_scale: float, warnings: list[str]
) -> tuple[list[Link], list[Joint]]:
    source = base / str(entry["source"])
    if not source.is_file():
        raise SceneError(f"{source}: no such file")
    newton = _newton()
    name = str(entry.get("name", source.stem))
    file_scale = _unit(entry.get("units", "m"))
    builder = newton.ModelBuilder()
    ext = source.suffix.lower()
    try:
        if ext == ".urdf":
            builder.add_urdf(str(source), floating=False, scale=file_scale)
        elif ext in (".xml", ".mjcf"):
            builder.add_mjcf(str(source), floating=False, scale=file_scale)
        elif ext in (".usd", ".usda", ".usdc", ".usdz"):
            builder.add_usd(str(source), floating=False)
        else:
            raise SceneError(f"{source}: articulated sources are .urdf, .xml (MJCF) or .usd*")
    except SceneError:
        raise
    except Exception as exc:
        raise SceneError(f"{source}: Newton could not read it: {exc}") from exc
    placement = transform(entry.get("transform"), length_scale)
    links, poses = _links(newton, builder, name, placement)
    joints = _joints(newton, builder, name, poses, links, warnings)
    overrides = _frontier_elements(source) if ext == ".urdf" else {}
    sidecar = entry.get("joints")
    if sidecar:
        overrides = _merge(overrides, _sidecar(base / str(sidecar)))
    _apply_overrides(joints, overrides, name)
    base_mode = str(entry.get("base", "fixed"))
    if base_mode not in ("fixed", "free"):
        raise SceneError(f"base {base_mode!r}: use fixed or free")
    roots = [j for j in joints if j.parent is None]
    root_links = {j.child for j in roots}
    for link in links:
        if link.name in root_links and base_mode == "fixed":
            link.fixed = True
            link.motion = motion(entry.get("motion"), length_scale, link.com)
    # a fixed root joint is the base itself; a free one is no joint at all
    joints = [j for j in joints if not (j.parent is None and j.type in ("fixed", "free"))]
    if not entry.get("collision", True):
        for link in links:
            link.collision = []
    return links, joints


def _unit(unit: Any) -> float:
    from frontier.solvers.geometry import length_scale

    return length_scale(str(unit))


def _links(
    newton: Any, b: Any, assembly: str, placement: np.ndarray
) -> tuple[list[Link], list[np.ndarray]]:
    count = len(b.body_mass)
    poses: list[np.ndarray | None] = [None] * count
    # forward kinematics at the zero configuration: X_wc = X_wp X_p X_c^-1
    for j in range(len(b.joint_type)):
        parent, child = int(b.joint_parent[j]), int(b.joint_child[j])
        xp, xc = _pose(b.joint_X_p[j]), _pose(b.joint_X_c[j])
        parent_pose = np.eye(4) if parent < 0 else poses[parent]
        if parent_pose is None:
            parent_pose = _pose(b.body_q[parent])
        poses[child] = parent_pose @ xp @ _inverse(xc)
    world = [placement @ (p if p is not None else _pose(b.body_q[i])) for i, p in enumerate(poses)]
    visible = int(newton.ShapeFlags.VISIBLE)
    collide = int(newton.ShapeFlags.COLLIDE_SHAPES)
    shapes: dict[int, tuple[list[Shape], list[Shape]]] = {i: ([], []) for i in range(count)}
    for s in range(len(b.shape_type)):
        body = int(b.shape_body[s])
        if body < 0:
            continue
        shape = _tessellate(newton, b, s, world[body])
        if shape is None:
            continue
        flags = int(b.shape_flags[s])
        if flags & collide:
            shapes[body][0].append(shape)
        if flags & visible:
            shapes[body][1].append(shape)
    links = []
    for i in range(count):
        r = world[i][:3, :3]
        com = world[i][:3, :3] @ np.asarray(b.body_com[i], np.float64) + world[i][:3, 3]
        inertia = r @ np.asarray(b.body_inertia[i], np.float64).reshape(3, 3) @ r.T
        collision, visual = shapes[i]
        links.append(
            Link(
                name=f"{assembly}/{_short(b.body_label[i])}",
                mass=float(b.body_mass[i]),
                com=com,
                inertia=inertia,
                pose=world[i],
                collision=collision,
                visual=visual or collision,
                assembly=assembly,
            )
        )
    return links, world


def _tessellate(newton: Any, b: Any, s: int, body_pose: np.ndarray) -> Shape | None:
    import trimesh

    kind = newton.GeoType(int(b.shape_type[s]))
    scale = np.asarray(b.shape_scale[s], np.float64)
    local = _pose(b.shape_transform[s])
    if kind == newton.GeoType.MESH:
        src = b.shape_source[s]
        if src is None:
            return None
        pts = np.asarray(src.vertices, np.float64) * scale
        tris = np.asarray(src.indices, np.int64).reshape(-1, 3)
        name = "mesh"
    elif kind == newton.GeoType.BOX:
        m = trimesh.creation.box(extents=2.0 * scale)
        pts, tris, name = m.vertices, m.faces, "box"
    elif kind == newton.GeoType.SPHERE:
        m = trimesh.creation.icosphere(2, radius=scale[0])
        pts, tris, name = m.vertices, m.faces, "sphere"
    elif kind == newton.GeoType.CAPSULE:
        m = trimesh.creation.capsule(height=2.0 * scale[1], radius=scale[0], count=[12, 8])
        pts, tris, name = m.vertices, m.faces, "capsule"
    elif kind == newton.GeoType.CYLINDER:
        m = trimesh.creation.cylinder(radius=scale[0], height=2.0 * scale[1], sections=16)
        pts, tris, name = m.vertices, m.faces, "cylinder"
    elif kind == newton.GeoType.ELLIPSOID:
        m = trimesh.creation.icosphere(2, radius=1.0)
        pts, tris, name = m.vertices * scale, m.faces, "ellipsoid"
    else:
        return None
    m4 = body_pose @ local
    world = np.asarray(pts, np.float64) @ m4[:3, :3].T + m4[:3, 3]
    return Shape(name, world, np.asarray(tris, np.int64))


def _joints(
    newton: Any,
    b: Any,
    assembly: str,
    poses: list[np.ndarray],
    links: list[Link],
    warnings: list[str],
) -> list[Joint]:
    jt = newton.JointType
    kinds = {
        int(jt.FIXED): "fixed",
        int(jt.REVOLUTE): "revolute",
        int(jt.PRISMATIC): "prismatic",
        int(jt.BALL): "spherical",
        int(jt.FREE): "free",
    }
    out = []
    for j in range(len(b.joint_type)):
        t = int(b.joint_type[j])
        kind = kinds.get(t)
        label = f"{assembly}/{_short(b.joint_label[j])}"
        if kind is None:
            warnings.append(f"{label}: joint type {jt(t).name} is not supported; it is left free")
            kind = "free"
        parent, child = int(b.joint_parent[j]), int(b.joint_child[j])
        parent_pose = np.eye(4) if parent < 0 else poses[parent]
        if parent < 0:  # the root joint is placed with the assembly
            parent_pose = poses[child] @ _pose(b.joint_X_c[j]) @ _inverse(_pose(b.joint_X_p[j]))
        frame = parent_pose @ _pose(b.joint_X_p[j])
        dof = int(b.joint_qd_start[j])
        axis = np.array([0.0, 0.0, 1.0])
        lower = upper = None
        stiffness = damping = rest = 0.0
        if kind in ("revolute", "prismatic"):
            axis = frame[:3, :3] @ np.asarray(b.joint_axis[dof], np.float64)
            lo, hi = float(b.joint_limit_lower[dof]), float(b.joint_limit_upper[dof])
            if kind == "revolute" and (hi - lo >= 2 * np.pi - 1e-6 or hi >= 1e5):
                kind = "continuous"
            else:
                lower, upper = (lo if lo > -1e5 else None), (hi if hi < 1e5 else None)
            stiffness = float(b.joint_stiffness[dof]) if hasattr(b, "joint_stiffness") else 0.0
            damping = float(b.joint_damping[dof]) if hasattr(b, "joint_damping") else 0.0
            rest = float(b.joint_rest_q[dof]) if hasattr(b, "joint_rest_q") else 0.0
        elif kind == "spherical":
            axis = frame[:3, :3] @ np.array([0.0, 0.0, 1.0])
            if hasattr(b, "joint_stiffness"):
                stiffness = float(np.mean([b.joint_stiffness[dof + k] for k in range(3)]))
                damping = float(np.mean([b.joint_damping[dof + k] for k in range(3)]))
        out.append(
            Joint(
                name=label,
                type=kind,
                parent=None if parent < 0 else links[parent].name,
                child=links[child].name,
                origin=frame[:3, 3].copy(),
                axis=axis / np.linalg.norm(axis),
                lower=lower,
                upper=upper,
                stiffness=stiffness,
                damping=damping,
                rest=rest,
            )
        )
    return out


def _frontier_elements(path: Path) -> dict[str, dict[str, Any]]:
    """``<frontier .../>`` elements inside URDF ``<joint>`` elements, by joint name."""
    try:
        root = ET.parse(path).getroot()
    except ET.ParseError as exc:
        raise SceneError(f"{path}: {exc}") from exc
    out: dict[str, dict[str, Any]] = {}
    for joint in root.iter("joint"):
        el = joint.find("frontier")
        if el is not None and joint.get("name"):
            values: dict[str, Any] = {}
            for k, v in el.attrib.items():
                if k not in JOINT_FIELDS:
                    raise SceneError(
                        f"{path}: joint {joint.get('name')}: <frontier {k}=...> "
                        f"is not one of {sorted(JOINT_FIELDS)}"
                    )
                values[k] = v if k == "type" else _number_or_text(v)
            out[str(joint.get("name"))] = values
    return out


def _number_or_text(v: str) -> Any:
    try:
        return float(v)
    except ValueError:
        return v


def _sidecar(path: Path) -> dict[str, dict[str, Any]]:
    import yaml

    if not path.is_file():
        raise SceneError(f"{path}: no such file")
    spec = yaml.safe_load(path.read_text()) or {}
    defaults = dict(spec.get("defaults") or {})
    joints = {str(k): dict(v or {}) for k, v in (spec.get("joints") or {}).items()}
    for name, values in [("*defaults*", defaults), *joints.items()]:
        unknown = set(values) - JOINT_FIELDS
        if unknown:
            raise SceneError(f"{path}: joint {name}: unknown keys {sorted(unknown)}")
    if defaults:
        joints = {"__defaults__": defaults, **joints}
    return joints


def _merge(a: dict[str, dict[str, Any]], b: dict[str, dict[str, Any]]) -> dict[str, dict[str, Any]]:
    out = {k: dict(v) for k, v in a.items()}
    for k, v in b.items():
        out.setdefault(k, {}).update(v)
    return out


def _apply_overrides(
    joints: list[Joint], overrides: dict[str, dict[str, Any]], assembly: str
) -> None:
    defaults = overrides.get("__defaults__", {})
    for j in joints:
        short = j.name[len(assembly) + 1 :]
        values: dict[str, Any] = {}
        for key, v in defaults.items():
            if getattr(j, key, None) in (0.0, None):  # defaults fill only what the file left
                values[key] = v
        # exact names win over globs; the sidecar was merged over the <frontier> elements
        for pattern, v in overrides.items():
            if pattern != "__defaults__" and pattern != short and fnmatch.fnmatch(short, pattern):
                values.update(v)
        values.update(overrides.get(short, {}))
        for key, v in values.items():
            if key == "type":
                if v not in ("fixed", "revolute", "continuous", "prismatic", "spherical", "free"):
                    raise SceneError(f"joint {j.name}: type {v!r} is not supported")
                j.type = str(v)
            elif key == "target":
                j.target = signal(v, "angle" if j.type in ANGULAR else "length")
            else:
                dim = _dimension(key, j.type)
                setattr(j, key, _value(v, dim))


def _dimension(key: str, kind: str) -> str:
    angular = kind in ANGULAR
    return {
        "stiffness": "rotational_stiffness" if angular else "stiffness",
        "damping": "rotational_damping" if angular else "damping",
        "lower": "angle" if angular else "length",
        "upper": "angle" if angular else "length",
        "rest": "angle" if angular else "length",
        "swing": "angle",
    }[key]


def _value(v: Any, dimension: str) -> float:
    """SI: plain numbers are rad, N m/rad, m, N/m...; strings may carry units."""
    if isinstance(v, int | float):
        return float(v)
    return quantity(v, dimension)
