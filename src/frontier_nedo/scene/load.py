# SPDX-License-Identifier: Apache-2.0
"""Read a scene file (YAML, JSON or a USD stage) into a :class:`~.model.Scene`.

Meshes are read, checked, repaired, decimated and tetrahedralised through
:mod:`frontier.solvers.geometry`; articulated assemblies through NVIDIA Newton
(:mod:`.articulated`). This module only maps the file's entries onto those calls.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np
from frontier.solvers import geometry as geo

from .materials import Material, material
from .model import (
    PRIMITIVES,
    ROLES,
    Attach,
    Body,
    Contact,
    ContactPair,
    Load,
    Scene,
    SceneError,
    Visual,
)
from .signals import motion, signal, transform
from .units import UnitError, quantity, vector

SCENE_KEYS = {
    "version",
    "name",
    "units",
    "dt",
    "steps",
    "gravity",
    "bodies",
    "articulated",
    "contact",
    "loads",
    "solver",
    "penalty",
}
BODY_KEYS = {
    "name",
    "mesh",
    "points",
    "role",
    "target_edge",
    "material",
    "transform",
    "fixed",
    "pinned",
    "motion",
    "visual",
    "decimate",
    "attach",
    "shape",
    "mass",
    "inertia",
    "com",
    "collision",
    "radius",
    "repair",
}


def _units(spec: Any) -> str:
    if spec is None:
        return "m"
    if isinstance(spec, Mapping):
        spec = spec.get("length", "m")
    unit = str(spec)
    geo.length_scale(unit)
    return unit


def load(path: str | Path) -> Scene:
    """Read a scene file; raises :class:`SceneError` naming the file and entry at fault."""
    path = Path(path).resolve()
    if not path.is_file():
        raise SceneError(f"{path}: no such file")
    if path.suffix.lower() in geo.USD_FORMATS:
        spec: dict[str, Any] = {
            "name": path.stem,
            "articulated": [{"source": path.name, "base": "free"}],
        }
    else:
        text = path.read_text()
        try:
            if path.suffix.lower() == ".json":
                spec = json.loads(text)
            else:
                import yaml

                spec = yaml.safe_load(text)
        except Exception as exc:
            raise SceneError(f"{path}: {exc}") from exc
    if not isinstance(spec, dict):
        raise SceneError(f"{path}: expected a mapping at the top level")
    try:
        return _scene(spec, path)
    except SceneError:
        raise
    except (ValueError, KeyError, TypeError, UnitError, geo.GeometryError) as exc:
        raise SceneError(f"{path}: {exc}") from exc


def _scene(spec: dict[str, Any], path: Path) -> Scene:
    unknown = set(spec) - SCENE_KEYS
    if unknown:
        raise SceneError(f"{path}: unknown keys {sorted(unknown)}")
    units = _units(spec.get("units"))
    ls = geo.length_scale(units)
    loads_spec = dict(spec.get("loads") or {})
    gravity = loads_spec.pop("gravity", spec.get("gravity", [0.0, 0.0, -9.81]))
    scene = Scene(
        name=str(spec.get("name", path.stem)),
        path=path,
        units=units,
        dt=quantity(spec.get("dt", 1.0 / 300.0), "time"),
        steps=int(spec.get("steps", 100)),
        gravity=tuple(vector(gravity, dimension="acceleration")),  # type: ignore[arg-type]
        solver=dict(spec.get("solver") or {}),
        penalty=float(spec.get("penalty", 1e3)),
    )
    names: set[str] = set()
    for i, entry in enumerate(spec.get("bodies") or []):
        where = f"{path.name}: bodies[{i}]"
        try:
            body = _body(entry, path.parent, ls, units, scene.warnings)
        except (ValueError, KeyError, TypeError, UnitError, geo.GeometryError) as exc:
            name = entry.get("name", "?") if isinstance(entry, Mapping) else "?"
            raise SceneError(f"{where} ({name}): {exc}") from exc
        if body.name in names:
            raise SceneError(f"{where}: duplicate body name {body.name!r}")
        names.add(body.name)
        scene.bodies.append(body)
    articulated = spec.get("articulated") or []
    if isinstance(articulated, str | Mapping):
        articulated = [articulated]
    for i, entry in enumerate(articulated):
        from .articulated import load_assembly

        if isinstance(entry, str):
            entry = {"source": entry}
        try:
            links, joints = load_assembly(entry, path.parent, ls, scene.warnings)
        except SceneError as exc:
            raise SceneError(f"{path.name}: articulated[{i}]: {exc}") from exc
        scene.links += links
        scene.joints += joints
    scene.contact = _contact(spec.get("contact") or {}, ls)
    scene.loads = _loads(loads_spec, scene, ls)
    _check_attach(scene)
    return scene


def _rel(base: Path, value: Any) -> Path:
    p = Path(str(value))
    return p if p.is_absolute() else (base / p)


def _apply(points: np.ndarray, m: np.ndarray) -> np.ndarray:
    return points @ m[:3, :3].T + m[:3, 3]


def _body(entry: Any, base: Path, ls: float, units: str, warnings: list[str]) -> Body:
    if not isinstance(entry, Mapping):
        raise SceneError(f"expected a mapping, got {entry!r}")
    unknown = set(entry) - BODY_KEYS
    if unknown:
        raise SceneError(f"unknown keys {sorted(unknown)}")
    name = str(entry.get("name") or "")
    if not name:
        raise SceneError("every body needs a name")
    role = str(entry.get("role", "solid"))
    if role not in ROLES:
        raise SceneError(f"role {role!r}: use one of {', '.join(ROLES)}")
    m = transform(entry.get("transform"), ls)
    mat: Material = material(entry["material"]) if "material" in entry else Material()
    report: dict[str, Any] = {}
    shape = None
    visual = None
    if "mesh" in entry:
        mesh = geo.read_mesh(_rel(base, entry["mesh"]), scale=ls)
        mesh.points = _apply(mesh.points, m)
        for w in geo.scale_warnings(mesh.points, units):
            warnings.append(f"{name}: {w}")
    elif "points" in entry:
        pts = np.asarray([vector(p, length_scale=ls) for p in entry["points"]], np.float64)
        mesh = geo.MeshData(
            _apply(pts, m), lines=np.stack([np.arange(len(pts) - 1), np.arange(1, len(pts))], 1)
        )
    elif role == "obstacle" and entry.get("shape"):
        mesh = geo.MeshData(np.empty((0, 3)))
    else:
        raise SceneError("give mesh (a file), points (a rod) or, for an obstacle, shape")
    report["input"] = {
        "file": mesh.source,
        "points": int(mesh.points.shape[0]),
        "triangles": int(mesh.triangles.shape[0]),
        "tets": int(mesh.tets.shape[0]),
        "segments": int(mesh.lines.shape[0]),
        "groups": sorted(mesh.groups),
    }
    full = mesh  # kept as the visual when decimated
    if role == "solid":
        mesh, rep = _solid(entry, mesh, ls, warnings, name)
        report.update(rep)
    elif role == "rod":
        if mesh.lines.size == 0:
            raise SceneError("a rod needs a polyline (OBJ 'l', VTK lines or points:)")
        mesh = geo.MeshData(mesh.points, lines=mesh.lines, groups=mesh.groups).compact()
    elif role in ("shell", "rigid", "obstacle") and mesh.points.size:
        if mesh.triangles.size == 0 and mesh.tets.size:
            import torch

            from ..mesh import boundary_faces

            mesh.triangles = boundary_faces(torch.from_numpy(mesh.tets)).numpy()
        if mesh.triangles.size == 0:
            raise SceneError(f"a {role} body needs a triangle surface")
        mesh = geo.MeshData(mesh.points, triangles=mesh.triangles, groups=mesh.groups).compact()
        if "decimate" in entry:
            target = int(entry["decimate"])
            p, f = geo.decimate(mesh.points, mesh.triangles, target)
            if len(f) < len(mesh.triangles):
                groups = _transfer_groups(mesh, p)
                report["decimated"] = {"from": int(len(mesh.triangles)), "to": int(len(f))}
                visual = Visual(full.points, full.triangles, "auto", full.source)
                mesh = geo.MeshData(p, triangles=f, groups=groups)
        surf = geo.check_surface(mesh.points, mesh.triangles)
        report["surface"] = surf.as_dict()
    body = Body(
        name=name,
        role=role,
        points=mesh.points,
        tets=mesh.tets,
        triangles=mesh.triangles,
        segments=mesh.lines,
        groups=mesh.groups,
        material=mat,
        report=report,
    )
    if role == "obstacle" and entry.get("shape") and entry.get("shape") != "auto":
        shape = _primitive(entry["shape"], mesh, ls)
        body.shape = shape
    if role == "rod":
        r = entry.get("radius", None)
        body.radius = quantity(r, "length", length_scale=ls) if r is not None else mat.radius
        if body.radius is None:
            raise SceneError("a rod needs radius (on the body or in its material)")
    if role == "rigid":
        _rigid_mass(body, entry, base, ls, m)
    if body.points.size:
        body.fixed = _select(entry.get("fixed"), body, ls)
        body.pinned = _select(entry.get("pinned"), body, ls)
    pivot = (
        body.com
        if body.com is not None
        else (body.points.mean(0) if body.points.size else np.zeros(3))
    )
    body.motion = motion(entry.get("motion"), ls, pivot)
    if body.motion is not None and role in ("rigid", "obstacle"):
        body.pinned[:] = True
    if role == "obstacle" and body.points.size:
        body.pinned[:] = True
    if body.visual is not None:  # a rigid body's given mesh, drawn over its collision mesh
        visual = body.visual
    vspec = entry.get("visual")
    if vspec:
        if isinstance(vspec, str):
            vspec = {"mesh": vspec}
        vm = geo.read_mesh(_rel(base, vspec["mesh"]), scale=ls)
        if vm.triangles.size == 0:
            raise SceneError("visual.mesh needs triangles")
        visual = Visual(
            _apply(vm.points, m), vm.triangles, str(vspec.get("skin", "auto")), vm.source
        )
    body.visual = visual
    for a in entry.get("attach") or []:
        sel = _select(a.get("select", "all"), body, ls)
        k = a.get("stiffness", "auto")
        body.attach.append(
            Attach(
                str(a["to"]), np.flatnonzero(sel), None if k == "auto" else quantity(k, "stiffness")
            )
        )
    return body


def _transfer_groups(mesh: geo.MeshData, points: np.ndarray) -> dict[str, np.ndarray]:
    """Groups of ``mesh`` on new vertices ``points``: a new vertex belongs to the group of
    its nearest old vertex."""
    if not mesh.groups:
        return {}
    from scipy.spatial import KDTree

    nearest = KDTree(mesh.points).query(points)[1]
    out = {}
    for name, ids in mesh.groups.items():
        member = np.zeros(mesh.points.shape[0], bool)
        member[ids] = True
        out[name] = np.flatnonzero(member[nearest])
    return out


def _solid(
    entry: Mapping[str, Any], mesh: geo.MeshData, ls: float, warnings: list[str], name: str
) -> tuple[geo.MeshData, dict[str, Any]]:
    report: dict[str, Any] = {}
    if mesh.tets.size:
        tets, flipped, dropped = geo.fix_tets(mesh.points, mesh.tets)
        if flipped:
            warnings.append(f"{name}: {flipped} inverted tetrahedra were flipped")
        if dropped:
            warnings.append(f"{name}: {dropped} degenerate tetrahedra were dropped")
        out = geo.MeshData(mesh.points, tets=tets, groups=mesh.groups).compact()
        report["tets"] = geo.tet_quality(out.points, out.tets)
        return out, report
    if mesh.triangles.size == 0:
        raise SceneError("a solid needs a tet mesh or a closed triangle surface")
    surface = geo.MeshData(mesh.points, triangles=mesh.triangles, groups=mesh.groups).compact()
    check = geo.check_surface(surface.points, surface.triangles)
    report["surface"] = check.as_dict()
    if not check.watertight:
        if entry.get("repair", True):
            p, f = geo.repair_surface(surface.points, surface.triangles)
            groups = _transfer_groups(surface, p)
            surface = geo.MeshData(p, triangles=f, groups=groups)
            check = geo.check_surface(p, f)
            report["repaired"] = check.as_dict()
            if not check.watertight:
                warnings.append(
                    f"{name}: the surface is not closed after repair; fTetWild wraps it"
                )
        else:
            raise SceneError("the surface of a solid must be closed (or set repair: true)")
    diag = float(np.linalg.norm(surface.points.max(0) - surface.points.min(0)))
    edge = entry.get("target_edge")
    target = quantity(edge, "length", length_scale=ls) if edge is not None else diag / 20.0
    # fTetWild keeps the input surface's detail: decimate it to about the target edge first
    area = float(
        np.linalg.norm(
            np.cross(
                *(
                    surface.points[surface.triangles[:, k]]
                    - surface.points[surface.triangles[:, 0]]
                    for k in (1, 2)
                )
            ),
            axis=1,
        ).sum()
        / 2.0
    )
    wanted = max(int(4.0 * area / (np.sqrt(3.0) * target * target)), 200)
    if len(surface.triangles) > 16 * wanted:
        p, f = geo.decimate(surface.points, surface.triangles, 4 * wanted)
        report["decimated_surface"] = {"from": int(len(surface.triangles)), "to": int(len(f))}
        surface = geo.MeshData(p, triangles=f, groups=_transfer_groups(surface, p))
    tm = geo.tetrahedralize(surface.points, surface.triangles, target)
    report["tets"] = tm.report
    out = geo.MeshData(tm.points, tets=tm.tets, groups=_transfer_groups(surface, tm.points))
    return out.compact(), report


def _primitive(spec: Any, mesh: geo.MeshData, ls: float) -> dict[str, Any]:
    """An analytic obstacle: ``sphere`` (center, radius), ``plane`` (point, normal), ``box``
    (center, half, optional rotate), ``capsule`` (a, b, radius). ``shape: sphere`` alone
    fits the primitive to the body's mesh."""
    if isinstance(spec, str):
        if spec not in PRIMITIVES or mesh.points.size == 0:
            raise SceneError(f"shape {spec!r}: give one of {PRIMITIVES} with parameters")
        lo, hi = mesh.points.min(0), mesh.points.max(0)
        c = 0.5 * (lo + hi)
        if spec == "sphere":
            r = float(np.linalg.norm(mesh.points - c, axis=1).mean())
            return {"kind": "sphere", "center": c, "radius": r}
        if spec == "box":
            return {"kind": "box", "center": c, "half": 0.5 * (hi - lo)}
        raise SceneError(f"shape {spec!r} cannot be fitted to a mesh; give its parameters")
    if not isinstance(spec, Mapping) or len(spec) != 1:
        raise SceneError(f"shape: expected {{kind: params}}, got {spec!r}")
    ((kind, q),) = spec.items()
    if kind not in PRIMITIVES:
        raise SceneError(f"shape {kind!r}: use one of {PRIMITIVES}")
    out: dict[str, Any] = {"kind": kind}
    for key, value in q.items():
        if key in ("center", "point", "a", "b", "half"):
            out[key] = np.asarray(vector(value, length_scale=ls))
        elif key == "normal":
            out[key] = np.asarray([float(v) for v in value])
        elif key == "radius":
            out[key] = quantity(value, "length", length_scale=ls)
        elif key == "rotate":
            from .signals import rotation

            out["rotation"] = rotation(value)
        else:
            raise SceneError(f"shape {kind}: unknown parameter {key!r}")
    return out


def _rigid_mass(body: Body, entry: Mapping[str, Any], base: Path, ls: float, m: np.ndarray) -> None:
    if "collision" in entry:  # the simulation surface differs from the given mesh
        cm = geo.read_mesh(_rel(base, entry["collision"]), scale=ls)
        visual = Visual(body.points, body.triangles, "rigid")
        body.points, body.triangles = _apply(cm.points, m), cm.triangles
        body.groups = cm.groups
        body.visual = visual
    if "mass" in entry:
        body.mass = quantity(entry["mass"], "mass")
        com = entry.get("com")
        body.com = np.asarray(vector(com, length_scale=ls)) if com else body.points.mean(0)
        inertia = entry.get("inertia")
        if inertia is None:  # a solid of the mesh's shape scaled to the given mass
            body.inertia = _mesh_inertia(body, body.mass)
        elif isinstance(inertia, Mapping):
            g = {k: quantity(v, "inertia") for k, v in inertia.items()}
            body.inertia = np.array(
                [
                    [g["ixx"], g.get("ixy", 0.0), g.get("ixz", 0.0)],
                    [g.get("ixy", 0.0), g["iyy"], g.get("iyz", 0.0)],
                    [g.get("ixz", 0.0), g.get("iyz", 0.0), g["izz"]],
                ]
            )
        else:
            body.inertia = np.asarray(inertia, np.float64).reshape(3, 3)
        return
    surface = geo.check_surface(body.points, body.triangles)
    if not surface.watertight:
        raise SceneError("a rigid body without mass: needs a closed surface for its volume")
    body.mass = abs(surface.volume) * body.material.density
    body.inertia = _mesh_inertia(body, body.mass)


def _mesh_inertia(body: Body, mass: float) -> np.ndarray:
    import trimesh

    tm = trimesh.Trimesh(body.points, body.triangles, process=False)
    if tm.is_watertight and abs(tm.volume) > 0:
        tm.density = mass / abs(tm.volume)
        if body.com is None:
            body.com = np.asarray(tm.center_mass, np.float64)
        return np.asarray(tm.moment_inertia, np.float64)
    # an open surface: the inertia of its bounding box
    lo, hi = body.points.min(0), body.points.max(0)
    d = hi - lo
    if body.com is None:
        body.com = 0.5 * (lo + hi)
    return (
        mass / 12.0 * np.diag([d[1] ** 2 + d[2] ** 2, d[0] ** 2 + d[2] ** 2, d[0] ** 2 + d[1] ** 2])
    )


def _select(spec: Any, body: Body, ls: float) -> np.ndarray:
    """Vertex mask of a selection (section 1.3 of the scene format)."""
    n = body.points.shape[0]
    mask = np.zeros(n, bool)
    if spec is None:
        return mask
    if spec == "all":
        mask[:] = True
        return mask
    if isinstance(spec, Mapping):
        spec = [spec]
    p = body.points
    for item in spec:
        if item == "all":
            mask[:] = True
        elif not isinstance(item, Mapping) or len(item) != 1:
            raise SceneError(
                f"selection entry {item!r}: expected one of group, box, plane, "
                "sphere, vertices, all"
            )
        elif "group" in item:
            name = str(item["group"])
            if name not in body.groups:
                raise SceneError(f"no group {name!r}; the mesh has {sorted(body.groups)}")
            mask[body.groups[name]] = True
        elif "box" in item:
            lo = np.asarray(vector(item["box"]["min"], length_scale=ls))
            hi = np.asarray(vector(item["box"]["max"], length_scale=ls))
            mask |= ((p >= lo) & (p <= hi)).all(1)
        elif "plane" in item:
            q = item["plane"]
            point = np.asarray(vector(q["point"], length_scale=ls))
            normal = np.asarray([float(v) for v in q["normal"]])
            normal /= np.linalg.norm(normal)
            below = quantity(q.get("below", 0.0), "length", length_scale=ls)
            tol = max(below, 1e-9 * float(np.abs(p).max(initial=1.0)))
            mask |= (
                ((p - point) @ normal) <= tol
                if "below" in q
                else np.abs((p - point) @ normal) <= tol
            )
        elif "sphere" in item:
            c = np.asarray(vector(item["sphere"]["center"], length_scale=ls))
            r = quantity(item["sphere"]["radius"], "length", length_scale=ls)
            mask |= np.linalg.norm(p - c, axis=1) <= r
        elif "vertices" in item:
            ids = np.asarray(item["vertices"], np.int64)
            if ids.size and (ids.min() < 0 or ids.max() >= n):
                raise SceneError(f"vertex ids out of range 0..{n - 1}")
            mask[ids] = True
        else:
            raise SceneError(f"unknown selection {sorted(item)}")
    return mask


def _contact(spec: Mapping[str, Any], ls: float) -> Contact:
    c = Contact()
    if "radius" in spec and spec["radius"] != "auto":
        c.radius = quantity(spec["radius"], "length", length_scale=ls)
    c.stiffness = float(spec.get("stiffness", c.stiffness))
    c.friction = float(spec.get("friction", c.friction))
    c.self_contact = bool(spec.get("self", True))
    if "obstacle_stiffness" in spec:
        c.obstacle_stiffness = float(spec["obstacle_stiffness"])
    for p in spec.get("pairs") or []:
        if isinstance(p, Mapping):
            a, b = p["bodies"]
            c.pairs.append(
                ContactPair((str(a), str(b)), None if "friction" not in p else float(p["friction"]))
            )
        else:
            a, b = p
            c.pairs.append(ContactPair((str(a), str(b))))
    return c


def _loads(spec: Mapping[str, Any], scene: Scene, ls: float) -> list[Load]:
    out = []
    for p in spec.get("pressure") or []:
        body = scene.body(str(p["body"]))
        mask = _select(p.get("select", "all"), body, ls)
        out.append(
            Load("pressure", signal(p["value"], "pressure"), body.name, np.flatnonzero(mask))
        )
    for f in spec.get("frame_acceleration") or []:
        sig = signal(
            f.get("value", {k: f[k] for k in ("signal", "params", "keyframes") if k in f}),
            "acceleration",
        )
        d = np.asarray([float(v) for v in f.get("direction", [1, 0, 0])])
        out.append(Load("frame_acceleration", sig, direction=d / np.linalg.norm(d)))
    for f in spec.get("point") or []:
        body = scene.body(str(f["body"]))
        mask = _select(f.get("select", "all"), body, ls)
        force = np.asarray([quantity(v, "force") for v in f["force"]])
        scale = signal(f.get("scale", 1.0), None)
        out.append(Load("point", scale, body.name, np.flatnonzero(mask), force))
    unknown = set(spec) - {"pressure", "frame_acceleration", "point"}
    if unknown:
        raise SceneError(f"loads: unknown keys {sorted(unknown)}")
    return out


def _check_attach(scene: Scene) -> None:
    targets = {b.name for b in scene.bodies if b.role == "rigid"} | {k.name for k in scene.links}
    for b in scene.bodies:
        for a in b.attach:
            if a.to not in targets:
                raise SceneError(
                    f"{scene.path.name}: {b.name}: attach.to {a.to!r} is not a rigid body or "
                    f"link ({', '.join(sorted(targets)) or 'none'})"
                )
