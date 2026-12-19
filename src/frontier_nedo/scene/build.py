# SPDX-License-Identifier: Apache-2.0
"""A scene becomes a NeDO :class:`~frontier_nedo.problem.Problem`: bodies, terms, controls.

Every role maps onto existing energy terms (section 1.1 of the scene format):
solids :class:`~frontier_nedo.energy.SolidHyperelastic`, shells
:class:`~frontier_nedo.energy.MembraneNeoHookean` and :class:`~frontier_nedo.energy.HingeBending`,
rods :class:`~frontier_nedo.energy.RodElastic`, rigid bodies and links
:class:`~frontier_nedo.joints.RigidFrames` with :class:`~frontier_nedo.joints.LinearTies`,
joints :class:`~frontier_nedo.joints.JointTerms`, contact
:class:`~frontier_nedo.contact.PairContact` (restricted to the scene's body pairs) and
:class:`~frontier_nedo.contact.ObstacleContact`, loads
:class:`~frontier_nedo.energy.FrameAcceleration`, :class:`~frontier_nedo.energy.PointLoads`
and :class:`~frontier_nedo.pressure.SurfacePressureLoad`.
"""

from __future__ import annotations

import fnmatch
import math
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import torch

from .. import joints as jt
from ..contact import Obstacle, ObstacleContact, PairContact
from ..energy import (
    FrameAcceleration,
    HingeBending,
    MembraneNeoHookean,
    PointLoads,
    RodElastic,
    SolidHyperelastic,
    stable_lame,
)
from ..mesh import Body as MeshBody
from ..mesh import Scene as MeshScene
from ..problem import Problem
from .materials import Material, material
from .model import Body, Joint, Link, Scene, SceneError, Shape
from .signals import Motion

COLLISION_MASS = 0.01  # share of a rigid body's mass on its collision vertices


@dataclass
class Rigid:
    """A rigid body or link as frame vertices plus collision vertices, in the mesh scene."""

    name: str
    mass: float
    com: np.ndarray
    axes: torch.Tensor
    half: torch.Tensor
    frame: torch.Tensor = field(default_factory=lambda: torch.empty(0, dtype=torch.long))
    collision: torch.Tensor = field(default_factory=lambda: torch.empty(0, dtype=torch.long))

    def weights(self, points: np.ndarray) -> torch.Tensor:
        """(P, 6) weights of world points (at rest) on this body's frame vertices."""
        return jt.frame_weights(
            torch.from_numpy(np.asarray(points, np.float64)),
            torch.from_numpy(self.com),
            self.axes,
            self.half,
        )


@dataclass
class VisualMap:
    """A visual mesh carried by scene vertices (:class:`frontier.solvers.geometry.Embedding`)."""

    name: str
    index: np.ndarray  # (V, k) scene vertex ids
    weights: np.ndarray  # (V, k)
    offset: np.ndarray | None  # (V, 3) in the carrying triangle's frame
    triangles: np.ndarray  # (F, 3) of the visual mesh
    source: str = ""

    def apply(self, x: np.ndarray) -> np.ndarray:
        from frontier.solvers.geometry import Embedding

        return Embedding(self.index, self.weights, self.offset).apply(x)


class ScenePairContact(PairContact):
    """Pair contact limited to allowed body pairs (``allowed[a, b]``) and to the segments of
    rods (the struts of rigid frames never collide)."""

    displacement = True

    def __init__(
        self,
        scene: MeshScene,
        *,
        allowed: torch.Tensor,
        segments: torch.Tensor,
        label: str,
        **kwargs: Any,
    ) -> None:
        super().__init__(scene, **kwargs)
        self.allowed = allowed.to(scene.rest.device)
        self.segments = segments.to(scene.rest.device)
        tri_v = self.triangles.unique() if self.triangles.numel() else self.triangles.new_empty(0)
        self.points = torch.cat((tri_v, self.segments.unique())).unique()
        self.name = f"pair_contact/{label}"

    def detect(self, x: torch.Tensor) -> None:
        super().detect(x)
        bid = self.scene.body_id
        v, f = self.vt
        if v.numel():
            keep = self.allowed[bid[v], bid[self.triangles[f, 0]]]
            self.vt = (v[keep], f[keep])
        a, b = self.ss
        if a.numel():
            keep = self.allowed[bid[self.segments[a, 0]], bid[self.segments[b, 0]]]
            self.ss = (a[keep], b[keep])


def build_problem_from_scene(scene: Scene, **overrides: Any) -> Problem:
    """The NeDO problem of ``scene``. Overrides: ``steps``, ``dt``, ``device``, ``dtype``,
    ``displacement``, ``reference`` (``newton`` | ``lbfgs``), ``contact`` (a mapping merged
    into the contact settings), ``materials`` (``{body: material}``), ``penalty``."""
    known = {
        "steps",
        "dt",
        "device",
        "dtype",
        "displacement",
        "reference",
        "contact",
        "materials",
        "penalty",
    }
    unknown = set(overrides) - known
    if unknown:
        raise SceneError(f"unknown overrides {sorted(unknown)}; use {sorted(known)}")
    return _Builder(scene, overrides).build()


class _Builder:
    def __init__(self, scene: Scene, overrides: dict[str, Any]) -> None:
        self.scene = scene
        self.device = torch.device(overrides.get("device", "cpu"))
        self.dtype: torch.dtype = overrides.get("dtype", torch.float32)
        self.dt = float(overrides.get("dt", scene.dt))
        self.steps = int(overrides.get("steps", scene.steps))
        self.penalty = float(overrides.get("penalty", scene.penalty))
        self.reference = str(overrides.get("reference", scene.solver.get("reference", "newton")))
        self.displacement = bool(overrides.get("displacement", False))
        self.contact_over = dict(overrides.get("contact") or {})
        self.materials = {
            k: material(v) if not isinstance(v, Material) else v
            for k, v in (overrides.get("materials") or {}).items()
        }
        self.bodies: list[MeshBody] = []
        self.roles: list[str] = []  # per mesh body
        self.names: list[str] = []
        self.motions: list[Motion | None] = []
        self.rigids: dict[str, Rigid] = {}
        self.visuals: list[VisualMap] = []
        self.offset = 0
        self.ties: list[tuple[list[int], list[float], float]] = []
        self.rod_segments: list[torch.Tensor] = []
        self.joint_coords: list[jt.JointCoordinate] = []
        self.starts: dict[str, int] = {}
        self.fixed: dict[str, np.ndarray] = {}

    # -- bodies --------------------------------------------------------------------------------

    def _add(self, body: MeshBody, role: str, motion: Motion | None) -> int:
        self.bodies.append(body)
        self.roles.append(role)
        self.names.append(body.name)
        self.motions.append(motion)
        start = self.offset
        self.offset += body.vertex_count
        return start

    def _t(self, a: np.ndarray, dtype: torch.dtype | None = None) -> torch.Tensor:
        return torch.as_tensor(np.array(a), dtype=dtype or self.dtype, device=self.device)

    def _long(self, a: np.ndarray) -> torch.Tensor:
        return torch.as_tensor(np.array(a), dtype=torch.long, device=self.device)

    def _deformable(self, b: Body) -> None:
        mat = self.materials.get(b.name, b.material)
        density = mat.density
        if b.role == "shell":
            if mat.thickness is None:
                raise SceneError(f"{b.name}: a shell material needs thickness")
            density *= mat.thickness
        elif b.role == "rod":
            assert b.radius is not None
            density *= math.pi * b.radius**2
        pinned = (
            b.fixed
            | b.pinned
            | (
                np.ones(len(b.points), bool)
                if b.role == "obstacle"
                else np.zeros(len(b.points), bool)
            )
        )
        body = MeshBody(
            b.name,
            self._t(b.points),
            triangles=self._long(b.triangles) if b.triangles.size else None,
            tets=self._long(b.tets) if b.tets.size else None,
            segments=self._long(b.segments) if b.segments.size else None,
            pinned=torch.as_tensor(pinned, device=self.device),
            density=density,
            thickness=mat.thickness or 1.0,
            tags={k: self._long(v) for k, v in b.groups.items()},
        )
        # fixed vertices stay at rest; pinned ones follow the motion
        start = self._add(body, b.role, b.motion)
        self.starts[b.name] = start
        self.fixed[b.name] = b.fixed.copy()
        if b.role == "rod":
            self.rod_segments.append(body.segments + start)

    def _rigid(
        self,
        name: str,
        mass: float,
        com: np.ndarray,
        inertia: np.ndarray,
        shapes: list[tuple[np.ndarray, np.ndarray]],
        pinned: bool,
        motion: Motion | None,
    ) -> Rigid:
        pts = np.concatenate([p for p, _ in shapes]) if shapes else np.empty((0, 3))
        size = float(np.linalg.norm(pts.max(0) - pts.min(0))) if len(pts) else 0.0
        inertia_t = torch.from_numpy(np.asarray(inertia, np.float64))
        axes, half = jt.frame_layout(mass, inertia_t, max(0.05 * size, 1e-3))
        frame = jt.frame_points(torch.from_numpy(com), axes, half).numpy()
        tris, off = [], jt.FRAME
        for p, f in shapes:
            tris.append(f + off)
            off += len(p)
        n_col = len(pts)
        masses = np.full(jt.FRAME + n_col, 0.0)
        share = COLLISION_MASS if n_col else 0.0
        masses[: jt.FRAME] = (1 - share) * mass / jt.FRAME
        if n_col:
            masses[jt.FRAME :] = share * mass / n_col
        # graph edges: frame struts, and every collision vertex to its nearest frame vertex
        struts = jt.FRAME_PAIRS.numpy()
        if n_col:
            near = np.linalg.norm(pts[:, None] - frame[None], axis=-1).argmin(1)
            tether = np.stack([np.arange(n_col) + jt.FRAME, near], 1)
            struts = np.concatenate([struts, tether])
        body = MeshBody(
            name,
            self._t(np.concatenate([frame, pts])),
            triangles=self._long(np.concatenate(tris)) if tris else None,
            segments=self._long(struts),
            pinned=torch.full((jt.FRAME + n_col,), pinned, dtype=torch.bool, device=self.device),
            masses=self._t(masses),
        )
        start = self._add(body, "rigid", motion)
        r = Rigid(
            name,
            mass,
            np.asarray(com, np.float64),
            axes,
            half,
            torch.arange(start, start + jt.FRAME),
            torch.arange(start + jt.FRAME, start + jt.FRAME + n_col),
        )
        self.rigids[name] = r
        if n_col and not pinned:
            w = r.weights(pts)
            k = self.penalty * (mass / jt.FRAME) / self.dt**2
            for i, row in enumerate(w.tolist()):
                self.ties.append(
                    ([int(r.collision[i])] + r.frame.tolist(), [1.0] + [-v for v in row], k)
                )
        return r

    def _rigid_body(self, b: Body) -> None:
        assert b.mass is not None and b.com is not None and b.inertia is not None
        pinned = bool(b.fixed.any() or b.pinned.any() or b.motion is not None)
        r = self._rigid(
            b.name, b.mass, b.com, b.inertia, [(b.points, b.triangles)], pinned, b.motion
        )
        if b.visual is not None:
            self.visuals.append(
                self._rigid_visual(b.name, r, b.visual.points, b.visual.triangles, b.visual.source)
            )

    def _rigid_visual(
        self, name: str, r: Rigid, pts: np.ndarray, tris: np.ndarray, source: str = ""
    ) -> VisualMap:
        w = r.weights(pts).numpy()
        index = np.broadcast_to(r.frame.numpy(), w.shape).copy()
        return VisualMap(name, index, w, None, tris, source)

    def _link(self, link: Link) -> None:
        shapes = [(s.points, s.triangles) for s in link.collision]
        r = self._rigid(
            link.name, max(link.mass, 1e-6), link.com, link.inertia, shapes, link.fixed, link.motion
        )
        vis = [s for s in link.visual]
        if vis:
            pts, tris, off = [], [], 0
            for s in vis:
                pts.append(s.points)
                tris.append(s.triangles + off)
                off += len(s.points)
            self.visuals.append(
                self._rigid_visual(link.name, r, np.concatenate(pts), np.concatenate(tris))
            )

    # -- joints and attachments ----------------------------------------------------------------

    def _anchor(self, j: Joint) -> Rigid:
        """A pinned frame standing for the world at a joint whose parent is the world."""
        child = self.rigids[j.child]
        size = float(child.half.mean())
        inertia = np.eye(3) * (2.0 / 3.0) * size**2  # half lengths = size for mass 1
        return self._rigid(f"{j.name}/world", 1.0, j.origin.copy(), inertia, [], True, None)

    def _joint(self, j: Joint) -> None:
        if j.type == "free":
            return
        b = self.rigids.get(j.child)
        if b is None:
            raise SceneError(f"joint {j.name}: no link {j.child!r}")
        a = self.rigids[j.parent] if j.parent is not None else self._anchor(j)
        length = 0.5 * (float(a.half.mean()) + float(b.half.mean()))
        mass = min(a.mass, b.mass) if j.parent is not None else b.mass
        kc = self.penalty * mass / self.dt**2
        o, n = j.origin, j.axis / np.linalg.norm(j.axis)
        m1 = np.cross(n, [1.0, 0.0, 0.0] if abs(n[0]) < 0.9 else [0.0, 1.0, 0.0])
        m1 /= np.linalg.norm(m1)
        m2 = np.cross(n, m1)
        pts = np.stack([o, o + length * n, o + length * m1, o + length * m2])
        wa, wb = a.weights(pts), b.weights(pts)  # (4, 6)
        index = a.frame.tolist() + b.frame.tolist()

        def tie(row_a: torch.Tensor, row_b: torch.Tensor, k: float) -> None:
            self.ties.append((index, row_a.tolist() + (-row_b).tolist(), k))

        zero = torch.zeros(jt.FRAME, dtype=torch.float64)
        if j.type in ("fixed", "revolute", "continuous", "spherical"):
            tie(wa[0], wb[0], kc)  # the joint origin is shared
        if j.type in ("fixed", "revolute", "continuous"):
            tie(wa[1], wb[1], kc)  # a second point on the axis
        if j.type == "fixed":
            tie(wa[2], wb[2], kc)
        if j.type == "prismatic":  # no relative rotation: the directions both carry agree
            for k in (1, 2):
                tie(wa[k] - wa[0], wb[k] - wb[0], kc)
        if j.type == "fixed":
            return

        def row(wa_: torch.Tensor, wb_: torch.Tensor) -> torch.Tensor:
            return torch.cat((wa_, wb_)) / length

        rows = {
            "axis_a": row(wa[1] - wa[0], zero),
            "axis_b": row(zero, wb[1] - wb[0]),
            "ref_a": row(wa[2] - wa[0], zero),
            "ref_b": row(zero, wb[2] - wb[0]),
            "ref2_a": row(wa[3] - wa[0], zero),
            "ref2_b": row(zero, wb[3] - wb[0]),
            "offset": torch.cat((-wa[0], wb[0])),
        }
        angular = j.type != "prismatic"
        coord = jt.JointCoordinate(
            name=j.name,
            kind=j.type,
            index=torch.tensor(index, dtype=torch.long),
            rows={k: v.to(torch.float64) for k, v in rows.items()},
            length=1.0,  # direction rows are already divided by the lever
            stiffness=j.stiffness,
            damping=j.damping,
            rest=j.rest,
            lower=j.lower,
            upper=j.upper,
            swing=j.swing,
            limit_stiffness=jt.limit_stiffness(kc, length, angular),
            constraint_stiffness=kc,
            control=f"joint_target/{j.name}" if j.target is not None else "",
        )
        self.joint_coords.append(coord)

    def _attach(self, b: Body) -> None:
        start = self.starts[b.name]
        mat = self.materials.get(b.name, b.material)
        for a in b.attach:
            r = self.rigids[a.to]
            w = r.weights(b.points[a.vertices])
            body = self.bodies[self.names.index(b.name)]
            mass = body.vertex_mass().double().cpu().numpy()[a.vertices]
            for i, (v, row) in enumerate(zip(a.vertices.tolist(), w.tolist(), strict=True)):
                k = a.stiffness
                if k is None:
                    k = max(self.penalty * float(mass[i]) / self.dt**2, 10.0 * mat.young * 1e-3)
                self.ties.append(([start + v] + r.frame.tolist(), [1.0] + [-x for x in row], k))

    # -- terms ---------------------------------------------------------------------------------

    def _material_terms(self, mesh: MeshScene) -> list[Any]:
        terms: list[Any] = []
        for i, (body, role) in enumerate(zip(self.bodies, self.roles, strict=True)):
            spec = next((b for b in self.scene.bodies if b.name == body.name), None)
            if spec is None or role in ("rigid", "obstacle"):
                continue
            mat = self.materials.get(body.name, spec.material)
            off = mesh.offsets[i]
            if role == "solid":
                if mat.model == "mooney_rivlin":
                    terms.append(
                        SolidHyperelastic(
                            mesh,
                            body.tets + off,
                            model="mooney_rivlin",
                            c10=mat.c10,
                            c01=mat.c01,
                            kappa=mat.kappa,
                        )
                    )
                else:
                    mu, lam = stable_lame(mat.young, mat.poisson)
                    terms.append(SolidHyperelastic(mesh, body.tets + off, mu=mu, lam=lam))
            elif role == "shell":
                t = float(mat.thickness or 0.0)
                mu, lam = stable_lame(mat.young * t, mat.poisson, membrane=True)
                terms.append(MembraneNeoHookean(mesh, body.triangles + off, mu, lam))
                k_bend = mat.young * t**3 / (12.0 * (1.0 - mat.poisson**2))
                terms.append(HingeBending(mesh, body.triangles + off, k_bend))
            elif role == "rod":
                r = float(spec.radius or 0.0)
                area, second = math.pi * r * r, 0.25 * math.pi * r**4
                terms.append(
                    RodElastic(mesh, body.segments + off, mat.young * area, mat.young * second)
                )
        return terms

    def _edge(self, mesh: MeshScene) -> float:
        """Median edge of the deformable bodies (of every surface when there are none)."""
        from ..mesh import unique_edges

        lengths = []
        for body, role in zip(self.bodies, self.roles, strict=True):
            if role in ("rigid", "obstacle") and any(
                r in ("solid", "shell", "rod") for r in self.roles
            ):
                continue
            cells = torch.cat(
                [
                    unique_edges(c)
                    for c in (
                        body.triangles,
                        body.tets,
                        body.segments if role == "rod" else body.segments[:0],
                    )
                    if c.numel()
                ]
                or [body.segments.new_empty((0, 2))]
            )
            if cells.numel():
                e = body.rest[cells[:, 1]] - body.rest[cells[:, 0]]
                lengths.append(e.norm(dim=-1).double().cpu())
        if not lengths:
            return 0.01
        return float(torch.cat(lengths).median())

    def _contacts(self, mesh: MeshScene) -> tuple[list[Any], list[Obstacle]]:
        c = self.scene.contact
        over = self.contact_over
        stiffness = float(over.get("stiffness", c.stiffness))
        friction = float(over.get("friction", c.friction))
        radius = over.get("radius", c.radius)
        radius = float(radius) if radius is not None else 0.25 * self._edge(mesh)
        nb = len(self.bodies)
        collides = torch.tensor(
            [
                role != "rigid" or bool(self.rigids[n].collision.numel())
                for n, role in zip(self.names, self.roles, strict=True)
            ]
        )
        groups: dict[float, torch.Tensor] = {}
        if c.pairs:
            for p in c.pairs:
                a = [i for i, n in enumerate(self.names) if fnmatch.fnmatch(n, p.bodies[0])]
                b = [i for i, n in enumerate(self.names) if fnmatch.fnmatch(n, p.bodies[1])]
                if not a or not b:
                    raise SceneError(f"contact pair {list(p.bodies)}: no such bodies")
                mu = friction if p.friction is None else p.friction
                m = groups.setdefault(mu, torch.zeros(nb, nb, dtype=torch.bool))
                for i in a:
                    for k in b:
                        m[i, k] = m[k, i] = True
        else:
            groups[friction] = torch.ones(nb, nb, dtype=torch.bool)
        # bodies of one assembly joined by a joint never collide with each other
        joined = [(j.parent, j.child) for j in self.scene.joints if j.parent is not None]
        terms: list[Any] = []
        segs = (
            torch.cat(self.rod_segments)
            if self.rod_segments
            else torch.empty((0, 2), dtype=torch.long, device=self.device)
        )
        for k, (mu, allowed) in enumerate(sorted(groups.items())):
            allowed = allowed & collides[:, None] & collides[None, :]
            for i, role in enumerate(self.roles):
                if role == "obstacle" or role == "rigid" or not c.self_contact:
                    allowed[i, i] = False
            for pa, pb in joined:
                if pa in self.names and pb in self.names:
                    ia, ib = self.names.index(pa), self.names.index(pb)
                    allowed[ia, ib] = allowed[ib, ia] = False
            pinned_pair = torch.tensor([r == "obstacle" for r in self.roles])
            allowed &= ~(pinned_pair[:, None] & pinned_pair[None, :])
            if allowed.any():
                terms.append(
                    ScenePairContact(
                        mesh,
                        allowed=allowed,
                        segments=segs,
                        label=str(k),
                        radius=radius,
                        query_radius=2.0 * radius,
                        stiffness=stiffness,
                        friction=mu,
                    )
                )
        obstacles = []
        movable = torch.nonzero(~mesh.pinned).flatten()
        for b in self.scene.bodies:
            if b.role != "obstacle" or b.shape is None:
                continue
            q = dict(b.shape)
            kind = q.pop("kind")
            params = {
                k: (
                    torch.as_tensor(v, dtype=self.dtype, device=self.device)
                    if isinstance(v, np.ndarray)
                    else float(v)
                )
                for k, v in q.items()
            }
            obstacles.append(Obstacle(b.name, kind, params))
        if obstacles and movable.numel():
            terms.append(
                ObstacleContact(
                    obstacles,
                    movable,
                    radius=radius,
                    stiffness=float(
                        over.get("obstacle_stiffness", c.obstacle_stiffness or stiffness)
                    ),
                    friction=friction,
                )
            )
        return terms, obstacles

    def _loads(self, mesh: MeshScene) -> tuple[list[Any], dict[str, Callable[[float], Any]]]:
        from ..pressure import CallbackPressure, SurfacePressureLoad

        terms: list[Any] = []
        controls: dict[str, Callable[[float], Any]] = {}
        for k, load in enumerate(self.scene.loads):
            key = f"{load.kind}/{k}"
            if load.kind == "frame_acceleration":
                assert load.direction is not None
                terms.append(FrameAcceleration(mesh, tuple(load.direction.tolist()), control=key))
                controls[key] = load.value.at
            elif load.kind == "point":
                assert load.body is not None and load.vertices is not None
                assert load.direction is not None
                i = self.names.index(load.body)
                v = self._long(load.vertices) + mesh.offsets[i]
                force = self._t(np.broadcast_to(load.direction, (len(load.vertices), 3)))
                terms.append(_ScaledPointLoads(v, force, key))
                controls[key] = load.value.at
            elif load.kind == "pressure":
                assert load.body is not None and load.vertices is not None
                i = self.names.index(load.body)
                body = self.bodies[i]
                sel = torch.zeros(body.vertex_count, dtype=torch.bool, device=self.device)
                sel[self._long(load.vertices)] = True
                tris = body.triangles[sel[body.triangles].all(1)] + mesh.offsets[i]

                def fn(
                    c: torch.Tensor, n: torch.Tensor, ctl: dict[str, Any], key=key
                ) -> torch.Tensor:
                    return torch.full((c.shape[0],), float(ctl.get(key, 0.0)), device=c.device)

                terms.append(SurfacePressureLoad(mesh, tris, CallbackPressure(fn)))
                controls[key] = load.value.at
        for j in self.scene.joints:
            if j.target is not None:
                controls[f"joint_target/{j.name}"] = j.target.at
        return terms, controls

    # -- the problem ---------------------------------------------------------------------------

    def build(self) -> Problem:
        s = self.scene
        for b in s.bodies:
            if b.role == "rigid":
                self._rigid_body(b)
            else:
                self._deformable(b)
        for link in s.links:
            self._link(link)
        if not self.bodies:
            raise SceneError(f"{s.path.name}: the scene has no bodies")
        for j in s.joints:
            self._joint(j)
        for b in s.bodies:
            if b.attach:
                self._attach(b)
        mesh = MeshScene(self.bodies)
        terms: list[Any] = self._material_terms(mesh)
        frames = [r.frame for r in self.rigids.values()]
        if frames:
            k = torch.tensor(
                [self.penalty * (r.mass / jt.FRAME) / self.dt**2 for r in self.rigids.values()],
                dtype=torch.float64,
            )
            terms.append(jt.RigidFrames(torch.stack(frames).to(self.device), mesh.rest, k))
        if self.ties:
            width = max(len(i) for i, _, _ in self.ties)
            idx = torch.zeros((len(self.ties), width), dtype=torch.long)
            w = torch.zeros((len(self.ties), width), dtype=torch.float64)
            for r, (i, wt, _) in enumerate(self.ties):
                idx[r, : len(i)] = torch.tensor(i)
                w[r, : len(wt)] = torch.tensor(wt, dtype=torch.float64)
            k = torch.tensor([t[2] for t in self.ties], dtype=torch.float64)
            terms.append(jt.LinearTies(idx.to(self.device), w, k, mesh.rest))
        if self.joint_coords:
            terms.append(jt.JointTerms(self.joint_coords))
        contact_terms, obstacles = self._contacts(mesh)
        terms += contact_terms
        load_terms, control_fns = self._loads(mesh)
        terms += load_terms
        for b in s.bodies:
            if b.visual is not None and b.role != "rigid":
                self.visuals.append(self._visual(b, mesh))

        rest = mesh.rest
        pinned_ids = torch.nonzero(mesh.pinned).flatten()
        rest_pinned = rest[pinned_ids].double().cpu().numpy()
        owner = mesh.body_id[pinned_ids].cpu().numpy()
        motions = self.motions
        obstacle_motion = {
            b.name: b.motion
            for b in s.bodies
            if b.role == "obstacle" and b.shape is not None and b.motion
        }

        def pinned_targets(t: float) -> torch.Tensor:
            out = rest_pinned.copy()
            for i, m in enumerate(motions):
                if m is None:
                    continue
                sel = owner == i
                if not sel.any():
                    continue
                fixed = self.fixed.get(self.names[i])
                if fixed is not None and fixed.any():
                    local = pinned_ids[torch.as_tensor(sel)].cpu().numpy() - mesh.offsets[i]
                    sel_idx = np.flatnonzero(sel)
                    if fixed is not None:
                        sel_idx = sel_idx[~fixed[local]]  # fixed vertices stay at rest
                    sel = np.zeros_like(sel)
                    sel[sel_idx] = True
                x = m.at(t)
                out[sel] = rest_pinned[sel] @ x[:3, :3].T + x[:3, 3]
            return torch.as_tensor(out, dtype=rest.dtype, device=rest.device)

        def controls(t: float) -> dict[str, Any]:
            values: dict[str, Any] = {k: fn(t) for k, fn in control_fns.items()}
            for name, m in obstacle_motion.items():
                assert m is not None
                values[f"obstacle_offset/{name}"] = torch.as_tensor(
                    m.at(t)[:3, 3], dtype=rest.dtype, device=rest.device
                )
            return values

        has_motion = any(m is not None for m in motions)
        problem = Problem(
            s.name,
            mesh,
            terms,
            dt=self.dt,
            steps=self.steps,
            gravity=s.gravity,
            pinned_targets=pinned_targets if has_motion else None,
            controls=controls if (control_fns or obstacle_motion) else None,
            obstacles=obstacles,
            newton_reference=self.reference == "newton",
            meta={"domain": "scene", "units": "SI", "scene": str(s.path)},
        )
        if self.displacement:
            problem.use_displacement()
        problem.__dict__["visuals"] = self.visuals
        problem.__dict__["rigids"] = self.rigids
        return problem

    def _visual(self, b: Body, mesh: MeshScene) -> VisualMap:
        from frontier.solvers import geometry as geo

        assert b.visual is not None
        i = self.names.index(b.name)
        body = self.bodies[i]
        off = mesh.offsets[i]
        rest = body.rest.double().cpu().numpy()
        skin = b.visual.skin
        if skin == "rigid":
            raise SceneError(f"{b.name}: skin: rigid is for rigid bodies and links")
        if skin in ("auto", "tets") and body.tets.numel():
            emb = geo.embed_in_tets(b.visual.points, rest, body.tets.cpu().numpy())
        elif body.triangles.numel():
            emb = geo.embed_on_surface(b.visual.points, rest, body.triangles.cpu().numpy())
        else:
            raise SceneError(f"{b.name}: a visual mesh needs tets or triangles to ride on")
        return VisualMap(
            b.name, emb.index + off, emb.weights, emb.offset, b.visual.triangles, b.visual.source
        )


class _ScaledPointLoads(PointLoads):
    """Point forces times a scalar control (a load ramp)."""

    displacement = True

    def __init__(self, vertices: torch.Tensor, force: torch.Tensor, control: str) -> None:
        super().__init__(vertices, force)
        self.control = control
        self.name = f"loads/{control}"

    def energy(self, x: torch.Tensor, ctx: Any) -> torch.Tensor:
        scale = float(ctx.controls.get(self.control, 1.0))
        return -scale * (x[self.vertices] * self.force.to(x.dtype)).sum()


def visual_positions(problem: Problem, x: torch.Tensor | np.ndarray) -> dict[str, np.ndarray]:
    """Positions (V, 3) of every visual mesh for vertex positions ``x`` (N, 3)."""
    pts = x.detach().double().cpu().numpy() if isinstance(x, torch.Tensor) else np.asarray(x)
    return {v.name: v.apply(pts) for v in problem.__dict__.get("visuals", [])}


def visual_frames(problem: Problem, frames: Any) -> dict[str, np.ndarray]:
    """``{body: (T, V, 3)}`` visual positions for positions per frame (T, N, 3)."""
    maps: list[VisualMap] = problem.__dict__.get("visuals", [])
    arr = np.stack(
        [
            np.asarray(f.detach().cpu().double() if isinstance(f, torch.Tensor) else f)
            for f in frames
        ]
    )
    return {v.name: np.stack([v.apply(f) for f in arr]) for v in maps}


def visual_meshes(problem: Problem) -> dict[str, np.ndarray]:
    """Triangles of every visual mesh, by name."""
    return {v.name: v.triangles for v in problem.__dict__.get("visuals", [])}


def shape_points(shapes: list[Shape]) -> int:
    return sum(len(s.points) for s in shapes)
