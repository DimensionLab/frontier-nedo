# SPDX-License-Identifier: Apache-2.0
"""What a scene file describes, after import: SI units, world coordinates, NumPy arrays."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from .materials import Material
from .signals import Motion, Signal

ROLES = ("solid", "shell", "rod", "rigid", "obstacle")
PRIMITIVES = ("sphere", "plane", "box", "capsule")


class SceneError(ValueError):
    """A scene file that cannot be used; the message names the file and the entry."""


def _empty(k: int) -> np.ndarray:
    return np.empty((0, k), np.int64)


@dataclass
class Visual:
    """A mesh drawn instead of the simulation mesh, carried by it (``skin``)."""

    points: np.ndarray  # (V, 3) m, world at rest
    triangles: np.ndarray  # (F, 3)
    skin: str = "auto"  # auto | tets | surface | rigid
    source: str = ""


@dataclass
class Attach:
    """Vertices of a body bound to a rigid body or link (``to``)."""

    to: str
    vertices: np.ndarray  # ids in the body
    stiffness: float | None = None  # N/m per vertex; None: automatic


@dataclass
class Shape:
    """A primitive or mesh of a link, in world coordinates at rest."""

    kind: str  # mesh | box | sphere | capsule | cylinder | ellipsoid | plane
    points: np.ndarray  # (N, 3) tessellated surface, m
    triangles: np.ndarray


@dataclass
class Body:
    name: str
    role: str
    points: np.ndarray  # (N, 3) m
    tets: np.ndarray = field(default_factory=lambda: _empty(4))
    triangles: np.ndarray = field(default_factory=lambda: _empty(3))
    segments: np.ndarray = field(default_factory=lambda: _empty(2))
    groups: dict[str, np.ndarray] = field(default_factory=dict)
    material: Material = field(default_factory=Material)
    fixed: np.ndarray = field(default_factory=lambda: np.zeros(0, bool))
    pinned: np.ndarray = field(default_factory=lambda: np.zeros(0, bool))
    motion: Motion | None = None
    visual: Visual | None = None
    mass: float | None = None  # rigid: kg
    com: np.ndarray | None = None  # rigid: (3,) m
    inertia: np.ndarray | None = None  # rigid: (3, 3) kg m^2 about the COM, world axes
    attach: list[Attach] = field(default_factory=list)
    shape: dict[str, Any] | None = None  # obstacle primitive: {kind: params} in SI
    radius: float | None = None  # rod
    report: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        n = self.points.shape[0]
        if self.fixed.shape[0] != n:
            self.fixed = np.zeros(n, bool)
        if self.pinned.shape[0] != n:
            self.pinned = np.zeros(n, bool)


@dataclass
class Link:
    """A rigid link of an articulated assembly."""

    name: str  # "<assembly>/<link>"
    mass: float
    com: np.ndarray  # (3,) world at rest
    inertia: np.ndarray  # (3, 3) about the COM, world axes
    pose: np.ndarray  # (4, 4) world transform of the link frame at rest
    collision: list[Shape] = field(default_factory=list)
    visual: list[Shape] = field(default_factory=list)
    assembly: str = ""
    fixed: bool = False  # the base of an assembly with base: fixed
    motion: Motion | None = None


@dataclass
class Joint:
    name: str  # "<assembly>/<joint>"
    type: str  # fixed | revolute | continuous | prismatic | spherical | free
    parent: str | None
    child: str
    origin: np.ndarray  # (3,) world at rest
    axis: np.ndarray  # (3,) world, unit
    lower: float | None = None
    upper: float | None = None
    swing: float | None = None
    stiffness: float = 0.0
    damping: float = 0.0
    rest: float = 0.0
    target: Signal | None = None


@dataclass
class ContactPair:
    bodies: tuple[str, str]  # names or globs
    friction: float | None = None


@dataclass
class Contact:
    radius: float | None = None  # m; None: automatic
    stiffness: float = 1e5
    friction: float = 0.3
    self_contact: bool = True
    pairs: list[ContactPair] = field(default_factory=list)  # empty: every pair
    obstacle_stiffness: float | None = None


@dataclass
class Load:
    kind: str  # pressure | frame_acceleration | point
    value: Signal
    body: str | None = None
    vertices: np.ndarray | None = None
    direction: np.ndarray | None = None  # frame acceleration, point force


@dataclass
class Scene:
    name: str
    path: Path
    units: str = "m"
    bodies: list[Body] = field(default_factory=list)
    links: list[Link] = field(default_factory=list)
    joints: list[Joint] = field(default_factory=list)
    contact: Contact = field(default_factory=Contact)
    loads: list[Load] = field(default_factory=list)
    dt: float = 1.0 / 300.0
    steps: int = 100
    gravity: tuple[float, float, float] = (0.0, 0.0, -9.81)
    solver: dict[str, Any] = field(default_factory=dict)
    penalty: float = 1e3  # rigid frames, ties and joints: stiffness = penalty * m / h^2
    warnings: list[str] = field(default_factory=list)

    def body(self, name: str) -> Body:
        for b in self.bodies:
            if b.name == name:
                return b
        raise SceneError(f"{self.path}: no body {name!r}")
