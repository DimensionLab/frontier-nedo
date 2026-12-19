# SPDX-License-Identifier: Apache-2.0
"""Simulations defined by scene files: the user's meshes, CAD and robots instead of code.

    from frontier_nedo.scene import load, build_problem_from_scene

    scene = load("scene.yaml")                  # meshes, materials, joints, contact, loads
    problem = build_problem_from_scene(scene, steps=100)

The scene format is specified in ``docs/scene-format.md`` of this package. Mesh input goes
through :mod:`frontier.solvers.geometry` (trimesh, meshio, Manifold, fast-simplification,
fTetWild, OCP, usd-core), URDF/MJCF/USD assemblies through NVIDIA Newton; this package maps
them onto NeDO's energy terms. Command line: ``python -m frontier_nedo.scene check|run``.

The classes :class:`Body` and :class:`Scene` here describe the *file* (SI, world
coordinates, NumPy); :class:`frontier_nedo.Body` and :class:`frontier_nedo.Scene` are the
solver's tensors that :func:`build_problem_from_scene` creates from them.
"""

from __future__ import annotations

from .build import build_problem_from_scene, visual_frames, visual_meshes, visual_positions
from .load import load
from .materials import Material, material, material_names, register_materials
from .model import (
    Attach,
    Body,
    Contact,
    ContactPair,
    Joint,
    Link,
    Load,
    Scene,
    SceneError,
    Shape,
    Visual,
)
from .signals import Motion, Signal, register_signal, signal_names

__all__ = [
    "Attach",
    "Body",
    "Contact",
    "ContactPair",
    "Joint",
    "Link",
    "Load",
    "Material",
    "Motion",
    "Scene",
    "SceneError",
    "Shape",
    "Signal",
    "Visual",
    "build_problem_from_scene",
    "load",
    "material",
    "material_names",
    "register_materials",
    "register_signal",
    "signal_names",
    "visual_frames",
    "visual_meshes",
    "visual_positions",
]
