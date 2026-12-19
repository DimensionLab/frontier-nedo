# SPDX-License-Identifier: Apache-2.0
"""``nedo/scene``: a problem from a scene file, for training and evaluation configs."""

from __future__ import annotations

from typing import Any

import torch

from ..problem import Problem
from . import device_of, register

_CACHE: dict[str, Any] = {}


@register("scene", "A simulation defined by a scene file: meshes, CAD, URDF, materials, joints")
def scene(params: dict[str, Any], gen: torch.Generator) -> Problem:
    """``params``: ``scene`` (path of the scene file) and any override of
    :func:`frontier_nedo.scene.build_problem_from_scene` (``steps``, ``dt``, ``contact``,
    ``materials``, ``reference``, ``penalty``). The scene is read once per path (meshing a
    CAD part can take seconds), so training samples it cheaply."""
    from ..scene import build_problem_from_scene, load

    path = params.get("scene")
    if not path:
        raise ValueError("nedo/scene needs params.scene: the path of a scene file")
    key = str(path)
    if key not in _CACHE:
        _CACHE[key] = load(key)
    keys = ("steps", "dt", "contact", "materials", "reference", "penalty")
    overrides = {k: params[k] for k in keys if k in params}
    return build_problem_from_scene(_CACHE[key], device=device_of(params), **overrides)
