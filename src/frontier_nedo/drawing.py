# SPDX-License-Identifier: Apache-2.0
"""Triangle surfaces of obstacles, for drawing only (contact uses the signed distance)."""

from __future__ import annotations

from typing import Any

import torch

from .contact import Obstacle
from .shapes import icosphere, tube_surface

_BOX_FACES = torch.tensor(
    [
        [0, 1, 3], [0, 3, 2], [4, 6, 7], [4, 7, 5], [0, 4, 5], [0, 5, 1],
        [2, 3, 7], [2, 7, 6], [0, 2, 6], [0, 6, 4], [1, 5, 7], [1, 7, 3],
    ]
)  # fmt: skip


def obstacle_surface(o: Obstacle, extent: float) -> tuple[torch.Tensor, torch.Tensor]:
    """``(points (P, 3) float64, triangles (F, 3))`` of an obstacle at rest."""
    q: dict[str, Any] = {
        k: (v.detach().cpu().double() if isinstance(v, torch.Tensor) else v)
        for k, v in o.params.items()
    }
    f64 = torch.float64
    if o.kind == "sphere":
        p, f = icosphere(3, float(q["radius"]), dtype=f64)
        return p + q["center"], f
    if o.kind == "plane":
        n = torch.nn.functional.normalize(torch.as_tensor(q["normal"], dtype=f64), dim=0)
        ref = torch.tensor([1.0, 0, 0] if abs(float(n[0])) < 0.9 else [0, 1.0, 0], dtype=f64)
        u = torch.nn.functional.normalize(torch.linalg.cross(n, ref), dim=0) * extent
        v = torch.linalg.cross(n, u)
        c = torch.as_tensor(q["point"], dtype=f64)
        p = torch.stack((c - u - v, c + u - v, c + u + v, c - u + v))
        return p, torch.tensor([[0, 1, 2], [0, 2, 3]])
    if o.kind == "box":
        signs = torch.tensor(
            [[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)], dtype=f64
        )
        corners = signs * q["half"]
        if "rotation" in q:
            corners = corners @ q["rotation"].T
        return corners + q["center"], _BOX_FACES.clone()
    if o.kind == "capsule":
        s = torch.linspace(0, 1, 8, dtype=f64)[:, None]
        line = q["a"] + (q["b"] - q["a"]) * s
        return tube_surface(line, float(q["radius"]))
    if o.kind == "tube":
        return tube_surface(q["centerline"], float(q["radius"]))
    raise ValueError(o.kind)
