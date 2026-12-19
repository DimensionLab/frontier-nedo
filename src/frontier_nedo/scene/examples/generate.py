# SPDX-License-Identifier: Apache-2.0
"""Writes the example meshes (all generated here; Apache-2.0 like the rest of the package).

python -m frontier_nedo.scene.examples.generate
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import trimesh

HERE = Path(__file__).parent


def sheet(n: int, size: float, z: float) -> trimesh.Trimesh:
    """A square grid sheet of n x n vertices (OBJ keeps it as one open surface)."""
    u = np.linspace(-size / 2, size / 2, n)
    x, y = np.meshgrid(u, u, indexing="ij")
    pts = np.stack([x.ravel(), y.ravel(), np.full(n * n, z)], 1)
    faces = []
    for i in range(n - 1):
        for j in range(n - 1):
            a, b, c, d = i * n + j, (i + 1) * n + j, (i + 1) * n + j + 1, i * n + j + 1
            faces += [[a, b, c], [a, c, d]] if (i + j) % 2 == 0 else [[a, b, d], [b, c, d]]
    return trimesh.Trimesh(pts, np.asarray(faces), process=False)


def main() -> None:
    drape = HERE / "sheet_drape"
    trimesh.creation.icosphere(2, radius=0.15).export(drape / "ball.stl")  # metres
    sheet(20, 0.8, 0.0).export(drape / "sheet.obj")
    grip = HERE / "gripper"
    # a soft finger: a capsule 60 mm long, 16 mm across, axis along z (millimetres)
    trimesh.creation.capsule(height=44.0, radius=8.0, count=[24, 12]).export(grip / "finger.stl")
    # the object: a cube of 24 mm with chamfered edges
    import manifold3d

    cube = manifold3d.Manifold.cube((24.0, 24.0, 24.0), True)
    cut = manifold3d.Manifold.cube((30.0, 30.0, 30.0), True).rotate((45.0, 0.0, 0.0))
    body = cube ^ cut.scale((1.0, 1.08, 1.08))
    m = body.to_mesh()
    trimesh.Trimesh(m.vert_properties[:, :3], m.tri_verts).export(grip / "object.stl")


if __name__ == "__main__":
    main()
