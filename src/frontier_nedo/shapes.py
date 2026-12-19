# SPDX-License-Identifier: Apache-2.0
"""Procedural meshes for scenarios: sheets, boxes of tetrahedra, tubes, polylines, spheres."""

from __future__ import annotations

import math

import torch


def grid_sheet(
    nx: int, ny: int, sx: float, sy: float, *, z: float = 0.0, dtype: torch.dtype = torch.float32
) -> tuple[torch.Tensor, torch.Tensor]:
    """A rectangular sheet in the xy-plane centred at the origin, ``(points, triangles)``."""
    xs = torch.linspace(-sx / 2, sx / 2, nx, dtype=dtype)
    ys = torch.linspace(-sy / 2, sy / 2, ny, dtype=dtype)
    gx, gy = torch.meshgrid(xs, ys, indexing="ij")
    pts = torch.stack((gx.flatten(), gy.flatten(), torch.full_like(gx.flatten(), z)), -1)
    idx = torch.arange(nx * ny).reshape(nx, ny)
    a, b, c, d = idx[:-1, :-1], idx[1:, :-1], idx[1:, 1:], idx[:-1, 1:]
    alt = ((torch.arange(nx - 1)[:, None] + torch.arange(ny - 1)[None]) % 2).bool()
    t1 = torch.where(alt[..., None], torch.stack((a, b, c), -1), torch.stack((a, b, d), -1))
    t2 = torch.where(alt[..., None], torch.stack((a, c, d), -1), torch.stack((b, c, d), -1))
    return pts, torch.cat((t1.reshape(-1, 3), t2.reshape(-1, 3)))


def box_tets(
    nx: int,
    ny: int,
    nz: int,
    size: tuple[float, float, float],
    *,
    origin: tuple[float, float, float] = (0.0, 0.0, 0.0),
    dtype: torch.dtype = torch.float32,
) -> tuple[torch.Tensor, torch.Tensor]:
    """A box of ``(nx-1)(ny-1)(nz-1)`` cubes, each split into 6 positive tetrahedra."""
    dims = zip((nx, ny, nz), size, origin, strict=True)
    axes = [torch.linspace(0, s, n, dtype=dtype) + o for n, s, o in dims]
    g = torch.meshgrid(*axes, indexing="ij")
    pts = torch.stack([a.flatten() for a in g], -1)
    idx = torch.arange(nx * ny * nz).reshape(nx, ny, nz)
    c = [
        idx[i : nx - 1 + i, j : ny - 1 + j, k : nz - 1 + k].flatten()
        for i, j, k in (
            (0, 0, 0),
            (1, 0, 0),
            (1, 1, 0),
            (0, 1, 0),
            (0, 0, 1),
            (1, 0, 1),
            (1, 1, 1),
            (0, 1, 1),
        )
    ]
    split = ((0, 1, 2, 6), (0, 2, 3, 6), (0, 3, 7, 6), (0, 7, 4, 6), (0, 4, 5, 6), (0, 5, 1, 6))
    tets = torch.cat([torch.stack([c[a] for a in s], -1) for s in split])
    return pts, orient_tets(pts, tets)


def orient_tets(pts: torch.Tensor, tets: torch.Tensor) -> torch.Tensor:
    c = pts[tets]
    vol = torch.linalg.det((c[:, 1:] - c[:, :1]).transpose(1, 2))
    flip = vol < 0
    tets = tets.clone()
    tets[flip] = tets[flip][:, [0, 2, 1, 3]]
    return tets


def ellipsoid_tets(
    radii: tuple[float, float, float],
    n: int,
    *,
    center=(0.0, 0.0, 0.0),
    dtype: torch.dtype = torch.float32,
) -> tuple[torch.Tensor, torch.Tensor]:
    """A tetrahedralised ellipsoid: the cubes of a grid whose centres lie inside, mapped smooth.

    Cube corners are pulled radially onto the ellipsoid surface where they lie outside, which
    keeps every tetrahedron positive for the resolutions used here (``n`` up to ~24).
    """
    pts, tets = box_tets(n, n, n, (2.0, 2.0, 2.0), origin=(-1.0, -1.0, -1.0), dtype=dtype)
    centre = pts[tets].mean(1)
    tets = tets[centre.norm(dim=-1) <= 1.0]
    used = tets.unique()
    remap = torch.full((pts.shape[0],), -1, dtype=torch.long)
    remap[used] = torch.arange(used.numel())
    pts, tets = pts[used], remap[tets]
    r = pts.norm(dim=-1, keepdim=True)
    pts = torch.where(r > 1.0, pts / r, pts)
    pts = pts * torch.tensor(radii, dtype=dtype) + torch.tensor(center, dtype=dtype)
    return pts, orient_tets(pts, tets)


def polyline(points: torch.Tensor) -> torch.Tensor:
    """Segments joining consecutive points."""
    n = points.shape[0]
    i = torch.arange(n - 1)
    return torch.stack((i, i + 1), -1)


def resample_curve(control: torch.Tensor, spacing: float) -> torch.Tensor:
    """Points every ``spacing`` metres along a polyline through ``control`` (K, 3)."""
    seg = control[1:] - control[:-1]
    length = seg.norm(dim=-1)
    cum = torch.cat((length.new_zeros(1), length.cumsum(0)))
    total = float(cum[-1])
    n = max(2, int(math.ceil(total / spacing)) + 1)
    s = torch.linspace(0, total, n, dtype=control.dtype)
    k = torch.searchsorted(cum, s, right=True).clamp(1, len(cum) - 1) - 1
    frac = ((s - cum[k]) / length[k].clamp_min(1e-12))[:, None]
    return control[k] + frac * seg[k]


def tube_surface(
    centerline: torch.Tensor, radius: float, sides: int = 16
) -> tuple[torch.Tensor, torch.Tensor]:
    """A triangulated tube around a centerline, for drawing vessels and hoses."""
    t = torch.diff(centerline, dim=0)
    t = torch.cat((t, t[-1:]))
    t = torch.nn.functional.normalize(t, dim=-1)
    ref = torch.tensor([0.0, 0.0, 1.0], dtype=centerline.dtype).expand_as(t).clone()
    ref[(t @ torch.tensor([0.0, 0.0, 1.0], dtype=t.dtype)).abs() > 0.9] = torch.tensor(
        [1.0, 0.0, 0.0], dtype=t.dtype
    )
    n1 = torch.nn.functional.normalize(torch.linalg.cross(t, ref), dim=-1)
    n2 = torch.linalg.cross(t, n1)
    ang = torch.linspace(0, 2 * math.pi, sides + 1, dtype=centerline.dtype)[:-1]
    ring = (
        torch.cos(ang)[None, :, None] * n1[:, None] + torch.sin(ang)[None, :, None] * n2[:, None]
    ) * radius
    pts = (centerline[:, None] + ring).reshape(-1, 3)
    m = centerline.shape[0]
    i = torch.arange(m - 1)[:, None] * sides
    j = torch.arange(sides)[None]
    a, b = i + j, i + (j + 1) % sides
    c, d = a + sides, b + sides
    tris = torch.cat(
        (torch.stack((a, b, d), -1).reshape(-1, 3), torch.stack((a, d, c), -1).reshape(-1, 3))
    )
    return pts, tris


def icosphere(
    subdivisions: int = 2, radius: float = 1.0, dtype: torch.dtype = torch.float32
) -> tuple[torch.Tensor, torch.Tensor]:
    """A closed triangle sphere with outward winding."""
    p = (1 + 5**0.5) / 2
    v = [
        (-1, p, 0),
        (1, p, 0),
        (-1, -p, 0),
        (1, -p, 0),
        (0, -1, p),
        (0, 1, p),
        (0, -1, -p),
        (0, 1, -p),
        (p, 0, -1),
        (p, 0, 1),
        (-p, 0, -1),
        (-p, 0, 1),
    ]
    f = [
        (0, 11, 5),
        (0, 5, 1),
        (0, 1, 7),
        (0, 7, 10),
        (0, 10, 11),
        (1, 5, 9),
        (5, 11, 4),
        (11, 10, 2),
        (10, 7, 6),
        (7, 1, 8),
        (3, 9, 4),
        (3, 4, 2),
        (3, 2, 6),
        (3, 6, 8),
        (3, 8, 9),
        (4, 9, 5),
        (2, 4, 11),
        (6, 2, 10),
        (8, 6, 7),
        (9, 8, 1),
    ]
    verts = [torch.tensor(x, dtype=torch.float64) for x in v]
    faces = list(f)
    for _ in range(subdivisions):
        cache: dict[tuple[int, int], int] = {}

        def mid(a: int, b: int, cache: dict[tuple[int, int], int] = cache) -> int:
            key = (min(a, b), max(a, b))
            if key not in cache:
                verts.append((verts[a] + verts[b]) / 2)
                cache[key] = len(verts) - 1
            return cache[key]

        new = []
        for a, b, c in faces:
            ab, bc, ca = mid(a, b), mid(b, c), mid(c, a)
            new += [(a, ab, ca), (b, bc, ab), (c, ca, bc), (ab, bc, ca)]
        faces = new
    pts = torch.stack(verts)
    pts = (pts / pts.norm(dim=-1, keepdim=True) * radius).to(dtype)
    return pts, torch.tensor(faces, dtype=torch.long)
