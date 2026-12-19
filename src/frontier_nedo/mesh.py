# SPDX-License-Identifier: Apache-2.0
"""Deformable bodies and the scene that joins them into one set of unknowns.

A body is a set of vertices with any mix of elements: triangles (shells, membranes, the
surface of a solid), tetrahedra (solids) and segments (rods, cables, catheters). A scene
concatenates bodies so one solver iterates on all of them together; contact couples them
through the energy gradient only.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import torch


def unique_edges(cells: torch.Tensor) -> torch.Tensor:
    """Sorted, unique vertex pairs of every edge of the given cells, ``(E, 2)``."""
    if cells.numel() == 0:
        return cells.new_empty((0, 2))
    n = cells.shape[1]
    pairs = torch.cat([cells[:, [i, j]] for i in range(n) for j in range(i + 1, n)])
    return pairs.sort(dim=1).values.unique(dim=0)


def boundary_faces(tets: torch.Tensor) -> torch.Tensor:
    """Triangles that belong to exactly one tetrahedron, wound outward for positive tets."""
    faces = tets[:, [[0, 2, 1], [0, 3, 2], [0, 1, 3], [1, 2, 3]]].reshape(-1, 3)
    _, inverse, counts = faces.sort(dim=1).values.unique(
        dim=0, return_inverse=True, return_counts=True
    )
    return faces[counts[inverse] == 1]


def triangle_hinges(faces: torch.Tensor) -> torch.Tensor:
    """``(H, 4)`` hinges ``(opposite_a, opposite_b, edge_0, edge_1)`` for interior edges."""
    if faces.numel() == 0:
        return faces.new_empty((0, 4))
    f = faces.shape[0]
    corners = torch.tensor([[0, 1, 2], [1, 2, 0], [2, 0, 1]], device=faces.device)
    edge = faces[:, corners[:, :2]].reshape(-1, 2)
    opposite = faces[:, corners[:, 2]].reshape(-1)
    key = edge.sort(dim=1).values
    _, inverse, counts = key.unique(dim=0, return_inverse=True, return_counts=True)
    shared = counts[inverse] == 2
    order = torch.argsort(inverse[shared], stable=True)
    idx = torch.nonzero(shared).flatten()[order]
    if idx.numel() == 0:
        return faces.new_empty((0, 4))
    first, second = idx[0::2], idx[1::2]
    del f
    return torch.stack((opposite[first], opposite[second], edge[first, 0], edge[first, 1]), dim=1)


def rod_bends(segments: torch.Tensor) -> torch.Tensor:
    """``(B, 3)`` consecutive vertex triples ``(prev, mid, next)`` along polyline segments."""
    if segments.numel() == 0:
        return segments.new_empty((0, 3))
    incoming = {int(b): int(a) for a, b in segments.tolist()}
    triples = [(incoming[a], a, b) for a, b in segments.tolist() if a in incoming]
    if not triples:
        return segments.new_empty((0, 3))
    return torch.tensor(triples, dtype=segments.dtype, device=segments.device)


def precise(t: torch.Tensor) -> torch.Tensor:
    """``t`` in float64 where the device has it; Apple MPS has no float64, so there the tensor
    stays in its own precision (the reference solve is then float32 and less tight)."""
    return t if t.device.type == "mps" else t.double()


@dataclass
class Body:
    """One deformable object in rest configuration (SI units: metres, kilograms)."""

    name: str
    rest: torch.Tensor  # (N, 3)
    # None means "no such elements"; after construction every one of these is a tensor
    triangles: torch.Tensor = None  # type: ignore[assignment]  # (F, 3) shells, solid surfaces
    tets: torch.Tensor = None  # type: ignore[assignment]  # (T, 4)
    segments: torch.Tensor = None  # type: ignore[assignment]  # (S, 2) rod polyline segments
    pinned: torch.Tensor = None  # type: ignore[assignment]  # (N,) bool, kinematic vertices
    density: float = 1000.0  # kg/m^3 for solids, kg/m^2 for shells, kg/m for rods
    thickness: float = 1.0  # used only to report shell stresses
    tags: dict[str, torch.Tensor] = field(default_factory=dict)  # named vertex index sets
    # (N,) kg per vertex; overrides the masses from density and elements (a rigid frame
    # carries a body's mass and inertia on a few vertices)
    masses: torch.Tensor | None = None

    def __post_init__(self) -> None:
        n = self.rest.shape[0]
        device = self.rest.device
        self.triangles = (
            torch.empty((0, 3), dtype=torch.long, device=device)
            if self.triangles is None
            else self.triangles.to(dtype=torch.long, device=device)
        )
        self.tets = (
            torch.empty((0, 4), dtype=torch.long, device=device)
            if self.tets is None
            else self.tets.to(dtype=torch.long, device=device)
        )
        self.segments = (
            torch.empty((0, 2), dtype=torch.long, device=device)
            if self.segments is None
            else self.segments.to(dtype=torch.long, device=device)
        )
        if self.pinned is None:
            self.pinned = torch.zeros(n, dtype=torch.bool, device=self.rest.device)
        if self.tets.numel() and self.triangles.numel() == 0:
            self.triangles = boundary_faces(self.tets)

    @property
    def vertex_count(self) -> int:
        return int(self.rest.shape[0])

    def vertex_mass(self) -> torch.Tensor:
        if self.masses is not None:
            return self.masses.to(self.rest).clamp_min(1e-12)
        rest, mass = self.rest, torch.zeros(self.vertex_count, dtype=self.rest.dtype)
        mass = mass.to(rest.device)
        if self.tets.numel():
            c = rest[self.tets]
            vol = torch.linalg.det((c[:, 1:] - c[:, :1]).transpose(1, 2)).abs() / 6.0
            for k in range(4):
                mass.index_add_(0, self.tets[:, k], vol * self.density / 4.0)
        elif self.triangles.numel():
            c = rest[self.triangles]
            area = 0.5 * torch.linalg.cross(c[:, 1] - c[:, 0], c[:, 2] - c[:, 0]).norm(dim=-1)
            for k in range(3):
                mass.index_add_(0, self.triangles[:, k], area * self.density / 3.0)
        if self.segments.numel():
            length = (rest[self.segments[:, 1]] - rest[self.segments[:, 0]]).norm(dim=-1)
            for k in range(2):
                mass.index_add_(0, self.segments[:, k], length * self.density / 2.0)
        return mass.clamp_min(1e-12)


@dataclass
class Scene:
    """Bodies joined into one vector of unknowns with offset-shifted element indices."""

    bodies: list[Body]
    rest: torch.Tensor = field(init=False)
    triangles: torch.Tensor = field(init=False)
    tets: torch.Tensor = field(init=False)
    segments: torch.Tensor = field(init=False)
    pinned: torch.Tensor = field(init=False)
    mass: torch.Tensor = field(init=False)
    body_id: torch.Tensor = field(init=False)  # (N,) body index per vertex
    offsets: list[int] = field(init=False)
    graph_edges: torch.Tensor = field(init=False)  # (2, 2E) directed message edges

    def __post_init__(self) -> None:
        offsets, rest, tri, tet, seg, pin, mass, bid = [], [], [], [], [], [], [], []
        offset = 0
        for i, b in enumerate(self.bodies):
            offsets.append(offset)
            rest.append(b.rest)
            tri.append(b.triangles + offset)
            tet.append(b.tets + offset)
            seg.append(b.segments + offset)
            pin.append(b.pinned)
            mass.append(b.vertex_mass())
            bid.append(torch.full((b.vertex_count,), i, dtype=torch.long, device=b.rest.device))
            offset += b.vertex_count
        self.offsets = offsets
        self.rest = torch.cat(rest)
        self.triangles = torch.cat(tri)
        self.tets = torch.cat(tet)
        self.segments = torch.cat(seg)
        self.pinned = torch.cat(pin)
        self.mass = torch.cat(mass)
        self.body_id = torch.cat(bid)
        undirected = torch.cat(
            (unique_edges(self.triangles), unique_edges(self.tets), unique_edges(self.segments))
        )
        undirected = undirected.unique(dim=0) if undirected.numel() else undirected
        self.graph_edges = torch.cat((undirected.T, undirected.T.flip(0)), dim=1)

    @property
    def vertex_count(self) -> int:
        return int(self.rest.shape[0])

    def body_slice(self, index: int) -> slice:
        start = self.offsets[index]
        return slice(start, start + self.bodies[index].vertex_count)

    def tag(self, body: int, name: str) -> torch.Tensor:
        return self.bodies[body].tags[name] + self.offsets[body]

    def to(self, device: torch.device | str, dtype: torch.dtype | None = None) -> Scene:
        moved = []
        for b in self.bodies:
            rest = b.rest.to(device=device, dtype=dtype or b.rest.dtype)
            moved.append(
                Body(
                    b.name,
                    rest,
                    b.triangles.to(device),
                    b.tets.to(device),
                    b.segments.to(device),
                    b.pinned.to(device),
                    b.density,
                    b.thickness,
                    {k: v.to(device) for k, v in b.tags.items()},
                    None if b.masses is None else b.masses.to(device),
                )
            )
        return Scene(moved)
