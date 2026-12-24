# SPDX-License-Identifier: Apache-2.0
"""A learned solver for stiff sheets that bend and turn without stretching (glass, laminate).

NeDO's per-vertex updates do not move such a sheet: its tensile stiffness is about 10^5 times
its bending stiffness, so any update that is not an exact bending motion is dominated by
stretch. :class:`SheetSolver` gives the network a small global level. One update is

1. **Fixed layer, shapes.** The energy gradient is pulled back to ``m`` smooth shapes of the
   sheet: ``f_k = g . d(update)/d(c_k)`` at ``c = 0``.
2. **Network.** From the structure's dimensionless numbers (:meth:`SheetLayers.numbers`), the
   sheet's present bend and the load on the shapes, both in plate thicknesses, it gives a
   lower-triangular matrix ``L`` and two step numbers for the stretch part. The shape
   coefficients are ``c = -s L L^T s f``: a compliance the network has learned, positive by
   construction, so a small step always goes downhill. ``s`` scales each shape by the plate's
   and the drive's stiffness on it; a sheet bent by more than its thickness in two directions
   is far stiffer than that, which only the network accounts for. A move of more than
   ``REACH`` chords is cut to it.
3. **Fixed layer, turning without stretch.** Each triangle is turned as the shapes turn it and
   keeps its present stretch; one product with a constant matrix puts the triangles together.
4. **Fixed layer, stretch.** The gradient smoothed by the same constant matrix, times the
   network's step number, corrects the in-plane forces.

The fixed layers (:class:`SheetLayers`) are computed once per mesh from its rest geometry: the
shapes are the responses of a plate of unit stiffness on a reference spring to smooth loads,
the constant matrix is the inverse of the mesh's Laplacian. No solution of any load case
enters them. An update has no tangent of the problem, no line search and no inner iteration;
the number of updates is fixed by the caller. Training minimises the energy after one update.

Two controls run the same loop without the network, to show what it adds:
:class:`ConstantSheetSolver` replaces it by constant step numbers, and
:class:`SmallDenseSheetSolver` is the classical alternative with the same shapes, a small
dense stiffness matrix factorised once per structure. Neither is a learned solver.

A problem opts in with :attr:`frontier_nedo.Problem.sheet` (a :class:`SheetLevel`). The sheet
must be flat at rest and its chart a grid of chord and span lines. Run it with the
displacement form and a float64 state (scenario parameters ``displacement`` and ``double``);
the network itself runs in float32.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, cast

import torch
from frontier.solvers import Problem, Solver, State, Step
from torch import nn

from .mesh import triangle_hinges

F64 = torch.float64
#: span polynomials per load of the shapes
SPAN_ORDER = 5
#: shapes of a sheet: the free turn, 4 chord loads and 2 edge loads times the span
#: polynomials, less the one edge load the others already hold in balance
SHAPES = 1 + 6 * SPAN_ORDER - 1
#: dimensionless numbers of the structure the network reads
NUMBERS = 4
#: the largest move of the shapes in one update, over the chord
REACH = 0.1


@dataclass
class SheetLevel:
    """What a scenario says about its sheet, a flat ``chord`` x ``span`` plate held along its
    mid-chord line, where it may turn, with springs along its two span-wise edges.

    ``grid`` (nc, ns) holds the vertex of every grid node, chord first. ``bending`` is the
    plate's bending stiffness (N m), ``tensile`` its tensile stiffness E t (N/m) and ``drive``
    the stiffness of the edge springs against a rigid turn (N m/rad)."""

    grid: torch.Tensor
    chord: float
    span: float
    bending: float
    tensile: float
    drive: float


def legendre(x: torch.Tensor, count: int) -> list[torch.Tensor]:
    """The first ``count`` Legendre polynomials at ``x``."""
    p = [torch.ones_like(x), x]
    for n in range(1, count):
        p.append(((2 * n + 1) * x * p[n] - n * p[n - 1]) / (n + 1))
    return p[:count]


def _assemble(cells: torch.Tensor, k: torch.Tensor, n: int) -> torch.Tensor:
    size = cells.shape[1]
    rows = cells[:, :, None].expand(-1, size, size)
    cols = cells[:, None].expand(-1, size, size)
    return torch.zeros(n, n, dtype=k.dtype, device=k.device).index_put(
        (rows, cols), k, accumulate=True
    )


class SheetLayers:
    """The fixed layers of one mesh, float64 (see the module doc)."""

    def __init__(
        self, rest: torch.Tensor, triangles: torch.Tensor, pinned: torch.Tensor, level: SheetLevel
    ) -> None:
        x = rest.detach().double()
        self.level, self.triangles, self.count, self.rest = level, triangles, x.shape[0], x
        self.free = (~pinned).nonzero()[:, 0]
        c = x[triangles]
        e1, e2 = c[:, 1] - c[:, 0], c[:, 2] - c[:, 0]
        n = torch.linalg.cross(e1, e2)
        self.area = 0.5 * n.norm(dim=-1)
        b0 = nn.functional.normalize(e1, dim=-1)
        b1 = nn.functional.normalize(torch.linalg.cross(n, e1), dim=-1)
        dm = torch.stack(
            (
                torch.stack(((b0 * e1).sum(-1), (b0 * e2).sum(-1)), -1),
                torch.stack(((b1 * e1).sum(-1), (b1 * e2).sum(-1)), -1),
            ),
            -2,
        )
        di = torch.linalg.inv(dm)
        # F = sum_v x_v grad_v^T per triangle
        self.grad = torch.stack((-(di[:, 0] + di[:, 1]), di[:, 0], di[:, 1]), 1)
        self.f0 = torch.einsum("fak,fai->fki", c, self.grad)
        k = torch.einsum("fai,fbi,f->fab", self.grad, self.grad, self.area)
        laplacian = _assemble(triangles, k, self.count)
        self.smooth = torch.linalg.inv(laplacian[self.free][:, self.free])
        self.normal = nn.functional.normalize(n.sum(0), dim=0)
        # every triangle has its own in-plane axes: the rest rotation is taken out per triangle
        self.axes = torch.stack((b0, b1, nn.functional.normalize(n, dim=-1)), -1)
        self._shapes(x)

    def _shapes(self, x: torch.Tensor) -> None:
        lv, free = self.level, self.free
        grid = lv.grid.to(x.device)
        nc, ns = grid.shape
        flat = grid.reshape(-1)
        chart = x.new_zeros(self.count, 2)
        chart[flat, 0] = torch.linspace(-1, 1, nc).to(x)[:, None].expand(nc, ns).reshape(-1)
        chart[flat, 1] = torch.linspace(-1, 1, ns).to(x)[None].expand(nc, ns).reshape(-1)
        xi, eta = chart.T
        area = x.new_zeros(self.count).index_add_(
            0, self.triangles.reshape(-1), (self.area / 3).repeat_interleave(3)
        )
        spans = legendre(eta, SPAN_ORDER)
        # pressure along the chord: constant, linear, quadratic and peaked at the leading edge
        chords = [torch.ones_like(xi), xi, xi.square(), (xi + 1 + 2 / nc).rsqrt()]
        loads = [a * b * area for a in chords for b in spans]
        for row, kept in ((0, spans), (nc - 1, spans[1:])):  # line loads along the edges
            line = x.new_zeros(self.count)
            line[grid[row]] = 1.0 / ns
            loads += [line * b for b in kept]
        plate = self._plate(x)[free][:, free]
        # the free turn is held by a reference spring at the edges, the same for every sheet
        spring = x.new_zeros(self.count)
        spring[grid[[0, -1]].reshape(-1)] = 2.0 / (ns * lv.chord**2)
        spring = torch.diag(spring[free])
        response = torch.linalg.solve(
            plate + lv.span / lv.chord * spring, torch.stack(loads, 1)[free]
        )
        b = torch.cat((xi[free, None], response), 1)
        # Gram-Schmidt in this order: every shape keeps its meaning and sign on every mesh
        q, r = torch.linalg.qr(b / b.norm(dim=0, keepdim=True))
        if float(torch.diagonal(r).abs().min()) < 1e-9:
            raise ValueError("the sheet's mesh is too coarse for its shapes")
        q = q * torch.sign(torch.diagonal(r)) * math.sqrt(free.shape[0])
        self.shapes = x.new_zeros(self.count, q.shape[1])
        self.shapes[free] = q
        self.plate, self.spring = q.T @ plate @ q, q.T @ spring @ q
        stiffness = lv.bending * torch.diagonal(self.plate) + lv.drive * torch.diagonal(self.spring)
        self.scale = stiffness.rsqrt()
        self.thickness = math.sqrt(12.0 * lv.bending / lv.tensile)  # of a homogeneous plate

    def _plate(self, x: torch.Tensor) -> torch.Tensor:
        """Bending stiffness (N, N) of a flat plate of unit stiffness for moves along its
        normal, on the hinges of :class:`~.energy.HingeBending`."""
        a, b, e0, e1 = triangle_hinges(self.triangles).T
        e = x[e1] - x[e0]
        length = e.norm(dim=-1)

        def altitude(v: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            d = x[v] - x[e0]
            along = (d * e).sum(-1) / length.square()
            return along, torch.linalg.cross(e, d).norm(dim=-1) / length

        (ta, ha), (tb, hb) = altitude(a), altitude(b)
        q = torch.stack((1 / ha, 1 / hb, -(1 - ta) / ha - (1 - tb) / hb, -ta / ha - tb / hb), 1)
        weight = 6.0 * length / (0.5 * (ha + hb))
        cells = torch.stack((a, b, e0, e1), 1)
        return _assemble(cells, torch.einsum("hi,hj,h->hij", q, q, weight), self.count)

    def load(self, f: torch.Tensor) -> float:
        """Size of a load on the shapes: the largest coefficient the plate and drive would give
        each shape by itself, in plate thicknesses."""
        return float((self.scale.square() * f).abs().max()) / self.thickness

    def numbers(self) -> torch.Tensor:
        """Drive against plate stiffness, span over chord, and the mesh's two numbers."""
        lv = self.level
        nc, ns = lv.grid.shape
        aspect = lv.span / lv.chord
        return torch.tensor(
            [
                0.5 * math.log(lv.drive * lv.chord / (lv.bending * lv.span)),
                0.5 * math.log(aspect),
                5.0 / nc - 0.5,
                0.5 * (ns / nc - aspect),
            ],
            dtype=torch.float32,
            device=self.shapes.device,
        )

    def _spread(self, r: torch.Tensor) -> torch.Tensor:
        return torch.zeros_like(r).index_put((self.free,), self.smooth @ r[self.free])

    def _frames(self, u: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Deformation gradient (F, 3, 2) and rotation (F, 3, 3) of every triangle."""
        f = self.f0 + torch.einsum("fak,fai->fki", u[self.triangles], self.grad)
        c = f.transpose(1, 2) @ f
        a, b, d = c[:, 0, 0], c[:, 0, 1], c[:, 1, 1]
        s = (a * d - b * b).clamp_min(1e-30).sqrt()  # sqrt(C) = (C + s I) / t
        t = (a + d + 2 * s).sqrt()
        inverse = (
            torch.stack((torch.stack((d + s, -b), -1), torch.stack((-b, a + s), -1)), -2)
            / (t * s)[:, None, None]
        )
        r = f @ inverse
        normal = torch.linalg.cross(r[:, :, 0], r[:, :, 1])
        return f, torch.cat((r, normal[:, :, None]), 2)

    def turn(self, u: torch.Tensor, coefficients: torch.Tensor) -> torch.Tensor:
        """The update that bends the sheet at ``u`` by the shapes, along its present normals,
        without stretching it."""
        move = (self.shapes @ coefficients)[:, None] * self.normals(u)
        f, r0 = self._frames(u)
        _, r1 = self._frames(u + move)
        eye = torch.eye(3, dtype=u.dtype, device=u.device)
        df = (r1 @ r0.transpose(1, 2) - eye) @ f
        k = torch.einsum("fki,fai,f->fak", df, self.grad, self.area)
        return self._spread(torch.zeros_like(u).index_put((self.triangles,), k, accumulate=True))

    def cut(self, coefficients: torch.Tensor) -> torch.Tensor:
        """``coefficients`` scaled down so that no vertex moves by more than ``REACH`` chords."""
        largest = (self.shapes @ coefficients.detach()).abs().max()
        return coefficients * (REACH * self.level.chord / largest.clamp_min(1e-30)).clamp_max(1.0)

    def normals(self, u: torch.Tensor) -> torch.Tensor:
        """Unit normals of the sheet at ``u`` per vertex (N, 3)."""
        c = (self.rest + u.detach())[self.triangles]
        n = torch.linalg.cross(c[:, 1] - c[:, 0], c[:, 2] - c[:, 0]).repeat_interleave(3, 0)
        total = torch.zeros_like(u).index_add_(0, self.triangles.reshape(-1), n)
        return nn.functional.normalize(total, dim=-1)

    def bend(self, u: torch.Tensor) -> torch.Tensor:
        """The present state on the shapes (m,): the bend relative to the sheet's own mean
        turn, and that turn in place of the first shape, both as moves along the normal."""
        u = u.detach()
        turns = self._frames(u)[1] @ self.axes.transpose(1, 2)
        a, _, b = torch.linalg.svd(torch.einsum("f,fij->ij", self.area, turns))
        turn = a @ b  # the nearest rotation (the mean of moderate turns has no reflection)
        own = (self.rest + u) @ turn - self.rest  # rows: R^T x - X
        bend = self.shapes.T @ (own @ self.normal) / self.free.shape[0]
        whole = self.shapes[:, 0] @ (u @ self.normal) / self.free.shape[0]
        return torch.cat((whole[None], bend[1:]))

    def pull(self, u: torch.Tensor, gradient: torch.Tensor) -> torch.Tensor:
        """The energy gradient on the shapes, ``g . d turn(u, c) / dc`` at ``c = 0`` (m,)."""
        with torch.enable_grad():
            c = u.new_zeros(self.shapes.shape[1]).requires_grad_(True)
            (f,) = torch.autograd.grad((self.turn(u.detach(), c) * gradient.detach()).sum(), c)
        return f

    def relax(self, gradient: torch.Tensor) -> torch.Tensor:
        """The smoothed in-plane correction, for a step number of 1."""
        return -self._spread(gradient) / self.level.tensile


class ScaleBackward(torch.autograd.Function):
    """Identity forward; the backward is multiplied by a constant, so that every structure
    and every iteration weighs the same in training whatever energy is left in it."""

    @staticmethod
    def forward(ctx, value: torch.Tensor, factor: torch.Tensor) -> torch.Tensor:  # type: ignore[override]
        ctx.factor = factor
        return value.view_as(value)

    @staticmethod
    def backward(ctx, grad: torch.Tensor):  # type: ignore[override]
        return grad * ctx.factor, None


class OutsideTraining(ValueError):
    """The network was not trained for this sheet or load; its answer could be off by metres."""


@dataclass
class SheetMemory:
    """The step the memory belongs to, its present displacements and last stretch update."""

    step: Step | None
    u: torch.Tensor
    relaxed: torch.Tensor


def layers_of(problem: Problem) -> SheetLayers:
    """The fixed layers of ``problem``'s mesh, computed once."""
    cached = problem.__dict__.get("_sheet_layers")
    if cached is None:
        level = getattr(problem, "sheet", None)
        if level is None:
            raise ValueError(f"{problem.name} does not describe a sheet (Problem.sheet)")
        if getattr(problem, "origin", None) is None:
            raise ValueError("the sheet solver needs the displacement form (displacement: true)")
        s = cast(Any, problem).scene
        cached = SheetLayers(s.rest, s.triangles, s.pinned, level)
        problem.__dict__["_sheet_layers"] = cached
    return cached


class _SheetLoop(Solver):
    """The loop around the fixed layers; subclasses choose coefficients and step numbers."""

    def start(self, problem: Problem, step: Step, x: torch.Tensor) -> SheetMemory:
        layers_of(problem)
        return SheetMemory(None, x, torch.zeros_like(x))

    def coefficients(self, layers: SheetLayers, u: torch.Tensor, f: torch.Tensor) -> torch.Tensor:
        """Shape coefficients of the update at ``u`` from the pulled-back gradient ``f``."""
        raise NotImplementedError

    def steps(self, layers: SheetLayers) -> tuple[Any, Any]:
        """Step number and momentum of the stretch correction."""
        raise NotImplementedError

    def check(self, layers: SheetLayers, f: torch.Tensor) -> None:
        """Raise :class:`OutsideTraining` when a step must not be solved (``f`` at its start)."""

    def propose(
        self, grad: torch.Tensor, memory: SheetMemory, problem: Problem, step: Step
    ) -> tuple[torch.Tensor, tuple[Step, torch.Tensor, torch.Tensor]]:
        layers = layers_of(problem)
        new = memory.step is not step
        u = (step.start if new else memory.u).detach().double()
        g = grad.detach().double()
        f = layers.pull(u, g)
        if new:
            self.check(layers, f)
        step_number, momentum = self.steps(layers)
        relaxed = step_number * layers.relax(g)
        if not new:
            relaxed = relaxed + momentum * memory.relaxed
        update = layers.turn(u, layers.cut(self.coefficients(layers, u, f))) + relaxed
        if update.requires_grad:
            left = 0.5 * (layers.scale * f).square().sum()
            update = cast(torch.Tensor, ScaleBackward.apply(update, 1.0 / left.clamp_min(1e-30)))
        return update.to(grad.dtype), (step, u, relaxed.detach())

    def remember(
        self,
        memory: SheetMemory,
        grad: torch.Tensor,
        proposed: torch.Tensor,
        applied: torch.Tensor,
        aux: tuple[Step, torch.Tensor, torch.Tensor],
    ) -> SheetMemory:
        step, u, relaxed = aux
        return SheetMemory(step, u + applied.detach(), relaxed)


class SheetSolver(_SheetLoop):
    """The learned sheet solver (see the module doc), about 200,000 parameters at width 256.

    ``limits`` are the ranges the network was trained on: ``drive_ratio`` (drive stiffness x
    chord over plate stiffness x span), ``aspect`` (span over chord), ``chord_nodes`` as
    ``[low, high]`` and ``load`` (:meth:`SheetLayers.load` at the start of a step) as an upper
    bound. A sheet or load outside them raises :class:`OutsideTraining` instead of being solved.
    None (training) checks nothing."""

    def __init__(self, width: int = 256, limits: dict[str, Any] | None = None) -> None:
        super().__init__()
        self.width, self.limits = width, limits
        rows, cols = torch.tril_indices(SHAPES, SHAPES)
        self.register_buffer("rows", rows, persistent=False)
        self.register_buffer("cols", cols, persistent=False)
        self.compliance = nn.Sequential(
            nn.Linear(NUMBERS + 2 * SHAPES, width),
            nn.SiLU(),
            nn.Linear(width, width),
            nn.SiLU(),
            nn.Linear(width, rows.shape[0]),
        )
        self.stretch = nn.Sequential(nn.Linear(NUMBERS, 32), nn.SiLU(), nn.Linear(32, 2))
        for head in (self.compliance[-1], self.stretch[-1]):
            nn.init.zeros_(cast(nn.Linear, head).weight)
            nn.init.zeros_(cast(nn.Linear, head).bias)

    def config(self) -> dict[str, Any]:
        return {"width": self.width} | ({"limits": self.limits} if self.limits else {})

    def check(self, layers: SheetLayers, f: torch.Tensor) -> None:
        if not self.limits:
            return
        lv = layers.level
        values = {
            "drive_ratio": lv.drive * lv.chord / (lv.bending * lv.span),
            "aspect": lv.span / lv.chord,
            "chord_nodes": float(lv.grid.shape[0]),
            "load": layers.load(f),
        }
        names = {
            "drive_ratio": "drive over plate stiffness",
            "aspect": "span over chord",
            "chord_nodes": "mesh nodes along the chord",
            "load": "load in plate thicknesses",
        }
        found = []
        for key, value in values.items():
            limit = self.limits.get(key)
            if limit is None:
                continue
            low, high = limit if isinstance(limit, list | tuple) else (0.0, limit)
            if not low * (1 - 1e-6) <= value <= high * (1 + 1e-6):  # also true for NaN
                found.append(f"{names[key]} {value:.3g} (trained on {low:.3g} to {high:.3g})")
        if found:
            raise OutsideTraining(
                "the learned sheet solver was not trained for this case and is not used: "
                + ", ".join(found)
                + ". Solve it with Newton"
            )

    def plain_parameters(self) -> list[nn.Parameter]:
        return [*self.compliance[-1].parameters(), *self.stretch[-1].parameters()]

    def factor(self, layers: SheetLayers, u: torch.Tensor, f: torch.Tensor) -> torch.Tensor:
        """The lower-triangular factor of the learned compliance (m, m), without units."""
        weight = cast(nn.Linear, self.compliance[0]).weight
        state = torch.cat((layers.bend(u), layers.scale.square() * f)) / layers.thickness
        state = 0.5 * torch.asinh(state).to(weight)
        numbers = layers.numbers().to(weight)
        # a sheet is as stiff bent up as bent down: the mean of both signs makes this exact
        both = torch.stack((torch.cat((numbers, state)), torch.cat((numbers, -state))))
        v = self.compliance(both).mean(0).double()
        lower = v.new_zeros(SHAPES, SHAPES).index_put((self.rows, self.cols), v)  # type: ignore[arg-type]
        d = torch.diagonal(lower)
        return lower - torch.diag(d) + torch.diag(0.5 * torch.exp(d.clamp(-6.0, 6.0)))

    def coefficients(self, layers: SheetLayers, u: torch.Tensor, f: torch.Tensor) -> torch.Tensor:
        lower = self.factor(layers, u, f)
        return -layers.scale * (lower @ (lower.T @ (layers.scale * f)))

    def steps(self, layers: SheetLayers) -> tuple[torch.Tensor, torch.Tensor]:
        weight = cast(nn.Linear, self.stretch[0]).weight
        s = self.stretch(layers.numbers().to(weight)).double()
        return 2.0 * torch.sigmoid(s[0]), 0.5 * torch.sigmoid(s[1] - 2.0)

    def describe(self) -> dict[str, Any]:
        return {
            "inputs": [
                {
                    "name": "numbers",
                    "channels": NUMBERS,
                    "about": "drive against plate stiffness, span over chord, mesh divisions",
                },
                {
                    "name": "bend",
                    "channels": SHAPES,
                    "about": "present bend on the sheet's smooth shapes, in plate thicknesses",
                },
                {
                    "name": "gradient on the shapes",
                    "channels": SHAPES,
                    "about": "energy gradient pulled back to the sheet's smooth shapes",
                },
            ],
            "stages": {
                "compliance": "Gives the triangular factor of a positive compliance matrix "
                "between the shapes",
                "stretch": "Gives the step number and momentum of the in-plane correction",
            },
            "parallel": ["compliance", "stretch"],
            "outputs": [
                {
                    "name": "update",
                    "per": "vertex",
                    "channels": 3,
                    "about": "displacement: the shapes turn the sheet without stretching it, "
                    "plus the in-plane correction",
                }
            ],
            "spec": self.config(),
        }


def next_move(solver: Solver, problem: Problem, state: State) -> float:
    """The largest move (m) of any vertex that one more update of a sheet solver would make on
    the step that gave ``state``: small when the updates have settled. A warning sign, not a
    bound of the error."""
    memory = state.memory
    if not isinstance(memory, SheetMemory) or memory.step is None:
        raise ValueError("the state does not come from a sheet solver")
    with torch.no_grad():
        gradient = problem.gradient(memory.u, memory.step)
        update, _ = solver.propose(gradient, memory, problem, memory.step)
    return float(update.norm(dim=-1).max())


class ConstantSheetSolver(_SheetLoop):
    """Control: the loop of :class:`SheetSolver` with constants instead of the network."""

    def __init__(self, step: float = 0.6, stretch: float = 1.0) -> None:
        super().__init__()
        self.step, self.stretch = step, stretch

    def config(self) -> dict[str, Any]:
        return {"step": self.step, "stretch": self.stretch}

    def coefficients(self, layers: SheetLayers, u: torch.Tensor, f: torch.Tensor) -> torch.Tensor:
        return -self.step * layers.scale.square() * f

    def steps(self, layers: SheetLayers) -> tuple[float, float]:
        return self.stretch, 0.0


class SmallDenseSheetSolver(_SheetLoop):
    """Control, classical: the stiffness of plate and drive on the same shapes, factorised
    once per structure, gives the coefficients."""

    def coefficients(self, layers: SheetLayers, u: torch.Tensor, f: torch.Tensor) -> torch.Tensor:
        factor = layers.__dict__.get("_factor")
        if factor is None:
            lv = layers.level
            k = lv.bending * layers.plate + lv.drive * layers.spring
            factor = layers.__dict__["_factor"] = torch.linalg.cholesky(k)
        return -torch.cholesky_solve(f[:, None], factor)[:, 0]

    def steps(self, layers: SheetLayers) -> tuple[float, float]:
        return 1.0, 0.0
