# SPDX-License-Identifier: Apache-2.0
"""A deformable-body problem: bodies, energy terms, controls over time.

Each step is one implicit-Euler minimisation

    G(x) = 1/(2 h^2) ||x - y||_M^2 + sum_k E_k(x),     y = x_t + h v_t + h^2 g,

with ``x`` the (N, 3) vertex positions. Terms are plain objects with
``energy(x, ctx) -> scalar`` written in PyTorch (see :mod:`frontier_nedo.energy`), so a new
material or load is a new term and needs no change to the solver.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import torch
from frontier.solvers import (
    Attachment,
    AuxSpec,
    Geometry,
    ParamRange,
    State,
    Step,
    Structure,
    precise,
)
from frontier.solvers import Problem as BaseProblem
from frontier.solvers.fallback import at_rounding, reachable, rounding
from frontier.solvers.problem import VTK_LINE, VTK_TETRA, VTK_TRIANGLE
from frontier.solvers.run import limit

from .contact import Obstacle, ObstacleContact, PairContact
from .energy import (
    Inertia,
    SolidHyperelastic,
    StepContext,
    Term,
    det3,
    positions,
    reads_displacements,
)
from .mesh import Scene
from .motion import MovingObstacle, RigidMotion
from .sheet import SheetLevel

Controls = Callable[[float], dict[str, Any]]

GAMMA = 0.9  # fraction of the contact clearance one update may use
#: a solid element below this fraction of its volume at rest is crushed (:meth:`Problem.refused`)
CRUSHED = 0.1
#: seed of the rounding perturbation of :meth:`Problem.precision_floor` (fixed, so a step's
#: floor does not change between calls)
ROUNDING_SEED = 1729
#: pinned vertices that do not move as one translation (a clip on a door) become one input
#: triple each, up to this many; more keep the translation of their mean
PINNED_ROWS_MAX = 64
#: candidate pairs per pair contact an exported step keeps when it holds all of them
#: (frontier-deploy lists detected pairs above it: ``ALL_CANDIDATES_MAX``)
MAX_EXPORT_PAIRS = 250_000
#: entries of a rigid motion's pose inputs: R row by row, then the translation
POSE = (*(f"r{i}{j}" for i in range(3) for j in range(3)), "sx", "sy", "sz")


@dataclass(frozen=True)
class RuntimeParam:
    """A runtime parameter of a problem (``frontier.solvers.Problem.runtime_params``): its
    range and how it reaches the potential. ``apply(value)`` sets it on the terms; ``value``
    is a float, or a 0-d tensor in an exported step (tensor operations only)."""

    default: float
    min: float
    max: float
    apply: Callable[[float | torch.Tensor], None]


@dataclass(eq=False)
class Problem(BaseProblem):
    """Everything one deformable simulation needs; scenarios build these.

    ``pinned_targets(t)`` gives the positions of pinned vertices at time ``t`` (a moving
    bone, a pushed guidewire, a clamp). ``controls(t)`` returns values the terms read (gas
    fill, anchor points, loads, ``obstacle_offset/<name>``). ``quasi_static`` drops velocities
    after each step: the time step is a load step. For stiff static problems where L-BFGS
    stops early, ``newton_reference=True`` makes the float64 reference the rod Newton
    (:mod:`.rod_newton`) and ``meta["reference"] = "newton"`` the general one (:mod:`.newton`).

    Deployed steps (:meth:`inputs`) read: ``pinned_offset_x|y|z`` (a translation of all pinned
    vertices from their positions at ``t = 0``), ``obstacle_<name>_x|y|z`` (obstacle
    offsets) and every scalar control by name (non-alphanumeric characters become ``_``).
    Signals: the support reaction ``reaction_x|y|z`` (N, force of the supports on the bodies),
    ``displacement_max`` (m), ``obstacle_penetrations``, ``min_pair_distance`` and the
    scenario's own ``signal_fns``.

    ``displacement=True`` (scenario parameter ``displacement: true``) makes the unknowns the
    displacements ``u = x - X`` from the rest positions ``X``, with ``X`` kept in float64
    (:attr:`origin`). A float32 solver then keeps the precision a stiff material needs:
    terms that support it (``displacement = True``, see :mod:`.energy`) form edge vectors and
    strains without rounding coordinates of order 1 m. Other terms get ``X + u``. States,
    ``x_prev``, the inertial target and the control ``load_shape`` are displacements;
    :meth:`positions` gives the points, and fields, signals, ``signal_fns`` and
    ``pinned_targets`` see positions as before. The network's inputs (gradients, updates)
    are the same in both forms, so trained checkpoints run on either.
    """

    name: str
    scene: Scene
    terms: Sequence[Term]
    dt: float
    steps: int
    gravity: tuple[float, float, float] = (0.0, 0.0, -9.81)
    pinned_targets: Callable[[float], torch.Tensor] | None = None
    controls: Controls | None = None
    initial_positions: torch.Tensor | None = None
    initial_velocity: torch.Tensor | None = None
    obstacles: list[Obstacle] = field(default_factory=list)
    quasi_static: bool = False
    meta: dict[str, Any] = field(default_factory=dict)
    # a signal returns a float or a 0-d tensor; tensor signals keep a step exportable
    signal_fns: dict[str, Callable[[torch.Tensor, StepContext], float | torch.Tensor]] = field(
        default_factory=dict
    )
    newton_reference: bool = False
    newton_tolerance: float = 1e-7
    # replaces the factorised solve in each Newton iteration (see :mod:`.inner`)
    newton_inner: Any = None
    newton_stats: list[dict[str, Any]] | None = None
    displacement: bool = False
    # start states in float64: rollouts and training then keep the unknowns and evaluate the
    # gradient in float64, whatever precision the solver's network has
    double: bool = False
    # what the sheet solver needs to know of a flat stiff sheet (:mod:`.sheet`)
    sheet: SheetLevel | None = None
    # scalar parameters a deployed step takes as inputs (stiffness, load, friction)
    runtime: dict[str, RuntimeParam] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.inertia = Inertia(self.scene)
        self.pair_contacts = [t for t in self.terms if isinstance(t, PairContact)]
        self.obstacle_contacts = [t for t in self.terms if isinstance(t, ObstacleContact)]
        self._anchor: torch.Tensor | None = None
        self._pinned_any = bool(self.scene.pinned.any())
        self._pinned_count = int(self.scene.pinned.sum())
        self._export = False
        self._listed = False
        # contact state set from outside (a runtime that loops single iterations owns
        # detection): lagged values and active masks, see ``use_anchor``
        self._anchored: tuple[dict[str, torch.Tensor], list[tuple[Any, Any]]] | None = None

    @property
    def device(self) -> torch.device:
        return self.scene.rest.device

    @property
    def has_contact(self) -> bool:
        return bool(self.pair_contacts or self.obstacle_contacts)

    # -- displacement form ---------------------------------------------------------------------

    def use_displacement(self, on: bool = True) -> Problem:
        """Switch the unknowns to displacements from the rest positions (before stepping)."""
        self.displacement = on
        self.__dict__.pop("_pin_base", None)
        return self

    @property
    def origin(self) -> torch.Tensor | None:
        """Rest positions in float64 (the reference of the displacements), or None."""
        if not self.displacement:
            return None
        cached = self.__dict__.get("_origin")
        if cached is None or cached.device != self.scene.rest.device:
            cached = self.__dict__["_origin"] = precise(self.scene.rest.detach())
        return cached

    def positions(self, x: torch.Tensor) -> torch.Tensor:
        """The points of unknowns ``x``: ``x`` itself, or rest + ``x`` for displacements."""
        o = self.origin
        return x if o is None else (o + x.to(o.dtype)).to(x.dtype)

    def unknowns(self, points: torch.Tensor) -> torch.Tensor:
        """The unknowns of positions ``points`` (the inverse of :meth:`positions`)."""
        o = self.origin
        if o is None:
            return points
        return (points.to(o.dtype) - o.to(points.device)).to(points.dtype)

    def absolute(self, x: torch.Tensor, ctx: StepContext) -> tuple[torch.Tensor, StepContext]:
        """Positions and a context in positions, for terms and functions that read points."""
        if ctx.origin is None:
            return x, ctx
        controls = ctx.controls
        shape = controls.get("load_shape")
        if isinstance(shape, torch.Tensor):  # in the unknowns' form, like ``x_prev``
            controls = {**controls, "load_shape": positions(shape.to(x), ctx)}
        return positions(x, ctx), StepContext(
            positions(ctx.x_prev, ctx),
            ctx.v_prev,
            positions(ctx.y, ctx),
            ctx.h,
            ctx.t,
            controls,
            ctx.lagged,
            aux=ctx.aux,
        )

    # -- frontier.solvers.Problem --------------------------------------------------------------

    def structure(self) -> Structure:
        s = self.scene
        return Structure(s.vertex_count, s.graph_edges, s.body_id, len(s.bodies), ~s.pinned)

    def initial(self) -> State:
        x = (
            self.scene.rest.clone()
            if self.initial_positions is None
            else self.initial_positions.clone()
        )
        v = torch.zeros_like(x) if self.initial_velocity is None else self.initial_velocity.clone()
        aux = self._aux_initial()
        if self.double:
            x, v = precise(x), precise(v)
        return State(self.unknowns(x), v, aux=aux or None)

    # -- auxiliary state: from the terms that keep one ------------------------------------------

    def _aux_terms(self) -> list[Any]:
        return [t for t in self.terms if callable(getattr(t, "aux_state", None))]

    def aux_state(self) -> dict[str, AuxSpec]:
        out: dict[str, AuxSpec] = {}
        for term in self._aux_terms():
            out.update(term.aux_state())
        return out

    def _aux_initial(self) -> dict[str, torch.Tensor]:
        out: dict[str, torch.Tensor] = {}
        for term in self._aux_terms():
            out.update(term.aux_initial())
        return out

    def advance(
        self,
        aux: Mapping[str, torch.Tensor],
        x: torch.Tensor,
        inputs: Mapping[str, torch.Tensor],
        step: Step,
    ) -> dict[str, torch.Tensor]:
        ctx = self._context_at(step)
        out = dict(aux)
        for term in self._aux_terms():
            out.update(term.advance(aux, x, ctx, inputs))
        return out

    def control_values(self, t: float, previous_t: float) -> dict[str, Any]:
        values = dict(self.controls(t)) if self.controls else {}
        given = self.input_values
        if given is not None:
            prev = self.previous_input_values or given
            for key, motion in self.motions().items():
                names = [f"motion_{key}_{e}" for e in POSE]
                if all(n in given for n in names):
                    motion.given = {
                        float(previous_t): _pose([prev[n] for n in names]),
                        float(t): _pose([given[n] for n in names]),
                    }
            for name, key in self._scalar_controls().items():
                if name in given:
                    values[key] = given[name]
            for name, load in self._pressure_fields().items():
                if name in given and load.field is not None:
                    values[load.field] = given[name]
            for o in self.obstacles:
                names = [f"obstacle_{_clean(o.name)}_{a}" for a in "xyz"]
                if all(n in given for n in names):
                    values[f"obstacle_offset/{o.name}"] = torch.stack([given[n] for n in names])
                    values[f"obstacle_offset_prev/{o.name}"] = torch.stack([prev[n] for n in names])
            return values
        if self.controls:
            for k, v in self.controls(previous_t).items():
                if k.startswith("obstacle_offset/"):
                    values["obstacle_offset_prev/" + k.split("/", 1)[1]] = v
        return values

    def context(self, step: Step) -> StepContext:
        ctx: StepContext = step.data["ctx"]
        ctx.controls["contact_scale"] = step.curriculum
        return ctx

    def begin(self, state: State) -> Step:
        """Inertial target with pinned vertices placed; the first iterate moves from ``x_t``
        toward it without crossing anything (step-bounded when there is contact)."""
        assert state.v is not None
        h = self.dt
        t1 = state.t + h
        g = torch.tensor(self.gravity, dtype=state.x.dtype, device=state.x.device)
        y = state.x + h * state.v + h * h * g
        pinned = self.scene.pinned
        given = self.input_values
        origin = self.origin
        if given is not None and self._pinned_any and "pinned_0_x" in given:
            rows = range(self._pinned_count)
            pts = torch.stack(
                [torch.stack([given[f"pinned_{k}_{a}"] for a in "xyz"]) for k in rows]
            )
            y[pinned] = self._pinned_target(pts).to(y.dtype)
        elif given is not None and self._pinned_any and "pinned_offset_x" in given:
            shift = torch.stack([given[f"pinned_offset_{a}"] for a in "xyz"]).to(y.dtype)
            y[pinned] = self._pinned_target(self._pinned_base().to(y.dtype) + shift)
        elif self.pinned_targets is not None and self._pinned_any:
            y[pinned] = self._pinned_target(self.pinned_targets(t1)).to(y.dtype)
        else:
            y[pinned] = state.x[pinned]
        if origin is not None:
            origin = origin.to(y.device)
        controls = self.control_values(t1, state.t)
        aux = dict(state.aux or {})
        ctx = StepContext(state.x, state.v, y, h, t1, controls, origin=origin, aux=aux)
        x = y.clone()
        if self._anchored is not None:
            lagged, active = self._anchored
            ctx.lagged.update(lagged)
            for c, (vt, ss) in zip(self.pair_contacts, active, strict=True):
                c.vt_active, c.ss_active = vt, ss
            return Step(state, x, h, t1, {"ctx": ctx, "fresh": False})
        if self.has_contact:
            start = StepContext(state.x, state.v, x, h, t1, ctx.controls, origin=origin, aux=aux)
            self._detect(state.x, start)
            delta, _ = limit(x - state.x, self._bound(state.x, start))
            x = torch.where(pinned[:, None], x, state.x + delta)
        return Step(state, x, h, t1, {"ctx": ctx})

    def energy(self, x: torch.Tensor, step: Step) -> torch.Tensor:
        ctx = self.context(step)
        total = self.inertia.energy(x, ctx)
        if ctx.origin is None:
            for term in self.terms:
                total = total + term.energy(x, ctx)
            return total
        points: tuple[torch.Tensor, StepContext] | None = None
        for term in self.terms:
            if reads_displacements(term):
                total = total + term.energy(x, ctx)
            else:  # a term that reads positions: correct, with the precision of positions
                points = points or self.absolute(x, ctx)
                total = total + term.energy(*points)
        return total


    def bound(self, x: torch.Tensor, step: Step) -> torch.Tensor | None:
        return self._bound(x, self.context(step)) if self.has_contact else None

    # -- training episodes: the schedule on another clock -----------------------------------

    def retime(self, clock: Callable[[float], float]) -> Problem:
        """Run the problem's schedule on ``clock``: at time ``t`` the controls, the pinned
        targets and the rigid motions take the values of the schedule at ``clock(t)``. A
        clock ``min(t / k, t_hold)`` loads ``k`` times slower and holds the load from
        ``t_hold`` on (training episodes, :func:`episode_clock`). Pinned targets and
        controls that follow a rigid motion are retimed once, not twice."""
        inside = [0]

        def outer(fn: Callable[[float], Any]) -> Callable[[float], Any]:
            def warped(t: float) -> Any:
                inside[0] += 1
                try:
                    return fn(clock(t))
                finally:
                    inside[0] -= 1

            return warped

        def inner(fn: Callable[[float], Any]) -> Callable[[float], Any]:
            return lambda t: fn(t if inside[0] else clock(t))

        if self.pinned_targets is not None:
            self.pinned_targets = outer(self.pinned_targets)
        if self.controls is not None:
            self.controls = outer(self.controls)
        for motion in self.motions().values():
            motion.fn = inner(motion.fn)
        return self

    # -- acceptance: what a residual is measured against ---------------------------------------

    def load_terms(self) -> list[Any]:
        """Terms that apply a load (``load = True`` on the term: pressure, point loads, gas,
        frame acceleration)."""
        return [t for t in self.terms if getattr(t, "load", False)]

    def term_gradient(self, term: Any, x: torch.Tensor, step: Step) -> torch.Tensor:
        """Gradient of one term at ``x`` as :meth:`energy` evaluates it; pinned rows zero."""
        ctx = self.context(step)
        with torch.enable_grad():
            xr = x.detach().requires_grad_(True)
            e = (
                term.energy(xr, ctx)
                if self._reads_unknowns(term, ctx)
                else term.energy(*self.absolute(xr, ctx))
            )
            if not e.requires_grad:
                return torch.zeros_like(x)
            (g,) = torch.autograd.grad(e, xr)
        return g.masked_fill(~self.free[:, None].to(g.device), 0.0)

    @staticmethod
    def _reads_unknowns(term: Any, ctx: StepContext) -> bool:
        return ctx.origin is None or reads_displacements(term)

    def load_scale(self, x: torch.Tensor, step: Step) -> float | None:
        """The external forces of the step over the free vertices (N): the weight (gravity
        times the lumped masses) and the forces of the load terms at ``x``, combined as
        ``sqrt(|weight|^2 + |loads|^2)`` so they cannot cancel. The inertial force of the
        step is in its start residual, which the acceptance scale also takes. None when the
        step carries no external force."""
        free = self.free.to(x.device)
        g = torch.tensor(self.gravity, dtype=torch.float64).norm()
        weight = float(g) * float(self.scene.mass.cpu().double()[free.cpu()].square().sum().sqrt())
        loads = self.load_terms()
        applied = 0.0
        if loads:
            total = sum((self.term_gradient(t, x, step) for t in loads), torch.zeros_like(x))
            applied = float(total.cpu().double().norm())
        scale = (weight**2 + applied**2) ** 0.5
        return scale if scale > 0 else None

    def precision_floor(self, x: torch.Tensor, step: Step) -> float:
        """The rounding floor of the gradient at ``x`` in its precision: the change of the
        gradient when every free unknown moves by its own rounding error (machine epsilon
        times its magnitude, random signs). Stiff terms turn the rounding of the unknowns
        into force; this measures it with one extra gradient. On membranes, rods and solids
        it is 3 to 4 times the float32 gradient at the float64 solution
        (:func:`.precision.floor`), see ``tests/test_acceptance.py``. Zero in float64, where
        it is far below any ratio a learned step is asked for."""
        if x.dtype == torch.float64:
            return 0.0
        gen = torch.Generator().manual_seed(ROUNDING_SEED)
        sign = torch.randint(0, 2, x.shape, generator=gen).to(x) * 2 - 1
        free = self.free.to(x.device)[:, None]
        delta = sign * torch.finfo(x.dtype).eps * x.abs() * free
        change = self.gradient(x + delta, step) - self.gradient(x, step)
        return float(change.cpu().double().norm())

    def moved(self, x: torch.Tensor, step: Step) -> bool:
        """Re-detect candidate pairs and re-lag friction once anything moved rq/8."""
        if not self.has_contact or self._anchored is not None:
            return False  # anchored from outside: the runtime re-detects
        ctx = self.context(step)
        if self._anchor is None or self._anchor.shape != x.shape or step.data.get("fresh", True):
            step.data["fresh"] = False
            self._detect(x, ctx)
            return True
        if not self.pair_contacts or (self._export and not self._listed):
            return False  # exported: every candidate pair is always in the potential
        reach = min(c.rq for c in self.pair_contacts) / 8.0
        if self._listed:
            self._moved_listed(x, ctx, reach)
            return False
        if float((x - self._anchor).norm(dim=-1).max()) >= reach:
            self._detect(x, ctx)
            return True
        return False

    def _pressure_fields(self) -> dict[str, Any]:
        """The surface pressure loads by input field name (``face_pressure``, or
        ``face_pressure_<k>`` with several), each told which control holds a given pressure."""
        from .pressure import SurfacePressureLoad

        loads = [t for t in self.terms if isinstance(t, SurfacePressureLoad)]
        named = {
            ("face_pressure" if len(loads) == 1 else f"face_pressure_{k}"): t
            for k, t in enumerate(loads)
        }
        for name, load in named.items():
            load.field = f"field/{name}"
        return named

    def input_fields(self) -> dict[str, tuple[int, ...]]:
        """The net face pressure (Pa, per triangle, before the ``load_scale`` ramp) of each
        surface pressure load: a deployed step takes it from outside (a fluid model in a
        partitioned coupling) instead of running the scenario's pressure model."""
        return {n: (int(t.triangles.shape[0]),) for n, t in self._pressure_fields().items()}

    def input_fields_at(self, state: State) -> dict[str, torch.Tensor]:
        """The face pressures the scenario's own model gives for the step from ``state``."""
        named = self._pressure_fields()
        if not named:
            return {}
        step = self.begin(state)
        ctx = self.context(step)
        out: dict[str, torch.Tensor] = {}
        for name, load in named.items():
            shape = load.load_shape(step.start, ctx).detach()
            out[name] = load.face_pressure(shape, ctx).detach().cpu().double()
        return out

    def reference_runtime(self) -> dict[str, Any]:
        """With the ``newton_krylov`` option: the Newton and PCG settings and the constant
        tensors a deployed runner needs (:func:`.newton_krylov.runtime`); else empty."""
        from .newton_krylov import runtime

        return runtime(self)

    def reference_lineage(self) -> dict[str, Any]:
        """How :meth:`converge` solves, for the run's verification report: with the scenario
        option ``newton_krylov``, its settings and the counts so far
        (:func:`.newton_krylov.lineage`); else empty."""
        from .newton_krylov import lineage

        return lineage(self)

    def reference_graphs(self) -> list[dict[str, Any]]:
        """What the preconditioner of the ``newton_krylov`` option adds to a deployed bundle
        (:func:`.newton_krylov.graphs`); else empty."""
        from .newton_krylov import graphs

        return graphs(self)

    def converge(
        self, x: torch.Tensor, step: Step, *, max_iter: int, tolerance: float
    ) -> tuple[torch.Tensor, int, list[float]] | None:
        """Newton's method for the float64 reference, else None (L-BFGS).

        ``newton_reference`` uses :mod:`.rod_newton` (sparse Hessian from coloured products,
        for rod networks with clips, ties and contact) to the absolute residual
        ``newton_tolerance`` or ``tolerance`` if smaller. ``meta["reference"] = "newton"``
        uses :mod:`.newton` (element tangents for solids, a dense Hessian otherwise).

        With an iterative linear solve (:func:`.krylov.krylov`) a step aims for no less than
        its forces resolve in float64 (:func:`frontier.solvers.fallback.reachable`). One that
        ends above ``tolerance`` at that rounding is kept and counted in ``newton_stats``
        (``kept_at_rounding``); one that stops above it goes on with direct solves and is
        counted too (``finished_direct``)."""
        newton: Any
        if self.newton_reference:
            from .rod_newton import newton

            tolerance, limit = min(tolerance, self.newton_tolerance), 100
        elif self.meta.get("reference") == "newton":
            from .newton import newton

            limit = 60
        else:
            return None
        finish = getattr(self.newton_inner, "finish", False)
        noise = rounding(self, x, step) if finish else 0.0
        limits = {"tolerance": reachable(tolerance, noise), "max_iter": min(max_iter, limit)}
        x, used, trace = newton(
            self, x, step, inner=self.newton_inner, stats=self.newton_stats, **limits
        )
        if not finish or not trace or trace[-1] <= tolerance:
            return x, used, trace
        record: dict[str, Any] = {"kept_at_rounding": True}
        if not at_rounding(trace[-1], noise):
            x, more, rest = newton(self, x, step, **limits)
            used, trace = used + more, trace + rest
            above = trace[-1] > tolerance and not at_rounding(trace[-1], noise)
            record = {"finished_direct": True, "unconverged": above}
        if self.newton_stats is not None:
            self.newton_stats.append(record)
        return x, used, trace

    def diverged(self, x: torch.Tensor) -> bool:
        if not bool(torch.isfinite(x).all()):
            return True
        x = self.positions(x)
        rest = self.scene.rest
        extent = float((rest.max(0).values - rest.min(0).values).norm())
        return float((x - rest).norm(dim=-1).max()) > 50.0 * max(extent, 1e-3)

    def refused(self, x: torch.Tensor) -> str:
        """Also refuses solids with crushed elements: a volume below :data:`CRUSHED` of the
        element's own at rest, or negative (turned inside out), and a solid stretched past its
        material's ``stretch_limit`` when it has one. A stable Neo-Hookean solid carries both
        with finite forces, so a step's force test passes them, and so does a converged
        solution."""
        reason = super().refused(x)
        if reason:
            return reason
        at = self.positions(x.detach())
        for term in self.terms:
            if not isinstance(term, SolidHyperelastic) or not term.tets.numel():
                continue
            f = term.deformation(at.double())
            ratio = det3(f)
            bad = ratio < CRUSHED
            if bool(bad.any()):
                worst = int(ratio.argmin())
                body = self.scene.bodies[int(self.scene.body_id[term.tets[worst, 0]])].name
                return (
                    f"{int(bad.sum())} of {ratio.numel()} solid elements crushed or inverted, the "
                    f"worst in {body} at {float(ratio[worst]):.2f} of its volume at rest"
                )
            if term.stretch_limit is not None:
                stretch = torch.linalg.matrix_norm(f, 2)  # the largest principal stretch
                worst = int(stretch.argmax())
                if float(stretch[worst]) > term.stretch_limit:
                    body = self.scene.bodies[int(self.scene.body_id[term.tets[worst, 0]])].name
                    return (
                        f"{body} is stretched to {float(stretch[worst]):.2f} times its length at "
                        f"rest, its material's limit is {term.stretch_limit:g}"
                    )
        return ""

    def fields(self, x: torch.Tensor, step: Step) -> dict[str, torch.Tensor]:
        x, ctx = self.absolute(x, self._context_at(step))
        out: dict[str, torch.Tensor] = {}
        for term in self.terms:
            fn = getattr(term, "fields", None)
            if fn is None:
                continue
            with torch.enable_grad():
                values = fn(x.detach(), ctx)
            for k, v in values.items():
                out[k] = (out[k] + v.detach()) if k in out else v.detach()
        out["displacement"] = (x - self.scene.rest.to(x.dtype)).norm(dim=-1).detach()
        return out

    def signals(self, x: torch.Tensor, step: Step) -> dict[str, float]:
        out = {k: float(v) for k, v in self.signal_tensors(x, step).items()}
        x = self.positions(x)
        if self.pair_contacts and not self._export:
            dmin = float("inf")
            for c in self.pair_contacts:
                c.detect(x)
                dmin = min(dmin, c.stats(x)["min_distance"])
            out["min_pair_distance"] = dmin if dmin != float("inf") else -1.0
        return out

    def signal_tensors(self, x: torch.Tensor, step: Step) -> dict[str, torch.Tensor]:
        x, ctx = self.absolute(x, self._context_at(step))
        out = {
            name: torch.as_tensor(fn(x, ctx), dtype=x.dtype, device=x.device)
            for name, fn in self.signal_fns.items()
        }
        if self._pinned_any:
            reaction = self._reaction(x, ctx)
            for i, a in enumerate("xyz"):
                out[f"reaction_{a}"] = reaction[i]
        out["displacement_max"] = (x - self.scene.rest.to(x.dtype)).norm(dim=-1).max()
        if self.pair_contacts and self._export:
            d = torch.cat([_listed_pair_distances(c, x) for c in self.pair_contacts])
            reach = min(c.rq for c in self.pair_contacts)
            dmin = d.min() if d.numel() else x.new_tensor(float("inf"))
            out["min_pair_distance"] = torch.where(dmin < reach, dmin, -torch.ones_like(dmin))
        if self.obstacle_contacts:
            count = sum((c.distances(x, ctx) < 0).sum() for c in self.obstacle_contacts)
            out["obstacle_penetrations"] = torch.as_tensor(count).to(x.dtype)
        return out

    # -- deployment ----------------------------------------------------------------------------

    def inputs(self) -> dict[str, float]:
        return self.inputs_at(0.0)

    def inputs_at(self, t: float) -> dict[str, float]:
        out: dict[str, float] = {}
        if self._pinned_any and self._pinned_rows():
            assert self.pinned_targets is not None
            pts = self.pinned_targets(t).detach().cpu().double()
            for k in range(pts.shape[0]):
                out.update({f"pinned_{k}_{a}": float(pts[k, i]) for i, a in enumerate("xyz")})
        elif self._pinned_any:
            shift = (
                (self.pinned_targets(t) - self._pinned_base()).mean(0).cpu().double()
                if self.pinned_targets is not None
                else torch.zeros(3, dtype=torch.float64)
            )
            out.update({f"pinned_offset_{a}": float(shift[i]) for i, a in enumerate("xyz")})
        values = self.controls(t) if self.controls else {}
        for o in self.obstacles:
            offset = torch.as_tensor(values.get(f"obstacle_offset/{o.name}", 0.0))
            offset = offset.detach().cpu().double().broadcast_to((3,))
            for i, a in enumerate("xyz"):
                out[f"obstacle_{_clean(o.name)}_{a}"] = float(offset[i])
        for name, key in self._scalar_controls().items():
            out[name] = float(torch.as_tensor(values.get(key, 0.0), dtype=torch.float64))
        for key, motion in self.motions().items():
            r, sh = motion.fn(t)
            flat = torch.cat((r.reshape(-1), sh.reshape(-1))).cpu().double()
            out.update({f"motion_{key}_{e}": float(flat[i]) for i, e in enumerate(POSE)})
        if self._aux_terms():  # time at the end of the step, for the auxiliary state
            out["t"] = float(t)
        return out

    def runtime_params(self) -> dict[str, ParamRange]:
        return {n: ParamRange(p.default, p.min, p.max) for n, p in self.runtime.items()}

    def use_params(self, values: Mapping[str, torch.Tensor] | None) -> None:
        super().use_params(values)
        for name, p in self.runtime.items():
            p.apply(self.param(name))

    def use_inputs(
        self,
        values: Mapping[str, torch.Tensor] | None,
        previous: Mapping[str, torch.Tensor] | None = None,
    ) -> None:
        super().use_inputs(values, previous)
        if values is None:  # back to the clock: forget the poses given by inputs
            for motion in self.motions().values():
                motion.given = None

    def motions(self) -> dict[str, RigidMotion]:
        """The rigid motions a deployed step takes as pose inputs (``motion_<key>_r00`` ...
        ``_sz``, ``R`` row by row and the translation): those of moving obstacles (keyed by
        the obstacle's name) and of terms (clips on a door, keyed by the term's name)."""
        cached = self.__dict__.get("_motions")
        if cached is None:
            cached = {}
            seen: set[int] = set()

            def add(key: str, m: Any) -> None:
                if isinstance(m, RigidMotion) and id(m) not in seen:
                    seen.add(id(m))
                    cached[_clean(key)] = m

            for o in self.obstacles:
                if isinstance(o, MovingObstacle):
                    add(o.name, o.motion)
            for term in self.terms:
                name = str(getattr(term, "name", type(term).__name__))
                add(name, getattr(term, "motion", None))
                for value in vars(term).values():
                    for i, item in enumerate(value if isinstance(value, (list, tuple)) else []):
                        label = getattr(item, "name", "") or str(i)
                        add(f"{name}_{label}", getattr(item, "motion", None))
            self.__dict__["_motions"] = cached
        return cached

    def _pinned_rows(self) -> bool:
        """Whether the pinned vertices take one input triple each: their targets do not
        move as one translation (sampled over the run) and there are few of them."""
        cached = self.__dict__.get("_pin_rows")
        if cached is None:
            cached = False
            count = self._pinned_count
            if self.pinned_targets is not None and 0 < count <= PINNED_ROWS_MAX:
                base = self._pinned_base().cpu().double()
                span = float((base.max(0).values - base.min(0).values).max()) or 1.0
                for k in range(9):
                    t = k * self.steps * self.dt / 8.0
                    shift = self.pinned_targets(t).detach().cpu().double() - base
                    if float((shift - shift.mean(0)).abs().max()) > 1e-9 * span:
                        cached = True
                        break
            self.__dict__["_pin_rows"] = cached
        return cached

    def prepare_export(
        self,
        max_pairs: int = MAX_EXPORT_PAIRS,
        pair_capacity: Sequence[tuple[int, int]] | None = None,
    ) -> None:
        """Make the problem exportable: no detection inside the graph.

        Without ``pair_capacity`` every candidate contact pair stays in the potential (pairs
        beyond the query radius add nothing); pair contact with more than ``max_pairs``
        candidates is refused. With it (one ``(vertex-triangle, segment-segment)`` capacity
        per pair contact) the step takes its candidate pairs as inputs (``use_pairs``),
        found by the runtime's own detection, and applies the same re-detection rule as an
        eager step on them: pairs within the query radius at the anchor are in the
        potential, and the anchor moves once anything moved rq/8."""
        if pair_capacity is not None:
            if len(pair_capacity) != len(self.pair_contacts):
                raise ValueError(
                    f"pair_capacity has {len(pair_capacity)} entries for "
                    f"{len(self.pair_contacts)} pair contacts"
                )
            for c, (n_vt, n_ss) in zip(self.pair_contacts, pair_capacity, strict=True):
                c.use_listed(int(n_vt), int(n_ss))
            self._listed = True
        else:
            for c in self.pair_contacts:
                c.use_all_candidates(max_pairs)
        for term in self.terms:
            prepare = getattr(term, "prepare_export", None)
            if prepare is not None:
                prepare()
        self._export = True

    def use_pairs(self, pairs: Sequence[Sequence[torch.Tensor]]) -> None:
        """Candidate pairs for a listed export, one ``(vt, vt_valid, ss, ss_valid)`` per
        pair contact (see ``PairContact.use_pairs``)."""
        for c, p in zip(self.pair_contacts, pairs, strict=True):
            c.use_pairs(*p)

    def contact_reach(self) -> float | None:
        """How far anything may move from the anchor before contact is re-detected (rq/8 of
        the pair contacts), or None when it never is."""
        if not self.pair_contacts:
            return None
        return min(c.rq for c in self.pair_contacts) / 8.0

    def anchor_state(
        self, x: torch.Tensor, step: Step
    ) -> tuple[dict[str, torch.Tensor], list[tuple[torch.Tensor, torch.Tensor]]]:
        """Detect at ``x`` (listed pairs: mark those within the query radius active) and
        return what the potential then reads: the lagged values (friction loads ...) and
        per pair contact its active masks. ``use_anchor`` sets them on later steps."""
        ctx = self.context(step)
        self._detect(x, ctx)
        lagged = {k: v for k, v in ctx.lagged.items() if isinstance(v, torch.Tensor)}
        return lagged, [(c.vt_active, c.ss_active) for c in self.pair_contacts]

    def use_anchor(
        self,
        lagged: dict[str, torch.Tensor] | None,
        active: Sequence[tuple[torch.Tensor, torch.Tensor]] = (),
    ) -> None:
        """Take the contact state of ``anchor_state`` instead of detecting: ``begin`` neither
        detects nor bounds its first iterate and ``moved`` does nothing (the runtime owns
        detection). ``None`` restores detection."""
        self._anchored = None if lagged is None else (dict(lagged), list(active))

    def _moved_listed(self, x: torch.Tensor, ctx: StepContext, reach: float) -> None:
        """The re-detection rule without a decision in Python: re-mark the active pairs,
        re-lag and move the anchor, then keep the new values only where anything moved
        ``reach`` from the anchor (fixed shapes, so the step can be traced)."""
        anchor = self._anchor
        assert anchor is not None
        moved = (x.detach() - anchor).norm(dim=-1).max() >= reach
        lagged = dict(ctx.lagged)
        active = [(c.vt_active, c.ss_active) for c in self.pair_contacts]
        self._detect(x, ctx)
        for k, old in lagged.items():
            new = ctx.lagged.get(k)
            if isinstance(old, torch.Tensor) and isinstance(new, torch.Tensor):
                ctx.lagged[k] = torch.where(moved, new, old)
        for c, (vt, ss) in zip(self.pair_contacts, active, strict=True):
            c.vt_active = torch.where(moved, c.vt_active, vt)
            c.ss_active = torch.where(moved, c.ss_active, ss)
        self._anchor = torch.where(moved, x.detach(), anchor)

    def geometry(self) -> Geometry:
        rows, types = [], []
        for body, off in zip(self.scene.bodies, self.scene.offsets, strict=True):
            groups = (
                [(body.tets, VTK_TETRA)] if body.tets.numel() else [(body.triangles, VTK_TRIANGLE)]
            )
            groups.append((body.segments, VTK_LINE))
            for cells, vtk in groups:
                if cells.numel():
                    c = cells.cpu() + off
                    pad = torch.full((c.shape[0], 4), -1, dtype=torch.long)
                    pad[:, : c.shape[1]] = c
                    rows.append(pad)
                    types.append(torch.full((c.shape[0],), vtk, dtype=torch.uint8))
        from .drawing import obstacle_surface

        extent = float(self.scene.rest.abs().max()) * 1.5 + 0.1
        attachments = []
        for o in self.obstacles:
            p, f = obstacle_surface(o, extent)
            attachments.append(Attachment(o.name, o.kind, p, f, self._motion(o)))
        scene = {
            "scenario": self.meta.get("scenario", self.name),
            "domain": self.meta.get("domain"),
            "parameters": self.meta.get("parameters", {}),
            "units": {"length": "m", "time": "s", "mass": "kg"},
            "bodies": [
                {
                    "name": b.name,
                    "points": [o, o + b.vertex_count],
                    "elements": {
                        "tets": int(b.tets.shape[0]),
                        "triangles": int(b.triangles.shape[0]),
                        "segments": int(b.segments.shape[0]),
                    },
                }
                for b, o in zip(self.scene.bodies, self.scene.offsets, strict=True)
            ],
            "rod_radius": self.meta.get("rod_radius"),
            "dt": self.dt,
        }
        return Geometry(torch.cat(rows), torch.cat(types), attachments, scene)

    # -- helpers -------------------------------------------------------------------------------

    def _pinned_target(self, points: torch.Tensor) -> torch.Tensor:
        """Pinned positions as unknowns (``pinned_targets`` and inputs give positions)."""
        o = self.origin
        if o is None:
            return points
        rest = o.to(points.device)[self.scene.pinned]
        return (points.to(rest.dtype) - rest).to(points.dtype)

    def _pinned_base(self) -> torch.Tensor:
        cached = self.__dict__.get("_pin_base")
        if cached is None:
            base = (
                self.pinned_targets(0.0)
                if self.pinned_targets is not None
                else self.positions(self.initial().x)[self.scene.pinned]
            )
            cached = self.__dict__["_pin_base"] = base.detach().clone()
        return cached

    def _scalar_controls(self) -> dict[str, str]:
        """Input name -> control key of the scalar controls (as at ``t = 0``)."""
        cached = self.__dict__.get("_scalar_keys")
        if cached is None:
            values = self.controls(0.0) if self.controls else {}
            cached = {
                _clean(k): k
                for k, v in values.items()
                if not k.startswith("obstacle_offset")
                and (isinstance(v, (int, float)) or (torch.is_tensor(v) and v.numel() == 1))
            }
            self.__dict__["_scalar_keys"] = cached
        return cached

    def _reaction(self, x: torch.Tensor, ctx: StepContext) -> torch.Tensor:
        """Force of the supports on the bodies: the potential's gradient summed over the
        pinned vertices (the inertia term is zero there)."""
        with torch.enable_grad():
            xr = x.detach().requires_grad_(True)
            total = sum((term.energy(xr, ctx) for term in self.terms), xr.new_zeros(()))
            if not total.requires_grad:
                return x.new_zeros(3)
            (g,) = torch.autograd.grad(total, xr)
        return g[self.scene.pinned].sum(0).detach()

    def _motion(self, o: Obstacle) -> Callable[[float], torch.Tensor] | None:
        if self.controls is None:
            return None
        controls = self.controls

        def at(t: float) -> torch.Tensor:
            v = controls(t).get(f"obstacle_offset/{o.name}", 0.0)
            return torch.as_tensor(v, dtype=torch.float64).detach().cpu().broadcast_to((3,))

        return at

    def _context_at(self, step: Step) -> StepContext:
        if "ctx" in step.data:
            return self.context(step)
        x = step.state.x
        v = step.state.v if step.state.v is not None else torch.zeros_like(x)
        o = self.origin
        origin = None if o is None else o.to(x.device)
        controls = self.control_values(step.t, step.t)
        aux = dict(step.state.aux or {})
        return StepContext(x, v, x, self.dt, step.t, controls, origin=origin, aux=aux)

    def _read(
        self, term: object, x: torch.Tensor, ctx: StepContext
    ) -> tuple[torch.Tensor, StepContext]:
        """``(x, ctx)`` as ``term`` reads them: positions unless it reads displacements."""
        if ctx.origin is None or reads_displacements(term):
            return x, ctx
        return self.absolute(x, ctx)

    def _detect(self, x: torch.Tensor, ctx: StepContext) -> None:
        for c in self.pair_contacts:
            if c.listed:
                c.refresh(*self._read(c, x, ctx))
            elif not self._export:
                c.detect(positions(x, ctx))
            c.lag(*self._read(c, x, ctx))
        for c in self.obstacle_contacts:
            c.lag(*self._read(c, x, ctx))
        self._anchor = x.detach().clone()

    def _bound(self, x: torch.Tensor, ctx: StepContext) -> torch.Tensor:
        bound = x.new_full((x.shape[0],), float("inf"))
        for c in self.obstacle_contacts:
            verts, clear = c.bound(*self._read(c, x, ctx))
            bound.scatter_reduce_(0, verts, GAMMA * clear.to(x.dtype), "amin")
        for c in self.pair_contacts:
            verts, clear = c.bound(*self._read(c, x, ctx))
            if verts.numel():
                bound.scatter_reduce_(0, verts, GAMMA * clear.to(x.dtype), "amin")
            bound = bound.clamp_max(c.rq / 8.0)
        return bound


def _listed_pair_distances(c: PairContact, x: torch.Tensor) -> torch.Tensor:
    d = torch.cat(c.pair_distances(x))
    if not c.listed:
        return d
    valid = torch.cat((c.vt_valid, c.ss_valid)) > 0
    return torch.where(valid, d, torch.full_like(d, float("inf")))


def _pose(values: Sequence[torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor]:
    """``(R, s)`` from the 12 pose inputs (R row by row, then s)."""
    flat = torch.stack(list(values))
    return flat[:9].reshape(3, 3), flat[9:]


def _clean(name: str) -> str:
    return re.sub(r"[^0-9A-Za-z_]", "_", name)
