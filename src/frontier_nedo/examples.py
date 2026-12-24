# SPDX-License-Identifier: Apache-2.0
"""Interactive examples on NeDO: shared pieces, and the sheet-drape example.

Extensions describe their examples as :class:`frontier.examples.ExampleSpec` and register
them under the ``frontier.examples`` entry point; this module gives them what every NeDO
example needs: loading a shipped model (:func:`load_model`), the learned step with an
opt-in classical fallback (:func:`learned_step`), placing moving obstacles per frame
(:func:`obstacle_points`), running a registered problem into a rollout (:func:`run_problem`)
and the viewer materials (:data:`LOOKS`), in line with the Frontier showcase renders.
"""

from __future__ import annotations

import time
from collections.abc import Callable, Mapping, Sequence
from contextvars import ContextVar
from dataclasses import dataclass, field
from importlib.resources import as_file, files
from typing import Any

import numpy as np
import torch
from frontier.examples import ExampleSpec, Level, ModelRef, Param, Rollout
from frontier.examples.capture import Out, Stepper, capture, device
from frontier.solvers import Acceptance, Attachment, Fallback, Problem, build_problem, solve

from .accuracy import Bound, Recorder, asked, measure, reference_run
from .motion import MovingObstacle
from .solver import NeDO

#: hyperparameters of a NeDO network a checkpoint's card may set
NEDO_PARAMS = ("width", "depth", "history", "initial_scale", "pool", "cells")


def _look(
    color: Sequence[float],
    roughness: float,
    metalness: float = 0.0,
    *,
    sheen: float = 0.0,
    texture: str | None = None,
    opacity: float = 1.0,
    clearcoat: float = 0.0,
    texture_scale: float = 1.0,
) -> dict[str, Any]:
    return {
        "base_colour": [float(c) for c in color],
        "roughness": roughness,
        "metalness": metalness,
        "sheen": sheen,
        "texture": texture,
        "opacity": opacity,
        "clearcoat": clearcoat,
        "texture_scale": texture_scale,
    }


#: viewer materials (linear RGB), the numbers of the showcase looks
#: (``frontier_showcase.looks.MATERIALS``); ``texture`` names a procedural texture of the
#: viewer, ``texture_scale`` its repeats over the part's uv range
LOOKS: dict[str, dict[str, Any]] = {
    "tissue": _look((0.145, 0.022, 0.016), 0.38, clearcoat=1.0, texture="tissue"),
    "tissue_bed": _look((0.10, 0.03, 0.02), 0.6, clearcoat=0.35, texture="tissue"),
    "vessel_wall": _look((0.62, 0.16, 0.13), 0.25, opacity=0.35, texture="tissue"),
    "steel": _look((0.78, 0.78, 0.80), 0.16, 1.0, texture="metal_painted"),
    "fabric": _look((0.86, 0.85, 0.81), 0.62, sheen=0.6, texture="woven", texture_scale=60.0),
    "weave_glass": _look(
        (0.62, 0.64, 0.56), 0.38, sheen=0.5, clearcoat=0.25, texture="woven", texture_scale=75.0
    ),
    "dummy_vinyl": _look((0.78, 0.55, 0.32), 0.42, clearcoat=0.25),
    "rubber": _look((0.018, 0.018, 0.02), 0.62, texture="rubber"),
    "black_plastic": _look((0.02, 0.02, 0.022), 0.38),
    "painted": _look((0.16, 0.165, 0.17), 0.45, clearcoat=0.3, texture="metal_painted"),
    "painted_body": _look((0.55, 0.56, 0.58), 0.32, clearcoat=0.8, texture="metal_painted"),
    "tool_dark": _look((0.02, 0.021, 0.024), 0.32, clearcoat=0.4, texture="metal_painted"),
    "conduit": _look((0.012, 0.012, 0.013), 0.45, clearcoat=0.15, texture="conduit"),
    "floor": _look((0.30, 0.30, 0.31), 0.8, opacity=0.6),
}


def looks(**parts: str) -> dict[str, dict[str, Any]]:
    """A look: part name -> one of :data:`LOOKS`."""
    return {name: dict(LOOKS[material]) for name, material in parts.items()}


# -- models --------------------------------------------------------------------------------


def load_model(model: ModelRef) -> NeDO:
    """A shipped NeDO model (``{"model": state dict, "card": {"model_params"}}``), loaded
    without pickle, in evaluation mode on the CPU."""
    with as_file(files(model.package) / model.resource) as path:
        data = torch.load(path, map_location="cpu", weights_only=True)
    card = data.get("card") or {}
    params = dict(card.get("model_params") or {})
    solver = NeDO(**{k: v for k, v in params.items() if k in NEDO_PARAMS})
    solver.load_state_dict(data.get("model") or data.get("state_dict") or data)
    return solver.eval()


def card(model: ModelRef) -> dict[str, Any]:
    """The card stored with a shipped model."""
    with as_file(files(model.package) / model.resource) as path:
        return dict(torch.load(path, map_location="cpu", weights_only=True).get("card") or {})


def learned_step(
    solver: Any, iterations: int, fallback: float | None = None, fallback_iterations: int = 200
) -> Stepper:
    """``iterations`` learned updates: the deployed step of a NeDO model, learned only by
    default as in :func:`frontier.solvers.solve`. With ``fallback`` (opt-in), L-BFGS (or
    gradient steps) finishes a step whose residual is still above ``fallback`` of its start.

    Pick ``iterations`` and ``fallback`` from the model's measured setting: a residual ratio
    is not an accuracy test on contact scenes (a draped sheet at rest stays at 0.3-0.6 while
    its error to the float64 reference is below 0.5 mm), so a fallback ratio the model never
    reaches hands every step to the classical solver for no gain in accuracy."""
    fb = None if fallback is None else Fallback(fallback, fallback_iterations)

    def step(problem: Problem, state: Any) -> Any:
        return solve(solver, problem, state, iterations=iterations, fallback=fb)

    step.settings = {  # type: ignore[attr-defined]  (read by exports of the example)
        "iterations": iterations,
        "fallback": fallback,
        "fallback_iterations": fallback_iterations,
    }
    return step


def converged_learned_step(solver: Any, max_iterations: int = 80, ratio: float = 1e-4) -> Stepper:
    """Learned updates only, until the residual is ``ratio`` of the step's first one or
    ``max_iterations`` were made, with the state in float64. For a case whose outputs (a
    reaction force, a strain) read the residual a fixed small number of updates leaves."""
    acceptance = Acceptance(ratio=ratio, mode="relative")

    def step(problem: Problem, state: Any) -> Any:
        return solve(
            solver,
            problem,
            state,
            iterations=1,
            acceptance=acceptance,
            max_iterations=max_iterations,
            precise=True,
        )

    step.settings = {  # type: ignore[attr-defined]  (read by exports of the example)
        "iterations": max_iterations,
        "fallback": None,
        "fallback_iterations": 200,
        "acceptance": "relative",
        "acceptance_ratio": ratio,
        "precise": True,
    }
    return step


# -- running -------------------------------------------------------------------------------


def obstacle_points(problem: Problem) -> Callable[[Attachment, float], np.ndarray]:
    """Where each attachment is at time ``t``: carried by its obstacle's rigid motion (a door
    hinge, an engine roll) or translated by the problem's controls."""
    obstacles = {o.name: o for o in getattr(problem, "obstacles", None) or []}

    def place(a: Attachment, t: float) -> np.ndarray:
        p = a.points.detach().to("cpu", torch.float64)
        o = obstacles.get(a.name)
        if isinstance(o, MovingObstacle):
            return o.motion.apply(p, float(t)).numpy()
        if a.motion is not None:
            return (p + a.motion(float(t)).to(torch.float64)).numpy()
        return p.numpy()

    return place


_PLANNING: ContextVar[bool] = ContextVar("frontier_nedo_example_planning", default=False)


@dataclass(frozen=True)
class Plan:
    """What an example's runner runs, without running it (:func:`plan_of`): the registered
    problem and its parameters, the stepper, the exported outputs and the capture options."""

    problem: str
    values: dict[str, Any]
    stepper: Callable[[Any], Stepper]
    fields: list[Out]
    signals: list[Out]
    options: dict[str, Any] = field(default_factory=dict)

    def build(self, device: str | None = None) -> Problem:
        """The problem, built as the runner builds it."""
        gen = torch.Generator().manual_seed(int(self.options.get("seed", 0)))
        return build_problem(self.problem, dict(self.values), gen, device or "cpu")

    def settings(self) -> dict[str, Any]:
        """The learned step's iterations and fallback (:func:`learned_step`), or empty."""
        return dict(getattr(self.stepper(None), "settings", {}))


def plan_of(spec: ExampleSpec, params: Mapping[str, Any], level: Level) -> Plan:
    """The :class:`Plan` of ``spec`` at ``params`` and ``level``: its runner, stopped where it
    would build and run the problem (examples that run through :func:`run_problem`)."""
    token = _PLANNING.set(True)
    try:
        plan = spec.runner(spec, dict(params), level, lambda _f: None)
    finally:
        _PLANNING.reset(token)
    if not isinstance(plan, Plan):
        raise ValueError(f"example {spec.id} does not run through run_problem")
    return plan


def run_problem(
    spec: ExampleSpec,
    params: Mapping[str, Any],
    level: Level,
    progress: Callable[[float], None],
    *,
    problem: str,
    problem_params: Mapping[str, Any],
    stepper: Callable[[Any], Stepper],
    fields: Sequence[Out],
    signals: Sequence[Out],
    every: int = 1,
    hide: Sequence[str] = (),
    seed: int = 0,
    prepare: Callable[[Problem], Any] | None = None,
    only: Callable[[Problem], Mapping[str, Sequence[int]]] | None = None,
    clip: float | None = None,
    bound: Bound | None = None,
) -> Rollout:
    """Build ``problem`` with ``problem_params`` and the level's parameters on the examples
    device, run it with ``stepper(model)`` (the spec's shipped model) and capture the
    rollout. ``prepare(problem)`` may return the start state (default: the problem's);
    ``only(problem)`` names the unknowns drawn per rod body and ``clip`` clamps large
    obstacles to the bodies' surroundings (see :func:`frontier.examples.capture.capture`).
    ``bound`` is how far a whole run may be from the reference trajectory; a run that is about
    to be published is measured against it (:mod:`frontier_nedo.accuracy`)."""
    if _PLANNING.get():
        options = {"every": every, "hide": tuple(hide), "seed": seed, "prepare": prepare,
                   "only": only, "clip": clip, "bound": bound}  # fmt: skip
        values = {**dict(problem_params), **dict(level.params)}
        return Plan(problem, values, stepper, list(fields), list(signals), options)  # type: ignore[return-value]
    if spec.model is None:
        raise ValueError(f"example {spec.id} ships no model")
    dev = device()
    values = {**dict(problem_params), **dict(level.params)}
    built = build_problem(problem, values, torch.Generator().manual_seed(seed), dev)
    model = load_model(spec.model).to(dev)
    state = prepare(built) if prepare is not None else None
    drawn = only(built) if only is not None else None
    step = stepper(model)
    recorder = Recorder(step, built, state) if bound is not None and asked() else None
    with torch.no_grad():
        rollout = capture(
            built,
            recorder or step,
            spec=spec,
            params=params,
            level=level,
            fields=fields,
            signals=signals,
            progress=progress,
            every=every,
            state=state,
            attachment_points=obstacle_points(built),
            hide=hide,
            only=drawn,
            clip_obstacles=clip,
        )
    if recorder is not None and bound is not None:
        t0 = time.perf_counter()
        fresh = build_problem(problem, values, torch.Generator().manual_seed(seed), "cpu")
        start = prepare(fresh) if prepare is not None else None
        rollout.meta["accuracy"] = {
            **measure(
                np.stack(recorder.run),
                reference_run(fresh, problem, values, start, covered(bound, fresh)),
                bound,
                drawn_points(drawn),
            ),
            "measured_in_s": time.perf_counter() - t0,
        }
    return rollout


def covered(bound: Bound, problem: Problem) -> int | None:
    """The steps a bound covers when that is not the whole run."""
    return None if bound.until_s is None else bound.steps(problem)


def drawn_points(only: Mapping[str, Sequence[int]] | None) -> list[int] | None:
    """The unknowns a rod example draws (``only`` of :func:`run_problem`), or ``None`` for all."""
    return None if only is None else sorted({int(i) for rows in only.values() for i in rows})


# -- sheet drape ---------------------------------------------------------------------------

DEFORMABLES = ModelRef("frontier_nedo", "models/deformables.pt")


def _drape(
    spec: ExampleSpec, params: dict[str, Any], level: Level, progress: Callable[[float], None]
) -> Rollout:
    return run_problem(
        spec,
        params,
        level,
        progress,
        problem="nedo/sheet_drape",
        problem_params={
            "size": params["size"],
            "tilt": 0.1,
            "height": params["height"],
            "density": 0.2,
            "mu": params["stiffness"],
            "lambda_ratio": 2.0,
            "bending": params["bending"] * 1e-4,
            "ball_radius": params["ball_radius"],
            "friction": params["friction"],
            # contact inside the triangles too: with vertex contact alone the coarse sheet's
            # triangles cut up to 2.9 mm into the ball (also in the float64 reference)
            "surface_samples": 3,
        },
        # learned only: error of a single step p90 0.3 mm against the 2 mm bound at ratio 0.3-0.6
        stepper=lambda model: learned_step(model, 10),
        # from 0.14 s on, as the sheet lands, the errors add up to 125 mm (medium) and 165 mm
        # (coarse); 300 updates per step still leave 111 mm. It is the model's error: the
        # float64 reference, started off by 1e-9 m, stays within 1.5 mm of itself
        bound=Bound(
            5.0,
            until_s=0.14,
            note="Once the sheet lands, do not trust the folds shown here: they lie up to 165 mm "
            "from the reference solver's. This is an error of the model. The reference repeats "
            "its own folds within 1.5 mm.",
        ),
        fields=[
            Out("displacement", "mm", scale=1e3),
            Out("max_stretch", ""),
            Out("membrane_energy_density", "J/m²"),
            Out("obstacle_contact_force", "N"),
        ],
        signals=[
            Out("sheet/max_displacement", "mm", source="displacement_max", scale=1e3),
            Out("sheet/obstacle_penetrations", "", source="obstacle_penetrations"),
        ],
    )


# Estimated run times (``est_seconds_gpu``) are CPU measurements scaled by 0.5 for a GPU worker: the
# wall time of the default level baked on an Apple M1 Max (4 threads, on a machine heavily shared
# with other jobs), the other levels scaled by their unknowns (by their step count where only the
# time step changes). Estimates, not GPU measurements.
def web_export(
    levels: tuple[str, ...],
    runtime: Mapping[str, Callable[[Problem, Any], None]],
    schedule: Mapping[str, int] | None = None,
) -> Any:
    """The browser files of an example (:mod:`frontier_nedo.web`), imported when baked."""
    from frontier.examples import WebExport

    def run(spec: ExampleSpec, level: Level, out: Any) -> dict[str, Any]:
        from .web import WebSetup, export_level

        return export_level(spec, level, out, WebSetup(levels, runtime, schedule or {}))

    return WebExport(levels, (*runtime, *(schedule or {})), run)


def set_terms(problem: Problem, names: Sequence[str], **values: Any) -> None:
    """Set attributes of the problem's terms called ``names`` (a runtime parameter's way in)."""
    terms = {getattr(t, "name", None): t for t in problem.terms}
    for name in names:
        if name not in terms:
            raise KeyError(f"{problem.name} has no term {name!r}")
        for key, value in values.items():
            setattr(terms[name], key, value)


def _drape_stiffness(problem: Problem, value: Any) -> None:
    lam = 2.0 * value  # the example's lambda_ratio
    set_terms(problem, ["membrane"], mu=value, lam=lam)


def _drape_friction(problem: Problem, value: Any) -> None:
    set_terms(problem, ["obstacle_contact", "pair_contact"], mu=value)


SHEET_DRAPE = ExampleSpec(
    id="sheet-drape",
    title="Cloth sheet draped over a ball",
    summary="A cloth sheet falls onto a ball and the floor and settles.",
    description=(
        "A square cloth sheet falls onto a ball and the floor and settles, with friction and "
        "self contact. NeDO's general deformables model solves every step."
    ),
    params=(
        Param(
            "height",
            "Drop height",
            "m",
            "float",
            0.35,
            min=0.3,
            max=0.5,
            step=0.01,
            help="Height of the sheet's centre at the start; the ball's top is at 0.27 m.",
        ),
        Param("size", "Sheet size", "m", "float", 0.9, min=0.6, max=1.2, step=0.05),
        Param(
            "stiffness",
            "Sheet stiffness (shear modulus)",
            "N/m",
            "float",
            15.0,
            min=5.0,
            max=50.0,
            step=1.0,
            help="Membrane shear modulus per unit width; cotton is about 10-30 N/m.",
        ),
        Param(
            "bending", "Bending stiffness", "×1e-4 N·m", "float", 1.0, min=0.01, max=50.0, step=0.01
        ),
        Param("ball_radius", "Ball radius", "m", "float", 0.15, min=0.1, max=0.2, step=0.01),
        Param("friction", "Friction", "", "float", 0.4, min=0.1, max=0.8, step=0.05),
    ),
    levels=(
        Level("coarse", "Coarse: 18 x 18 mesh", {"resolution": 18}, 70.0),
        Level("medium", "Medium: 26 x 26 mesh", {"resolution": 26}, 146.0),
        Level("fine", "Fine: 36 x 36 mesh", {"resolution": 36}, 279.0),
    ),
    default_level="coarse",
    fields=("displacement", "max_stretch", "membrane_energy_density", "obstacle_contact_force"),
    signals=("sheet/max_displacement", "sheet/obstacle_penetrations"),
    look=looks(sheet="fabric", ball="painted", floor="floor"),
    model=DEFORMABLES,
    runner=_drape,
    extension="frontier-nedo",
    # in the browser: stiffness and friction; the drop height, sheet and ball sizes change
    # the scene and stay at their defaults
    web=web_export(
        ("coarse", "medium"), {"stiffness": _drape_stiffness, "friction": _drape_friction}
    ),
)


def examples() -> list[ExampleSpec]:
    """The examples of ``frontier-nedo`` (the ``frontier.examples`` entry point)."""
    return [SHEET_DRAPE]
