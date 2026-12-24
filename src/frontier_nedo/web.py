# SPDX-License-Identifier: Apache-2.0
"""Interactive examples that run in the visitor's browser, from static files.

For each level an example exports for the browser, :func:`export_level` writes:

* an iteration-mode learned-solver bundle (``frontier_deploy``: one ONNX graph per part of a
  step, ``state.npz``, ``manifest.json`` with the loop's rules, ``run.py``), whose runtime
  parameters are the example's physical inputs (graph inputs ``param_<name>``, in the
  example's units) and whose schedule parameters are its motion inputs (the input schedule
  over a grid of values);
* ``template.frr``: the first frame of the rollout, with the parts, the topology, the look
  and the field and signal names, so the page draws the scene before anything runs;
* ``web.json``: how the page turns the graphs' outputs into rollout frames: the unknowns
  drawn per part, how each obstacle moves (an offset input, or a pose input of a rigid
  motion), the fields (``fields.onnx`` outputs with their scale) and signals (``finish``
  outputs, or a per-frame table for signals that depend on time only), and the inputs that
  stay at their defaults in the browser (they change the mesh or the geometry).

Frontier's interactive examples page runs the graphs with onnxruntime-web and
loops them by ``manifest.loop``, as ``run.py`` does with ONNX Runtime.
"""

from __future__ import annotations

import gzip
import json
import sys
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, cast

import numpy as np
import torch
from frontier.examples import ExampleSpec, Level, WebExport, write_web
from frontier.examples.capture import _bodies, capture, frame_limit

from .examples import Plan, covered, drawn_points, load_model, obstacle_points, plan_of
from .motion import MovingObstacle
from .problem import POSE, Problem, RuntimeParam, _clean

#: files compressed for static hosting (a ``.gz`` sibling the server sends to clients that
#: accept gzip)
GZIP_SUFFIXES = (".onnx", ".npz", ".json", ".frr")
GZIP_MIN_BYTES = 4096

Apply = Callable[[Problem, Any], None]


@dataclass(frozen=True)
class WebSetup:
    """How an example runs in the browser.

    ``runtime``: per example input, how its value (in the example's units, a float or a 0-d
    tensor) reaches the built problem's terms. ``schedule``: per example input that moves
    something (it changes the input schedule), the number of grid values (2 when the
    schedule is affine in it). The other inputs stay at their defaults in the browser.
    ``iterations``, ``fallback``, ``fallback_iterations``: the learned step's settings when
    they are not those of the example's own :func:`~frontier_nedo.examples.learned_step`.
    ``target_ratio``: the learned updates stop once the residual is this share of the step's
    first one. ``note``: one line for the page on what the browser's step does and how close
    it stays to the reference.
    """

    levels: tuple[str, ...]
    runtime: Mapping[str, Apply] = field(default_factory=dict)
    schedule: Mapping[str, int] = field(default_factory=dict)
    iterations: int | None = None
    fallback: float | None = None
    fallback_iterations: int | None = None
    target_ratio: float = 1e-2
    note: str = ""
    verify_steps: int = 12

    def export(self) -> WebExport:
        def run(spec: ExampleSpec, level: Level, out: Path) -> dict[str, Any]:
            return export_level(spec, level, out, self)

        return WebExport(self.levels, (*self.runtime, *self.schedule), run)


def term(problem: Problem, name: str) -> Any:
    """The problem's term called ``name``."""
    for t in problem.terms:
        if getattr(t, "name", None) == name:
            return t
    raise KeyError(f"{problem.name} has no term {name!r}")


def _settings(plan: Plan, setup: WebSetup) -> dict[str, Any]:
    own = plan.settings()
    iterations = setup.iterations or own.get("iterations")
    if iterations is None:
        raise ValueError("the example's step has no iteration count: give WebSetup.iterations")
    fallback = setup.fallback if setup.fallback is not None else own.get("fallback")
    return {
        "iterations": int(iterations),
        "fallback": None if fallback is None else float(fallback),
        "fallback_iterations": int(
            setup.fallback_iterations or own.get("fallback_iterations") or 200
        ),
        "target_ratio": setup.target_ratio,
    }


def _grid(lo: float, hi: float, count: int) -> list[float]:
    return [float(v) for v in np.linspace(lo, hi, max(2, int(count)))]


def _gzip_siblings(root: Path) -> int:
    total = 0
    for path in sorted(root.iterdir()):
        if path.suffix in GZIP_SUFFIXES and path.stat().st_size >= GZIP_MIN_BYTES:
            gz = path.with_name(path.name + ".gz")
            gz.write_bytes(gzip.compress(path.read_bytes(), compresslevel=9, mtime=0))
            total += gz.stat().st_size
        elif path.suffix != ".gz":
            total += path.stat().st_size
    return total


def _pinned_rows(problem: Any) -> None:
    """One input triple per pinned vertex whenever there are few: a schedule table holds the
    same inputs at every grid point, and whether pinned targets move as one translation
    can differ between grid points (a translation is a special case of the triples)."""
    from .problem import PINNED_ROWS_MAX

    count = getattr(problem, "_pinned_count", 0)
    if getattr(problem, "pinned_targets", None) is not None and 0 < count <= PINNED_ROWS_MAX:
        problem.__dict__["_pin_rows"] = True


def export_level(spec: ExampleSpec, level: Level, out: Path, setup: WebSetup) -> dict[str, Any]:
    """Write the browser files of ``spec`` at ``level`` into ``out``; returns a summary."""
    from frontier_deploy.learned_solver import ScheduleParam, export_solver

    if spec.model is None:
        raise ValueError(f"example {spec.id} ships no model")
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    defaults = spec.defaults()
    by_name = {p.name: p for p in spec.params}
    plan = plan_of(spec, defaults, level)
    settings = _settings(plan, setup)

    def prepare(problem: Any) -> None:
        if setup.schedule:
            _pinned_rows(problem)
        problem.runtime = {
            name: RuntimeParam(
                float(by_name[name].default),
                float(by_name[name].min if by_name[name].min is not None else 0.0),
                float(by_name[name].max if by_name[name].max is not None else 0.0),
                lambda value, apply=apply, problem=problem: apply(problem, value),
            )
            for name, apply in setup.runtime.items()
        }

    def at(name: str) -> Callable[[float], Problem]:
        def build(value: float) -> Problem:
            problem = cast(Problem, plan_of(spec, {**defaults, name: value}, level).build())
            _pinned_rows(problem)
            return problem

        return build

    schedule = [
        ScheduleParam(
            name,
            float(by_name[name].default),
            float(by_name[name].min),  # type: ignore[arg-type]
            float(by_name[name].max),  # type: ignore[arg-type]
            _grid(by_name[name].min, by_name[name].max, count),  # type: ignore[arg-type]
            at(name),
            by_name[name].unit,
        )
        for name, count in setup.schedule.items()
    ]
    model = load_model(spec.model)
    manifest = export_solver(
        model, plan.problem, plan.values, out, mode="iteration",
        iterations=settings["iterations"], fallback_ratio=settings["fallback"],
        fallback_iterations=settings["fallback_iterations"],
        target_ratio=settings["target_ratio"], verify_steps=setup.verify_steps,
        schedule_params=schedule, prepare=prepare, tensorrt=False,
    )  # fmt: skip
    problem = cast(Problem, plan.build())
    prepare(problem)
    template = _template(spec, level, plan, problem, defaults)
    write_web(template, out / "template.frr")
    web = _web_json(spec, level, plan, problem, manifest, template, setup, schedule)
    (out / "web.json").write_text(json.dumps(web, indent=1) + "\n", encoding="utf-8")
    for extra in ("reference.npz",):  # the export's own check, not needed to run
        (out / extra).unlink(missing_ok=True)
    gz = _gzip_siblings(out)
    ver = manifest["verification"]
    accuracy = _accuracy(spec, level, plan, out, int(web["steps"]))
    return {
        "frames": web["frames"],
        "steps": web["steps"],
        "unknowns": int(manifest["problem"]["unknowns"][0]),
        "params": web["params"]["browser"],
        "bytes_gz": gz,
        "verification": {
            "passed": ver["passed"],
            "x_max_rel_extent": ver["system_parity"]["x_max_rel_extent"],
            "floor_m": ver["system_parity"]["floor"]["x_max_abs"],
            **({"params_passed": ver["params"]["passed"]} if "params" in ver else {}),
        },
        "ort_ms_per_step": ver["timing"]["ort_ms_per_step"],
        "iterations_per_step": ver["iterations"]["per_step_mean"],
        **({"note": setup.note} if setup.note else {}),
        "accuracy": accuracy,
    }


def _accuracy(
    spec: ExampleSpec, level: Level, plan: Plan, bundle: Path, steps: int
) -> dict[str, Any]:
    """The exported graphs run as the page runs them, over the whole example at its default
    inputs, against the reference trajectory. ``bake`` refuses the level when this is over the
    example's bound; exports by other callers get a warning here."""
    from .accuracy import browser_run, measure, reference_run

    bound = plan.options.get("bound")
    if bound is None:
        raise ValueError(f"example {spec.id} states no bound on its distance to the reference")
    problem = cast(Problem, plan.build())
    prepare, only = plan.options.get("prepare"), plan.options.get("only")
    start = prepare(problem) if prepare is not None else None
    found = measure(
        browser_run(bundle, steps),
        reference_run(problem, plan.problem, plan.values, start, covered(bound, problem)),
        bound,
        drawn_points(only(problem) if only is not None else None),
    )
    if not found["error_mm"] <= bound.mm:
        print(
            f"WARNING: {spec.id}, level {level.name}: the browser's run is up to "
            f"{found['error_mm']:.3g} mm from the reference, the bound is {bound.mm:g} mm",
            file=sys.stderr,
        )
    return found


def _template(
    spec: ExampleSpec, level: Level, plan: Plan, problem: Problem, params: dict[str, Any]
) -> Any:
    """The rollout's first frame, as the example's own run records it."""
    o = plan.options
    only = o.get("only")

    def never(_problem: Any, _state: Any) -> Any:
        raise AssertionError("the template runs no step")

    with frame_limit(1), torch.no_grad():
        return capture(
            problem, never, spec=spec, params=params, level=level, fields=plan.fields,
            signals=plan.signals, every=int(o.get("every", 1)),
            attachment_points=obstacle_points(problem), hide=o.get("hide", ()),
            only=only(problem) if only is not None else None, clip_obstacles=o.get("clip"),
        )  # fmt: skip


def _web_json(
    spec: ExampleSpec,
    level: Level,
    plan: Plan,
    problem: Problem,
    manifest: Mapping[str, Any],
    template: Any,
    setup: WebSetup,
    schedule: list[Any],
) -> dict[str, Any]:
    o = plan.options
    io = manifest["interface"]
    inputs = [i["name"] for i in io["inputs"]]
    every = int(o.get("every", 1))
    steps = int(problem.steps)
    frames = steps // every + 1 + (1 if steps % every else 0)
    only = o.get("only")
    bodies, attachments, _ = _bodies(problem, None, only(problem) if only is not None else {})
    hidden = set(o.get("hide", ()))
    moving = {
        ob.name: _clean(ob.name) for ob in problem.obstacles if isinstance(ob, MovingObstacle)
    }
    motions = {id(m): k for k, m in problem.motions().items()}
    obstacles = []
    for a in attachments:
        if a.name in hidden:
            continue
        entry: dict[str, Any] = {"name": a.name, "moves": "static"}
        ob = next((x for x in problem.obstacles if x.name == a.name), None)
        if isinstance(ob, MovingObstacle) and id(ob.motion) in motions:
            key = motions[id(ob.motion)]
            entry.update(moves="pose", inputs=[inputs.index(f"motion_{key}_{e}") for e in POSE])
        elif a.name not in moving:
            names = [f"obstacle_{_clean(a.name)}_{ax}" for ax in "xyz"]
            if all(n in inputs for n in names):
                entry.update(moves="offset", inputs=[inputs.index(n) for n in names])
                entry["rest_offset"] = [
                    float(io["inputs"][inputs.index(n)]["start"]) for n in names
                ]
        obstacles.append(entry)
    finish_signals = list(io["signals"])
    signals: list[dict[str, Any]] = []
    tracks: dict[str, Any] = {}
    for s in plan.signals:
        entry = {"name": s.name, "unit": s.unit, "scale": s.scale}
        src = s.source if s.source is not None else s.name
        if isinstance(src, str):
            entry["output"] = finish_signals.index(src) if src in finish_signals else None
        else:
            key = _clean(s.name)
            tracks[key] = _track(s, problem, every, frames, schedule)
            entry["track"] = key
        signals.append(entry)
    fields = []
    for f in plan.fields:
        src = f.source if f.source is not None else f.name
        fields.append(
            {
                "name": f.name,
                "unit": f.unit,
                "output": src if isinstance(src, str) and src in io["fields"] else None,
                "scale": f.scale,
            }
        )
    browser = [*setup.runtime, *setup.schedule]
    return {
        "version": 1,
        "example": spec.id,
        "level": level.name,
        "problem": plan.problem,
        "steps": steps,
        "every": every,
        "frames": frames,
        "dt": float(problem.dt) * every,
        "unknowns": int(manifest["problem"]["unknowns"][0]),
        "displacement": manifest["problem"]["unknowns_form"] == "displacement",
        "bodies": [{"name": b.name, "index": b.index.astype(int).tolist()} for b in bodies],
        "field_part": bodies[0].name if bodies else None,
        "obstacles": obstacles,
        "fields": fields,
        "signals": signals,
        "tracks": tracks,
        "params": {
            "browser": browser,
            "runtime": list(setup.runtime),
            "schedule": list(setup.schedule),
            "fixed": {p.name: p.default for p in spec.params if p.name not in browser},
        },
        "loop": {
            "iterations": manifest["iterations"],
            "fallback": manifest["fallback"],
            "target_ratio": manifest["loop"]["target_ratio"],
        },
        "model": spec.model.info() if spec.model is not None else None,
    }


def _track(sig: Any, problem: Problem, every: int, frames: int, schedule: list[Any]) -> Any:
    """A signal that depends on time only (and on the motion inputs), per frame: the values at
    the defaults and per schedule parameter over its grid, as the input schedule."""

    def table(p: Problem) -> list[float]:
        dt = float(p.dt) * every
        return [float(np.asarray(sig.read({}, k * dt)).reshape(-1)[0]) for k in range(frames)]

    return {
        "values": table(problem),
        "params": {
            s.name: {"grid": list(s.values), "values": [table(s.problem(v)) for v in s.values]}
            for s in schedule
        },
    }
