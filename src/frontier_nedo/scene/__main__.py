# SPDX-License-Identifier: Apache-2.0
"""Command line for scene files.

    python -m frontier_nedo.scene check scene.yaml [--json report.json]
    python -m frontier_nedo.scene run scene.yaml --steps 100 --solver newton --out runs/scene
    python -m frontier_nedo.scene run scene.yaml --solver learned --checkpoint best.pt \\
        --iterations 10 [--fallback 0.05] --check 5 --picture scene.png --film scene.gif

``check`` reads the scene (meshes, repair, tetrahedralisation, articulated assemblies),
builds the problem and prints a report: bodies, mesh checks, tet quality, links, joints,
unknowns and warnings. ``run`` steps the problem with the float64 Newton reference or a
trained NeDO checkpoint and writes ``rollout.npz`` (positions per frame, times, per-step
residuals and iterations, cells, visual meshes per frame) and ``summary.json``. ``--picture``
and ``--film`` draw the rollout (:mod:`frontier.examples.picture`), without a display. With the
Frontier runtime (``frontier_train``) installed it also writes the rollout store
``predictions/<name>.zarr`` that Frontier's viewers read.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

from . import build_problem_from_scene, load, visual_frames, visual_meshes
from .model import SceneError


def _clean(value: Any) -> Any:
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, np.generic):
        return _clean(value.item())
    if isinstance(value, np.ndarray):
        return _clean(value.tolist())
    if isinstance(value, dict):
        return {str(k): _clean(v) for k, v in value.items() if not str(k).startswith("_")}
    if isinstance(value, list | tuple):
        return [_clean(v) for v in value]
    return value


def report(path: str | Path) -> dict[str, Any]:
    """What ``check`` prints, as a mapping."""
    t0 = time.perf_counter()
    scene = load(path)
    t_load = time.perf_counter() - t0
    problem = build_problem_from_scene(scene)
    s = problem.scene
    out: dict[str, Any] = {
        "scene": scene.name,
        "units": scene.units,
        "dt": scene.dt,
        "steps": scene.steps,
        "bodies": [
            {
                "name": b.name,
                "role": b.role,
                "vertices": int(b.points.shape[0]),
                "tets": int(b.tets.shape[0]),
                "triangles": int(b.triangles.shape[0]),
                "segments": int(b.segments.shape[0]),
                "material": b.material.as_dict(),
                "fixed": int(b.fixed.sum()),
                "pinned": int(b.pinned.sum()),
                "bbox_m": [b.points.min(0).tolist(), b.points.max(0).tolist()]
                if b.points.size
                else None,
                "mass_kg": b.mass,
                "visual": None if b.visual is None else int(b.visual.points.shape[0]),
                **b.report,
            }
            for b in scene.bodies
        ],
        "links": [
            {
                "name": k.name,
                "mass_kg": k.mass,
                "collision_shapes": len(k.collision),
                "visual_shapes": len(k.visual),
                "fixed": k.fixed,
            }
            for k in scene.links
        ],
        "joints": [
            {
                "name": j.name,
                "type": j.type,
                "parent": j.parent,
                "child": j.child,
                "lower": j.lower,
                "upper": j.upper,
                "swing": j.swing,
                "stiffness": j.stiffness,
                "damping": j.damping,
            }
            for j in scene.joints
        ],
        "problem": {
            "vertices": s.vertex_count,
            "unknowns": 3 * int((~s.pinned).sum()),
            "mass_kg": float(s.mass[~s.pinned].sum()),
            "terms": [t.name for t in problem.terms],
            "reference": "newton" if problem.newton_reference else "lbfgs",
        },
        "seconds_to_load": t_load,
        "warnings": scene.warnings,
    }
    return _clean(out)


def _print_report(rep: dict[str, Any]) -> None:
    print(f"scene {rep['scene']}: units {rep['units']}, dt {rep['dt']:g} s, {rep['steps']} steps")
    for b in rep["bodies"]:
        cells = ", ".join(f"{b[k]} {k}" for k in ("tets", "triangles", "segments") if b[k])
        print(
            f"  {b['name']:<20} {b['role']:<8} {b['vertices']} vertices, {cells or 'primitive'}"
            f"; material {b['material'].get('name')}; fixed {b['fixed']}, pinned {b['pinned']}"
        )
        if "tets" in b and isinstance(b.get("tets"), dict):
            q = b["tets"]
            print(
                f"    tets: {q.get('tets')} (target edge {q.get('target_edge', '-')}),"
                f" min dihedral {q.get('dihedral_min_deg', 0):.1f} deg, quality min"
                f" {q.get('quality_min', 0):.3f} median {q.get('quality_median', 0):.3f},"
                f" volume ratio {q.get('volume_ratio', float('nan')):.3f}"
            )
        surf = b.get("surface")
        if isinstance(surf, dict):
            print(
                f"    surface: watertight {surf['watertight']}, manifold {surf['manifold']},"
                f" components {surf['components']}"
            )
    for k in rep["links"]:
        print(
            f"  link {k['name']:<24} {k['mass_kg']:.3g} kg, {k['collision_shapes']} collision"
            f" shapes{' (fixed base)' if k['fixed'] else ''}"
        )
    for j in rep["joints"]:
        print(f"  joint {j['name']:<23} {j['type']:<10} {j['parent']} -> {j['child']}")
    p = rep["problem"]
    print(
        f"problem: {p['vertices']} vertices, {p['unknowns']} unknowns, {p['mass_kg']:.4g} kg free"
        f" mass; terms {', '.join(p['terms'])}; reference {p['reference']}"
    )
    for w in rep["warnings"]:
        print(f"warning: {w}")


def cmd_check(args: argparse.Namespace) -> int:
    rep = report(args.scene)
    _print_report(rep)
    if args.json:
        Path(args.json).write_text(json.dumps(rep, indent=2))
    return 0


def load_solver(path: str | Path, device: str = "cpu") -> Any:
    """A NeDO checkpoint written by Frontier training (``best.pt``) or a bare state dict."""
    from frontier_nedo import NeDO

    blob = torch.load(path, map_location=device, weights_only=True)
    state = blob.get("model", blob) if isinstance(blob, dict) else blob
    params = (
        dict((blob.get("card") or {}).get("model_params", {})) if isinstance(blob, dict) else {}
    )
    solver = NeDO(**params) if params else NeDO()
    solver.load_state_dict(state)
    return solver.to(device).eval()


def cmd_run(args: argparse.Namespace) -> int:
    from frontier.solvers import Fallback, reference, solve

    scene = load(args.scene)
    overrides: dict[str, Any] = {"device": args.device}
    if args.steps:
        overrides["steps"] = args.steps
    if args.dt:
        overrides["dt"] = args.dt
    problem = build_problem_from_scene(scene, **overrides)
    if args.solver == "learned":
        if not args.checkpoint:
            print("run: --solver learned needs --checkpoint", file=sys.stderr)
            return 2
        solver = load_solver(args.checkpoint, args.device)
        fallback = Fallback(ratio=args.fallback) if args.fallback else None

        def stepper(p: Any, s: Any) -> Any:
            return solve(solver, p, s, iterations=args.iterations, fallback=fallback)
    else:

        def stepper(p: Any, s: Any) -> Any:
            return reference(p, s)

    state = problem.initial()
    states, reports = [state], []
    frames = [problem.positions(state.x).detach().double().cpu().numpy()]
    times = [0.0]
    rows: list[dict[str, Any]] = []
    signals: dict[str, list[float]] = {}
    failed = None
    t_run = time.perf_counter()
    for k in range(problem.steps):
        state, rep = stepper(problem, state)
        if problem.diverged(state.x):
            failed = {"step": k + 1, "reason": "diverged"}
            break
        frames.append(problem.positions(state.x).detach().double().cpu().numpy())
        times.append(state.t)
        states.append(state)
        reports.append(rep)
        rows.append(
            {
                "iterations": rep.iterations,
                "residual0": rep.residual0,
                "residual": rep.residual,
                "seconds": rep.seconds,
                "fallback_iterations": rep.fallback_iterations,
            }
        )
        if not args.quiet:
            print(
                f"step {k + 1:4d}  t {state.t:.4f}  iterations {rep.iterations:3d}  residual "
                f"{rep.residual0:.3e} -> {rep.residual:.3e}  {rep.seconds:.2f} s",
                flush=True,
            )
    seconds = time.perf_counter() - t_run
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    s = problem.scene
    arrays: dict[str, Any] = {
        "positions": np.stack(frames).astype(np.float32),
        "times": np.asarray(times),
        "iterations": np.asarray([r["iterations"] for r in rows], np.int32),
        "residual0": np.asarray([r["residual0"] for r in rows]),
        "residual": np.asarray([r["residual"] for r in rows]),
        "triangles": s.triangles.cpu().numpy(),
        "tets": s.tets.cpu().numpy(),
        "segments": s.segments.cpu().numpy(),
        "body_id": s.body_id.cpu().numpy(),
        "pinned": s.pinned.cpu().numpy(),
    }
    for name, pts in visual_frames(problem, frames).items():
        arrays[f"visual/{name}/positions"] = pts.astype(np.float32)
    for name, tris in visual_meshes(problem).items():
        arrays[f"visual/{name}/triangles"] = tris
    np.savez_compressed(out / "rollout.npz", **arrays)
    iters = [r["iterations"] for r in rows]
    summary = {
        "scene": scene.name,
        "solver": args.solver if args.solver == "newton" else str(args.checkpoint),
        "steps": len(rows),
        "failed": failed,
        "seconds": seconds,
        "seconds_per_step": seconds / max(len(rows), 1),
        "iterations_mean": float(np.mean(iters)) if iters else None,
        "iterations_max": int(max(iters)) if iters else None,
        "residual_max": max((r["residual"] for r in rows), default=None),
        "residual_ratio_max": max(
            (r["residual"] / r["residual0"] for r in rows if r["residual0"] > 0), default=None
        ),
        "bodies": [b.name for b in problem.scene.bodies],
    }
    if args.check:
        summary["check"] = _check(problem, states, args.check)
    (out / "summary.json").write_text(json.dumps(_clean(summary), indent=2))
    _store(problem, frames, times, rows, signals, out)
    print(json.dumps(_clean(summary)))
    if args.check:
        c = summary["check"]
        print(
            f"Check: {c['steps']} steps solved again by the converged reference from the same"
            f" state. Distance: at most {c['max_mm']:.3g} mm, typically {c['median_mm']:.3g} mm;"
            f" the largest movement in one of these steps is {c['moved_mm']:.3g} mm."
        )
    if args.picture or args.film:
        _draw(problem, scene.name, states, reports, args)
    return 0 if failed is None else 1


def _check(problem: Any, states: list[Any], count: int) -> dict[str, Any]:
    """The error of single steps: ``count`` steps spread over the run, each solved by the
    converged float64 reference from the state the run was in, against what the run made of it.
    Meshing a scene twice gives two meshes, so two runs cannot be compared point by point."""
    from frontier.solvers import reference

    last = len(states) - 1
    picked = sorted({round(k) for k in np.linspace(0, last - 1, min(count, last))})
    worst, typical, moved = [], [], []
    for k in picked:
        exact, _ = reference(problem, states[k])
        start, end, made = (
            problem.positions(s.x).detach().double().cpu()
            for s in (states[k], exact, states[k + 1])
        )
        gap = 1e3 * (made - end).norm(dim=-1)
        worst.append(float(gap.max()))
        typical.append(float(gap.median()))
        moved.append(1e3 * float((end - start).norm(dim=-1).max()))
    return {
        "steps": len(picked),
        "max_mm": max(worst),
        "median_mm": float(np.median(typical)),
        "moved_mm": max(moved),
    }


def _draw(
    problem: Any, name: str, states: list[Any], reports: list[Any], args: argparse.Namespace
) -> None:
    """The run as a picture and a film, from its states: nothing is solved again."""
    from frontier.examples import ExampleSpec, Level
    from frontier.examples.capture import capture
    from frontier.examples.picture import save_film, save_picture

    from ..examples import obstacle_points

    level = Level("scene", "", {}, 0.0)
    learned = args.solver == "learned"
    steps = iter(zip(states[1:], reports, strict=True))
    rollout = capture(
        problem,
        lambda _problem, _state: next(steps),
        spec=ExampleSpec(
            id=name, title=name.replace("_", " ").capitalize(), summary="", description="",
            params=(), levels=(level,), default_level="scene", fields=(), signals=(), look={},
            model=None, runner=lambda *_: None,  # type: ignore[arg-type, return-value]
            extension="frontier-nedo",
        ),
        params={},
        level=level,
        fields=(),
        signals=(),
        steps=len(reports),
        state=states[0],
        model={"name": Path(args.checkpoint).name} if learned else {},
        attachment_points=obstacle_points(problem),
        clip_obstacles=1.0,
    )  # fmt: skip
    rollout.meta["solver"] = "Classical reference solver in float64, no trained model."
    if args.picture:
        print(f"Picture: {save_picture(rollout, args.picture)}")
    if args.film:
        print(f"Film: {save_film(rollout, args.film)}")


def _store(
    problem: Any,
    frames: list[np.ndarray],
    times: list[float],
    rows: list[dict[str, Any]],
    signals: dict[str, list[float]],
    out: Path,
) -> None:
    """The Frontier rollout store, when the Frontier runtime is installed."""
    try:
        from frontier_train.learned_solver.rollout import (  # type: ignore[import-not-found]
            write_rollout,
        )
    except ImportError:
        return
    result = {
        "frames": frames,
        "times": times,
        "fields": {},
        "signals": {
            "residual": [0.0] + [r["residual"] for r in rows],
            "iterations": [0.0] + [float(r["iterations"]) for r in rows],
            **signals,
        },
        "reports": [],
        "failed": None,
    }
    try:
        write_rollout(problem, result, out, problem.name)
    except Exception as exc:  # the npz is the primary output; the store is a convenience
        print(f"the Frontier rollout store was not written: {exc}", file=sys.stderr)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m frontier_nedo.scene")
    sub = parser.add_subparsers(dest="cmd", required=True)
    check = sub.add_parser("check", help="read a scene and report on it")
    check.add_argument("scene")
    check.add_argument("--json", help="also write the report as JSON")
    run = sub.add_parser("run", help="simulate a scene and write the rollout")
    run.add_argument("scene")
    run.add_argument("--steps", type=int)
    run.add_argument("--dt", type=float)
    run.add_argument("--solver", choices=("newton", "learned"), default="newton")
    run.add_argument("--checkpoint")
    run.add_argument("--iterations", type=int, default=10)
    run.add_argument(
        "--fallback",
        type=float,
        default=0.0,
        help="hand a step to the classical solver above this residual ratio",
    )
    run.add_argument("--device", default="cpu")
    run.add_argument("--out", default="runs/scene")
    run.add_argument(
        "--check",
        type=int,
        default=0,
        metavar="N",
        help="solve N steps again with the converged reference and print the distance",
    )
    run.add_argument("--picture", help="six moments of the run as a PNG")
    run.add_argument("--film", help="the run as a .gif or .mp4")
    run.add_argument("--quiet", action="store_true")
    args = parser.parse_args(argv)
    try:
        return cmd_check(args) if args.cmd == "check" else cmd_run(args)
    except SceneError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
