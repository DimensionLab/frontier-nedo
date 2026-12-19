# SPDX-License-Identifier: Apache-2.0
"""General deformables: a sheet draping over an obstacle, a clamped solid beam, a hanging cable.

These three cover the element families (shells, solids, rods) and both kinds of contact.
Training on all three gives a general solver that domain scenarios fine-tune from.
"""

from __future__ import annotations

from typing import Any

import torch

from ..constraints import SurfaceSampleContact
from ..contact import Obstacle, ObstacleContact, PairContact
from ..energy import HingeBending, MembraneNeoHookean, RodElastic, SolidHyperelastic
from ..mesh import Body, Scene
from ..problem import Problem
from ..shapes import box_tets, grid_sheet, polyline, resample_curve
from . import device_of, pick, register


@register("sheet_drape", "A cloth sheet falls onto a sphere and a floor, with self contact")
def sheet_drape(params: dict[str, Any], gen: torch.Generator) -> Problem:
    dev = device_of(params)
    n = int(pick(params, "resolution", gen, 18, 36))
    size = pick(params, "size", gen, 0.6, 1.2)
    # the sheet starts flat at ``height`` (default 0.35 m) above the floor
    pts, tris = grid_sheet(n, n, size, size, z=float(params.get("height", 0.35)))
    tilt = pick(params, "tilt", gen, -0.3, 0.3)
    rot = torch.tensor(
        [
            [1, 0, 0],
            [0, torch.cos(torch.tensor(tilt)), -torch.sin(torch.tensor(tilt))],
            [0, torch.sin(torch.tensor(tilt)), torch.cos(torch.tensor(tilt))],
        ],
        dtype=pts.dtype,
    )
    pts = (pts @ rot.T).to(dev)
    density = pick(params, "density", gen, 0.1, 0.4)
    body = Body("sheet", pts, triangles=tris.to(dev), density=density)
    scene = Scene([body])
    mu = pick(params, "mu", gen, 5.0, 50.0, log=True)
    lam = mu * pick(params, "lambda_ratio", gen, 1.5, 3.0)
    k_bend = pick(params, "bending", gen, 1e-6, 5e-3, log=True)
    spacing = size / (n - 1)
    obstacles = [
        Obstacle(
            "ball",
            "sphere",
            {
                "center": torch.tensor([0.0, 0.0, 0.12], device=dev),
                "radius": pick(params, "ball_radius", gen, 0.1, 0.2),
            },
        ),
        Obstacle(
            "floor",
            "plane",
            {
                "point": torch.tensor([0.0, 0.0, 0.0], device=dev),
                "normal": torch.tensor([0.0, 0.0, 1.0], device=dev),
            },
        ),
    ]
    friction = pick(params, "friction", gen, 0.1, 0.8)
    terms = [
        MembraneNeoHookean(scene, scene.triangles, mu, lam),
        HingeBending(scene, scene.triangles, k_bend),
        ObstacleContact(
            obstacles,
            torch.arange(scene.vertex_count, device=dev),
            radius=0.004,
            stiffness=1e5,
            friction=friction,
        ),
        PairContact(
            scene,
            radius=0.25 * spacing,
            query_radius=0.5 * spacing,
            stiffness=1e5,
            friction=friction,
        ),
    ]
    # Contact at the vertices alone lets triangle interiors cut into the ball: a triangle's
    # sagitta over the ball (about 5 mm at 18 x 18) exceeds the 4 mm contact radius.
    # ``surface_samples: n`` adds frictionless contact at points inside each triangle on an
    # n-step barycentric grid (0, the default the models were trained with: vertices only).
    samples = int(params.get("surface_samples", 0))
    if samples > 0:
        terms.append(
            SurfaceSampleContact(
                obstacles[:1], scene.triangles, radius=0.004, stiffness=1e5, density=samples
            )
        )
    return Problem(
        "sheet_drape",
        scene,
        terms,
        dt=1 / 300,
        steps=int(params.get("steps", 300)),
        obstacles=obstacles,
        meta={"domain": "basic", "units": "SI"},
    )


@register("beam_sag", "A solid beam clamped at one end bends under its weight")
def beam_sag(params: dict[str, Any], gen: torch.Generator) -> Problem:
    dev = device_of(params)
    length = pick(params, "length", gen, 0.4, 1.0)
    nl = int(pick(params, "resolution", gen, 10, 24))
    width = length * pick(params, "aspect", gen, 0.08, 0.2)
    nw = max(3, int(nl * width / length) + 2)
    pts, tets = box_tets(nl, nw, nw, (length, width, width), origin=(0.0, -width / 2, 0.3))
    pts, tets = pts.to(dev), tets.to(dev)
    pinned = pts[:, 0] < 1e-6
    body = Body(
        "beam", pts, tets=tets, pinned=pinned, density=pick(params, "density", gen, 500, 2000)
    )
    scene = Scene([body])
    young = pick(params, "young", gen, 1e4, 1e6, log=True)
    nu = pick(params, "poisson", gen, 0.3, 0.45)
    mu, lam = young / (2 * (1 + nu)), young * nu / ((1 + nu) * (1 - 2 * nu))
    stiff_ratio = params.get("stiffness_ratio")
    scale = None
    if stiff_ratio is not None:
        c = pts[tets].mean(1)[:, 0]
        scale = torch.where((c / length * 4).floor() % 2 == 0, 1.0, float(stiff_ratio)).to(
            pts.dtype
        )
    terms = [SolidHyperelastic(scene, scene.tets, mu=mu, lam=lam, scale=scale)]
    return Problem(
        "beam_sag",
        scene,
        terms,
        dt=1 / 300,
        steps=int(params.get("steps", 300)),
        pinned_targets=lambda t: pts[pinned],
        meta={"domain": "basic", "units": "SI"},
    )


@register("cable_hang", "A slack cable hangs between two clamps and lands on a box")
def cable_hang(params: dict[str, Any], gen: torch.Generator) -> Problem:
    dev = device_of(params)
    span = pick(params, "span", gen, 0.4, 1.0)
    slack = pick(params, "slack", gen, 1.05, 1.4)
    radius = pick(params, "radius", gen, 0.002, 0.008)
    spacing = pick(params, "spacing", gen, 0.008, 0.02)
    sag = 0.5 * span * (slack - 1.0) ** 0.5
    ctrl = torch.tensor(
        [
            [-span / 2, 0, 0.4],
            [-span / 4, 0.05, 0.4 + sag * 0.2],
            [0.0, 0.0, 0.42],
            [span / 4, -0.05, 0.4 + sag * 0.2],
            [span / 2, 0, 0.4],
        ]
    )
    pts = resample_curve(ctrl, spacing).to(dev)
    segs = polyline(pts).to(dev)
    pinned = torch.zeros(pts.shape[0], dtype=torch.bool, device=dev)
    pinned[0] = pinned[-1] = True
    body = Body(
        "cable", pts, segments=segs, pinned=pinned, density=pick(params, "density", gen, 0.05, 0.4)
    )
    scene = Scene([body])
    young = pick(params, "young", gen, 5e6, 2e9, log=True)
    area = 3.14159 * radius**2
    inertia = 0.25 * 3.14159 * radius**4
    box = Obstacle(
        "box",
        "box",
        {
            "center": torch.tensor([0.0, 0.0, 0.2], device=dev),
            "half": torch.tensor([0.08, 0.2, 0.12], device=dev),
        },
    )
    friction = pick(params, "friction", gen, 0.1, 0.8)
    terms = [
        RodElastic(scene, scene.segments, young * area, young * inertia),
        ObstacleContact(
            [box],
            torch.arange(scene.vertex_count, device=dev),
            radius=radius,
            stiffness=1e6,
            friction=friction,
        ),
        PairContact(
            scene,
            radius=2 * radius,
            query_radius=4 * radius + spacing,
            stiffness=1e6,
            rest_exclusion=6 * radius + 2 * spacing,
        ),
    ]
    return Problem(
        "cable_hang",
        scene,
        terms,
        dt=1 / 300,
        steps=int(params.get("steps", 300)),
        pinned_targets=lambda t: pts[pinned],
        obstacles=[box],
        meta={"domain": "basic", "units": "SI", "rod_radius": radius},
    )
