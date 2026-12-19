# Neural Deformation Optimizer for Frontier

A learned iterative solver for deformable bodies. A small mesh graph network (113,380
parameters at the default width 96) reads the gradient of each implicit time step's
potential, its last gradients and updates, and proposes the next vertex update. It is
trained on the potential itself: no simulation data. New physics is a new energy term.

Based on the Neural Deformable Optimizer of Zhou, Zhou, Cao, Macklin and Chen (2026),
<https://zhoujingyu.com/nedo/>, Apache-2.0 (see `src/frontier_nedo/NOTICE`).

## Install

In Frontier: **Resources → Extensions → Community extensions → Neural Deformation
Optimizer → Install**, or paste this repository's link into **Install from GitHub**.

From a shell, into the Python environment of a Frontier runtime:

```bash
pip install git+https://github.com/DimensionLab/frontier-nedo
```

The extension needs the Frontier SDK (`frontier.solvers`), which every Frontier runtime has.

## Use

```yaml
task: learned_solver
solver: {name: nedo, params: {width: 96, depth: 1, history: 1}}
scenarios:
  - {name: nedo/sheet_drape, weight: 1}
  - {name: nedo/beam_sag, weight: 1}
  - {name: nedo/cable_hang, weight: 1}
train: {steps: 30000, batch_size: 8, pool_size: 16, lr: 3.0e-4}
```

`src/frontier_nedo/configs/deformables.yaml` is a complete configuration with evaluation
cases. In Python:

```python
from frontier.solvers import build_problem, solve, verify
from frontier_nedo import NeDO

problem = build_problem("nedo/beam_sag", {"resolution": 20})
solver = NeDO()
state, report = solve(solver, problem, problem.initial(), iterations=10)
```

### Coarse pooling

`params: {pool: true, width: 89}` adds two coarse levels to every message-passing block: the
mean of the hidden state over voxel clusters of each body (a 6³ grid over its bounding box,
`cells` to change it, rebuilt at the start of every time step) and over the whole body. A
vertex then hears from the whole body in one block rather than one mesh edge per block. At
width 89 the network has 113,657 parameters, about the default count. Measured on held-out
harness, surgical and airbag cases with equal training time, it gave 0.87 of the default
network's error overall: 47 % less on the organ probe and 11 % less on the airbag, and
no difference on the harness after longer training. The default stays `pool: false`, so
existing checkpoints load unchanged.

### Iterative linear solves in the reference

A scenario whose float64 reference is a Newton solve factorises each tangent directly. That is the
default, and the right choice for small problems. `newton_krylov` solves by preconditioned conjugate
gradients instead:

```yaml
params:
  newton_krylov:
    preconditioner: ic0  # ic0, block-jacobi, jacobi, amg or learned
    setup: step          # once per load step, or "iteration"
    forcing: 0.5         # stop at forcing * |g|, tighter as Newton converges
    max_iter: 1000       # iterations per linear solve
```

Every accepted step meets the same tolerance; where a problem has several equilibria, the path, and
so the end state, can differ. `problem.reference_lineage()` returns the settings and the running
counts for a report. `preconditioner: learned` is a separate package. Write to
hello@dimensionlab.org for access. Without it the option stops with that message.

## Simulate your own meshes, CAD and robots

A scene file defines a simulation from files instead of code: STL, OBJ, PLY, glTF, VTU/VTK,
Gmsh, Exodus, MED, XDMF, STEP/IGES and USD meshes as solids, shells, rods, rigid bodies or
obstacles; materials by name or value with units; fixed and moving supports; URDF, MJCF or
USD assemblies with joints; contact; pressure, point loads and frame acceleration.

```bash
pip install frontier-nedo                 # + [cad] for STEP/IGES, [articulated] for URDF/MJCF/USD
python -m frontier_nedo.scene check scene.yaml   # mesh checks, tet quality, unknowns, warnings
python -m frontier_nedo.scene run scene.yaml --steps 60 --out runs/gripper
```

```yaml
units: mm
dt: 0.005
steps: 60
bodies:
  - name: finger
    mesh: finger.stl
    role: solid
    target_edge: 6                        # tetrahedralised by fTetWild
    material: silicone_shore_40
    pinned: [{box: {min: [-40, -20, 62], max: [0, 20, 80]}}]
    motion: {keyframes: [{t: 0, translate: [0, 0, 0]}, {t: 0.15, translate: [5, 0, 0]}]}
  - name: object
    mesh: object.stl
    role: solid
    material: {base: silicone_shore_20, young: 0.3 MPa}
  - {name: table, role: obstacle, shape: {plane: {point: [0, 0, 0], normal: [0, 0, 1]}}}
contact: {radius: 0.8, stiffness: 1.0e9, friction: 0.8}
```

The full format, with articulated assemblies, the `<frontier>` URDF element and the
`joints.yaml` sidecar, is in [`docs/scene-format.md`](docs/scene-format.md). Two examples
ship in `src/frontier_nedo/scene/examples`: `sheet_drape` (the `nedo/sheet_drape` scenario
with an STL ball) and `gripper` (two STL fingers squeeze an STL object). In Python,
`frontier_nedo.scene.load(path)` returns the scene and `build_problem_from_scene(scene)` the
problem; in a training or evaluation config the scenario is
`{name: nedo/scene, params: {scene: path/to/scene.yaml}}`.

Rigid bodies and links are six vertices that carry the body's exact mass, centre of mass and
inertia, kept rigid by stiff springs; collision surfaces, joints (fixed, revolute,
continuous, prismatic, spherical) and soft parts attached to links are linear ties on them,
and joint springs, dampers and limits are energy terms (`joints.py`).

**The learned solver on new geometry.** NeDO is a mesh graph network trained on the energy,
so it runs on any mesh. Running is not the same as being accurate: a geometry, mesh
resolution, material or load outside the range it was trained on must be checked against the
float64 reference with `verify` before its results are used, and fine-tuned on the scene
(`nedo/scene` in a training config) when the residual or the error misses the target. See
"Train, solve, verify" in the Frontier documentation's "Learned iterative solvers" page for
both steps.

Libraries used for scene input and their licences (no GPL or AGPL dependency):

| Library | Licence | Used for | Extra |
|---|---|---|---|
| trimesh | MIT | STL, OBJ, PLY, glTF, OFF; surface checks, repair, mass properties | required |
| meshio | MIT | VTU/VTK, Gmsh, Exodus, MED, XDMF, Abaqus, Nastran | required |
| Manifold (`manifold3d`) | Apache-2.0 | manifold checks, booleans | required |
| fast-simplification | MIT | decimation to a simulation resolution | required |
| SciPy | BSD-3-Clause | nearest-point queries for visual meshes and groups | required |
| PyYAML | MIT | scene files | required |
| pytetwild / fTetWild | MPL-2.0 (the wheel links GMP, LGPL-3, dynamically) | tetrahedralisation | required |
| OCP (`cadquery-ocp`) | Apache-2.0; OCCT LGPL-2.1 with exception | STEP and IGES | `cad` |
| NVIDIA Newton, NVIDIA Warp | Apache-2.0 | URDF, MJCF and USD assemblies | `articulated` |
| OpenUSD (`usd-core`), `newton-usd-schemas` | Tomorrow Open Source Technology Licence 1.0 (Apache-2.0 based); Apache-2.0 | USD stages | `usd` |

## What is inside

| Module | Contents |
|---|---|
| `solver.py`, `network.py` | `NeDO`, the learned update rule |
| `problem.py` | `Problem`: implicit Euler over bodies, energy terms, controls, contact bounds |
| `energy.py` | Neo-Hookean membranes and solids (`stable_lame` converts Young's modulus), anisotropic fabric, hinge bending, rods, springs and joints, enclosed gas, point loads, frame acceleration |
| `contact.py` | Signed-distance obstacles (plane, sphere, capsule, box, tube) and vertex-triangle / segment-segment pair contact with friction |
| `rods.py` | Rod networks with per-element stiffness and branches, clips (hold and tangent alignment, reaction loads), ties |
| `motion.py` | Rigid motions over time (hinge, slide, path) and obstacles that follow them |
| `pressure.py` | Pressure on surfaces frozen at a load shape: flat-plate wind model, or any function (a trained field surrogate, a panel method) for fluid-structure coupling |
| `newton.py` | Float64 Newton for the reference solution of stiff static steps (`meta["reference"] = "newton"`; needs `frontier-nedo[reference]`) |
| `krylov.py`, `newton_krylov.py` | Iterative linear solves for the Newton reference: conjugate gradients with classical preconditioners, and the `newton_krylov` scenario option |
| `rod_newton.py` | Newton for rod networks (clips, ties, contact) with a sparse Hessian from coloured products (`Problem(newton_reference=True)`) |
| `constraints.py` | Contact inside a union of tubes (vessels, conduits), contact of points inside surface triangles, grasp springs that follow a moving obstacle, sliding stitches (a rod sliding through points) |
| `mesh.py`, `shapes.py` | Bodies, scenes and mesh generators |
| `joints.py` | Rigid bodies as six-vertex frames, linear ties, joint coordinates with springs, dampers and limits |
| `scene/` | Scene files: loading meshes, CAD and URDF/MJCF/USD, materials, signals, the problem builder, visual meshes, the `check`/`run` command line |
| `scenarios/` | `nedo/sheet_drape`, `nedo/beam_sag`, `nedo/cable_hang`, `nedo/scene` |

## Add physics or a scenario

Write an energy term (`energy(x, ctx) -> scalar` in PyTorch), build a `Problem` from bodies
and terms, and register a factory in your own package:

```toml
[project.entry-points."frontier.problems"]
acme = "acme.scenarios:PROBLEMS"
```

Float64 L-BFGS, the default reference, stalls on stiff static steps (metal parts, thin
blades, clamped rods). Set `meta={"reference": "newton"}` in such a problem: the reference
then solves each step by Newton with exact tangents, and `verify` compares the learned solver
with a converged solution.

## Change the architecture

Fork this repository, change `network.py` or add another `frontier.solvers.Solver`, and
register it under a new name in `[project.entry-points."frontier.solvers"]`. The problems,
training loop, verification against the float64 reference, and Frontier's jobs, viewers and
exports work unchanged.

## Test

```bash
python -m pytest tests
```

Licence: Apache-2.0.
