# NeDO reference

Every option of the solver, the scene files and the modules. Start with the
[README](../README.md); this page is for looking things up.

## Train and use from a configuration

```yaml
task: learned_solver
solver: {name: nedo, params: {width: 96, depth: 2, history: 1, pool: true}}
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

### Network: two blocks with coarse pooling

New networks run two message-passing blocks per iteration (`depth: 2`) with coarse pooling
(`pool: true`): every block also averages the hidden state over voxel clusters of each body
(a 6³ grid over its bounding box, `cells` to change it, rebuilt at the start of every time
step) and over the whole body. A vertex then hears from the whole body in one iteration, which
global modes (a membrane's bulge, a cable's swing) need. At width 96 that is 234,532
parameters. In our tests pooling on a one-block network lowered the error on soft bodies and made no
difference on cables; the two-block default was not part of that test.

The shipped models are one block without pooling (`depth: 1`, `pool: false`). Their cards
name `initial_scale` and not `pool`, and a spec of that form rebuilds as trained; loading a
checkpoint also takes its block count and pooling from the weights. Write `pool: false` to
train the old network.

### Long rollouts: acceptance, episodes and loss

A learned step is accepted by force balance (`frontier.solvers.Acceptance`): NeDO problems
give the load scale (`Problem.load_scale`: the weight and the forces of load terms, those
with `load = True` such as pressure, point loads, gas and frame acceleration) and the
float32 rounding floor of the gradient (`Problem.precision_floor`: the gradient's change when
every unknown moves by its own rounding error, 3 to 4 times the float32 gradient at the
float64 solution). A step under a held load passes once its forces balance. `solve(...,
max_iterations=N, precise=True)` iterates the learned updates until the step passes, on a
float64 state; with the displacement form (`displacement: true`) that is the setting for
rollouts longer than the training horizon.

Every scenario takes an `episode` parameter for training on the programs long rollouts
meet: `slow` (a factor or a `[low, high]` range) runs the schedule that many times slower,
`hold` (a probability) holds the load from a random time on, and `steps` (a count or a
range) sets the episode's length. Rigid motions, pinned targets and controls follow the
episode's clock (`Problem.retime`).

```yaml
scenarios:
  - name: industrial/membrane_wind
    params: {episode: {slow: [1, 6], hold: 0.5, steps: [12, 300]}}
train:
  horizons: [1, 2, 4, 8, 16, 32, 64, 128, 256]
  classical_moves: 0.05  # finish 5 % of steps classically; memory is re-seeded after
```

`residual_weight` (default 0) adds the scaled gradient norm after the update to the
incremental potential. On `membrane_wind` (CPU, 12,000 steps, the episodes above) it did not
help: the largest trajectory error over a 300-step held-load rollout rose from 0.003 mm at
weight 0 to 0.25 mm at 0.1 and 0.59 mm at 1. Leave it at 0 unless a measurement on your
problem says otherwise.

After a classical step NeDO's memory is re-seeded (`NeDO.reseed`): the past gradients and
updates are cleared and the per-body step length is kept.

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

Check the residual in the report. A step that gets stuck above the tolerance goes on with direct
solves: `problem.reference_lineage()` counts it as `finished_direct`, and as `unconverged` if it stays
above. A tolerance below what float64 forces resolve cannot be met. A step that ends at that rounding
is kept and counted as `kept_at_rounding`. Where a problem has several equilibria, the path, and so the end state, can differ. `preconditioner: learned` is a separate package. Write to
hello@dimensionlab.org for access. Without it the option stops with that message.

### Stiff sheets that bend without stretching: `nedo-sheet`

NeDO moves every vertex by itself. A glass plate does not follow: it is about 10⁵ times stiffer
in its plane than in bending, so any update that is not a pure bending motion raises the energy.
`solver: {name: nedo-sheet}` (`frontier_nedo.sheet.SheetSolver`) is a learned solver for such
sheets. Use Newton first: on the solar tracker, the case it was built for, a compiled Newton is
faster and exact. The network earns its place where a sheet bends far; for small bends the fixed
layers make the problem easy and constant steps do as well. An update has a learned part and two
fixed layers:

- **Network** (about 200,000 parameters). It reads the energy gradient on 30 smooth shapes, the
  sheet's present bend on the same shapes and four dimensionless numbers (drive against plate
  stiffness, span over chord, mesh divisions). It gives a positive compliance matrix between
  the shapes, so the update goes downhill, and two step numbers for the in-plane correction.
- **Fixed: the shapes.** Responses of a plate of unit stiffness, on a reference spring, to
  smooth loads. They come from the mesh at rest. No solution of a load case enters them.
- **Fixed: the turning layer.** It turns each triangle as the shapes turn it, keeps its present
  stretch and puts the triangles together with one constant matrix (the inverse of the mesh's
  Laplacian).

There is no tangent of the problem, no line search and no inner iteration; the caller fixes the
number of updates. Training minimises the energy after one update and reads no solutions.

The scale of each shape comes from the plate's and the drive's stiffness, so the solver is told
the material. Two controls show what the network adds to that:
`frontier_nedo.sheet.ConstantSheetSolver` runs the same loop with constant steps, and
`SmallDenseSheetSolver` is the classical alternative with the same shapes, a 30 x 30 stiffness
matrix factorised once. Always report them next to the learned solver.

Give a trained solver its ranges, `params: {limits: {drive_ratio: [low, high], aspect: ..., chord_nodes:
..., load: high}}`. A sheet or load outside them raises `OutsideTraining` with the reason. Without
`limits` nothing is checked, which is for training. `next_move(solver, problem, state)` gives the
largest move one more update would make, a warning sign when the updates have not settled. The
in-plane forces balance much later than the shape: look at `Report.passed` and `force_ratio`
before you read stresses or reactions.

A problem opts in with `Problem(sheet=SheetLevel(...))`: a flat rectangular sheet held along its
mid-chord line, free to turn there, with springs along two edges. It needs the displacement form
and a float64 state (scenario parameters `displacement: true` and `double: true`). It exports in
step mode, with a fixed number of updates; the bundle refuses a load outside `limits` and warns
when the updates have not settled. Results, with the cases where it fails and its speed against
Newton, are in the README of `frontier-nedo-industrial` (solar tracker).

## Simulate your own meshes, CAD and robots

A scene file defines a simulation from files instead of code: STL, OBJ, PLY, glTF, VTU/VTK,
Gmsh, Exodus, MED, XDMF, STEP/IGES and USD meshes as solids, shells, rods, rigid bodies or
obstacles; materials by name or value with units; fixed and moving supports; URDF, MJCF or
USD assemblies with joints; contact; pressure, point loads and frame acceleration.

```bash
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
`joints.yaml` sidecar, is in [`scene-format.md`](scene-format.md). STEP and IGES files need the extra `cad`,
URDF, MJCF and USD assemblies the extra `articulated` (`uv pip install -e '.[cad]'`). Two examples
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
| `sheet.py` | `SheetSolver`, the learned solver for stiff sheets, its fixed layers and two controls |
| `problem.py` | `Problem`: implicit Euler over bodies, energy terms, controls, contact bounds |
| `energy.py` | Neo-Hookean membranes and solids (`stable_lame` converts Young's modulus), anisotropic fabric, hinge bending, rods, springs and joints, enclosed gas, point loads, frame acceleration |
| `contact.py` | Signed-distance obstacles (plane, sphere, capsule, box, tube) and vertex-triangle / segment-segment pair contact with friction |
| `rods.py` | Rod networks with per-element stiffness and branches, clips (hold and tangent alignment, reaction loads), ties |
| `motion.py` | Rigid motions over time (hinge, slide, path) and obstacles that follow them |
| `pressure.py` | Pressure on surfaces frozen at a load shape: flat-plate wind model, or any function (a trained field surrogate, a panel method) for fluid-structure coupling |
| `newton.py` | Float64 Newton for the reference solution of stiff static steps (`meta["reference"] = "newton"`; needs `frontier-nedo[reference]`) |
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
