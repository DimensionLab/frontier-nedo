# NeDO scene format (v1)

The scene file format of `frontier_nedo.scene` (`python -m frontier_nedo.scene check|run`).
Rigid bodies and joints map onto the terms in `frontier_nedo/joints.py`.

## 0. Library survey (decides what Frontier writes itself)

Frontier's own code is a thin mapping from imported geometry onto NeDO energy terms. Readers,
repair, decimation, tet meshing and articulation parsing come from these libraries. Licences
were read from each repository's licence file on 2026-12-18 (`gh api repos/<repo>`).
Timings: Apple M-series CPU, Python 3.12, no CUDA.

| Library | Licence (verified) | What it gives us | Speed measured here | Use |
|---|---|---|---|---|
| **NVIDIA Newton** `newton` 1.9 (newton-physics/newton) | Apache-2.0 | `ModelBuilder.add_urdf` / `add_mjcf` / `add_usd`: bodies with mass, COM, inertia; joints (revolute, prismatic, ball, fixed, free, D6) with axis, parent/child frames, limits, stiffness, damping; collision and visual shapes (primitives and meshes) | first import 16 s (Warp init, kernel cache), then URDF parse 0.44 s, MJCF 2.9 s (first), USD 0.56 s for a 2-link test | **optional extra `articulated`**: the only URDF/MJCF/USD reader |
| **NVIDIA Warp** `warp-lang` 1.20 | Apache-2.0 | `wp.Mesh` BVH (`mesh_query_aabb`, `mesh_query_point`), SDF, hash grid; CPU and CUDA | vertex-triangle broad phase, two parallel sheets, CPU, incl. BVH build: 3.2k verts 6 ms vs 70 ms (ours); 20k: 137 vs 274 ms; 80k: 662 vs 904 ms; 180k: 1.54 s vs 2.91 s | comes with Newton; candidate drop-in broad phase for `PairContact.detect` (follow-up, not wired in v1) |
| **OpenUSD** `usd-core` 26.11 + `newton-usd-schemas` 0.9 | Tomorrow Open Source Technology Licence 1.0 (Apache-2.0 based); schemas Apache-2.0 | USD stages with UsdPhysics (rigid bodies, joints, mass, colliders) read through Newton's `add_usd`; `UsdGeom.Mesh` for surfaces | see Newton row; wheel 230 MB | optional extra `usd` (pulled in with `articulated`); a USD stage is a first-class scene input |
| **trimesh** 4.x/5.x | MIT | STL (ASCII/binary), OBJ (+groups), PLY, GLB/GLTF, OFF readers; watertightness, winding, normals, mass properties, nearest-point queries | 20k-tri binary STL load 0.35 s (first call, incl. import) | **required** (small, pure Python + numpy) |
| **meshio** 5.3 | MIT | VTU/VTK, Gmsh MSH 2/4 (physical groups), Exodus (needs netCDF4, MIT), MED and XDMF (need h5py, BSD), Abaqus INP, Nastran | VTU write+read of 283k tets 3.4 s | **required** |
| **pytetwild** 0.4 (pyvista/pytetwild) on **fTetWild** | MPL-2.0 (both); wheel ships GMP (LGPL-3/GPL-2 dual) as a dynamically linked library | robust tetrahedralisation of messy, non-manifold or self-intersecting surfaces at an absolute target edge | unit sphere, 1280 tris: edge 0.2 -> 5.5k tets in 1.2 s; edge 0.1 -> 35k tets in 7 s (0.4 s for 3.6k tets with `optimize=False`); a 20k-tri input at edge 0.1 took 76 s, so surfaces are decimated to about the target edge first | **optional extra `tets`** (native wheel) |
| **Manifold** `manifold3d` 4.0 (elalish/manifold) | Apache-2.0 | guaranteed-manifold booleans, volume, watertight status | 20k-tri sphere: build, status, volume 58 ms | **required** (2.6 MB wheel): repair check and booleans (e.g. carving a cavity) |
| **fast-simplification** 0.2 (pyvista) | MIT | quadric decimation (Fast-Quadric-Mesh-Simplification) | 20k -> 2k tris 113 ms | **required** (small; also what `trimesh.simplify_quadric_decimation` calls) |
| **OCP** (CadQuery/OCP) / **build123d** | Apache-2.0 bindings; OCCT is LGPL-2.1 with exception | STEP/IGES import, surface triangulation (`BRepMesh_IncrementalMesh`) | not measured (wheel ~150 MB) | **optional extra `cad`**; pure-Python fallback: none (STEP needs OCCT) |
| NVIDIA **Kaolin** | Apache-2.0 | DMTet/FlexiCubes (differentiable iso-surfacing, optimisation, not a mesher), mesh ops | no macOS wheels; needs a matching CUDA torch build | **not used**: no capability we need that the above lack |
| **Open3D** | MIT | point clouds, Poisson reconstruction, mesh ops | not measured (~400 MB) | **not used** in v1; trimesh + Manifold cover mesh ops |
| TetGen / gmsh | AGPL / GPL | tet meshing | | **excluded** (licence) |

In frontier-nedo the small libraries (trimesh, meshio, Manifold, fast-simplification, SciPy,
PyYAML, pytetwild) are dependencies; Newton and Warp (`articulated`), OpenUSD (`usd`) and OCP
(`cad`, the `cadquery-ocp-novtk` build, so the workspace's VTK is not pinned) are extras.
Without `articulated`, `articulated:` fails with an install hint (there is no built-in URDF
reader).

URDF/MJCF/USD loading comes from NVIDIA Newton
(`newton.ModelBuilder.add_urdf/add_mjcf/add_usd`) behind `frontier_nedo.scene`. Code that
builds on assemblies should use `Scene.links` / `Scene.joints` below. Frontier reads only its
own additions itself: the `<frontier>` element
and the `joints.yaml` sidecar (section 2).

## 1. The scene file

YAML or JSON (`.yaml`, `.yml`, `.json`). Paths are relative to the scene file. A USD stage
(`.usd`, `.usda`, `.usdc`, `.usdz`) may be given directly to `load()`; it becomes a scene with
one `articulated:` entry and `role: obstacle` bodies for static colliders.

```yaml
version: 1
name: gripper_squeeze
units: mm                     # length unit of mesh files and of lengths in this file
                              # (m, cm, mm, in, ft); or {length: mm, mass: kg, time: s}
                              # explicit values with units ("2 mm") always win
dt: 0.002                     # s
steps: 200
gravity: [0, 0, -9.81]        # m/s^2, always SI; shorthand for loads.gravity

bodies:
  - name: finger
    mesh: meshes/finger.stl   # any supported format (section 3)
    role: solid               # solid | shell | rod | rigid | obstacle
    target_edge: 4            # solid from a closed surface: tet edge length (units above)
    material: silicone_shore_20       # library name, or a mapping (below)
    transform:                        # applied to the mesh, in this order: scale, rotate, translate
      scale: 1.0                      # number or [sx, sy, sz]
      rotate: {axis: [0, 0, 1], angle: 90}       # degrees (or "1.57 rad"); or {euler_xyz: [rx, ry, rz]} or {quat: [w, x, y, z]}
      translate: [0, 0, 40]
    fixed:                            # held at the rest position for the whole run
      - group: base                   # a named group of the mesh (section 3)
    pinned:                           # kinematic: follow `motion` (rest position if none)
      - box: {min: [-10, -10, 75], max: [10, 10, 85]}
    motion:                           # rigid transform of the pinned vertices over time
      keyframes:
        - {t: 0.0, translate: [0, 0, 0]}
        - {t: 0.2, translate: [0, 0, -12], rotate: {axis: [1, 0, 0], angle: 5 deg}}
      interpolation: smooth           # linear | smooth (eased in and out per segment) | step
                                      # rotations turn about the body's centre (COM for rigid)
    visual:
      mesh: meshes/finger_hires.obj   # drawn instead of the simulation mesh
      skin: auto                      # auto | tets | surface | rigid
    decimate: 2000                    # optional: simulate on <= 2000 surface triangles,
                                      # keep the full mesh as `visual`
    attach:                           # optional: bind vertices to a rigid body or URDF link
      - {to: hand, select: {group: root}, stiffness: auto}

  - name: ball
    mesh: meshes/ball.stl
    role: obstacle                    # static or prescribed motion, never deformed
    shape: auto                       # auto: mesh; or sphere|plane|box|capsule (analytic SDF)

articulated:                          # jointed rigid assemblies (optional, list or one)
  - source: dummy/dummy.urdf          # .urdf, .xml (MJCF), .usd*; read by NVIDIA Newton
    joints: dummy/joints.yaml         # optional sidecar (section 2)
    name: dummy                       # prefix of link and joint names (default: file stem)
    base: fixed                       # fixed | free
    transform: {translate: [0, 0, 0.5]}
    units: m                          # URDF/MJCF are metres unless told otherwise
    collision: true                   # collision shapes take part in contact
    motion: {signal: crash_pulse}     # prescribed motion of the base (base: fixed)

contact:
  radius: auto                        # contact thickness; auto = 0.25 x median edge
  stiffness: 1.0e5                    # N/m^2 (cubic penalty, as in nedo/sheet_drape)
  friction: 0.3
  self: true                          # self contact inside deformable bodies
  pairs:                              # default: every pair of bodies; listed: only these
    - [finger, ball]
    - {bodies: [finger, dummy/*], friction: 0.6}

loads:
  gravity: [0, 0, -9.81]
  pressure:                           # follower pressure on surface triangles
    - {body: bag, select: all, value: 20 kPa}                 # or signal / keyframes
  frame_acceleration:                 # pseudo-force of an accelerating frame (crash pulse)
    - {direction: [1, 0, 0], signal: crash_pulse, params: {peak: 300}}   # m/s^2
  point:
    - {body: finger, select: {vertices: [12]}, force: [0, 0, -1]}       # N

solver:                               # optional defaults for `run`
  reference: newton                   # newton | lbfgs
penalty: 1000                         # rigid frames, ties and joints: k = penalty * m / dt^2
```

### 1.1 Roles and how each maps onto NeDO

| role | input | NeDO body | energy terms |
|---|---|---|---|
| `solid` | tet mesh (VTU, MSH, ...) or a closed surface tetrahedralised at `target_edge` | `Body(tets=...)`, surface from `boundary_faces` | `SolidHyperelastic` (neo_hookean or mooney_rivlin) |
| `shell` | triangle surface (open or closed) | `Body(triangles=...)`, density x thickness | `MembraneNeoHookean` (E t) + `HingeBending` (E t^3 / 12(1-nu^2)) |
| `rod` | polyline (OBJ `l`, VTK lines, `points:` list) + `radius` | `Body(segments=...)`, density x area | `RodElastic` (E A, E I) |
| `rigid` | any surface; `collision:` may name a different mesh | 6 frame vertices carrying the exact mass, COM and inertia tensor, plus the collision surface vertices | `RigidFrame` (stiff, keeps the frame rigid), `RigidAttach` (collision points follow the frame) |
| `obstacle` | mesh, or `shape:` primitive | mesh: a body whose vertices are all pinned (moves by `motion`); primitive: `Obstacle` | contact only |

A `rigid` body's mass comes from `mass:` (kg), optional `com:` and `inertia:` (kg m^2, 3x3 or
`{ixx, iyy, izz, ixy, ixz, iyz}` about the COM, world axes) or else from the closed mesh and
the material density (trimesh mass properties). The six frame vertices carry 99 % of the
mass, the collision vertices 1 %. A rigid body with `motion`, `fixed` or `pinned` moves as a
whole along its motion. Stiffness of frames, ties and joints: `penalty * m / dt^2` (default
penalty 1000, so a joint drifts about `g dt^2 / 1000` under its own weight).

Contact: `PairContact` between the surfaces of all bodies (rods: their segments), limited to
`pairs` when given; links joined by a joint never collide with each other; rigid bodies and
obstacles have no self contact. Pairs with different `friction` become separate contact terms.
Primitive obstacles (`shape:`) act on every free vertex through `ObstacleContact`.

### 1.2 Materials

`material: <name>` reads the library `frontier_nedo/scene/materials.yaml`; an extension adds
its own with `frontier_nedo.scene.register_materials({...})` (e.g. the airbag fabric).
Explicit values:

```yaml
material: {young: 1.2 MPa, poisson: 0.45, density: 1100 kg/m^3, model: neo_hookean}
material: {model: mooney_rivlin, c10: 80 kPa, c01: 20 kPa, kappa: 50 MPa, density: 1.1 g/cm^3}
material: {young: 3 GPa, poisson: 0.3, density: 1200, thickness: 0.4 mm}   # shell
material: {young: 200 GPa, density: 7850, radius: 1 mm}                     # rod
```

Numbers without units are SI. Accepted units: Pa, kPa, MPa, GPa, psi; kg/m^3, g/cm^3; m, cm,
mm, um, in, ft; kg, g; s, ms; N, N/m, N*m, N*m/rad, N*m*s/rad, N*s/m; deg, rad.

### 1.3 Selections (`fixed`, `pinned`, `attach.select`, load `select`)

A list; the union of its entries is selected. Coordinates are world coordinates (after the
body's `transform`) in scene units.

```yaml
- group: clamp                         # named mesh group: Gmsh physical group, VTU cell/point
                                       # data `group`, OBJ `g`/`o`, a USD GeomSubset
- box: {min: [x, y, z], max: [x, y, z]}
- plane: {point: [x, y, z], normal: [nx, ny, nz], below: 1.0}   # within 1 unit on the -normal side
- sphere: {center: [x, y, z], radius: r}
- vertices: [0, 5, 17]                 # indices of the simulation mesh
- all
```

### 1.4 Motion and signals

```yaml
motion: {keyframes: [{t: 0, translate: [...], rotate: {...}}, ...], interpolation: smooth}
motion: {signal: crash_pulse, params: {peak: 300, duration: 0.08}, direction: [1, 0, 0]}
```

A signal is a named function `f(t, **params)` returning a displacement (3,) or a 4x4 rigid
transform. Extensions register theirs: `frontier_nedo.scene.register_signal(name, fn)`.
Built-ins: `ramp`, `sine`, `half_sine_pulse`. Load values (`pressure.value`,
`frame_acceleration`) take a number, `{keyframes: [[t, v], ...]}` or `{signal: ..., params}`
returning a scalar.

### 1.5 Visual meshes

`visual.mesh` is drawn instead of the simulation mesh. `skin: tets` embeds each visual vertex
barycentrically in the tetrahedron that contains it best, `surface` at its closest point on
the surface plus an offset in that triangle's frame (exact at rest, turns with the triangle),
`rigid` uses the body's rigid frame, `auto` picks rigid > tets > surface.
URDF/MJCF/USD visual meshes are skinned rigidly to their link.
`frontier_nedo.scene.visual_frames(problem, frames) -> {name: (T, V, 3)}` returns visual
positions for positions per frame (T, N, 3); `visual_positions(problem, x)` does one frame
and `visual_meshes(problem)` gives the triangles. Names are body or link names. These
functions are what a renderer or the `.frr` writer calls; they need nothing beyond NumPy.

## 2. Articulated assemblies (URDF, MJCF, USD)

Read with NVIDIA Newton (`pip install frontier-nedo[articulated]`). Everything Newton reads is
used: link inertial (mass, COM origin, inertia), visual and collision geometry (meshes and
box/sphere/cylinder/capsule primitives), joints (`revolute`, `continuous`, `prismatic`,
`fixed`, `floating`; MJCF `hinge`/`slide`/`ball`/`free`; UsdPhysics joints), axis, origin,
limits, and dynamics (`damping`; MJCF `stiffness`).

Each link becomes a `rigid` body (6 frame vertices + collision surface). Joints become terms
between the frames of parent and child:

| joint | constraint (stiff penalty) | joint coordinate | spring / damping / limit |
|---|---|---|---|
| fixed | 3 non-collinear points coincide | none | none |
| revolute / continuous | 2 points on the axis coincide | angle about the axis (rad) | `k/2 (q - q0)^2`, `c/(2h) (q - q_prev)^2`, cubic penalty outside [lower, upper] (revolute only) |
| prismatic | relative rotation locked, offset only along the axis | slide along the axis (m) | same, in N/m and N s/m |
| spherical (ball) | 1 point coincides | rotation vector (rad) | isotropic `k/2 |theta|^2`, damping, cone limit `swing` on the axis |
| floating / free | none | | none |

URDF has no spherical joint. Two ways to declare one, and to set stiffness, damping and
limits, which win over URDF values:

1. Inline, a `<frontier>` element inside `<joint>` (URDF parsers ignore unknown elements):

```xml
<joint name="neck" type="fixed">          <!-- type is overridden below -->
  <parent link="torso"/><child link="head"/><origin xyz="0 0 0.3"/>
  <frontier type="spherical" stiffness="20" damping="0.5" swing="0.6"/>
</joint>
<joint name="knee_l" type="revolute">
  ...
  <frontier stiffness="50" damping="1.0" lower="-2.1" upper="0" rest="0"/>
</joint>
```

   Attribute values are SI (rad, N m/rad, N m s/rad, N/m, N s/m); a value may carry a unit
   (`swing="35 deg"`). Plain numbers in `joints.yaml` are SI too (rad), unlike `rotate:` angles
   in the scene file, which are degrees.

2. A sidecar `joints.yaml` (named by `articulated[].joints`; values with units allowed):

```yaml
defaults: {stiffness: 0, damping: 0.2}     # every joint without its own values
joints:
  neck:   {type: spherical, stiffness: 20 N*m/rad, damping: 0.5 N*m*s/rad, swing: 35 deg}
  knee_l: {stiffness: 50, damping: 1, lower: -120 deg, upper: 0 deg, rest: 0 deg}
  hip_*:  {damping: 2}                     # glob on joint names
  shoulder_l:
    stiffness: 200
    target: {keyframes: [[0, 0 deg], [0.1, 30 deg]]}   # a driven joint: the spring pulls to target(t)
```

Precedence: sidecar > `<frontier>` > URDF/MJCF/USD values > `defaults`.

Link names are prefixed with the assembly name in the scene (`dummy/head`), so contact
pairs and `attach.to` can name them (`dummy/*` globs).

## 3. Mesh files

| format | extensions | reader | groups |
|---|---|---|---|
| STL ASCII/binary | `.stl` | trimesh | none (one group per solid in multi-solid ASCII) |
| Wavefront OBJ | `.obj` | trimesh (faces), own pass for `l` polylines | `g` / `o` |
| PLY | `.ply` | trimesh | none |
| glTF | `.glb`, `.gltf` | trimesh | node names |
| VTK | `.vtu`, `.vtk` | meshio | cell data `group` / `gmsh:physical` |
| Gmsh | `.msh` | meshio | physical groups |
| Exodus | `.e`, `.exo` | meshio (+ netCDF4) | element blocks, node sets |
| MED | `.med` | meshio (+ h5py) | families |
| XDMF | `.xdmf` | meshio (+ h5py) | cell data |
| Abaqus / Nastran | `.inp`, `.bdf`, `.nas` | meshio | sets |
| STEP / IGES | `.step`, `.stp`, `.iges`, `.igs` | OCP (extra `cad`), triangulated at `target_edge / 2` | faces of named solids |
| USD | `.usd`, `.usda`, `.usdc`, `.usdz` | usd-core (`UsdGeom.Mesh`) | GeomSubsets |

Checks run by `load()` and reported by `check` (errors stop, warnings print):

- solids from a surface: watertight and consistently wound; `repair: true` (the default)
  runs trimesh repair and, if still open, lets fTetWild wrap it with a warning;
  `repair: false` makes an open surface an error;
- tet meshes: inverted tets are flipped (warning), degenerate ones (volume < 1e-12 of the
  mean) dropped (warning);
- scale sanity: bbox diagonal > 20 m with `units: m` warns "looks like mm"; < 1 mm warns too;
- decimation: `decimate: N` reduces the simulation surface to about N triangles with
  fast-simplification; the full mesh becomes `visual`;
- tetrahedralisation (fTetWild, envelope a quarter of `target_edge`): report of tets,
  vertices, min dihedral angle, shape quality `6 sqrt(2) V / l_rms^3` (min, median), edge
  lengths vs `target_edge`, volume vs the surface volume. Surfaces much finer than the target
  edge are decimated first. Without `target_edge`, it is the bbox diagonal / 20.

## 4. Python API

```python
from frontier_nedo.scene import load, build_problem_from_scene

scene = load("scene.yaml")             # Scene; raises SceneError with file:line context
problem = build_problem_from_scene(scene, steps=100, dt=1e-3, device="cpu")
```

```python
@dataclass
class Body:            # one scene body after import, in SI and world coordinates
    name: str
    role: str                          # solid | shell | rod | rigid | obstacle
    points: np.ndarray                 # (N, 3) m, simulation mesh
    tets: np.ndarray | None            # (T, 4)
    triangles: np.ndarray | None       # (F, 3)
    segments: np.ndarray | None        # (S, 2)
    groups: dict[str, np.ndarray]      # name -> vertex ids
    material: Material                 # SI values
    fixed: np.ndarray                  # (N,) bool
    pinned: np.ndarray                 # (N,) bool
    motion: Motion | None
    visual: Visual | None              # points, triangles, skin kind
    mass: float | None; com: np.ndarray | None; inertia: np.ndarray | None   # rigid
    attach: list[Attach]
    report: dict                       # checks and tet-quality numbers

@dataclass
class Link:            # a rigid link of an articulated assembly
    name: str                          # "<assembly>/<link>"
    mass: float; com: np.ndarray; inertia: np.ndarray       # world frame at rest, SI
    pose: np.ndarray                   # (4, 4) world transform of the link frame at rest
    collision: list[Shape]; visual: list[Shape]             # meshes or primitives, link frame

@dataclass
class Joint:
    name: str
    type: str                          # fixed | revolute | continuous | prismatic | spherical | free
    parent: str | None; child: str     # link names (parent None: the world)
    origin: np.ndarray                 # (3,) world position at rest
    axis: np.ndarray                   # (3,) world, unit
    lower: float | None; upper: float | None; swing: float | None
    stiffness: float; damping: float; rest: float
    target: Signal | None

@dataclass
class Scene:
    name: str; path: Path; units: Units
    bodies: list[Body]; links: list[Link]; joints: list[Joint]
    contact: Contact; loads: Loads
    dt: float; steps: int; gravity: tuple[float, float, float]
    warnings: list[str]
```

`build_problem_from_scene(scene, **overrides) -> frontier_nedo.Problem`; overrides:
`steps`, `dt`, `device`, `dtype`, `displacement`, `reference` (`newton`|`lbfgs`), `contact`
(mapping merged into the contact settings), `materials` (`{body: material}`), `penalty`.
The problem carries `problem.rigids` (frame vertex ids per rigid body and link, with
`Rigid.weights(points)` for points fixed in it) and the visual maps.

Joint terms for other code (`frontier_nedo.joints`): `frame_layout`, `frame_points`,
`frame_weights`, `RigidFrames`, `LinearTies`, `JointCoordinate`, `JointTerms`. Controls read
during a step: `frame_acceleration/<k>`, `pressure/<k>`, `point/<k>` (load index `k` in file
order) and `joint_target/<joint>`.
The scenario `nedo/scene` wraps it for training and evaluation configs:
`{name: nedo/scene, params: {scene: path/to/scene.yaml, steps: 100}}`.

CLI:

```
python -m frontier_nedo.scene check scene.yaml           # report, mesh stats, tet quality
python -m frontier_nedo.scene run scene.yaml --steps N --solver newton|learned \
       [--checkpoint ckpt.pt --iterations 10] [--out runs/scene]
```

`run` writes `rollout.npz` (`positions` (T, N, 3), `times`, `iterations`, `residual0`,
`residual`, `triangles`, `tets`, `segments`, `body_id`, `pinned`, and per visual mesh
`visual/<name>/positions` (T, V, 3) and `visual/<name>/triangles`), `summary.json` and,
when the Frontier runtime (`frontier_train`) is installed, the usual
`predictions/<name>.zarr` store.

## 5. Learned solver on new geometry

NeDO is a mesh graph network trained on the energy, so it runs on meshes it never saw. That
it runs does not mean it is accurate there: a geometry, mesh resolution or material outside
the trained range must be checked against the float64 reference with `verify`, and the
network fine-tuned on the scene (`nedo/scene` in a training config) when the residual misses
the target.
