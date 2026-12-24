# Simulate your own scene

You describe a scene in one YAML file: which meshes there are, what they are made of, what holds or
moves them. NeDO then moves it, and a built-in check tells you how far to trust the result.

Start with the scene in this repository: two silicone fingers squeeze a soft block. After the
[install](../README.md#install):

```bash
SCENE=src/frontier_nedo/scene/examples/gripper/scene.yaml
python -m frontier_nedo.scene check $SCENE
```

`check` reads the meshes, fills solids with tetrahedra and reports what it found, without simulating:
sizes, materials, mesh quality and warnings. Fix the warnings first; most wrong results start there.

## Run it with the trained model

```bash
python -m frontier_nedo.scene run $SCENE --solver learned \
  --checkpoint src/frontier_nedo/models/deformables.pt --iterations 30 --device cuda \
  --quiet --check 3 --picture gripper.png --film gripper.gif
```

![Two soft fingers squeeze a block](../media/gripper.png)

This takes about a minute. Without a GPU, use `--device cpu`. The line to read is the check:

```text
Check: 3 steps solved again by the converged reference from the same state. Distance: at most
0.289 mm, typically 0.0671 mm; the largest movement in one of these steps is 0.268 mm.
```

Three time steps were solved a second time by a slow, converged solver. Typically the model is right
to 0.07 mm. But at its worst point it is off by as much as things move in one step, so where the
fingers touch the block this result is a sketch and not a measurement. The shipped model has never
seen fingers and blocks.

## Make it better

Look at the check after each of these.

1. **More updates.** `--iterations 60` brings the typical distance from 0.07 to 0.02 mm. The worst
   point improves less: 0.9 mm with 10 updates, 0.3 with 30, 0.2 with 60.
2. **Let a classical solver finish the hard steps.** `--fallback 0.05` hands a step over when the
   trained model leaves more than 5 % of its starting force. It guards against steps that go wrong.
   Here it does not help: the worst point stays at 0.3 mm.
3. **Train on your scene.** [Change the network](change-the-network.md) shows the training loop. Use
   `build_problem("nedo/scene", {"scene": "path/to/scene.yaml"})` in place of the beam.
4. **Use the classical solver alone.** `--solver newton` needs no model and is the reference itself.
   It is slow on this scene, several seconds for each step.

## Use your own files

Copy the example and change it:

```bash
cp -r src/frontier_nedo/scene/examples/gripper my-scene
```

```yaml
units: mm
dt: 0.005                                 # s
steps: 60
bodies:
  - name: part
    mesh: part.stl                        # beside this file; a closed surface for a solid
    role: solid                           # or shell, rod, rigid, obstacle
    target_edge: 6                        # mm, the size of the simulation mesh
    material: silicone_shore_40
    pinned: [{box: {min: [-40, -20, 62], max: [0, 20, 80]}}]
  - {name: table, role: obstacle, shape: {plane: {point: [0, 0, 0], normal: [0, 0, 1]}}}
contact: {radius: 0.8, stiffness: 1.0e9, friction: 0.8}
```

Begin coarse, with a large `target_edge`, and refine once the motion looks right.
[The scene format](scene-format.md) lists every option: STL, OBJ, STEP and other files, materials by
name or number, moving supports, robots from URDF, loads and joints.

The run writes `rollout.npz` with all positions and `summary.json` with the check into `runs/scene`;
`--out` changes the folder.
