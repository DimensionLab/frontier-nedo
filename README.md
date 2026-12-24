# Neural Deformation Optimizer (NeDO)

NeDO is a small trained network that moves soft bodies, cloth and cables: at every time step it
reads the forces and proposes the next positions, again and again, until they balance. It was
trained on the physics alone, without any simulation data, and you can run it, change it and
train it yourself on one GPU.

![A soft organ is pressed and swept by a surgical probe](media/organ-probe.webp)

*A soft organ under a surgical probe, solved by a trained NeDO model without a classical solver.
Largest distance to a converged reference: 0.41 mm. Solved beforehand, shown at 1/12 speed. The
model and the scene are in
[frontier-nedo-experiments](https://github.com/DimensionLab/frontier-nedo-experiments).*

Based on the Neural Deformable Optimizer of Zhou, Zhou, Cao, Macklin and Chen (2026),
<https://zhoujingyu.com/nedo/>.

## Install

You need Linux with an NVIDIA GPU (a laptop, a workstation or a rented machine), 20 GB of free
disk and [uv](https://docs.astral.sh/uv/getting-started/installation/). Without a GPU it runs on
the CPU, more slowly. No Frontier account or server is needed.

```bash
git clone https://github.com/DimensionLab/frontier-nedo && cd frontier-nedo
uv venv --python 3.12 && source .venv/bin/activate
uv pip install -r requirements.txt
```

No machine at hand? [Run it on any GPU](https://github.com/DimensionLab/frontier-sdk/blob/main/docs/run-on-any-gpu.md)
goes through laptops, cloud providers, Docker, Slurm and Kubernetes.

## First result

```bash
python -m frontier.examples run sheet-drape --picture sheet.png --film sheet.gif
```

A cloth sheet falls onto a ball. The command says what it is doing, and after two to three minutes
(measured: 117 s on an NVIDIA RTX 2000 Ada, 167 s on an RTX A4000 with a processor from 2017) it prints

```text
Cloth sheet draped over a ball
All 300 time steps solved by the trained model, no classical solver.
Time to solve: 46 s on cuda:0
max displacement: 465.1 mm at the end, largest 465.1 mm
obstacle penetrations: 0 at the end, largest 0
Picture: sheet.png
Film: sheet.gif
```

and `sheet.png` looks like this. The cloth folds a little differently every time, so your number will
differ: in our runs on two machines the displacement at the end was between 432 and 471 mm.

![Six moments of the sheet falling onto the ball](media/sheet.png)

`--level medium` uses a finer mesh. `python -m frontier.examples describe sheet-drape` lists what
you can change, for example `--params '{"ball_radius": 0.2, "stiffness": 40}'`.

## More examples

| Example | What is solved | Solver | |
|---|---|---|---|
| `sheet-drape` | Cloth falls onto a ball, with friction and self contact | trained | 3D |
| [Your own scene](docs/your-own-scene.md) | Meshes, CAD or robots from files, described in one YAML file | trained or classical | 3D |
| [Change the network](docs/change-the-network.md) | Fork the network, train it on a bending beam, check it | trained | 3D |
| [Organ probe, guidewire, door harness, O-ring, forming](https://github.com/DimensionLab/frontier-nedo-experiments) | Five applications with their trained models | trained | 3D |

[Your first learned solver](https://github.com/DimensionLab/frontier-sdk/blob/main/docs/first-solver.md)
explains the idea from the beginning, in one short script.

## What to expect

- The shipped model, `models/deformables.pt`, is a general starting point for sheets, solids and
  cables. On a mesh, material or load unlike those it was trained on, check it against the
  classical reference before you use the result, and train it further on your case if it is off.
- For small problems, prefer a classical solver with a sparse direct solve: it converges further
  and is often faster. For your own energy, use
  [`frontier.solvers.sparse`](https://github.com/DimensionLab/frontier-sdk/blob/main/packages/frontier/src/frontier/solvers/sparse.py).
  `--solver newton` in the scene runner is another one, written for checking results.
- Peak forces need more care than positions. Read them from the classical reference.

## In the Frontier app

NeDO is also an extension of [Frontier](https://frontier.dimensionlab.org), a commercial platform.
There you run and train it from a board with live curves, look at results in 3D in the browser and
deploy models. Install it under **Resources → Extensions**, or paste this repository's address
into **Install from GitHub**. Everything on this page works without it.

## Change it

Fork the repository, change `src/frontier_nedo/network.py` or add your own
`frontier.solvers.Solver`, and train: [Change the network](docs/change-the-network.md) does it
from start to end. The problems, the training loop and the checks stay the same. New physics is
one energy term; [the reference](docs/reference.md) shows how, and lists every option and module.

```bash
uv pip install pytest && python -m pytest tests
```

## Licence, citation, help

Apache-2.0, see [LICENSE](LICENSE) and `src/frontier_nedo/NOTICE`. If you use NeDO in research,
cite Zhou, Zhou, Cao, Macklin and Chen, *Neural Deformable Optimizer*, 2026, and link this
repository. Questions and problems:
[open an issue](https://github.com/DimensionLab/frontier-nedo/issues) with the command, its output
and the output of `nvidia-smi`.
