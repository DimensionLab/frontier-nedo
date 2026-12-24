# Change the network

You have an idea for a better network. This tutorial forks NeDO, makes one change, trains it for a
few minutes and compares it with the shipped model.

After the [install](../README.md#install):

```bash
python examples/change_network.py
```

The script trains for three minutes, with a check before and after. It prints two distances, one for
the shipped model and one for your fork, each the largest over the whole motion of a test beam:

```text
shipped model: at most 3.81 mm from the converged beam
fork: 3 new weights, training for 3 minutes ...
fork: at most 1.95 mm from the converged beam
```

**Do not expect a gain every time.** We ran it three times on an NVIDIA RTX 2000 Ada. The fork went
from 3.81 to 1.95 mm and from 4.46 to 2.40 mm, and once it got worse, from 4.31 to 6.49 mm. The
unchanged network, trained the same way with `--original`, went from 4.28 to 4.85 mm. Even the
shipped model's own number moved between runs, from 3.81 to 4.46 mm, so a smaller difference than that
means nothing. Three minutes are enough to see that your change runs and trains, not that it is better.

## What it does

[`examples/change_network.py`](../examples/change_network.py) is about 130 lines, in four parts.

1. **The change.** `SlopedNeDO` is NeDO with one new number in each activation, which training can
   adjust. The new numbers start so that the network behaves exactly like the original. That lets you
   load the shipped weights and keep what they know.
2. **The problem.** Beams of two materials: every other quarter is 30 times stiffer. Training draws a
   new beam each time, with another length and stiffness.
3. **Training.** `train` lets the network propose updates and lowers the energy after each one. There
   is no dataset. `max_minutes` ends it.
4. **The check.** The original and the fork both move the same test beam, and both are compared with
   a converged classical solution.

## Make your own change

- **Inside the network:** replace `SlopedNeDO` with your own subclass. `src/frontier_nedo/network.py`
  has the blocks that pass messages between mesh points, and `solver.py` what the network sees and
  how its output becomes an update.
- **A different kind of network:** write a class with the methods of `frontier.solvers.Solver`.
  [Your first learned solver](https://github.com/DimensionLab/frontier-sdk/blob/main/docs/first-solver.md)
  does that in 40 lines.
- **Another problem:** change `random_beam` and `check`. `build_problem("nedo/sheet_drape", ...)` is
  cloth, `nedo/cable_hang` a cable, and `nedo/scene` [your own scene](your-own-scene.md).

If your change adds weights, start them so that the network's output does not change. If it changes
the shape of existing weights, the shipped ones no longer fit: train from the beginning, for hours
rather than minutes. `src/frontier_nedo/configs/deformables.yaml` has the settings of the shipped model.

## Judge it fairly

One beam and one training run prove little. Before you believe a gain:

- test on several cases that training never saw, and look at the worst one;
- train the original network for the same time on the same problems, and compare with that;
- repeat with another `torch.manual_seed`, because two runs of the same network differ too.

A smaller remaining force is not the same as a smaller error. Compare positions with the converged
solution, as `check` does.

## Share it

Keep your class in your own package and name it in `pyproject.toml`. Then every tool that knows NeDO
finds it too, by name:

```toml
[project.entry-points."frontier.solvers"]
sloped-nedo = "my_package.solver:SlopedNeDO"
```
