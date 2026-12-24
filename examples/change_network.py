# SPDX-License-Identifier: Apache-2.0
"""Fork NeDO: change its network, start from the shipped weights, train, compare.

    python examples/change_network.py
    python examples/change_network.py --original      # the same training without the change

The goal is a network that needs fewer updates for each time step. The changed network behaves like
the shipped model at first. Three minutes of training on bending beams of two materials, from their
energy alone, then teach it to do with 5 updates. Both are checked on a beam that training did not
use, against a converged float64 solution. The result goes to ``change-network/fork.pt``.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import torch
from frontier.solvers import TrainSettings, build_problem, reference, rollout, solve, train
from torch import nn

from frontier_nedo import NeDO
from frontier_nedo.examples import DEFORMABLES, load_model


# The change, and all of it: every activation gets a slope of its own that training can adjust.
# Replace it with your idea. For a different kind of network, write a `frontier.solvers.Solver`.
class SlopedNeDO(NeDO):
    """NeDO with learned slopes in its activations."""

    def __init__(self, **params):
        super().__init__(**params)
        for name, layer in list(self.named_modules()):
            if isinstance(layer, nn.SiLU):
                parent = self.get_submodule(name.rpartition(".")[0])
                parent._modules[name.rpartition(".")[2]] = Slope()


class Slope(nn.Module):
    """SiLU with a learned slope; at the start it is SiLU."""

    def __init__(self):
        super().__init__()
        self.slope = nn.Parameter(torch.zeros(()))

    def forward(self, x):
        return x * torch.sigmoid(self.slope.exp() * x)


# The shipped model takes 10 to 30 updates for each time step. Here both get only this many.
UPDATES = 5
# every other quarter of the beam is 30 times stiffer: harder than what the shipped model saw
BEAM = {
    "length": 0.8,
    "resolution": 14,
    "aspect": 0.12,
    "density": 1000.0,
    "poisson": 0.4,
    "stiffness_ratio": 30.0,
}


def random_beam(device: str):
    """Training sees beams of many stiffnesses and lengths, drawn at random."""

    def draw(generator: torch.Generator):
        return build_problem(
            "nedo/beam_sag",
            {"resolution": 12, "steps": 60, "stiffness_ratio": 30.0},
            generator,
            device,
        )

    return draw


def check(solver: NeDO, device: str, steps: int = 30, iterations: int = UPDATES) -> float:
    """The largest distance to the converged solution over the whole motion, in mm."""
    params = {**BEAM, "young": 1.0e5, "steps": steps}
    problem = build_problem("nedo/beam_sag", params, torch.Generator().manual_seed(1), device)
    with torch.no_grad():
        learned = rollout(problem, lambda p, s: solve(solver, p, s, iterations=iterations))
    exact = rollout(
        build_problem("nedo/beam_sag", params, torch.Generator().manual_seed(1)), reference
    )
    gap = torch.stack(learned.positions).double() - torch.stack(exact.positions).double()
    return 1e3 * float(gap.norm(dim=-1).max())


def main() -> None:
    ap = argparse.ArgumentParser(description="Change NeDO, train it, compare it.")
    ap.add_argument("--minutes", type=float, default=3.0, help="training time")
    ap.add_argument(
        "--original", action="store_true", help="train the unchanged network, for comparison"
    )
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--out", type=Path, default=Path("change-network"))
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(0)

    shipped = load_model(DEFORMABLES).to(args.device)
    print(f"shipped model: at most {check(shipped, args.device):.2f} mm from the converged beam")

    kind, name = (NeDO, "original") if args.original else (SlopedNeDO, "fork")
    forked = kind(**shipped.config())
    new = forked.load_state_dict(shipped.state_dict(), strict=False)
    if new.unexpected_keys:
        raise SystemExit(f"the fork dropped weights: {new.unexpected_keys}")
    forked = forked.to(args.device).train()
    print(f"{name}: {len(new.missing_keys)} new weights, training for {args.minutes:g} minutes ...")
    settings = TrainSettings(
        steps=1_000_000,  # the time limit ends the training
        max_minutes=args.minutes,
        batch_size=4,
        lr=1e-4,
        optimizer="adamw",
        warmup_steps=50,
        iteration_budgets=[UPDATES],
        horizons=[1, 4, 16, 60],
        horizon_unlock_steps=50,
        curriculum_steps=1,
        log_every=25,  # the time limit is looked at each time
    )

    def log(step: int, _values: dict[str, float]) -> None:
        print(f"\r  step {step}", end="", flush=True)

    train(forked, random_beam(args.device), settings, device=args.device, on_log=log)
    print(f"\n{name}: at most {check(forked.eval(), args.device):.2f} mm from the converged beam")
    card = {"model_params": forked.config()}
    torch.save({"model": forked.state_dict(), "card": card}, args.out / f"{name}.pt")
    print(f"Weights: {args.out / f'{name}.pt'}")


if __name__ == "__main__":
    main()
