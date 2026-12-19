# SPDX-License-Identifier: Apache-2.0
"""NeDO as a :class:`frontier.solvers.Solver`: the update rule of :mod:`.network` with its
gradient/update history as solver memory."""

from __future__ import annotations

from typing import Any

import torch
from frontier.solvers import Problem, Solver, Step
from torch import nn

from .network import History, LearnedOptimizer, Levels, MeshGraph, voxel_clusters


class NeDO(Solver):
    """Neural Deformable Optimizer: a ~110K-parameter mesh graph network (``width=96``,
    ``depth=1``) that reads the current gradient, the last ``history`` gradients and applied
    updates, and returns a direction per vertex and a step length per body.

    ``pool=True`` adds two coarse levels to every block: the mean over voxel clusters of each
    body (``cells``^3 grid, rebuilt from the positions at the start of every time step) and
    over the whole body. At width 89 it has about the default parameter count.

    Unknowns must have 3 components per row (vertex positions). Fork this class, or register
    another :class:`~frontier.solvers.Solver` under ``frontier.solvers``, to try another
    architecture with the same problems and training.
    """

    def __init__(
        self,
        width: int = 96,
        depth: int = 1,
        history: int = 1,
        initial_scale: float = 1e-4,
        pool: bool = False,
        cells: int = 6,
    ) -> None:
        super().__init__()
        self.net = LearnedOptimizer(width, depth, history, initial_scale, pool, cells)

    def config(self) -> dict[str, Any]:
        return dict(self.net.spec())

    def plain_parameters(self) -> list[nn.Parameter]:
        return [
            *self.net.direction_head[-1].parameters(),
            *self.net.scale_head[-1].parameters(),
        ]

    @staticmethod
    def _graph(problem: Problem) -> MeshGraph:
        cached = problem.__dict__.get("_nedo_graph")
        if cached is None:
            s = problem.structure()
            cached = problem.__dict__["_nedo_graph"] = (MeshGraph(s.edges, s.count), s)
        return cached[0]

    def start(self, problem: Problem, step: Step, x: torch.Tensor) -> History:
        s = problem.structure()
        if self.net.pool:
            graph = self._graph(problem)
            to_points = getattr(problem, "positions", None)  # unknowns may be displacements
            points = to_points(x) if to_points is not None else x
            cluster, clusters = voxel_clusters(points.detach(), s.group, s.groups, self.net.cells)
            graph.levels = Levels(cluster, clusters, s.group, s.groups)
        return self.net.initial_history(x.shape[0], s.groups, x)

    def propose(
        self, grad: torch.Tensor, memory: History, problem: Problem, step: Step
    ) -> tuple[torch.Tensor, torch.Tensor]:
        graph = self._graph(problem)
        s = problem.__dict__["_nedo_graph"][1]
        return self.net(grad, memory, s.free, s.group, s.groups, graph)

    def remember(
        self,
        memory: History,
        grad: torch.Tensor,
        proposed: torch.Tensor,
        applied: torch.Tensor,
        aux: torch.Tensor,
    ) -> History:
        log_scale = aux
        if applied is not proposed:
            # the next step length starts from what was actually applied
            # (a clamp, not a branch on the value, so the step can be exported as a graph)
            ratio = applied.norm() / proposed.norm().clamp_min(1e-30)
            log_scale = log_scale + torch.log(ratio.clamp(1e-6, 1.0))
        return memory.push(grad, applied, log_scale)

    def describe(self) -> dict[str, Any]:
        """Inputs, stages and outputs of the network, for the model graph view."""
        history = self.net.history
        inputs = [
            {
                "name": "gradient",
                "channels": 3,
                "about": "current energy gradient divided by its RMS over the body",
            }
        ]
        inputs += [
            {
                "name": f"gradient t-{k + 1}",
                "channels": 3,
                "about": f"energy gradient {k + 1} iteration(s) back, same scale",
            }
            for k in range(history)
        ]
        inputs += [
            {
                "name": f"update t-{k + 1}",
                "channels": 3,
                "about": f"applied update {k + 1} iteration(s) back divided by the step length",
            }
            for k in range(history)
        ]
        return {
            "inputs": inputs,
            "input_width": 3 * (1 + 2 * history),
            "stages": {
                "net.encoder": "Encoder: lifts the per-vertex input channels to the hidden width",
                "net.blocks": (
                    "Message passing: each block averages the hidden state over the mesh edges "
                    "of every vertex, over its voxel cluster and over its body, then applies a "
                    "residual MLP"
                    if self.net.pool
                    else "Message passing: each block averages the hidden state over the "
                    "mesh edges of every vertex, then applies a residual MLP"
                ),
                "net.output_norm": "Normalises the hidden state before the heads",
                "net.direction_head": "Direction head: one update direction per vertex "
                "(tanh, unit norm per body)",
                "net.scale_head": "Scale head: one step-length change per body, from the hidden "
                "state averaged over the body",
            },
            "order": ["net.encoder", "net.blocks", "net.output_norm"],
            "parallel": ["net.direction_head", "net.scale_head"],
            "outputs": [
                {
                    "name": "update",
                    "per": "vertex",
                    "channels": 3,
                    "about": "displacement of every free vertex",
                },
                {
                    "name": "log_scale",
                    "per": "body",
                    "channels": 1,
                    "about": "new step length per body",
                },
            ],
            "message_passing": "mean over mesh edges (triangle, tetrahedron and rod edges)"
            + (
                f", voxel clusters ({self.net.cells}^3 per body) and bodies"
                if self.net.pool
                else ""
            ),
            "spec": self.config(),
        }

    def detach_memory(self, memory: History) -> History:
        return memory.detach()

    def load_state_dict(self, state_dict, strict: bool = True, assign: bool = False):  # type: ignore[override]
        """Accepts checkpoints of the bare network (keys without the ``net.`` prefix)."""
        if state_dict and not any(k.startswith("net.") for k in state_dict):
            state_dict = {f"net.{k}": v for k, v in state_dict.items()}
        return super().load_state_dict(state_dict, strict=strict, assign=assign)

    def parameter_count(self) -> int:
        return sum(p.numel() for p in self.parameters())
