# SPDX-License-Identifier: Apache-2.0
"""The learned update rule: a small mesh graph network that reads energy gradients.

Adapted from the Neural Deformable Optimizer (NeDO) of Zhou, Zhou, Cao, Macklin and Chen
(2026), https://github.com/zhojyu/nedo, licensed under the Apache License 2.0; see NOTICE in
this directory. Changes: a configurable history length, per-body scale controllers for
scenes with several bodies, a pinned-vertex mask over any element mix, and no fused kernels.

Per vertex the network reads the current gradient of the incremental potential and the last
``history`` gradients and applied displacements, all made dimensionless: gradients by the
RMS of the current gradient over the body, displacements by the previous step scale. It
returns a direction per vertex and a multiplicative change of one global step length per
body. No positions, materials or Hessians enter, so new energy terms need no retraining.

With ``pool`` each graph block also averages the hidden state over two coarse levels, voxel
clusters of each body (a ``cells``^3 grid over its bounding box) and the whole body, so
information crosses a mesh in one block rather than one edge per block. Positions only
decide the clusters; they are not network inputs.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import cast

import torch
from torch import nn

MIN_LOG_SCALE = -30.0
#: upper bound of the per-body log step length. A body with no free vertex never has its step
#: cut, so its log scale only drifts upward; without this cap it reaches float32's ``exp``
#: limit (88.7) after about 2000 iterations and ``exp(log_scale) * 0`` is NaN. Trained bodies
#: sit far below it (about -15 on the airbag dummy), so it changes no step they take.
MAX_LOG_SCALE = 30.0


def soft_clip(value: torch.Tensor, limit: float = 10.0) -> torch.Tensor:
    return limit * torch.tanh(value / limit)


class NormalizeBackward(torch.autograd.Function):
    """Identity forward; per-body unit-norm backward so every instance pulls equally."""

    @staticmethod
    def forward(ctx, value: torch.Tensor, body: torch.Tensor, bodies: int) -> torch.Tensor:  # type: ignore[override]
        ctx.save_for_backward(body)
        ctx.bodies = bodies
        return value.view_as(value)

    @staticmethod
    def backward(ctx, grad: torch.Tensor):  # type: ignore[override]
        (body,) = ctx.saved_tensors
        flat = grad.reshape(grad.shape[0], -1)
        peak = flat.new_zeros(ctx.bodies).index_reduce_(
            0, body, flat.abs().amax(-1), "amax", include_self=False
        )
        scaled = flat / torch.where(peak > 0, peak, torch.ones_like(peak))[body, None]
        norm = scaled.new_zeros(ctx.bodies).index_add_(0, body, scaled.square().sum(-1)).sqrt()
        out = scaled / torch.where(norm > 0, norm, torch.ones_like(norm))[body, None]
        return out.reshape_as(grad), None, None


@dataclass
class History:
    """Per-vertex past gradients and updates, and the per-body log step scale."""

    gradients: torch.Tensor  # (K, N, 3), most recent first
    updates: torch.Tensor  # (K, N, 3)
    log_scale: torch.Tensor  # (B,)

    @classmethod
    def zeros(
        cls, n: int, bodies: int, length: int, initial_scale: float, like: torch.Tensor
    ) -> History:
        z = like.new_zeros((length, n, 3))
        return cls(z, z.clone(), like.new_full((bodies,), math.log(initial_scale)))

    def push(
        self, gradient: torch.Tensor, update: torch.Tensor, log_scale: torch.Tensor
    ) -> History:
        g = (
            torch.cat((gradient[None], self.gradients[:-1]))
            if self.gradients.shape[0]
            else self.gradients
        )
        u = torch.cat((update[None], self.updates[:-1])) if self.updates.shape[0] else self.updates
        return History(g.detach(), u.detach(), log_scale.detach())

    def detach(self) -> History:
        return History(self.gradients.detach(), self.updates.detach(), self.log_scale.detach())


def scatter_mean(values: torch.Tensor, index: torch.Tensor, count: int) -> torch.Tensor:
    """Mean of the rows of ``values`` per ``index`` value (``count`` groups)."""
    total = values.new_zeros((count, values.shape[1])).index_add_(0, index, values)
    n = values.new_zeros(count).index_add_(0, index, values.new_ones(values.shape[0]))
    return total / n.clamp_min(1)[:, None]


def voxel_clusters(
    x: torch.Tensor, body: torch.Tensor, bodies: int, cells: int
) -> tuple[torch.Tensor, int]:
    """Cluster id per vertex: a ``cells``^3 grid over each body's bounding box (cubic, its
    longest side); empty voxels get no id."""
    lo = x.new_full((bodies, 3), float("inf")).index_reduce_(0, body, x, "amin")
    hi = x.new_full((bodies, 3), float("-inf")).index_reduce_(0, body, x, "amax")
    size = (hi - lo).amax(-1).clamp_min(1e-9)[:, None]
    ijk = ((x - lo[body]) / size[body] * cells).floor().clamp(0, cells - 1).long()
    key = ((body * cells + ijk[:, 0]) * cells + ijk[:, 1]) * cells + ijk[:, 2]
    _, inverse = torch.unique(key, return_inverse=True)
    return inverse, int(inverse.max()) + 1 if inverse.numel() else 0


@dataclass
class Levels:
    """Coarse levels for pooled blocks: voxel cluster and body of every vertex."""

    cluster: torch.Tensor  # (N,)
    clusters: int
    body: torch.Tensor  # (N,)
    bodies: int


class MeshGraph:
    """Mean aggregation over mesh edges (a scatter-add of the neighbours' values divided by
    the in-degree; plain indexing operations, so exported graphs need no loops)."""

    def __init__(self, edges: torch.Tensor, n: int) -> None:
        self.src, self.dst = edges[0], edges[1]
        counts = torch.bincount(self.dst, minlength=n)
        self.inverse_degree = 1.0 / counts.clamp_min(1).to(torch.float32)
        self.n = n
        self.levels: Levels | None = None

    def mean(self, values: torch.Tensor) -> torch.Tensor:
        if self.src.numel() == 0:
            return torch.zeros_like(values)
        total = values.new_zeros(values.shape).index_add_(0, self.dst, values[self.src])
        return total * self.inverse_degree.to(values.dtype)[:, None]


class GraphBlock(nn.Module):
    def __init__(self, width: int) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(width)
        self.projection = nn.Linear(width, width)
        self.norm2 = nn.LayerNorm(width)
        self.mlp = nn.Sequential(
            nn.Linear(width, 4 * width), nn.GELU(), nn.Linear(4 * width, width)
        )

    def forward(self, x: torch.Tensor, graph: MeshGraph) -> torch.Tensor:
        x = x + self.projection(graph.mean(self.norm1(x)))
        return x + self.mlp(self.norm2(x))


class PoolBlock(GraphBlock):
    """:class:`GraphBlock` plus the mean over the vertex's voxel cluster and over its body,
    each through its own linear map."""

    def __init__(self, width: int) -> None:
        super().__init__(width)
        self.coarse = nn.Linear(width, width)
        self.body = nn.Linear(width, width)

    def forward(self, x: torch.Tensor, graph: MeshGraph) -> torch.Tensor:
        levels = graph.levels
        if levels is None:
            raise RuntimeError("pooled blocks need graph levels; NeDO.start sets them")
        h = self.norm1(x)
        x = (
            x
            + self.projection(graph.mean(h))
            + self.coarse(scatter_mean(h, levels.cluster, levels.clusters)[levels.cluster])
            + self.body(scatter_mean(h, levels.body, levels.bodies)[levels.body])
        )
        return x + self.mlp(self.norm2(x))


class LearnedOptimizer(nn.Module):
    """Gradient-history graph network predicting one update of every free vertex."""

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
        if cells < 1:
            raise ValueError(f"cells must be at least 1, got {cells}")
        self.width, self.depth, self.history, self.initial_scale = (
            width,
            depth,
            history,
            initial_scale,
        )
        self.pool, self.cells = pool, cells
        inputs = 3 * (1 + 2 * history)
        self.encoder = nn.Sequential(nn.Linear(inputs, width), nn.SiLU(), nn.Linear(width, width))
        block = PoolBlock if pool else GraphBlock
        self.blocks = nn.ModuleList(block(width) for _ in range(depth))
        self.output_norm = nn.LayerNorm(width)
        self.direction_head = nn.Sequential(nn.Linear(width, width), nn.SiLU(), nn.Linear(width, 3))
        self.scale_head = nn.Sequential(nn.Linear(width, width), nn.SiLU(), nn.Linear(width, 1))
        direction_out = cast(nn.Linear, self.direction_head[-1])
        scale_out = cast(nn.Linear, self.scale_head[-1])
        nn.init.zeros_(direction_out.weight)
        nn.init.zeros_(direction_out.bias)
        nn.init.zeros_(scale_out.weight)
        nn.init.constant_(scale_out.bias, math.log(3.0))

    def spec(self) -> dict[str, float | int | bool]:
        spec: dict[str, float | int | bool] = {
            "width": self.width,
            "depth": self.depth,
            "history": self.history,
            "initial_scale": self.initial_scale,
        }
        if self.pool:
            spec.update(pool=True, cells=self.cells)
        return spec

    def initial_history(self, n: int, bodies: int, like: torch.Tensor) -> History:
        return History.zeros(n, bodies, self.history, self.initial_scale, like)

    def features(
        self,
        gradient: torch.Tensor,
        history: History,
        free: torch.Tensor,
        body: torch.Tensor,
        bodies: int,
    ) -> torch.Tensor:
        g = gradient.detach() * free[:, None]
        sq = g.new_zeros(bodies).index_add_(0, body, g.square().sum(-1))
        count = g.new_zeros(bodies).index_add_(0, body, free.to(g.dtype) * 3).clamp_min(1)
        rms = (sq / count).sqrt().clamp_min(torch.finfo(g.dtype).tiny)[body, None]
        scale = history.log_scale.exp().clamp_min(torch.finfo(g.dtype).tiny)[body, None]
        parts = [soft_clip(g / rms)]
        parts += [soft_clip(h * free[:, None] / rms) for h in history.gradients.to(g.dtype)]
        parts += [soft_clip(u * free[:, None] / scale) for u in history.updates.to(g.dtype)]
        return torch.cat(parts, dim=-1)

    def forward(
        self,
        gradient: torch.Tensor,
        history: History,
        free: torch.Tensor,
        body: torch.Tensor,
        bodies: int,
        graph: MeshGraph,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """``(update (N, 3), new log scale (B,))`` for gradient ``(N, 3)``."""
        dtype = cast(nn.Linear, self.encoder[0]).weight.dtype
        f = self.features(gradient, history, free, body, bodies).to(dtype)
        h = self.encoder(f)
        for block in self.blocks:
            h = block(h, graph)
        h = self.output_norm(h)
        direction = torch.tanh(self.direction_head(h))
        direction = NormalizeBackward.apply(direction, body, bodies)
        counts = (
            h.new_zeros(bodies)
            .index_add_(0, body, torch.ones_like(body, dtype=h.dtype))
            .clamp_min(1)
        )
        pooled = h.new_zeros(bodies, h.shape[1]).index_add_(0, body, h) / counts[:, None]
        control = 2.0 * torch.tanh(self.scale_head(pooled).squeeze(-1) / 2.0) - 1.0
        control = NormalizeBackward.apply(
            control[:, None], torch.arange(bodies, device=h.device), bodies
        )[:, 0]
        log_scale = (history.log_scale.to(control.dtype) + control).clamp(
            MIN_LOG_SCALE, MAX_LOG_SCALE
        )
        update = log_scale.exp()[body, None] * direction * free[:, None].to(direction.dtype)
        return update.to(gradient.dtype), log_scale.to(history.log_scale.dtype)
