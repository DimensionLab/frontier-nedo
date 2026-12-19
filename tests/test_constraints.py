# SPDX-License-Identifier: Apache-2.0
import torch

from frontier_nedo.constraints import (
    GraspSprings,
    LumenContact,
    SlidingStitch,
    SurfaceSampleContact,
    penalty_forces,
    triangle_samples,
)
from frontier_nedo.contact import Obstacle
from frontier_nedo.energy import StepContext


def ctx(x: torch.Tensor, **controls) -> StepContext:
    return StepContext(x, torch.zeros_like(x), x, 1e-2, 0.01, dict(controls))


def tube(name: str, a, b, radius: float) -> Obstacle:
    return Obstacle(
        name, "tube", {"centerline": torch.tensor([a, b], dtype=torch.float64), "radius": radius}
    )


def fd_check(energy, x: torch.Tensor, eps: float = 1e-6) -> None:
    x = x.double().requires_grad_(True)
    (g,) = torch.autograd.grad(energy(x), x)
    for i, k in [(0, 0), (1, 2), (x.shape[0] - 1, 1)]:
        e = torch.zeros_like(x)
        e[i, k] = eps
        fd = (energy(x.detach() + e) - energy(x.detach() - e)) / (2 * eps)
        assert abs(float(fd) - float(g[i, k])) < 1e-5 * max(1.0, abs(float(fd)))


def test_lumen_contact_takes_the_tube_that_holds_a_point_best() -> None:
    trunk = tube("trunk", [0.0, 0.0, 0.0], [1.0, 0.0, 0.0], 0.1)
    branch = tube("branch", [1.0, 0.0, 0.0], [1.0, 1.0, 0.0], 0.1)
    x = torch.tensor([[0.5, 0.05, 0.0], [1.0, 0.5, 0.0], [0.5, 0.5, 0.0]], dtype=torch.float64)
    c = LumenContact([trunk, branch], torch.arange(3), radius=0.01, stiffness=1.0, name="lumen")
    d = c.distances(x, ctx(x))
    assert torch.allclose(d, torch.tensor([0.05, 0.1, -0.4], dtype=torch.float64))
    assert c.nearest_tube(x, ctx(x)).tolist() == [0, 1, 0]
    c.lag(x, ctx(x))  # friction off: nothing lagged
    fd_check(lambda y: c.energy(y, ctx(x)), x + torch.tensor([0.0, 0.095, 0.0]))


def test_lumen_contact_lags_friction_under_its_own_name() -> None:
    trunk = tube("trunk", [0.0, 0.0, 0.0], [1.0, 0.0, 0.0], 0.1)
    x = torch.tensor([[0.5, 0.095, 0.0]], dtype=torch.float64)
    c = LumenContact(
        [trunk], torch.arange(1), radius=0.01, stiffness=1e3, friction=0.2, name="wire"
    )
    context = ctx(x)
    c.lag(x, context)
    assert set(context.lagged) == {"wire/load", "wire/normal", "wire/motion"}
    assert float(context.lagged["wire/load"][0]) > 0
    assert float(penalty_forces(c, x, context)[0, 1]) < 0  # the wall pushes toward the axis


def test_surface_samples_see_an_instrument_between_vertices() -> None:
    tri = torch.tensor([[0, 1, 2]])
    x = torch.tensor([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=torch.float64)
    ball = Obstacle("ball", "sphere", {"center": torch.tensor([0.3, 0.3, 0.05]), "radius": 0.1})
    c = SurfaceSampleContact([ball], tri, radius=0.01, stiffness=1e3, density=3)
    assert triangle_samples(3).shape == (7, 3)
    assert float(c.distances(x, ctx(x)).min()) < 0  # vertices are all far from the ball
    assert float(c.force(x, ctx(x))[2]) < 0  # pushes the surface down, away from the ball
    fd_check(lambda y: c.energy(y, ctx(x)), x)


def test_grasp_springs_follow_the_jaw_while_closed() -> None:
    x = torch.zeros(2, 3, dtype=torch.float64)
    g = GraspSprings("jaw", torch.tensor([1]), stiffness=10.0)
    assert float(g.energy(x, ctx(x))) == 0.0
    move = torch.tensor([0.0, 0.0, 0.1])
    closed = ctx(x, **{"grasp/jaw": 1.0, "obstacle_offset/jaw": move})
    assert float(g.energy(x, closed)) > 0
    assert torch.allclose(g.force(x, closed), torch.tensor([0.0, 0.0, 1.0], dtype=torch.float64))
    g.reset()
    assert g.captured is None


def test_sliding_stitch_lets_the_thread_slide() -> None:
    # a bite point on vertex 0; the thread is vertices 1-3 along x
    x = torch.tensor(
        [[0.5, 0.0, 0.0], [0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [2.0, 0.0, 0.0]], dtype=torch.float64
    )
    seg = torch.tensor([[1, 2], [2, 3]])
    s = SlidingStitch(torch.tensor([0]), seg, stiffness=100.0)
    slid = x.clone()
    slid[1:, 0] -= 0.3  # the thread moved along itself: still through the bite
    assert float(s.energy(slid, ctx(x))) < 1e-12
    off = x.clone()
    off[0, 1] = 0.1
    assert abs(float(s.energy(off, ctx(x))) - 0.5) < 1e-9
    fd_check(lambda y: s.energy(y, ctx(x)), off)
