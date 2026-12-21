import math

import torch

from auralis_isaac.memory import SpatialMemory


def observation(n=1):
    return [
        torch.zeros(n, 3),
        torch.full((n, 72), 3.0),
        torch.tensor([[1.0, 0.0]]).repeat(n, 1),
        torch.full((n,), 4.0),
        torch.full((n,), 197.0),
        torch.full((n,), 0.05),
    ]


def test_straight_ahead_and_selective_reset():
    memory = SpatialMemory(2, "cpu")
    args = observation(2)
    command, done, plan = memory.step(*args)
    assert not done.any()
    assert (command[:, 0] > 0.5).all()
    assert command[:, 1:].abs().max() == 0
    assert (plan[:, 3] - 4).abs().max() < 0.1
    args[0][:, 0] = 0.2
    memory.step(*args)
    memory.reset(torch.tensor([False, True]))
    for tensor in (memory.occupancy, memory.visits, memory.evidence, memory.pose):
        assert tensor[0].abs().sum() > 0 and tensor[1].count_nonzero() == 0


def test_body_odometry_and_persistent_wall():
    memory = SpatialMemory(1, "cpu")
    args = observation()
    args[1][0, 0] = 1.5
    memory.step(*args)
    k = memory.radius
    assert memory.occupancy[0, k, k + 10] > 0
    memory.integrate(torch.tensor([[0.0, 0.0, math.pi / 2]]))
    memory.integrate(torch.tensor([[4.0, 0.0, 0.0]]))
    args[1].fill_(3.0)
    memory.step(*args)
    torch.testing.assert_close(memory.pose[0, :2], torch.tensor([0.0, 4.0]))
    assert memory.occupancy[0, k, k + 10] > 0


def test_plan_detour_through_gap():
    memory = SpatialMemory(1, "cpu")
    k = memory.radius
    memory.occupancy.fill_(-5)
    memory.occupancy[:, : k + 7, k + 6] = 8
    memory.evidence.fill_(-50)
    memory.evidence[0, k, k + 20] = 0
    target, waypoint = memory.plan(memory.grid.norm(dim=2)[None], torch.tensor([True]))
    assert target[0, 0] > 2.5
    assert waypoint[0, 0] < 0.6 and waypoint[0, 1] > 0.5


def test_stop_requires_repeated_consistent_direct_measurements():
    memory = SpatialMemory(1, "cpu")
    args = observation()
    args[3].fill_(0.6)
    args[4].fill_(39.0)
    args[5].fill_(0.01)
    for _ in range(3):
        assert not memory.step(*args)[1].item()
    args[5].fill_(0.4)
    assert not memory.step(*args)[1].item()
    assert memory.step(*args)[1].item()
    memory.reset(slice(None))
    assert not memory.step(*args)[1].item()


def test_replay_transforms_local_estimates_and_ranges():
    import numpy as np

    from auralis_isaac.nav_replay import spatial_trace

    path = np.array([[3.0, 2.0, math.pi / 2]])
    plans = np.array([[0, 0, 0, 1, 0, 0, 1]])
    trace = spatial_trace(path, plans, np.array([[1.5, 3.0]]))
    np.testing.assert_allclose(trace[0, 3:], [3, 3, 2, 2, 30, 60])


def test_pairing_preserves_regressions():
    from auralis_isaac.check_memory import report

    records = torch.tensor([[1, 0, 1, 0, 1, 0, 0], [0, 1, 0, 0, 0, 1, 0]], dtype=torch.bool)
    totals = report(records)
    assert totals["gained"] == totals["lost"] == 1
    assert totals["blocked_reactive"] == 1 and totals["blocked_memory"] == 0
    assert totals["resets"] == [0, 1] and totals["wrong_stops"] == [1, 0]
