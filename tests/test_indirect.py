import math
from types import SimpleNamespace

import torch

from auralis_isaac.beacon import PERIOD, codes, signature
from auralis_isaac.indirect import Listener, inputs, teacher
from auralis_isaac.memory import SpatialMemory


def test_silent_features_and_circular_network():
    reference = codes("cpu")
    sound = torch.zeros(2, 4, PERIOD)
    x = inputs(
        sound,
        reference,
        torch.rand(2, 72),
        signature(sound, reference),
        torch.randn(2, 3),
        torch.zeros(2),
    )
    assert x.shape == (2, 13, 72) and x.isfinite().all()
    net = Listener().eval()
    a, p = net(x)
    b, q = net(x.roll(13, 2))
    torch.testing.assert_close(a.roll(13, 1), b)
    torch.testing.assert_close(p, q)


def test_route_label_uses_door_and_body_heading():
    listener = SimpleNamespace(
        nodes=torch.tensor([[0.0, 0.0, 1.0], [0.0, 1.0, 1.0], [1.0, 1.0, 1.0]]),
        hops=torch.tensor([[0, 1, 1], [0, 1, 2], [1, 1, 2]]),
        sources=torch.tensor([[0.0, 0.0, 1.0], [0.0, 1.0, 1.0], [1.0, 1.0, 1.0]]),
        visible=torch.eye(3, dtype=torch.bool),
    )
    route, direct = teacher(
        listener,
        torch.tensor([0, 0]),
        torch.tensor([2, 2]),
        torch.tensor([[0.0, 0.0, 1.0], [0.0, 1.0, 1.0]]),
        torch.tensor([0.0, math.pi / 2]),
    )
    assert route.tolist() == [18, 54]
    assert not direct.any()


def test_only_blocked_robot_follows_listening_advice():
    grid = SpatialMemory(2, "cpu")
    grid.occupancy.fill_(-1)
    grid.evidence.fill_(-20)
    grid.evidence[:, grid.radius, grid.radius + 15] = 0
    d = grid.grid.norm(dim=2).expand(2, -1, -1)
    logits = torch.zeros(2, 72)
    logits[:, 18] = 10
    reliable = torch.ones(2, dtype=torch.bool)
    _, baseline = grid.plan(d, reliable)
    _, guided = grid.plan(d, reliable, (logits, torch.tensor([0.1, 0.9])))
    assert guided[0, 1] > 0.5 and baseline[0, 1] == 0
    torch.testing.assert_close(guided[1], baseline[1])


def test_matched_peaks_follow_requested_code_and_head_rotation():
    reference = codes("cpu")
    arrival = torch.tensor([-5, 0, 5, 0])
    audio = torch.stack(
        [reference[0].roll(100 + int(d)) + reference[1].roll(100 - int(d)) for d in arrival]
    ).expand(2, -1, -1)
    x = inputs(
        audio,
        reference,
        torch.ones(2, 72),
        signature(audio, reference),
        torch.zeros(2, 3),
        torch.full((2,), math.pi / 2),
    )
    # Main arrival is in front of the head for the first code and behind for the second.
    score = x[:, 3]
    assert score[0, 18] > score[0, 54]
    assert score[1, 54] > score[1, 18]
