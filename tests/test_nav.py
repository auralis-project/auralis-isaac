import math

import numpy as np
import pytest
import torch

from auralis_isaac.nav import cues, emitters, network, report, routes, scores
from auralis_isaac.nav_lab import steer
from auralis_isaac.nav_scene import layout


@pytest.mark.parametrize("seed", [0, 5, 101, 201])
def test_apartment_graph(seed):
    scene = layout(seed)
    m = scene.metadata
    nodes = np.array(m["nodes"])
    np.testing.assert_allclose(nodes[0, :2], m["robot"][:2])
    hops = routes(m["edges"], len(nodes))
    for room in range(4):
        assert hops[room, room] == room
        for start in range(len(nodes)):
            node = start
            for _ in range(6):
                node = int(hops[node, room])
            assert node == room
    # Every edge must fit a 50 cm wide robot, including through the jambs.
    for i, j in m["edges"]:
        points = np.linspace(nodes[i, :2], nodes[j, :2], 101)
        for part in scene.parts:
            lo, hi = part.vertices
            if hi[2] <= 0 or lo[2] >= 1.6:
                continue
            assert not ((points > lo[:2] - 0.25) & (points < hi[:2] + 0.25)).all(1).any()


def test_no_shortcut():
    hops = routes(layout(7).metadata["edges"], 11)
    assert hops[0, 1] == 4 and hops[8, 1] == 10 and hops[9, 1] == 5
    with pytest.raises(ValueError, match="Unreachable"):
        routes([(0, 1), (1, 2)], 4)


def test_audio_inputs():
    gen = torch.Generator().manual_seed(7)
    goal, noise, gains = emitters(32, "cpu", gen)
    assert (goal != noise).all() and (gains > 0).all()
    silent = cues(torch.zeros(32, 4, 1920), torch.zeros(32))
    assert silent.shape == (32, 131) and silent.isfinite().all()
    model = network()
    node = torch.arange(32) % 11
    assert scores(model, silent, node).shape == (32, 4)


def test_body_commands():
    delta = torch.tensor([[1.0, 0.0], [0.0, 1.0], [0.0, -1.0], [0.0, 0.0]])
    command = steer(delta, torch.tensor([0.0, math.pi / 2, 0.0, 0.0]))
    torch.testing.assert_close(command[0], command[1], atol=1e-6, rtol=0.0)
    assert command[2, 1] < 0 and command[2, 2] < 0
    assert command[3].count_nonzero() == 0


def test_success_requires_stop():
    data = torch.tensor(
        [[0, 1, 2, 1, 1, 1, 8, 4, 0], [1, 3, 2, 3, 3, 0, 4, 4, 1]], dtype=torch.float32
    )
    result = report(data)
    assert result["success_pct"] == 50 and result["occluded_success_pct"] == 100
    assert result["spl"] == 0.25 and result["timeout_pct"] == 50
