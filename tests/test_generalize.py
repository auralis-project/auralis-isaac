import numpy as np
import torch
from torch import nn

from auralis_isaac.check_generalize import report
from auralis_isaac.generalize import CALIBRATE, HOLDOUT, TRAIN, Ensemble, calibrate, destinations
from auralis_isaac.memory import SpatialMemory


def test_disjoint_layouts():
    assert (
        len(set(TRAIN + CALIBRATE + HOLDOUT + (1, 7, 16))) == len(TRAIN + CALIBRATE + HOLDOUT) + 3
    )


def test_route_uses_gap(tmp_path):
    free = np.ones((41, 41), dtype=bool)
    free[:30, 20] = False
    np.savez(tmp_path / "scan.npz", free=free, res=0.1, lo=np.zeros(2))
    meta = {"nodes": [[1.5, 1.0, 1.25], [3.0, 1.0, 1.25]], "emitters": [[3.0, 1.0, 1.5]]}
    target = destinations(tmp_path, meta, "cpu")
    assert target[0, 0, 1] > 1.8
    torch.testing.assert_close(target[0, 1], torch.tensor([3.0, 1.0]))


class Prediction(nn.Module):
    def __init__(self, direction, visibility):
        super().__init__()
        self.direction = direction
        self.visibility = visibility

    def forward(self, x):
        logits = x.new_zeros(len(x), 72)
        logits[:, self.direction] = 20
        return logits, x.new_full((len(x),), self.visibility)


def test_disagreement_suppresses_navigation():
    x = torch.zeros(1, 13, 72)
    net = Ensemble()
    net.members = nn.ModuleList([Prediction(0, -5), Prediction(71, -5)])
    assert net(x)[2].item()
    net.members[1] = Prediction(36, -5)
    assert not net(x)[2].item()
    net.members[1] = Prediction(0, 2)
    assert not net(x)[2].item()


def test_visibility_error_is_distinct_from_activation():
    rows = torch.tensor(
        [[0, 1, 0, 1, 1, 1, 0, 0, 0], [1, 0, 1, 1, 1, 1, 1, 0, 0]], dtype=torch.bool
    )
    totals = report(rows)
    assert totals["successes"] == [1, 1, 2]
    assert totals["false_blocked_start"] == [1, 1]
    assert totals["gate_on_direct"] == 0 and totals["gate_on_blocked"] == 1


def test_threshold_persists_and_fallback_ignores_low_direct_score():
    net = Ensemble()
    net.members = nn.ModuleList([Prediction(18, -2), Prediction(18, -1)])
    data = (torch.zeros(2, 13, 72), torch.tensor([18, 18]), torch.tensor([True, False]))
    result = calibrate(net, {"example": data})
    assert 0.26 < result["threshold"] < 0.27
    assert "threshold" in net.state_dict()
    logits, p, trust, *_ = net(data[0])
    assert (p < 0.5).all() and not trust.any()
    grid = SpatialMemory(2, "cpu")
    grid.occupancy.fill_(-1)
    grid.evidence.fill_(-20)
    grid.evidence[:, grid.radius, grid.radius + 15] = 0
    d = grid.grid.norm(dim=2).expand(2, -1, -1)
    reliable = torch.ones(2, dtype=torch.bool)
    torch.testing.assert_close(grid.plan(d, reliable, (logits, p, trust)), grid.plan(d, reliable))
