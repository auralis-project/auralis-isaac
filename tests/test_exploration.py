import numpy as np
import pytest
import torch

from auralis_isaac.check_exploration import decisions
from auralis_isaac.exploration import Explorer, observation, steer
from auralis_isaac.explore_train import advantages, distances, update


def prediction():
    peaks = torch.zeros(5, 72)
    peaks[:, 68] = 4
    direct = torch.linspace(0, 1, 5)
    return peaks, direct, direct < 0.4, torch.ones(5), direct


def test_relative_actions_wrap_and_keep_fallback():
    heading, _, use = steer(prediction(), torch.arange(5))
    assert use.tolist() == [False, True, True, True, True]
    assert heading.argmax(1).tolist() == [68, 68, 8, 56, 0]
    assert not heading[-1].any()


def test_initial_policy_and_rotation():
    scan = torch.rand(5, 72)
    pred = prediction()
    args = (torch.ones(5), torch.ones(5), torch.ones(5), torch.full((5,), -1), torch.zeros(5))
    x = observation(scan, pred, *args)
    assert x.shape == (5, 26) and not x[:, 21:].any()
    rotated = (pred[0].roll(13, 1), *pred[1:])
    torch.testing.assert_close(x, observation(scan.roll(13, 1), rotated, *args))
    torch.testing.assert_close(Explorer()(x)[0].argmax(1), pred[2].long())


def test_stop_blocks_future_rewards_and_padding():
    rewards = torch.tensor([[1.0], [2.0], [123.0]])
    ends = torch.tensor([[False], [True], [True]])
    adv = advantages(rewards, torch.zeros_like(rewards), ends)
    assert adv[1] == 2 and adv[0].item() == pytest.approx(1 + 2 * 0.98 * 0.95)


def test_update_changes_policy_without_padded_frames():
    net = Explorer()
    opt = torch.optim.Adam(net.parameters(), lr=0.001)
    x = torch.zeros(3, 8, 26)
    actions = torch.arange(8).repeat(3, 1) % 2
    with torch.no_grad():
        scores, v = net(x)
        logp = torch.distributions.Categorical(logits=scores).log_prob(actions)
    active = torch.ones_like(actions, dtype=torch.bool)
    active[-1] = False
    ends = ~active
    ends[1] = True
    stats = update(net, opt, (x, actions, logp, v, actions.float(), active, ends))
    assert stats.isfinite().all() and net.actor.weight.count_nonzero()


def test_reward_routes_around_wall():
    free = np.ones((41, 41), dtype=bool)
    free[:30, 20] = False
    d = distances(free, 0.1, np.array([[30, 10]]))[0]
    assert d[10, 30] == 0 and d[10, 10] > 4 and np.isinf(d[10, 20])


def test_decision_count_excludes_finished_robots():
    data = {
        "strategy": torch.tensor([[-1], [-1]] + [[1]] * 5 + [[3]] * 5),
        "trace": torch.zeros(12, 1, 6),
        "steps": torch.tensor([17]),
        "confidence": torch.zeros(12, 1, 3),
    }
    assert decisions(data).tolist() == [0, 1, 0, 0, 0, 1]
    data["strategy"][4] = 2
    with pytest.raises(ValueError):
        decisions(data)
