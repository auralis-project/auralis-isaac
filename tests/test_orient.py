"""Audio-only policy, angular wraparound and PPO training checks."""

import math
from types import SimpleNamespace

import torch

from auralis_isaac.learn import features
from auralis_isaac.orient import error, evaluate, metrics, policy, update


def test_angle_wrap():
    eps = 0.02
    pos = torch.zeros(2, 3)
    q = torch.tensor([[0, 0, math.cos(eps / 2), math.sin(eps / 2)], [0, 0, 0, 1]])
    source = torch.tensor([[-math.cos(eps), -math.sin(eps), 0], [1.0, 0, 2.0]])
    torch.testing.assert_close(error(pos, q, source), torch.tensor([2 * eps, 0.0]))


def test_metrics_exclude_resets_and_clipped_positions():
    values = torch.tensor([[0.0, 0.1, 0, 0], [0.0, 0.1, 0, 1], [0.0, 0.1, 1, 0], [0.0, 0.2, 0, 0]])
    assert metrics(values)["success_pct"] == 25.0


def test_evaluate_preserves_weights_and_reuses_seeds(tmp_path):
    seen = []

    def episode(net, seed, mode):
        seen.append((mode, seed))
        return [], torch.zeros(1, 4)

    task = SimpleNamespace(device="cpu", episode=episode)
    args = SimpleNamespace(out=tmp_path, seed=42, eval_batches=2)
    for name in ("initial", "policy"):
        torch.save(policy().state_dict(), tmp_path / f"{name}.pt")
    weights = {p: p.read_bytes() for p in tmp_path.glob("*.pt")}
    evaluate(task, args)
    assert all(p.read_bytes() == contents for p, contents in weights.items())
    assert seen == [
        (mode, seed)
        for mode in ("initial", "hold", "trained", "mute", "shuffle")
        for seed in (1000042, 1000043)
    ]


def test_policy_update():
    torch.manual_seed(7)
    net = policy()
    opt = torch.optim.Adam(net.parameters(), lr=0.002)
    x = features(torch.zeros(12, 4, 1600))[:, :-1]
    assert x.shape == (12, 126) and x.count_nonzero() == 0
    x = torch.randn_like(x)
    before = net(x).detach()
    choice = torch.arange(12) % 3
    logp = before[:, :3].log_softmax(1).gather(1, choice[:, None]).squeeze(1)
    alive = torch.ones(12, dtype=torch.bool)
    reward = torch.randn(12)
    step = (x, choice, logp, before[:, 3], reward, alive)
    loss = update(net, opt, [step, (*step[:-1], choice != 1)])
    assert math.isfinite(loss) and not torch.equal(before, net(x))
