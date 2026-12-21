"""High-level exploration decisions shared by the PPO simulator and walking G1."""

import torch
from torch import nn

ACTIONS = ("memory", "heading", "left", "right", "frontier")
INTERVAL = 5


def observation(scan, prediction, estimate, lag, strength, previous, displacement):
    logits, direct, trust, concentration, upper = prediction
    flight = ((lag - 11) * 344 / 16000).clamp(0.15, 15)
    ray = logits.argmax(1)
    offsets = torch.arange(-36, 36, 6, device=scan.device)
    sectors = scan.gather(1, (ray[:, None] + offsets) % 72)
    context = torch.stack(
        [
            direct,
            trust,
            concentration,
            upper,
            estimate.clamp_max(10) / 10,
            flight / 10,
            (flight - estimate).abs().clamp_max(3) / 3,
            (strength * flight).clamp_max(0.3) / 0.3,
            displacement.clamp_max(0.5) * 2,
        ],
        1,
    )
    last = (previous[:, None] == torch.arange(len(ACTIONS), device=scan.device)).float()
    return torch.cat([context, sectors / 3, last], 1)


class Explorer(nn.Module):
    def __init__(self):
        super().__init__()
        self.body = nn.Sequential(
            nn.Linear(21 + len(ACTIONS), 64), nn.Tanh(), nn.Linear(64, 64), nn.Tanh()
        )
        self.actor = nn.Linear(64, len(ACTIONS))
        self.critic = nn.Sequential(
            nn.Linear(21 + len(ACTIONS), 64),
            nn.Tanh(),
            nn.Linear(64, 64),
            nn.Tanh(),
            nn.Linear(64, 1),
        )
        nn.init.zeros_(self.actor.weight)
        nn.init.zeros_(self.actor.bias)

    def forward(self, x):
        hidden = self.body(x)
        # A small prior makes the untrained greedy policy identical to phase 10.
        logits = self.actor(hidden)
        prior = torch.zeros_like(logits)
        prior[..., :2] = 0.15 * torch.stack([1 - x[..., 1], x[..., 1]], -1)
        return logits + prior, self.critic(x).squeeze(-1)


def steer(prediction, action):
    """Apply a relative strategy while retaining the obstacle and stop checks."""
    logits, direct, _, _, _ = prediction
    shift = 12 * ((action == 2).long() - (action == 3).long())
    bins = (torch.arange(72, device=logits.device) - shift[:, None]) % 72
    heading = logits.gather(1, bins)
    heading = torch.where((action == 4)[:, None], torch.zeros_like(heading), heading)
    use = action != 0
    return heading, direct, use
