"""Train and evaluate an audio-only controller by imitation."""

import argparse
import math

import torch
from torch import nn
from torch.nn import functional as F

from .sensor import Microphones


def features(audio):
    """GCC-PHAT over the six pairs, plus a level cue for stopping."""
    spec = torch.fft.rfft(audio)
    a, b = torch.triu_indices(4, 4, 1, device=audio.device)
    cross = spec[:, a] * spec[:, b].conj()
    corr = torch.fft.irfft(cross / cross.abs().clamp_min(1e-10), n=audio.size(-1))
    delays = torch.cat((corr[..., -10:], corr[..., :11]), -1)
    level = audio.square().mean((1, 2)).clamp_min(1e-12).log()
    return torch.cat((delays.flatten(1), level[:, None]), 1)


def model(device, weights=None):
    net = nn.Sequential(
        nn.Linear(127, 96), nn.ReLU(), nn.Linear(96, 64), nn.ReLU(), nn.Linear(64, 3)
    )
    if weights:
        net.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True))
    return net.to(device)


def rotate(v, yaw):
    c, s = yaw.cos(), yaw.sin()
    x, y = v.unbind(-1)
    return torch.stack((x * c - y * s, x * s + y * c), -1)


def observe(sensor, xy, yaw):
    dry = torch.randn(len(xy), sensor.block, device=xy.device)
    audio = sensor.render(xy, yaw, dry)
    return features(
        audio + torch.randn_like(audio) * audio.square().mean((1, 2), keepdim=True).sqrt() * 0.03
    )


def train(sensor, weights, steps):
    device = sensor.points.device
    n = len(sensor.history)
    net = model(device)
    opt = torch.optim.Adam(net.parameters(), lr=0.004)
    for i in range(steps):
        xy = sensor.points[torch.randint(len(sensor.points), (n,), device=device), :2]
        yaw = torch.randint(4, (n,), device=device) * math.pi / 2
        delta = sensor.source[:2] - xy
        direction = rotate(F.normalize(delta), -yaw)
        near = delta.norm(dim=-1) < 1.0
        pred = net(observe(sensor, xy, yaw))
        loss = F.mse_loss(pred[:, :2], direction) + F.binary_cross_entropy_with_logits(
            pred[:, 2], near.float()
        )
        opt.zero_grad()
        loss.backward()
        opt.step()
        if i % 100 == 0 or i == steps - 1:
            print(f"step {i} loss {loss.item():.4f}", flush=True)
    torch.save(net.state_dict(), weights)


def action(pred):
    """Choose one cardinal step in the robot frame or stop."""
    axis = pred[:, :2].abs().argmax(1)
    return F.one_hot(axis, 2) * pred[:, :2].sign(), pred[:, 2] > 0


@torch.no_grad()
def evaluate(path, weights, device, limit=12):
    net = model(device, weights).eval()
    field = Microphones(path, 1, device)
    starts = field.points[(field.points[:, :2] - field.source[:2]).norm(dim=1) >= 1, :2]
    xy = starts.repeat_interleave(4, 0)
    n = len(xy)
    yaw = torch.arange(n, device=device) % 4 * math.pi / 2
    sensor = Microphones(path, n, device)
    done = torch.zeros(n, dtype=torch.bool, device=device)
    lower, upper = starts.new_ones(2), sensor.points[:, :2].amax(0)
    for t in range(limit):
        pred = net(observe(sensor, xy, yaw))
        if t == 0:
            truth = rotate(sensor.source[:2] - xy, -yaw)
            angles = F.cosine_similarity(truth, pred[:, :2]).clamp(-1, 1).acos().rad2deg()
            print(f"initial mean angular error {angles.mean().item():.2f} degrees")
        step, stop = action(pred)
        done |= stop
        xy = (xy + rotate(step, yaw).round() * (~done[:, None])).clamp(lower, upper)
    success = done & ((xy - sensor.source[:2]).norm(dim=1) < 1.0)
    print(
        f"stopped within 1 m: {success.sum().item()}/{n}, premature stops: {(done & ~success).sum().item()}"
    )
    return success.float().mean().item()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("command", choices=["train", "eval"])
    p.add_argument("field")
    p.add_argument("weights")
    p.add_argument("--steps", type=int, default=600)
    p.add_argument("--batch", type=int, default=128)
    p.add_argument("--device", default="cpu")
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()
    torch.manual_seed(args.seed)
    if args.command == "train":
        train(Microphones(args.field, args.batch, args.device), args.weights, args.steps)
    else:
        evaluate(args.field, args.weights, args.device)
