"""Learn an egocentric listening direction and direct-path probability from Auralis."""

import argparse
import json
import math
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from .beacon import PERIOD, codes, model, signature
from .nav import Listening, emitters
from .spatial import rotation


def rays(device):
    angles = torch.arange(72, device=device) * (math.pi / 36)
    return torch.stack([angles.cos(), angles.sin()], 1)


def inputs(audio, reference, scan, features, pred, head_yaw):
    """Match the requested code and score angular delays in three arrival windows."""
    device = audio.device
    axes = rays(device)
    c, s = head_yaw.cos(), head_yaw.sin()
    x, y = axes.T
    ux = c[:, None] * x + s[:, None] * y
    uy = c[:, None] * y - s[:, None] * x
    response = (
        torch.fft.irfft(torch.fft.rfft(audio) * torch.fft.rfft(reference)[:, None].conj(), n=PERIOD)
        / PERIOD
    )
    # Delays relative to the strongest arrival, including earlier weak arrivals.
    peak = features[:, -1].exp().round().long()
    t = torch.arange(PERIOD, device=device)[None] - peak[:, None]
    gates = torch.stack([(t >= -220) & (t < -18), (t >= -18) & (t < 25), (t >= 25) & (t < 360)], 1)
    gated = response[:, None] * gates[:, :, None]
    energy = gated.square().sum(-1).clamp_min(1e-12)
    spec = torch.fft.rfft(gated)
    i, j = torch.triu_indices(4, 4, 1, device=device)
    cross = spec[:, :, i] * spec[:, :, j].conj()
    corr = torch.fft.irfft(cross / cross.abs().clamp_min(1e-10), n=PERIOD)
    # Front, left, rear and right mics at radius 104 mm.
    delay = -torch.stack([ux, uy, -ux, -uy], 1) * (0.104 * 16000 / 344)
    lags = (delay[:, i] - delay[:, j]).round().long() % PERIOD
    srp = corr.gather(3, lags[:, None].expand(-1, 3, -1, -1)).mean(2)
    diff = energy.log()
    level = (diff[:, :, 0] - diff[:, :, 2])[:, :, None] * ux[:, None] + (
        diff[:, :, 1] - diff[:, :, 3]
    )[:, :, None] * uy[:, None]
    bearing = ux * pred[:, 0:1] + uy * pred[:, 1:2]
    summary = torch.cat([diff.mean(2) / 5, features[:, -1:], pred[:, 2:]], 1)
    return torch.cat(
        [
            scan[:, None] / 3,
            bearing[:, None],
            srp * 8,
            level,
            summary[:, :, None].expand(-1, -1, 72),
        ],
        1,
    )


class Listener(nn.Module):
    def __init__(self):
        super().__init__()
        layers = []
        channels = 13
        for dilation in (1, 2, 4, 8):
            layers.extend(
                [
                    nn.Conv1d(
                        channels,
                        32,
                        5,
                        dilation=dilation,
                        padding=2 * dilation,
                        padding_mode="circular",
                    ),
                    nn.BatchNorm1d(32),
                    nn.SiLU(),
                ]
            )
            channels = 32
        self.layers = nn.Sequential(*layers, nn.Conv1d(32, 2, 1))

    def forward(self, x):
        logits = self.layers(x)
        return logits[:, 0], logits[:, 1].mean(1)


def teacher(listener, node, goal, position, yaw):
    """The graph and path flags are privileged training labels only."""
    nxt = listener.hops[node, goal]
    short = (listener.nodes[nxt, :2] - position[:, :2]).norm(dim=1) < 0.34
    nxt = torch.where(short, listener.hops[nxt, goal], nxt)
    offset = (
        torch.where((nxt == goal)[:, None], listener.sources[goal], listener.nodes[nxt]) - position
    )
    heading = torch.atan2(offset[:, 1], offset[:, 0]) - yaw
    return (heading * (36 / math.pi)).round().long() % 72, listener.visible[goal, node]


@torch.no_grad()
def collect(args, bearing, seeds, batches, seed, *, imported=False):
    from .homing import RangeSensor

    device = "cuda:0"
    n = args.batch
    gen = torch.Generator(device=device).manual_seed(seed)
    signals = codes(device)
    records = []
    for scene in seeds:
        folder = args.imports / f"proc{scene}" if imported else args.root / str(scene)
        listener = Listening(folder, args.device_ir, n, device, neighbors=2)
        scanner = RangeSensor(folder, device)
        if imported:
            from .generalize import destinations

            targets = destinations(folder, listener.meta, device)
        else:
            edges = torch.tensor(listener.meta["edges"], device=device)
        for _ in range(batches):

            def random(*shape):
                return torch.rand(*shape, generator=gen, device=device)

            if imported:
                count = len(listener.sources)
                a = torch.randint(count, (n,), generator=gen, device=device)
                b = (a + torch.randint(1, count, (n,), generator=gen, device=device)) % count
                gain = 0.5 + random(n, 2)
                node = torch.randint(len(listener.nodes), (n,), generator=gen, device=device)
                node[: n // 8] = 0
                position = listener.nodes[node].clone()
                position[:, :2] += (random(n, 2) - 0.5) * 0.24
            else:
                a, b, gain = emitters(n, device, gen)
                edge = edges[torch.randint(len(edges), (n,), generator=gen, device=device)]
                p, q = listener.nodes[edge].unbind(1)
                position = torch.lerp(p, q, random(n, 1))
                position[:, :2] += (random(n, 2) - 0.5) * 0.32
                node = torch.cdist(position, listener.nodes).argmin(1)
            yaw = (random(n) - 0.5) * 2 * math.pi
            head = (random(n) - 0.5) * 0.32

            def quat(angle):
                z = torch.zeros_like(angle)
                return torch.stack([z, z, (angle / 2).sin(), (angle / 2).cos()], 1)

            scan = scanner.scan(position[:, :2], rotation(quat(yaw)))
            listener.sensor.reset()
            dry = signals[None] * gain[:, :, None]
            pair = listener.sources[torch.stack([a, b], 1)]
            for _ in range(3):
                audio = listener.sensor.step(pair, position, quat(yaw + head), dry)
            for i, goal in enumerate([a, b]):
                reference = signals[i : i + 1]
                features = signature(audio, reference)
                x = inputs(audio, reference, scan, features, bearing(features), head)
                if imported:
                    dx, dy = (targets[goal, node] - position[:, :2]).unbind(1)
                    route = ((torch.atan2(dy, dx) - yaw) * (36 / math.pi)).round().long() % 72
                    records.append((x, route, listener.visible[goal, node]))
                else:
                    records.append((x, *teacher(listener, node, goal, position, yaw)))
        print("sampled", scene, flush=True)
        del listener
    return tuple(map(torch.cat, zip(*records)))


@torch.no_grad()
def evaluate(net, data):
    x, route, direct = data
    logits, visibility = net(x)
    error = ((logits.argmax(1) - route + 36) % 72 - 36).abs().float() * 5
    return {
        "queries": len(route),
        "blocked": int((~direct).sum()),
        "direct_accuracy": float(((visibility >= 0) == direct).float().mean()),
        "blocked_median_deg": float(error[~direct].median()),
        "blocked_within_30": float((error[~direct] <= 30).float().mean()),
        "direct_median_deg": float(error[direct].median()),
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--root", type=Path, default=Path("runs/phase6/scenes"))
    p.add_argument("--device-ir", default="runs/g1-bem.sofa")
    p.add_argument("--bearing", type=Path, default=Path("runs/phase7/beacon/bearing.pt"))
    p.add_argument("--batch", type=int, default=256)
    p.add_argument("--batches", type=int, default=16)
    p.add_argument("--epochs", type=int, default=20)
    args = p.parse_args()
    if min(args.batch, args.batches, args.epochs) < 1:
        p.error("Expected positive counts")
    args.out.mkdir(parents=True, exist_ok=False)
    (args.out / "config.json").write_text(json.dumps(vars(args), default=str, indent=2))
    torch.manual_seed(42)
    bearing = model().cuda().eval()
    bearing.load_state_dict(torch.load(args.bearing, map_location="cuda", weights_only=True))
    net = Listener().cuda()
    x, route, direct = collect(args, bearing, range(12), args.batches, 42)
    validation = collect(args, bearing, [103, 104], 4, 123)
    opt = torch.optim.AdamW(net.parameters(), lr=0.002)
    bins = torch.arange(72, device="cuda")
    for epoch in range(args.epochs):
        net.train()
        for ids in torch.randperm(len(x), device="cuda").split(512):
            logits, visibility = net(x[ids])
            offset = (bins - route[ids, None] + 36) % 72 - 36
            labels = (-0.5 * (offset / 3.0) ** 2).softmax(1)
            loss = F.cross_entropy(logits, labels) + 0.5 * F.binary_cross_entropy_with_logits(
                visibility, direct[ids].float()
            )
            opt.zero_grad()
            loss.backward()
            opt.step()
        if not loss.isfinite():
            raise ValueError("Non-finite training loss")
        metrics = evaluate(net.eval(), validation)
        print(epoch + 1, metrics, flush=True)
    torch.save(net.state_dict(), args.out / "listener.pt")
    (args.out / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")


if __name__ == "__main__":
    main()
