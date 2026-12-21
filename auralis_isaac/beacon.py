"""Reference-conditioned bearing and range from two simultaneous coded beacons."""

import argparse
import json
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from .nav import Listening, emitters

PERIOD = 1920


def codes(device, seed=17):
    # Allocate one random bin per adjacent pair to each beacon. Both span 0-8 kHz.
    rng = torch.Generator().manual_seed(seed)
    even = torch.arange(1, 960, 2)
    bins = even + torch.randint(2, even.shape, generator=rng)
    mask = torch.zeros(961, dtype=torch.bool)
    mask[bins] = True
    spectrum = torch.polar(torch.ones(2, 961), torch.rand(2, 961, generator=rng) * 2 * torch.pi)
    spectrum *= torch.stack([mask, ~mask])
    spectrum[:, [0, -1]] = 0
    signal = torch.fft.irfft(spectrum, n=PERIOD)
    return (signal / signal.square().mean(1, keepdim=True).sqrt()).to(device)


def signature(audio, reference):
    """Circular matched filters with lag and waveform cues around the strongest arrival."""
    response = (
        torch.fft.irfft(torch.fft.rfft(audio) * torch.fft.rfft(reference)[:, None].conj(), n=PERIOD)
        / PERIOD
    )
    energy = F.avg_pool1d(response.square().mean(1, keepdim=True), 15, 1, 7).squeeze(1)
    peak = energy[:, :800].argmax(1)
    ids = (peak[:, None] + torch.arange(-20, 21, device=audio.device)) % PERIOD
    pulse = response.gather(2, ids[:, None].expand(-1, 4, -1))
    level = pulse.square().mean(2).clamp_min(1e-14).log()
    norm = pulse.square().mean((1, 2), keepdim=True).clamp_min(1e-14).sqrt()
    delay = peak.float().clamp_min(1).log()
    return torch.cat([(pulse / norm).flatten(1), level / 4, delay[:, None]], 1)


def model():
    return nn.Sequential(
        nn.Linear(169, 128), nn.SiLU(), nn.Linear(128, 64), nn.SiLU(), nn.Linear(64, 3)
    )


def targets(delta, yaw):
    dx, dy = delta[:, :2].unbind(1)
    x = dx * yaw.cos() + dy * yaw.sin()
    y = dy * yaw.cos() - dx * yaw.sin()
    return F.normalize(torch.stack([x, y], 1), dim=1), delta.norm(dim=1)


@torch.no_grad()
def sample(listener, n, batches, gen, signals):
    records = []
    device = listener.device
    for _ in range(batches):
        a, b, gain = emitters(n, device, gen)
        pair = torch.stack([a, b], 1)
        node = torch.randint(len(listener.nodes), (n,), device=device, generator=gen)
        yaw = (torch.rand(n, device=device, generator=gen) - 0.5) * 2 * torch.pi
        z = torch.zeros_like(yaw)
        quat = torch.stack([z, z, (yaw / 2).sin(), (yaw / 2).cos()], 1)
        pos = listener.nodes[node]
        source = listener.sources[pair]
        listener.sensor.reset()
        dry = signals[None] * gain[:, :, None]
        for _ in range(3):
            audio = listener.sensor.step(source, pos, quat, dry)
        # Both queries see exactly the same four-channel mixture.
        for i in range(2):
            x = signature(audio, signals[i : i + 1])
            direction, distance = targets(source[:, i] - pos, yaw)
            visible = listener.visible[pair[:, i], node]
            records.append((x, direction, distance, visible))
    return tuple(map(torch.cat, zip(*records)))


def evaluate(net, data, n):
    x, direction, distance, visible = data
    with torch.no_grad():
        pred = net(x)
        unit = F.normalize(pred[:, :2], dim=1)
        error = (unit * direction).sum(1).clamp(-1, 1).acos().rad2deg()
        other = direction.view(-1, 2, n, 2).flip(1).reshape(-1, 2)
        separated = (other * direction).sum(1) < 0.5
        correct = (unit * direction).sum(1) > (unit * other).sum(1)
        return {
            "queries": len(error),
            "median_deg": float(error.median()),
            "visible_median_deg": float(error[visible].median()),
            "blocked_median_deg": float(error[~visible].median()),
            "range_mae_m": float((pred[:, 2].exp() - distance).abs().mean()),
            "separated_queries": int(separated.sum()),
            "selection_pct": float(correct[separated].float().mean() * 100),
        }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("runs/phase6/scenes"))
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--device-ir", default="runs/g1-bem.sofa")
    p.add_argument("--batch", type=int, default=256)
    p.add_argument("--batches", type=int, default=16)
    p.add_argument("--epochs", type=int, default=25)
    args = p.parse_args()
    if min(args.batch, args.batches, args.epochs) < 1:
        p.error("Expected positive counts")
    args.out.mkdir(parents=True, exist_ok=False)
    device = "cuda:0"
    torch.manual_seed(42)
    net = model().to(device)

    def collect(seeds, count, seed):
        gen = torch.Generator(device=device).manual_seed(seed)
        signals = codes(device)
        parts = []
        for s in seeds:
            listener = Listening(args.root / str(s), args.device_ir, args.batch, device)
            parts.append(sample(listener, args.batch, count, gen, signals))
            del listener
            print("sampled", s, flush=True)
        return tuple(map(torch.cat, zip(*parts)))

    x, direction, distance, _ = collect(range(12), args.batches, 42)
    opt = torch.optim.AdamW(net.parameters(), lr=0.002)
    for _ in range(args.epochs):
        for ids in torch.randperm(len(x), device=device).split(512):
            y = net(x[ids])
            loss = F.mse_loss(y[:, :2], direction[ids]) + 0.25 * F.mse_loss(
                y[:, 2], distance[ids].log()
            )
            opt.zero_grad()
            loss.backward()
            opt.step()
    if not loss.isfinite():
        raise ValueError("Non-finite training loss")
    torch.save(net.state_dict(), args.out / "bearing.pt")
    data = collect(range(201, 205), 4, 123)
    report = evaluate(net.eval(), data, args.batch)
    print(report)
    (args.out / "metrics.json").write_text(json.dumps(report, indent=2) + "\n")
    (args.out / "config.json").write_text(json.dumps(vars(args), default=str, indent=2) + "\n")


if __name__ == "__main__":
    main()
