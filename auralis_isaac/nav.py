"""Learn room selection from the G1 microphone array and navigate a known graph."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .assets import load_device, load_field
from .learn import features


def routes(edges, n):
    """First hop from each node to each room, without a direct line through walls."""
    neighbors = [[] for _ in range(n)]
    for i, j in edges:
        neighbors[i].append(j)
        neighbors[j].append(i)
    hops = torch.full((n, 4), -1)
    for goal in range(4):
        queue = [goal]
        hops[goal, goal] = goal
        for parent in queue:
            for child in neighbors[parent]:
                if hops[child, goal] < 0:
                    hops[child, goal] = parent
                    queue.append(child)
    if (hops < 0).any():
        raise ValueError("Unreachable room")
    return hops


def network():
    # Condition the room classifier on the current map node via separate heads.
    return nn.Sequential(
        nn.Linear(131, 192), nn.SiLU(), nn.Linear(192, 128), nn.SiLU(), nn.Linear(128, 44)
    )


def scores(net, x, node):
    return net(x).reshape(-1, 11, 4)[torch.arange(len(node), device=node.device), node]


def accumulate(net, posterior, audio, yaw, node):
    """Keep recent evidence while giving more weight to the new listening pose."""
    pred = scores(net, cues(audio, yaw), node)
    return posterior * 0.4 + pred.log_softmax(1)


def cues(audio, yaw):
    # The beacon is broadband. Suppress the low-frequency competing source.
    filtered = torch.diff(audio, n=2, dim=-1)
    gcc = features(filtered)
    level = filtered.square().mean(-1).clamp_min(1e-12).log()
    return torch.cat(
        [
            gcc[:, :126] * 12,
            level[:, 0:2] - level[:, 2:],
            gcc[:, 126:] / 4,
            yaw.cos()[:, None],
            yaw.sin()[:, None],
        ],
        1,
    )


class Listening:
    """Independent 120 ms recordings following a 120 ms warm-up at each stop."""

    def __init__(self, path, device_ir, batch, device, *, neighbors=1):
        import auralis as au

        room, self.meta, _ = load_field(path / "field.npz")
        drtf, _, _ = load_device(device_ir)
        if list(drtf.names) != ["front", "left", "rear", "right"] or room.sample_rate != 16000:
            raise ValueError("Expected the 16 kHz G1 array")
        self.device = device
        self.nodes = torch.tensor(self.meta["nodes"], device=device, dtype=torch.float32)
        self.sources = torch.tensor(self.meta["emitters"], device=device, dtype=torch.float32)
        torch.testing.assert_close(
            self.nodes, torch.as_tensor(room.receiver_grid, device=device).float()
        )
        torch.testing.assert_close(
            self.sources, torch.as_tensor(room.source_grid, device=device).float()
        )
        if "edges" in self.meta:
            self.hops = routes(self.meta["edges"], len(self.nodes)).to(device)
        # Path zero is Auralis' direct arrival. Used for labels and evaluation.
        with np.load(path / "field.npz") as data:
            keys = data["keys"]
        direct = torch.as_tensor(keys[keys[:, 2] == 0, :2], device=device)
        self.visible = torch.zeros(
            len(self.sources), len(self.nodes), dtype=torch.bool, device=device
        )
        self.visible[direct[:, 0], direct[:, 1]] = True
        self.sensor = au.AcousticSensor(
            room,
            drtf,
            batch_size=batch,
            num_sources=2,
            block_size=1920,
            device_id=device,
            hybrid=True,
            ambisonic_order=2,
            neighbors=neighbors,
            crossfade=False,
            cuda_graph=str(device).startswith("cuda"),
        )

    def listen(self, node, goal, noise, yaw, gains, gen, *, quat=None, broadband_noise=False):
        n = len(node)
        self.sensor.reset()
        source = self.sources[torch.stack((goal, noise), 1)]
        position = self.nodes[node]
        if quat is None:
            zero = torch.zeros_like(yaw)
            quat = torch.stack((zero, zero, (yaw / 2).sin(), (yaw / 2).cos()), 1)
        dry = torch.randn(n, 2, 3840, device=self.device, generator=gen)
        # A low-pitched distractor overlaps the beacon in the lower bands.
        if not broadband_noise:
            dry[:, 1] = F.avg_pool1d(dry[:, 1:2], 11, 1, 5).squeeze(1) * 11**0.5
        dry *= gains[:, :, None]
        for block in dry.chunk(2, -1):
            audio = self.sensor.step(source, position, quat, block.contiguous())
        return audio


def emitters(n, device, gen, goal=None):
    if goal is None:
        goal = torch.randint(4, (n,), device=device, generator=gen)
    noise = (goal + torch.randint(1, 4, (n,), device=device, generator=gen)) % 4
    gains = 0.5 + torch.rand(n, 2, device=device, generator=gen)
    return goal, noise, gains


@torch.no_grad()
def dataset(listener, batches, n, gen):
    records = []
    for _ in range(batches):
        device = listener.device
        node = torch.randint(11, (n,), device=device, generator=gen)
        goal, noise, gains = emitters(n, device, gen)
        yaw = (torch.rand(n, device=device, generator=gen) - 0.5) * 2 * torch.pi
        audio = listener.listen(node, goal, noise, yaw, gains, gen)
        records.append((cues(audio, yaw), node, goal))
    return tuple(map(torch.cat, zip(*records)))


def train(args, net):
    gen = torch.Generator(device=args.device).manual_seed(args.seed)
    sets = []
    for seed in args.train:
        listener = Listening(args.root / str(seed), args.device_ir, args.batch, args.device)
        sets.append(dataset(listener, args.batches, args.batch, gen))
        del listener
        print("sampled", seed, flush=True)
    x, node, goal = map(torch.cat, zip(*sets))
    opt = torch.optim.AdamW(net.parameters(), lr=0.002)
    for epoch in range(args.epochs):
        for ids in torch.randperm(len(node), device=args.device, generator=gen).split(512):
            loss = F.cross_entropy(scores(net, x[ids], node[ids]), goal[ids])
            opt.zero_grad()
            loss.backward()
            opt.step()
    if not torch.isfinite(loss):
        raise ValueError("Non-finite training loss")
    torch.save(net.state_dict(), args.out / "rooms.pt")


@torch.no_grad()
def rollout(listener, net, n, seed, mode, limit=7):
    device = listener.device
    gen = torch.Generator(device=device).manual_seed(seed)
    goal, noise, gains = emitters(n, device, gen)
    node = (goal + torch.randint(1, 4, (n,), device=device, generator=gen)) % 4
    if mode == "louder":
        gains[:, 1] *= 2
    start = node.clone()
    yaw = torch.zeros(n, device=device)
    stopped = torch.zeros_like(goal, dtype=torch.bool)
    distance = torch.zeros_like(yaw)
    posterior = torch.zeros(n, 4, device=device)
    for t in range(limit + 1):
        audio = listener.listen(
            node, goal, noise, yaw, gains, gen, broadband_noise=mode == "matched"
        )
        if mode == "mute":
            audio.zero_()
        elif mode == "shuffle":
            audio = audio.roll(1, 0)
        elif mode == "mono":
            audio = audio.mean(1, keepdim=True).expand_as(audio)
        posterior = accumulate(net, posterior, audio, yaw, node)
        choice = posterior.argmax(1)
        if t == 0:
            initial = choice
        stopped |= node == choice
        if t == limit:
            break
        nxt = torch.where(stopped, node, listener.hops[node, choice])
        delta = listener.nodes[nxt] - listener.nodes[node]
        distance += delta.norm(dim=1)
        yaw = torch.atan2(delta[:, 1], delta[:, 0])
        node = nxt
    optimal = torch.zeros_like(distance)
    cursor = start
    for _ in range(len(listener.nodes)):
        nxt = listener.hops[cursor, goal]
        optimal += (listener.nodes[nxt] - listener.nodes[cursor]).norm(dim=1)
        cursor = nxt
    visible = listener.visible[goal, start]
    return torch.stack(
        [start, goal, noise, initial, node, stopped, distance, optimal, visible], 1
    ).cpu()


def report(rows):
    _start, goal, _noise, initial, node, stopped, distance, optimal, visible = rows.unbind(1)
    success = (goal == node) & stopped.bool()
    blocked = visible == 0
    spl = (success * optimal / torch.maximum(distance, optimal)).mean()
    return {
        "episodes": len(rows),
        "first_room_pct": float((initial == goal).float().mean() * 100),
        "success_pct": float(success.float().mean() * 100),
        "mean_m": float(distance.mean()),
        "spl": float(spl),
        "occluded": int(blocked.sum()),
        "occluded_success_pct": float(success[blocked].float().mean() * 100)
        if blocked.any()
        else None,
        "timeout_pct": float((1 - stopped).mean() * 100),
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("runs/phase6/scenes"))
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--train", type=int, nargs="+", default=list(range(12)))
    p.add_argument("--test", type=int, nargs="+", default=[201, 202, 203, 204])
    p.add_argument("--device-ir", default="runs/g1-bem.sofa")
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--batch", type=int, default=256)
    p.add_argument("--batches", type=int, default=32)
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--evaluate", action="store_true", help="Replay a saved network and split")
    args = p.parse_args()
    if args.evaluate:
        saved = json.loads((args.out / "config.json").read_text())
        args.train, args.test, args.batch = saved["train"], saved["test"], saved["batch"]
    if (
        len(set(args.train + args.test)) != len(args.train + args.test)
        or min(args.epochs, args.batches) < 1
        or args.batch < 2
    ):
        p.error("Expected disjoint splits and positive counts")
    for seed in args.train + args.test:
        meta = json.loads((args.root / str(seed) / "field.scene.json").read_text())
        if meta["seed"] != seed:
            raise ValueError("Scene seed does not match the split")
    torch.manual_seed(args.seed)
    net = network().to(args.device)
    if args.evaluate:
        net.load_state_dict(
            torch.load(args.out / "rooms.pt", map_location=args.device, weights_only=True)
        )
    else:
        args.out.mkdir(parents=True, exist_ok=False)
        (args.out / "config.json").write_text(json.dumps(vars(args), default=str, indent=2))
        train(args, net)
    net.eval()
    records = {mode: [] for mode in ("trained", "mute", "shuffle", "mono", "louder", "matched")}
    for seed in args.test:
        listener = Listening(args.root / str(seed), args.device_ir, args.batch, args.device)
        for mode, rows in records.items():
            rows.append(rollout(listener, net, args.batch, 100000 + seed, mode))
        del listener
    metrics = {}
    for mode, rows in records.items():
        torch.save(torch.stack(rows), args.out / (mode + ".pt"))
        metrics[mode] = report(torch.cat(rows))
        metrics[mode]["per_scene"] = {s: report(r) for s, r in zip(args.test, rows, strict=True)}
        print(mode, metrics[mode], flush=True)
    (args.out / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")


if __name__ == "__main__":
    main()
