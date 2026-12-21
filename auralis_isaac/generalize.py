"""Adapt active listening to mixed layouts and calibrate when to trust it."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .beacon import model
from .indirect import Listener, collect, rays

TRAIN = (40, 41, 43, 45, 46, 48, 49, 76, 90, 99)
CALIBRATE = (81, 84)
HOLDOUT = (44, 82, 88)


def walking_graph(safe, scale=1.0):
    """Eight-connected graph with no diagonal moves through blocked corners."""
    from scipy.sparse import coo_matrix

    cells = np.arange(safe.size).reshape(safe.shape)
    links = []
    for y, x in ((1, 0), (0, 1), (1, 1), (1, -1)):
        i, j = np.where(safe)
        inside = (i + y < len(safe)) & (j + x >= 0) & (j + x < safe.shape[1])
        i, j = i[inside], j[inside]
        valid = safe[i + y, j + x] & safe[i + y, j] & safe[i, j + x]
        i, j = i[valid], j[valid]
        links.append((cells[i, j], cells[i + y, j + x], np.full(len(i), np.hypot(y, x) * scale)))
    u, v, w = map(np.concatenate, zip(*links))
    graph = coo_matrix((w, (u, v)), shape=(safe.size, safe.size)).tocsr()
    return graph, cells


def destinations(folder, meta, device):
    """Trace shortest walking paths on the simulator grid for supervision only."""
    from scipy.ndimage import distance_transform_edt
    from scipy.sparse.csgraph import dijkstra

    with np.load(folder / "scan.npz") as grid:
        lo, res = grid["lo"], float(grid["res"])
        clearance = distance_transform_edt(grid["free"]) * res
    safe = clearance > 0.32
    graph, cells = walking_graph(safe)

    def indices(points):
        x, y = np.rint((np.asarray(points)[:, :2] - lo) / res).astype(int).T
        return cells[y, x]

    src = indices(meta["emitters"])
    nodes = indices(meta["nodes"])
    dist, prev = dijkstra(graph, directed=False, indices=src, return_predecessors=True)
    if not np.isfinite(dist[:, nodes]).all():
        raise ValueError(f"Unreachable acoustic probe in {folder}")
    rows = np.arange(len(src))[:, None]
    at = np.broadcast_to(nodes, (len(src), len(nodes)))
    for _ in range(round(1 / res)):
        at = np.where(at == src[:, None], at, prev[rows, at])
    y, x = np.unravel_index(at, safe.shape)
    return torch.as_tensor(lo + res * np.stack([x, y], -1), device=device, dtype=torch.float32)


class Ensemble(nn.Module):
    def __init__(self):
        super().__init__()
        self.members = nn.ModuleList([Listener(), Listener()])
        self.register_buffer("threshold", torch.tensor(0.5))

    def forward(self, x):
        routes, visibility = zip(*(member(x) for member in self.members))
        prob = torch.stack(routes).softmax(-1).mean(0)
        direct = torch.stack(visibility).sigmoid()
        # A low resultant length indicates a broad or multimodal heading.
        concentration = (prob @ rays(x.device)).norm(dim=1)
        trust = (direct.amax(0) < self.threshold) & (concentration > 0.65)
        return prob.clamp_min(1e-12).log(), direct.mean(0), trust, concentration, direct.amax(0)


@torch.no_grad()
def calibrate(net, sets):
    # Limit false activation on direct examples in each calibration domain.
    predictions = {name: net(data[0]) for name, data in sets.items()}
    threshold = net.threshold.new_tensor(0.5)
    for name, (_, _, labels) in sets.items():
        score = predictions[name][-1][labels]
        if not score.numel() or not score.isfinite().all():
            raise ValueError(f"Missing or invalid direct scores for {name}")
        threshold = torch.minimum(threshold, torch.quantile(score, 0.05))
    net.threshold.copy_(threshold)
    report = {"threshold": float(net.threshold)}
    for name, (_, route, direct) in sets.items():
        logits, p, _, c, upper = predictions[name]
        use = (upper < net.threshold) & (c > 0.65)
        err = ((logits.argmax(1) - route + 36) % 72 - 36).abs() * 5
        report[name] = {
            "queries": len(route),
            "direct": int(direct.sum()),
            "brier": float((p - direct.float()).square().mean()),
            "false_activation": int((direct & use).sum()),
            "blocked_activation": int((~direct & use).sum()),
            "blocked_activated_within_30": int((~direct & use & (err <= 30)).sum()),
        }
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--imports", type=Path, default=Path("runs/phase10"))
    parser.add_argument("--root", type=Path, default=Path("runs/phase6/scenes"))
    parser.add_argument("--bearing", type=Path, default=Path("runs/phase7/beacon/bearing.pt"))
    parser.add_argument("--base", type=Path, default=Path("runs/phase9/model/listener.pt"))
    parser.add_argument("--device-ir", default="runs/g1-bem.sofa")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch", type=int, default=256)
    args = parser.parse_args()
    if min(args.epochs, args.batch) < 1:
        parser.error("Expected positive counts")
    args.out.mkdir(parents=True, exist_ok=False)
    config = dict(vars(args), train=TRAIN, calibration=CALIBRATE, holdout=HOLDOUT)
    (args.out / "config.json").write_text(json.dumps(config, default=str, indent=2))
    torch.manual_seed(110)
    bearing = model().cuda().eval()
    bearing.load_state_dict(torch.load(args.bearing, map_location="cuda", weights_only=True))
    procedural = collect(args, bearing, range(12), 6, 110)
    imported = collect(args, bearing, TRAIN, 10, 111, imported=True)
    x, route, direct = map(torch.cat, zip(procedural, imported))
    validation = {
        "procedural": collect(args, bearing, [103, 104], 4, 112),
        "imported": collect(args, bearing, CALIBRATE, 6, 113, imported=True),
    }
    net = Ensemble().cuda()
    bins = torch.arange(72, device="cuda")
    for index, member in enumerate(net.members):
        member.load_state_dict(torch.load(args.base, map_location="cuda", weights_only=True))
        opt = torch.optim.AdamW(member.parameters(), lr=0.0006)
        for epoch in range(args.epochs):
            for ids in torch.randint(len(x), (len(x),), device="cuda").split(512):
                logits, visible = member(x[ids])
                offset = (bins - route[ids, None] + 36) % 72 - 36
                labels = (-0.5 * (offset / 3.0) ** 2).softmax(1)
                loss = F.cross_entropy(logits, labels) + F.binary_cross_entropy_with_logits(
                    visible, direct[ids].float()
                )
                opt.zero_grad()
                loss.backward()
                opt.step()
            if not loss.isfinite():
                raise ValueError("Non-finite training loss")
            print(index, epoch + 1, float(loss.detach()), flush=True)
    report = calibrate(net.eval(), validation)
    torch.save(net.state_dict(), args.out / "ensemble.pt")
    (args.out / "metrics.json").write_text(json.dumps(report, indent=2) + "\n")
    print(report)


if __name__ == "__main__":
    main()
