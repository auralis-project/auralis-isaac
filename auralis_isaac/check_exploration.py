"""Pair simulated G1 walking traces and audit PPO strategy choices."""

import argparse
import json
from pathlib import Path

import torch

from .check_memory import controls, matched
from .exploration import ACTIONS, INTERVAL
from .generalize import HOLDOUT


def decisions(data):
    actions = data["strategy"]
    if actions.shape != data["trace"].shape[:2] or (actions[:2] != -1).any():
        raise ValueError("Invalid strategy trace or warm-up")
    actions = actions[2:]
    if ((actions < 0) | (actions >= len(ACTIONS))).any():
        raise ValueError("Invalid strategy")
    selected = actions[::INTERVAL]
    if not torch.equal(actions, selected.repeat_interleave(INTERVAL, 0)[: len(actions)]):
        raise ValueError("Strategy changed between PPO decisions")
    # Include the stop decision, exclude subsequent frames of completed robots.
    ticks = 17 + torch.arange(len(selected))[:, None] * 6 * INTERVAL
    valid = ticks <= data["steps"][None]
    baseline = data["confidence"][2::INTERVAL, :, 0].long()
    histogram = torch.bincount(selected[valid], minlength=len(ACTIONS))
    return torch.cat([histogram, ((selected != baseline) & valid).sum().view(1)])


def compare(old, new, initial=None):
    before, a, after, b = matched(old, new)
    if (
        not before.get("generalize")
        or before.get("explore")
        or not after.get("explore")
        or before["ensemble"] != after["ensemble"]
    ):
        raise ValueError("Expected matched phase 10 and 11 runs")
    columns = [a["blocked"], a["success"], b["success"], b["failed"], b["wrong"]]
    if initial is not None:
        cfg, start, _, _ = matched(initial, new)
        if (
            not cfg.get("explore")
            or cfg["ensemble"] != after["ensemble"]
            or Path(cfg["explorer"]).name != "update-0.pt"
            or decisions(start)[-1] != 0
        ):
            raise ValueError("Expected the initial confidence gate at the PPO decision rate")
        columns.append(start["success"])
    rows = torch.stack(columns, 1)
    return rows, decisions(b)


def report(pairs):
    rows, counts = zip(*pairs)
    blocked, a, b, resets, wrong, *initial = torch.cat(rows).unbind(1)
    hist = torch.stack(counts).sum(0)
    result = {
        "episodes": len(a),
        "phase10": int(a.sum()),
        "ppo": int(b.sum()),
        "blocked": int(blocked.sum()),
        "blocked_phase10": int((a & blocked).sum()),
        "blocked_ppo": int((b & blocked).sum()),
        "gained": int((~a & b).sum()),
        "lost": int((a & ~b).sum()),
        "resets": int(resets.sum()),
        "wrong_stops": int(wrong.sum()),
        "decisions": dict(zip(ACTIONS, hist[:-1].tolist(), strict=True)),
        "different_from_gate": int(hist[-1]),
    }
    if initial:
        start = initial[0]
        result["initial"] = int(start.sum())
        result["blocked_initial"] = int((start & blocked).sum())
        result["gained_vs_initial"] = int((~start & b).sum())
        result["lost_vs_initial"] = int((start & ~b).sum())
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, default=Path("runs/phase10"))
    parser.add_argument("--root", type=Path, default=Path("runs/phase11"))
    parser.add_argument(
        "--initial", action="store_true", help="Include update zero at the same decision rate"
    )
    args = parser.parse_args()
    groups = {
        "benchmark": ["201", "202", "203", "204", "proc1", "proc7", "proc16", "replica"],
        "holdout": [f"proc{s}" for s in HOLDOUT],
    }
    result = {}
    for name, scenes in groups.items():
        pairs = {
            s: compare(
                args.baseline / f"test-{s}",
                args.root / f"test-{s}",
                args.root / "initial" / f"test-{s}" if args.initial else None,
            )
            for s in scenes
        }
        result[name] = {s: report([pair]) for s, pair in pairs.items()}
        result[name]["all"] = report(pairs.values())
    result["controls"] = controls(args.root / "control203", args.root / "test-203")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
