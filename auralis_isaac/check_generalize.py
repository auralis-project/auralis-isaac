"""Audit the three controllers on identical archived and held-out routes."""

import argparse
import json
from pathlib import Path

import torch

from .check_memory import controls, matched
from .generalize import HOLDOUT


def compare(memory, active, current):
    before, a, middle, b = matched(memory, active)
    _, _, after, c = matched(active, current)
    if (
        not before.get("memory")
        or before.get("active")
        or not middle.get("active")
        or middle.get("generalize")
        or not after.get("generalize")
    ):
        raise ValueError("Expected memory, active and ensemble controllers")
    return torch.stack(
        [
            a["blocked"],
            a["success"],
            b["success"],
            c["success"],
            b["advice"][2, :, -1] < 0.5,
            c["advice"][2, :, -1] < 0.5,
            c["confidence"][2, :, 0].bool(),
            c["failed"],
            c["wrong"],
        ],
        1,
    )


def report(rows):
    blocked, a, b, c, p, q, trust, resets, wrong = rows.unbind(1)
    return {
        "episodes": len(rows),
        "blocked": int(blocked.sum()),
        "successes": [int(y.sum()) for y in (a, b, c)],
        "blocked_successes": [int((y & blocked).sum()) for y in (a, b, c)],
        "gained_vs_active": int((~b & c).sum()),
        "lost_vs_active": int((b & ~c).sum()),
        "false_blocked_start": [int((y & ~blocked).sum()) for y in (p, q)],
        "missed_blocked_start": [int((~y & blocked).sum()) for y in (p, q)],
        "gate_on_direct": int((trust & ~blocked).sum()),
        "gate_on_blocked": int((trust & blocked).sum()),
        "resets": int(resets.sum()),
        "wrong_stops": int(wrong.sum()),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("runs/phase10"))
    parser.add_argument("--memory", type=Path, default=Path("runs/phase8"))
    parser.add_argument("--active", type=Path, default=Path("runs/phase9"))
    args = parser.parse_args()
    root = args.root
    groups = {
        "benchmark": (
            args.memory,
            args.active,
            ["201", "202", "203", "204", "proc1", "proc7", "proc16", "replica"],
        ),
        "holdout": (root / "memory", root / "active", [f"proc{i}" for i in HOLDOUT]),
    }
    result = {}
    for name, (memory, active, scenes) in groups.items():
        rows = {s: compare(*(d / f"test-{s}" for d in (memory, active, root))) for s in scenes}
        result[name] = {s: report(v) for s, v in rows.items()}
        result[name]["all"] = report(torch.cat(list(rows.values())))
    result["controls"] = controls(root / "control203", root / "test-203")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
