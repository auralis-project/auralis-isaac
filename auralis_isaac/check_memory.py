"""Pair homing episodes and check stop positions against the saved motion traces."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch


def checked(run, mode="trained"):
    cfg = json.loads((run / "config.json").read_text())
    data = torch.load(run / (mode + ".pt"), weights_only=True, map_location="cpu")
    scene = Path(cfg["scene"])
    meta = json.loads((scene / "field.scene.json").read_text())
    trace = data["trace"]
    n = cfg["num_envs"]
    if trace.shape[1:] != (n, 6) or not trace.isfinite().all():
        raise ValueError(f"Invalid trajectory in {run}")
    if cfg.get("memory"):
        plans = data["plans"]
        scans = data["scans"]
        if plans.shape != (*trace.shape[:2], 7) or scans.shape != (*trace.shape[:2], 72):
            raise ValueError("Inconsistent memory trace")
        if not (plans.isfinite().all() and scans.isfinite().all()):
            raise ValueError("Non-finite memory trace")
    if cfg.get("active"):
        advice = data["advice"]
        if advice.shape != (*trace.shape[:2], 73) or not advice.isfinite().all():
            raise ValueError("Invalid listening predictions")
        if ((advice[..., -1] < 0) | (advice[..., -1] > 1)).any():
            raise ValueError("Invalid visibility probability")
    if cfg.get("generalize"):
        confidence = data["confidence"]
        if (
            confidence.shape != (*trace.shape[:2], 3)
            or not ((confidence >= 0) & (confidence <= 1.00001)).all()
        ):
            raise ValueError("Invalid confidence trace")
    labels = data["goal"]
    goal = torch.tensor(meta["emitters"])[labels, :2]
    stopped = trace[:, :, 4].bool().any(0)
    first = trace[:, :, 4].argmax(0)
    pos = trace[first, torch.arange(n), :2]
    success = stopped & ~data["failed"] & ((pos - goal).norm(dim=1) < 0.85)
    if not torch.equal(success, data["success"]):
        raise ValueError(f"Stop score mismatch in {run}")
    # Probe zero is the start in all generated and imported benchmark scenes.
    with np.load(scene / "field.npz") as field:
        np.testing.assert_allclose(field["receiver_grid"][0, :2], meta["robot"][:2])
        paths = field["keys"]
    direct = paths[(paths[:, 1] == 0) & (paths[:, 2] == 0), 0]
    data["blocked"] = ~torch.isin(labels, torch.as_tensor(direct))
    data["wrong"] = stopped & ~success
    other = torch.tensor(meta["emitters"])[data["pair"].sum(1) - labels, :2]
    data["at_other"] = stopped & ~data["failed"] & ((pos - other).norm(dim=1) < 0.85)
    return cfg, data


def matched(old, new):
    before, a = checked(old)
    after, b = checked(new)
    for key in (
        "seed",
        "num_envs",
        "steps",
        "walk",
        "bearing",
        "scene",
        "device_ir",
        "motor_gain",
        "usd",
    ):
        if before[key] != after[key]:
            raise ValueError(f"Different {key} for {old} and {new}")
    for key in ("pair", "goal", "initial"):
        torch.testing.assert_close(a[key], b[key])
    return before, a, after, b


def paired(old, new, active=False):
    before, a, after, b = matched(old, new)
    if (
        bool(before.get("memory")) != active
        or before.get("active")
        or not after.get("memory")
        or bool(after.get("active")) != active
        or after.get("generalize")
    ):
        raise ValueError("Unexpected baseline or controller")
    # First decision after the two warm-up frames, compared with the start probe.
    prediction = [b["advice"][2, :, -1] < 0.5] if active else []
    return torch.stack(
        [
            a["success"],
            b["success"],
            a["blocked"],
            a["failed"],
            b["failed"],
            a["wrong"],
            b["wrong"],
            *prediction,
        ],
        1,
    )


def report(rows, active=False):
    a, b, blocked, ra, rb, wa, wb = rows[:, :7].unbind(1)
    old, new = ("memory", "active") if active else ("reactive", "memory")
    counts = {
        "episodes": len(rows),
        old: int(a.sum()),
        new: int(b.sum()),
        "gained": int((b & ~a).sum()),
        "lost": int((a & ~b).sum()),
        "blocked": int(blocked.sum()),
        "blocked_" + old: int((blocked & a).sum()),
        "blocked_" + new: int((blocked & b).sum()),
        "resets": [int(ra.sum()), int(rb.sum())],
        "wrong_stops": [int(wa.sum()), int(wb.sum())],
    }
    if active:
        predicted = rows[:, 7]
        counts["false_blocked_start"] = int((predicted & ~blocked).sum())
        counts["missed_blocked_start"] = int((~predicted & blocked).sum())
    return counts


def controls(run, reference):
    results = {}
    cfg, original = checked(reference)
    for mode in ("mute", "swap"):
        settings, data = checked(run, mode)
        if any(cfg[k] != settings[k] for k in cfg if k not in ("out", "modes")):
            raise ValueError("Mismatched control settings")
        for key in ("goal", "pair", "initial"):
            torch.testing.assert_close(original[key], data[key])
        results[mode] = {
            "episodes": len(data["goal"]),
            "original_target": int(data["success"].sum()),
            "other_target": int(data["at_other"].sum()),
            "resets": int(data["failed"].sum()),
        }
    return results


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--baseline", type=Path)
    p.add_argument("--root", type=Path)
    p.add_argument("--controls", help="Scene with additional mute and swap runs")
    p.add_argument(
        "scenes",
        nargs="*",
        default=["201", "202", "203", "204", "proc1", "proc7", "proc16", "replica"],
    )
    p.add_argument("--active", action="store_true", help="Compare memory and active listening")
    args = p.parse_args()
    args.baseline = args.baseline or Path("runs/phase8" if args.active else "runs/phase7")
    args.root = args.root or Path("runs/phase9" if args.active else "runs/phase8")
    pairs = {
        s: paired(args.baseline / ("test-" + s), args.root / ("test-" + s), args.active)
        for s in args.scenes
    }
    metrics = {s: report(d, args.active) for s, d in pairs.items()}
    metrics["all"] = report(torch.cat(list(pairs.values())), args.active)
    if args.controls:
        metrics["controls-" + args.controls] = controls(
            args.root / ("control" + args.controls), args.root / ("test-" + args.controls)
        )
    print(json.dumps(metrics, indent=2))
