"""Export available training histories as PNG charts. Use --watch during PPO."""

import argparse
import ast
import csv
import json
import time
from pathlib import Path

import numpy as np


def series(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def draw(path, title, panels, columns=2):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(
        (len(panels) + columns - 1) // columns,
        columns,
        figsize=(6.1 * columns, 3.55 * ((len(panels) + columns - 1) // columns)),
        squeeze=False,
        layout="constrained",
    )
    fig.suptitle(title, fontsize=17, fontweight="bold", color="#14383a")
    for ax, (name, xlabel, lines) in zip(axes.flat, panels):
        for i, (label, x, y) in enumerate(lines):
            color = ["#087c72", "#d46824", "#6853ae"][i]
            ax.plot(
                x,
                y,
                label=label,
                color=color,
                alpha=0.32 if label == "Single layout" else 1,
                linewidth=1.65,
                marker="o" if len(x) < 30 else None,
                markersize=4,
            )
        ax.set_title(name, loc="left", fontweight="bold", color="#14383a")
        ax.set_xlabel(xlabel)
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", alpha=0.22)
        if len(lines) > 1:
            ax.legend(frameon=False, fontsize=8, ncol=len(lines))
    for ax in list(axes.flat)[len(panels) :]:
        ax.remove()
    tmp = path.with_suffix(".tmp")
    fig.savefig(tmp, format="png", dpi=145)
    plt.close(fig)
    tmp.replace(path)


def history(root):
    charts = {}
    gait = root / "phase6/gait/scalars.csv"
    if not gait.exists() and any(gait.parent.glob("events.out.tfevents.*")):
        from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

        events = EventAccumulator(str(gait.parent), size_guidance={"scalars": 0}).Reload()
        with gait.open("w") as stream:
            writer = csv.writer(stream)
            writer.writerow(["metric", "step", "value"])
            for tag in events.Tags()["scalars"]:
                writer.writerows((tag, s.step, s.value) for s in events.Scalars(tag))
    if gait.exists():
        data = series(gait)
        panels = []
        for tag, name in [
            ("Train/mean_reward", "Mean reward"),
            ("Train/mean_episode_length", "Episode length (steps)"),
            ("Metrics/base_velocity/error_vel_xy", "Planar velocity error"),
            ("Loss/value", "Value loss"),
        ]:
            x, y = zip(*[(int(r["step"]), float(r["value"])) for r in data if r["metric"] == tag])
            panels.append((name, "Iteration", [("G1", x, y)]))
        draw(gait.with_name("curves.png"), "Phase 6  /  G1 locomotion", panels)
        charts["06 · G1 locomotion"] = panels
    path = root / "phase9/train.log"
    if path.exists():
        records = [
            (int(line.split()[0]), ast.literal_eval(line.split(" ", 1)[1]))
            for line in path.read_text().splitlines()
            if line.split(" ", 1)[0].isdigit()
        ]
        panels = []
        for key, label in [
            ("direct_accuracy", "Direct path accuracy (%)"),
            ("blocked_within_30", "Blocked routes within 30° (%)"),
        ]:
            panels.append(
                (
                    label,
                    "Epoch",
                    [("Validation", [r[0] for r in records], [100 * r[1][key] for r in records])],
                )
            )
        if records:
            draw(path.with_name("curves.png"), "Phase 9  /  Stationary validation", panels)
            charts["09 · Stationary validation"] = panels
    path = root / "phase10/train.log"
    if path.exists():
        lines = []
        for i in range(2):
            points = [
                (int(b), float(c))
                for a, b, c in (
                    l.split() for l in path.read_text().splitlines() if l.startswith(f"{i} ")
                )
            ]
            if points:
                x, y = zip(*points)
                lines.append((f"Network {i + 1}", x, y))
        if lines:
            panels = [("Last mini-batch loss", "Epoch", lines)]
            draw(path.with_name("curves.png"), "Phase 10  /  Fine-tuning", panels, 1)
            charts["10 · Fine-tuning"] = panels
    return charts


def ppo(root):
    path = root / "phase11/model/history.csv"
    data = series(path)
    train = [r for r in data if r["split"] == "train"]
    val = [r for r in data if r["split"] == "validation"]
    if not train:
        return
    panels = []
    for key, label in [
        ("reward", "Return per episode"),
        ("success", "Successful stops (%)"),
        ("progress_m", "Route progress (m)"),
        ("entropy", "Policy entropy (nats)"),
        ("actor_loss", "Clipped policy loss"),
        ("value_loss", "Value loss"),
    ]:
        factor = 100 if key == "success" else 1
        x = [int(r["update"]) for r in train]
        y = [factor * float(r[key]) for r in train]
        lines = [("Single layout", x, y)]
        if len(y) >= 22:
            lines.append(("22 updates", x[21:], np.convolve(y, np.ones(22) / 22, "valid")))
        if val and val[0][key]:
            steps = sorted({int(r["update"]) for r in val})
            means = [
                np.mean([factor * float(r[key]) for r in val if int(r["update"]) == s])
                for s in steps
            ]
            lines.append(("Greedy validation", steps, means))
        panels.append((label, "PPO update", lines))
    draw(
        path.parent.parent / "curves.png",
        "Phase 11  /  Acoustic exploration in the kinematic simulator",
        panels,
    )
    return panels


def dashboard(root, charts):
    if not charts:
        return
    template = Path(__file__).with_name("curves.html").read_text()
    payload = json.dumps(charts, default=lambda v: v.tolist(), allow_nan=False).replace(
        "<", "\\u003c"
    )
    target = root / "training.html"
    temp = target.with_suffix(".tmp")
    temp.write_text(template.replace("__CHARTS__", payload))
    temp.replace(target)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("runs"))
    p.add_argument("--watch", action="store_true")
    args = p.parse_args()
    charts = history(args.root)
    while True:
        if (args.root / "phase11/model/history.csv").exists():
            panels = ppo(args.root)
            if panels:
                charts["11 · PPO exploration"] = panels
        dashboard(args.root, charts)
        if not args.watch:
            break
        time.sleep(10)
