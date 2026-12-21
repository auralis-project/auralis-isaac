"""Export an offline map of measured Newton trajectories, without a web server."""

import argparse
import base64
import io
import json
import wave
from pathlib import Path

import numpy as np
import torch


def stereo(path):
    """Preview left and right channels of episode one at reduced gain."""
    with wave.open(str(path), "rb") as stream:
        samples = np.frombuffer(stream.readframes(stream.getnframes()), dtype="<i2").reshape(-1, 4)
        rate = stream.getframerate()
    buf = io.BytesIO()
    with wave.open(buf, "wb") as stream:
        stream.setparams((2, 2, rate, 0, "NONE", "NONE"))
        stream.writeframes((samples[:, [1, 3]] // 4).astype("<i2").tobytes())
    return "data:audio/wav;base64," + base64.b64encode(buf.getvalue()).decode()


def spatial_trace(path, plans, scans):
    """Transform estimates from the initial body frame for display only."""
    yaw = path[0, 2]
    c, s = np.cos(yaw), np.sin(yaw)
    rot = np.array([[c, s], [-s, c]])
    marks = plans[:, 3:7].reshape(-1, 2, 2) @ rot + path[0, :2]
    mapped = np.column_stack([path, marks.reshape(len(path), 4)])
    # Store scans as five-centimetre range bins.
    return np.column_stack([mapped, np.rint(scans / 0.05)])


def replay(run):
    from .usd import load_usd

    config = json.loads((run / "config.json").read_text())
    scene = load_usd(Path(config["scene"]) / "apartment.usdc")
    walls = {"partition", "jamb", "junction", "door", "proxy"}
    homing = "bearing" in config
    bounds = np.vstack([p.vertices for p in scene.parts])
    lo = np.zeros(2) if "size" in scene.metadata else bounds.min(0)[:2]
    size = scene.metadata.get("size", bounds.max(0)[:2] - lo)
    boxes = []
    for part in scene.parts:
        if part.name.startswith("shell_") or part.name == "lintel":
            continue
        a, b = part.vertices
        boxes.append([*(a[:2] - lo), *(b - a)[:2], int(part.name in walls)])
    runs = {}
    for mode in config["modes"]:
        data = torch.load(run / (mode + ".pt"), weights_only=True, map_location="cpu")
        traces = []
        for i, path in enumerate(data["trace"].transpose(0, 1)):
            steps = int(data["steps"][i])
            count = max(1, (steps + 1) // 6) if homing else steps // 6 + 1
            path = path[:count, : 3 if homing else 4].numpy().astype(float)
            path[:, :2] -= lo
            if "plans" in data:
                path = spatial_trace(
                    path, data["plans"][:count, i].numpy(), data["scans"][:count, i].numpy()
                )
            if "advice" in data:
                advice = data["advice"][:count, i].numpy()
                path = np.column_stack([path, advice[:, :72].argmax(1), advice[:, 72]])
            if "confidence" in data:
                path = np.column_stack([path, data["confidence"][:count, i, :2].numpy()])
            if "strategy" in data:
                path = np.column_stack([path, data["strategy"][:count, i].numpy()])
            target = int(data["goal"][i])
            noise = int(data["pair"][i].sum()) - target if homing else int(data["noise"][i])
            status = (
                "reached"
                if data["success"][i]
                else (
                    "reset"
                    if data["failed"][i]
                    else "timeout"
                    if steps == config["steps"]
                    else "wrong stop"
                )
            )
            traces.append(
                [
                    target,
                    noise,
                    status,
                    path.round(4).tolist(),
                ]
            )
        runs[mode] = traces
    return {
        "size": list(size[:2]),
        "continuous": homing or config.get("continuous", False),
        "homing": homing,
        "memory": config.get("memory", False),
        "active": config.get("active", False),
        "generalize": config.get("generalize", False),
        "explore": config.get("explore", False),
        "boxes": boxes,
        "runs": runs,
        "audio": {m: stereo(run / (m + ".wav")) for m in runs if (run / (m + ".wav")).exists()},
        "nodes": [] if homing else scene.metadata["nodes"],
        "sources": (np.array(scene.metadata["emitters"])[:, :2] - lo).tolist(),
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("runs", nargs="+", type=Path)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    payload = {r.name: replay(r) for r in args.runs}
    source = Path(__file__).with_name("nav_replay.html").read_text()
    args.out.write_text(
        source.replace(
            "__RUNS__", json.dumps(payload, separators=(",", ":")).replace("<", "\\u003c")
        )
    )


if __name__ == "__main__":
    main()
