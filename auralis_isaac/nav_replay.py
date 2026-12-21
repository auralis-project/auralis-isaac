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


def replay(run):
    from .usd import load_usd

    config = json.loads((run / "config.json").read_text())
    scene = load_usd(Path(config["scene"]) / "apartment.usdc")
    walls = {"partition", "jamb", "junction", "door"}
    boxes = []
    for part in scene.parts:
        if part.name.startswith("shell_") or part.name == "lintel":
            continue
        a, b = part.vertices
        boxes.append([*a[:2], *(b - a)[:2], int(part.name in walls)])
    runs = {}
    for mode in config["modes"]:
        data = torch.load(run / (mode + ".pt"), weights_only=True, map_location="cpu")
        traces = []
        for i, path in enumerate(data["trace"].transpose(0, 1)):
            steps = int(data["steps"][i])
            path = path[: steps // 6 + 1, :4]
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
                    int(data["goal"][i]),
                    int(data["noise"][i]),
                    status,
                    path.numpy().astype(float).round(4).tolist(),
                ]
            )
        runs[mode] = traces
    return {
        "size": scene.metadata["size"][:2],
        "boxes": boxes,
        "runs": runs,
        "audio": {m: stereo(run / (m + ".wav")) for m in runs if (run / (m + ".wav")).exists()},
        "nodes": scene.metadata["nodes"],
        "sources": scene.metadata["emitters"],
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
