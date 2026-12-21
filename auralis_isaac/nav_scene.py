"""Generate furnished navigation scenes with acoustic probes along clear routes."""

import argparse
import json
from pathlib import Path

import numpy as np

from .scenes import apartment


def layout(seed):
    scene = apartment(seed, area=np.random.default_rng(seed + 10000).uniform(45, 76))
    meta = scene.metadata
    anchors = np.array([r["anchor"] for r in meta["rooms"]])
    doors = np.array([d["center"] for d in meta["doors"]])
    x = np.mean(meta["hall"])
    y = doors[:, 1].reshape(2, 2).mean(0)
    hall = np.array([[x, y[0]], [x, y[1]], [x, y.mean()]])
    points = np.vstack([anchors, doors, hall])
    targets = anchors.copy()
    targets[:, 0] += np.array([-0.35, -0.35, 0.35, 0.35])
    edges = (
        [[i, i + 4] for i in range(4)] + [[i + 4, 8 + i % 2] for i in range(4)] + [[8, 10], [9, 10]]
    )
    meta.update(
        nodes=np.c_[points, np.full(len(points), 1.25)].tolist(),
        emitters=np.c_[targets, np.full(4, 1.5)].tolist(),
        edges=edges,
    )
    return scene


def bake(directory, seed):
    import auralis as au

    scene = layout(seed)
    m = scene.metadata
    nodes = np.array(m["nodes"])
    sources = np.array(m["emitters"])
    sim = au.Simulation(
        scene.room(),
        [au.Source(sources[0], name="s")],
        [au.Receiver(nodes[0], name="r")],
        mode="advanced",
        transition_hz=350,
        ir_length=0.25,
        ambisonic_order=2,
        engine={
            "fs": 16000,
            "n_rays": 12000,
            "ism_order": 2,
            "wave_ambi_order": 2,
            "tail_seed": "fixed",
            "engine": "gpu",
        },
    )
    field = sim.bake_field(sources, nodes, ambisonic_order=2)
    if (
        not np.isfinite(field.responses).all()
        or not (np.abs(field.responses).max(axis=(-1, -2)) > 0).all()
    ):
        raise ValueError("Invalid or silent paths")
    directory.mkdir(parents=True, exist_ok=True)
    scene.save(directory / "apartment.usdc")
    (directory / "field.scene.json").write_text(json.dumps(m, indent=2) + "\n")
    field.save(directory / "field.npz")
    print("saved", directory, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("seeds", type=int, nargs="+")
    args = p.parse_args()
    for seed in args.seeds:
        bake(args.root / str(seed), seed)
