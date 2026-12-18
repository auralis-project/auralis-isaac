"""Bake a horizontal microphone grid with Auralis."""

import argparse
from pathlib import Path

import numpy as np
from scipy.signal import resample_poly

OFFSETS = np.array([[0.09, 0, 0], [0, 0.09, 0], [-0.09, 0, 0], [0, -0.09, 0]])
MATERIALS = {"floor": "parquet", "walls": "plaster", "ceiling": "acoustic_tile"}


def bake(path, workers=1, mode="survey", source=(3.5, 3.5, 1.2), size=6):
    import auralis as au

    dims = (size + 1, size + 1, 3)
    points = np.array([(x, y, 1.2) for x in range(1, size + 1) for y in range(1, size + 1)])
    if not np.all((np.asarray(source) > 0) & (np.asarray(source) < dims)):
        raise ValueError("Source outside room")
    if np.min(np.linalg.norm(points - source, axis=1)) < 0.3:
        raise ValueError("Keep the source at least 30 cm from grid centres")
    receivers = [
        au.Receiver(p + d, name=f"r{i}_{j}")
        for i, p in enumerate(points)
        for j, d in enumerate(OFFSETS)
    ]
    sim = au.Simulation(
        au.Room.shoebox(dims, materials=MATERIALS),
        [au.Source(source, name="target")],
        receivers,
        mode=mode,
        engine={"n_rays": 2000, "ism_order": 1} if mode == "survey" else {},
    )
    results = sim.run(progress=False, pair_workers=workers)
    responses = []
    for mic in receivers:
        pair = results["target", mic.name]
        signal = resample_poly(pair.omni, 16000, pair.fs)
        responses.append(np.pad(signal[:4096], (0, max(0, 4096 - len(signal)))))
    ir = np.asarray(responses, dtype=np.float32).reshape(len(points), 4, -1)
    if not np.isfinite(ir).all() or (np.abs(ir).max(-1) == 0).any():
        raise ValueError("Invalid Auralis response")
    np.savez(
        path,
        ir=ir,
        points=points,
        source=source,
        dims=dims,
        offsets=OFFSETS,
        fs=16000,
        mode=mode,
        version=au.__version__,
        **MATERIALS,
    )
    print(path, ir.shape)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--mode", choices=["survey", "default"], default="survey")
    parser.add_argument("--source", type=float, nargs=3, default=(3.5, 3.5, 1.2))
    parser.add_argument("--size", type=int, default=6)
    bake(**vars(parser.parse_args()))
