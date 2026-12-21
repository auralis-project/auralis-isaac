"""Bake second-order ACN/SN3D fields on regular source and receiver grids."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.signal import resample_poly

from .bake import MATERIALS

FS = 16000
SOURCES = ([1.0, 2.0], [2.0, 4.0], [1.0, 1.8])
RECEIVERS = ([2.6, 3.5, 4.4], [2.0, 3.0, 4.0], [0.95, 1.45])


def grid(axes):
    return np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1).reshape(-1, 3)


def fingerprint(scene):
    if scene is None:
        return "shoebox"
    key = hashlib.sha256(json.dumps(scene.metadata, sort_keys=True).encode())
    for p in scene.parts:
        key.update(p.material.encode())
        key.update(p.vertices.round(6).tobytes())
        if p.faces is not None:
            key.update(p.faces.tobytes())
    return key.hexdigest()


def bake(
    directory, rank=0, workers=1, sources=SOURCES, receivers=RECEIVERS, scene=None, native=False
):
    import auralis as au

    directory.mkdir(parents=True, exist_ok=True)
    if not 0 <= rank < workers:
        raise ValueError("Invalid worker index")
    if scene is not None:
        room = scene.room()
        sources, receivers = scene.metadata["sources"], scene.metadata["receivers"]
    else:
        room = au.Room.shoebox((6, 6, 3), materials=MATERIALS)
    mics = [au.Receiver(p, name=f"m{j}") for j, p in enumerate(grid(receivers))]
    if native and workers != 1:
        raise ValueError("A native field is built in a single invocation")
    for i, xyz in enumerate(grid(sources)):
        if i % workers != rank:
            continue
        sim = au.Simulation(
            room,
            [au.Source(xyz, name="s")],
            mics,
            mode="advanced",
            transition_hz=350,
            ir_length=0.4,
            ambisonic_order=2,
            engine={
                **({"fs": FS} if native else {}),
                "n_rays": 12000,
                "ism_order": 2,
                "wave_ambi_order": 2,
                "tail_seed": "fixed",
                "engine": "gpu",
            },
        )
        if native:
            field = sim.bake_field(grid(sources), grid(receivers), ambisonic_order=2)
            if field.sample_rate != FS or not np.isfinite(field.responses).all():
                raise ValueError("Invalid Auralis field")
            field.save(directory / "field.npz")
            metadata = dict(scene.metadata) if scene else {}
            metadata["geometry"] = fingerprint(scene)
            (directory / "field.scene.json").write_text(json.dumps(metadata, indent=2) + "\n")
            return
        result = sim.run(progress=False)
        channels = []
        for mic in mics:
            pair = result["s", mic.name]
            if not pair.transition_hz or pair.ambisonic is None or pair.solver_omni is None:
                raise RuntimeError("Missing hybrid Auralis output")
            ir = resample_poly(pair.ambisonic, FS, pair.fs, axis=0)[:6144]
            if ir.shape != (6144, 9) or not np.isfinite(ir).all() or not ir.any():
                raise RuntimeError("Invalid spatial IR")
            channels.append(ir.T.astype("f"))
        print(i, xyz, pair.engine_used, pair.transition_hz, flush=True)
        np.savez(
            directory / f"source{i}.npz",
            ir=channels,
            source=xyz,
            receivers=grid(receivers),
            version=au.__version__,
            transition=pair.transition_hz,
            engine=pair.engine_used,
            geometry=fingerprint(scene),
        )


def merge(directory, sources=SOURCES, receivers=RECEIVERS, scene=None):
    if scene is not None:
        sources, receivers = scene.metadata["sources"], scene.metadata["receivers"]
    identity = fingerprint(scene)
    fields = []
    metadata = set()
    for i, xyz in enumerate(grid(sources)):
        with np.load(directory / f"source{i}.npz") as part:
            if str(part.get("geometry", "shoebox")) != identity:
                raise ValueError("Incompatible acoustic scenes")
            np.testing.assert_array_equal(xyz, part["source"])
            np.testing.assert_array_equal(grid(receivers), part["receivers"])
            metadata.add((str(part["version"]), float(part["transition"]), str(part["engine"])))
            fields.append(part["ir"])
    if len(metadata) != 1:
        raise ValueError("Inconsistent Auralis versions or solvers")
    version, transition, engine = metadata.pop()
    np.savez(
        directory / "field.npz",
        ir=fields,
        fs=FS,
        version=version,
        transition=transition,
        engine=engine,
        dims=scene.metadata["size"] if scene else [6, 6, 3],
        geometry=identity,
        scene=json.dumps(scene.metadata if scene else {}),
        sources=grid(sources),
        receivers=grid(receivers),
        **({} if scene else MATERIALS),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory", type=Path)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--merge", action="store_true")
    mode.add_argument(
        "--native", action="store_true", help="Save an Auralis field with path records in one pass"
    )
    p.add_argument("--rank", type=int, default=0)
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--scene", type=Path)
    args = p.parse_args()
    scene = None
    if args.scene:
        from .usd import load_usd

        scene = load_usd(args.scene, limit=0)
        if not {"sources", "receivers", "size"} <= scene.metadata.keys():
            p.error("Supply a USD with Cartesian source and receiver grids")
    if args.merge:
        merge(args.directory, scene=scene)
    else:
        bake(args.directory, args.rank, args.workers, scene=scene, native=args.native)
