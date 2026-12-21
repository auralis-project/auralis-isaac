"""Translate Isaac coordinates and historical archives into native Auralis assets."""

import json
from pathlib import Path

import numpy as np


def load_field(path):
    import auralis as au

    with np.load(path) as data:
        if "responses" in data:
            # Native archives carry the original path records and speed of sound.
            field = au.AcousticField.load(path)
            meta = Path(path).with_suffix(".scene.json")
            scene = json.loads(meta.read_text()) if meta.exists() else {}
            return field, scene, None
        field = au.AcousticField(
            data["sources"],
            data["receivers"],
            data["ir"].swapaxes(-1, -2),
            int(data["fs"]),
            344.0,
            np.empty((0, 4)),
            {},
        )
        return field, json.loads(str(data.get("scene", "{}"))), (4, 10)


def device_rate(path):
    if Path(path).suffix.lower() == ".sofa":
        import h5py

        with h5py.File(path) as data:
            return int(data["Data.SamplingRate"][()].item())
    with np.load(path) as data:
        return int(data["fs"])


def load_device(path):
    import auralis as au

    path = Path(path)
    if path.suffix.lower() == ".sofa":
        drtf = au.DRTF.load(path)
        sidecar = path.with_suffix(".mount.json")
        meta = json.loads(sidecar.read_text()) if sidecar.exists() else {}
        if "channels" in meta and list(drtf.names) != meta["channels"]:
            raise ValueError("SOFA channel order differs from the mount manifest")
        mount = np.asarray(meta.get("mount", [0, 0, 0]), float)
        if mount.shape != (3,) or not np.isfinite(mount).all():
            raise ValueError("Invalid microphone mount")
        return drtf, mount, True
    with np.load(path) as data:
        dense = bool(data.get("direct_lookup", False))
        if "response" in data:
            directions = data["directions"]
            ir = data["response"].swapaxes(0, 1)
        else:
            # Decoder-only fixtures represent an order-two field. Sample it on
            # a full-rank sphere so Auralis can reconstruct the same decoder.
            if dense:
                raise ValueError("Dense devices need directional responses")
            from auralis.engine.rendering.ambidecode import virtual_layout
            from auralis.engine.rendering.ir_synthesis import sh_sn3d

            directions = virtual_layout(32)
            ir = np.einsum("dk,mkt->dmt", sh_sn3d(directions, 2), data["decoder"])
        drtf = au.DRTF(
            directions,
            ir,
            int(data["fs"]),
            data["offsets"],
            latency_samples=int(data["latency"]),
            distance=float(data.get("radius", 1)),
        )
        return drtf, data.get("mount", [0.0, 0.0, 0.409]), dense


def bake_rigid(
    path,
    triangles,
    offsets,
    mount,
    *,
    names=None,
    directions=128,
    holdout=0,
    radius=1.0,
    fs=16000,
    engine="gpu",
    geometry=None,
):
    """Solve a closed rigid array and keep the attachment frame outside SOFA."""
    import auralis as au
    from auralis.engine.rendering.ambidecode import virtual_layout

    path = Path(path)
    if path.suffix.lower() != ".sofa":
        raise ValueError("Rigid devices require a .sofa destination")
    model = au.Device(triangles)
    if names is None:
        names = [f"mic{i}" for i in range(len(offsets))]
    for name, p in zip(names, offsets, strict=True):
        model.add_microphone(name, p)
    probes = virtual_layout(directions)
    if holdout:
        probes = np.vstack((probes, -virtual_layout(holdout)))
    latency = int(np.ceil(np.linalg.norm(offsets, axis=1).max() * fs / 344)) + 4
    taps = max(128, 2 * latency + 16)
    result = model.compute_drtf(
        probes, fs, engine=engine, solver="bem", taps=taps, speed_of_sound=344.0, distance=radius
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    if holdout:
        np.savez(
            path.with_suffix(".probes.npz"),
            test_directions=result.directions[directions:],
            test_response=result.ir[directions:].transpose(1, 0, 2),
        )
        result = au.DRTF(
            result.directions[:directions],
            result.ir[:directions],
            fs,
            result.positions,
            result.names,
            result.latency_samples,
            radius,
        )
    result.save(path)
    metadata = {
        "mount": np.asarray(mount).tolist(),
        "channels": list(result.names),
        "solver": "bem",
        "geometry": geometry,
        "auralis": au.__version__,
        "speed": 344.0,
        "holdout": holdout,
    }
    path.with_suffix(".mount.json").write_text(json.dumps(metadata, indent=2) + "\n")
    return path
