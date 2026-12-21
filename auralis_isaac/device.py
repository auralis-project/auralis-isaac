"""Measure reciprocal microphone responses using Auralis."""

import argparse
from pathlib import Path

import numpy as np
from scipy.signal import resample_poly
from scipy.spatial import ConvexHull

from .field import FS

# Coordinates relative to the virtual array centre, in metres.
MICS = np.array([[0.104, 0, 0], [0, 0.104, 0], [-0.104, 0, 0], [0, -0.104, 0]])


def shell(v):
    hull = ConvexHull(v)
    faces = hull.simplices.copy()
    a, b, c = v[faces].transpose(1, 0, 2)
    flip = (np.cross(b - a, c - a) * hull.equations[:, :3]).sum(1) < 0
    faces[flip] = faces[flip, ::-1]
    return v, faces


def g1_shells(path, mount, support_count=96):
    """Reduce the fixed G1 visual meshes to two outward-facing convex shells."""
    from auralis.engine.rendering.ambidecode import virtual_layout
    from pxr import Usd, UsdGeom

    stage = Usd.Stage.Open(str(path))
    cache = UsdGeom.XformCache()
    for link in ("head", "torso"):
        prim = stage.GetPrimAtPath(f"/g1/{link}_link/visuals/mesh_0")
        if not prim:
            raise ValueError("Expected Isaac Lab G1 minimal USD visual meshes")
        vertices = np.asarray(UsdGeom.Mesh(prim).GetPointsAttr().Get())
        matrix = np.asarray(cache.GetLocalToWorldTransform(prim))
        points = (vertices @ matrix[:3, :3] + matrix[3, :3]) * UsdGeom.GetStageMetersPerUnit(
            stage
        ) - mount
        # The visual meshes overlap at the fixed neck. Keep closed disjoint surfaces.
        points = (
            points[points[:, 2] > (0.317 - mount[2])]
            if link == "head"
            else points[points[:, 2] < (0.313 - mount[2])]
        )
        support = (points @ virtual_layout(support_count).T).argmax(0)
        yield shell(points[np.unique(support)])


def bake(path, g1=None, dense=False, workers=1):
    import auralis as au
    from auralis.engine.rendering.ambidecode import virtual_layout

    mount = np.array([0.0, 0.0, 0.409])
    if g1:
        (v, f), (w, g) = g1_shells(g1, mount, 384 if dense else 96)
    else:
        v, f = shell(virtual_layout(48) * [0.083, 0.076, 0.103])
        w, g = shell(virtual_layout(48) * [0.11, 0.185, 0.22] + [0, 0, -0.345])
    if Path(path).suffix.lower() == ".sofa":
        from .assets import bake_rigid

        return bake_rigid(
            path,
            np.vstack((v[f], w[g])),
            MICS,
            mount,
            names=("front", "left", "rear", "right"),
            directions=512,
            holdout=64 if dense else 0,
            geometry="g1_minimal" if g1 else "ellipsoids",
        )
    if Path(path).suffix.lower() != ".npz":
        raise ValueError("Choose .sofa for a rigid device or .npz for a material bake")
    room = au.Room(
        np.vstack([v, w]),
        np.vstack([f, g + len(v)]),
        np.zeros(len(f) + len(g)),
        ["shell"],
        {"shell": au.Material(0.05, scattering=0.05)},
    )
    measure(
        path,
        room,
        MICS,
        mount,
        "g1_minimal" if g1 else "ellipsoids",
        512 if dense else 24,
        64 if dense else 0,
        workers,
        direct=dense,
    )


def measure(
    path,
    room,
    offsets,
    mount,
    geometry,
    count,
    holdout,
    workers,
    direct=True,
    radius=1.0,
    transition=1700,
    reference_z=0.4,
    fs=FS,
):
    import auralis as au
    from auralis.engine.rendering.ambidecode import virtual_layout
    from auralis.engine.rendering.ir_synthesis import sh_sn3d

    directions = virtual_layout(count)
    probes = np.vstack((directions, -virtual_layout(holdout))) if holdout else directions
    receivers = [au.Receiver(radius * p, name=f"r{i}") for i, p in enumerate(probes)]
    # An additional outward-facing path measures the free-field arrival and level.
    sources = [au.Source(p, name=f"mic{i}") for i, p in enumerate(offsets)]
    reference = au.Source([0, 0, reference_z], name="ref")
    receivers.append(au.Receiver([0, 0, reference_z + radius], name="free"))
    pairs = [(s.name, r.name) for s in sources for r in receivers[:-1]] + [("ref", "free")]
    sim = au.Simulation(
        room,
        sources + [reference],
        receivers,
        pairs=pairs,
        open_scene=True,
        mode="advanced",
        transition_hz=transition,
        ir_length=0.035,
        ambisonic_order=1,
        engine={
            "engine": "gpu",
            "fdtd_fcross_max": transition,
            "n_rays": 6000,
            "ism_order": 1,
            "output_layout": "stereo",
            "fdtd_conformal_aniso": False,
        },
    )

    def progress(frac, stage):
        if " done (" in stage and round(frac * len(pairs)) % 32 == 0:
            print(stage, flush=True)

    result = sim.run(progress=progress, pair_workers=workers)

    def signal(s, r):
        pair = result[s, r]
        if not pair.transition_hz:
            raise RuntimeError("Device measurement requires FDTD")
        return resample_poly(pair.omni, fs, pair.fs)

    ref = signal("ref", "free")
    peak = np.abs(ref).argmax()
    # Gate before the first torso/head echo in the reference measurement.
    gate = ref[peak - 12 : peak + 13]
    latency = max(16, int(np.ceil(np.linalg.norm(offsets, axis=1).max() * fs / 344)) + 8)
    taps = latency + round(0.007 * fs)
    if peak < latency:
        raise ValueError("Increase probe radius for this array aperture")
    ir = np.array(
        [
            [signal(s.name, r.name)[peak - latency : peak - latency + taps] for r in receivers[:-1]]
            for s in sources
        ]
    )
    # Regularized deconvolution preserves the propagation differences between microphones.
    n = 2 * taps
    ref_fft = np.fft.rfft(gate, n) * np.exp(2j * np.pi * np.fft.rfftfreq(n) * 12)
    inverse = ref_fft.conj() / (abs(ref_fft) ** 2 + 0.002 * abs(ref_fft).max() ** 2)
    response = np.fft.irfft(np.fft.rfft(ir, n) * inverse)[..., :taps]
    if not np.isfinite(response).all() or not (np.abs(response).max(-1) > 0).all():
        raise ValueError("Invalid device response")
    extra = {}
    if holdout:
        extra = {
            "test_directions": probes[count:],
            "test_response": response[:, count:].astype("f"),
        }
        response = response[:, :count]
    decoder = np.einsum("kd,mdt->mkt", np.linalg.pinv(sh_sn3d(directions, 2)), response)
    np.savez(
        path,
        decoder=decoder.astype("f"),
        response=response.astype("f"),
        directions=directions,
        direct_lookup=direct,
        radius=radius,
        offsets=offsets,
        mount=mount,
        geometry=geometry,
        fs=fs,
        latency=latency,
        transition=result["ref", "free"].transition_hz,
        **extra,
    )
    print(path, decoder.shape, peak, abs(response).max())


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("path", nargs="?", default="runs/g1-bem.sofa")
    p.add_argument("--g1")
    p.add_argument("--workers", type=int, default=1, help="Auralis pair workers")
    p.add_argument(
        "--dense",
        action="store_true",
        help="Include 64 validation probes and use 512 directions for NPZ too",
    )
    args = p.parse_args()
    if args.path == "runs/g1-bem.sofa" and not args.g1:
        args.g1 = "runs/g1/robot.usd"
    bake(**vars(args))
