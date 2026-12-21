"""Prepare acoustic probes and collision proxies from static apartment USDs."""

import argparse
import json
from pathlib import Path

import numpy as np

from .scenes import Scene
from .usd import load_usd


def raster(scene, resolution=0.10):
    """Project torso-height geometry, clipped to the floor, onto a planar range grid."""
    import shapely as sh

    triangles = np.concatenate([p.mesh().triangles for p in scene.parts])
    z = triangles[:, :, 2]
    floor = (np.abs(z).max(1) < 0.06) & (np.ptp(z, axis=1) < 0.015)
    if not floor.any():
        raise ValueError("No floor at z=0")
    footprint = sh.union_all(sh.polygons(triangles[floor, :, :2]))
    lo = np.floor(np.array(footprint.bounds[:2]) - 1)
    hi = np.ceil(np.array(footprint.bounds[2:]) + 1)
    if not np.isfinite(hi - lo).all() or (hi - lo).max() > 100:
        raise ValueError("Invalid floor extent")
    x, y = np.meshgrid(*(np.arange(a, b, resolution) for a, b in zip(lo, hi, strict=True)))
    free = sh.contains_xy(footprint, x, y)
    # Vertical wall triangles project to line segments. Buffer before union.
    walls = triangles[(z.max(1) > 0.09) & (z.min(1) < 1.65), :, :2]
    for chunk in np.array_split(walls, max(1, len(walls) // 1000)):
        barrier = sh.union_all(sh.buffer(sh.polygons(chunk), resolution * 0.55, quad_segs=1))
        free &= ~sh.intersects_xy(barrier, x, y)
    return free, lo, resolution


def sample(free, lo, res):
    from scipy.ndimage import distance_transform_edt, label

    clearance = distance_transform_edt(free) * res
    parts, n = label(clearance > 0.32)
    if not n:
        raise ValueError("No connected walking region")
    component = np.argmax(np.bincount(parts.ravel())[1:]) + 1
    cells = np.argwhere(parts == component)
    points = lo + cells[:, ::-1] * res
    safe = points[clearance[tuple(cells.T)] > 0.64]
    if len(safe) < 4:
        raise ValueError("No safe G1 start")
    selected = [safe[np.linalg.norm(safe - safe.mean(0), axis=1).argmin()]]
    for _ in range(3):
        dist = np.linalg.norm(safe[:, None] - np.array(selected), axis=2).min(1)
        if dist.max() < 1.5:
            raise ValueError("Need three separated sources")
        selected.append(safe[dist.argmax()])
    start, *emitters = selected
    probes = [start]
    for _ in range(79):
        dist = np.linalg.norm(points[:, None] - np.array(probes), axis=2).min(1)
        if dist.max() < 0.55:
            break
        probes.append(points[dist.argmax()])
    return [*start, 0], np.c_[emitters, np.full(3, 1.5)], np.c_[probes, np.full(len(probes), 1.25)]


def collision_scene(free, lo, res, meta):
    from scipy.ndimage import binary_dilation

    solid = binary_dilation(free) & ~free
    scene = Scene(metadata=meta)
    # Merge runs of occupied cells into axis-aligned Newton colliders.
    for y, x in np.argwhere(solid):
        if not solid[y, x]:
            continue
        w = h = 1
        while x + w < solid.shape[1] and solid[y, x + w]:
            w += 1
        while y + h < len(solid) and solid[y + h, x : x + w].all():
            h += 1
        solid[y : y + h, x : x + w] = False
        corner = lo + (np.array([x, y]) - 0.5) * res
        scene.box("proxy", "plaster", [*corner, 0], [*(corner + np.array([w, h]) * res), 2.0])
    return scene


def prepare(path, out):
    import auralis as au

    scene = load_usd(path, limit=0)
    free, lo, res = raster(scene)
    robot, sources, nodes = sample(free, lo, res)
    replica = scene.metadata["kind"] == "replica"
    meta = dict(
        scene.metadata,
        robot=robot,
        emitters=sources.tolist(),
        nodes=nodes.tolist(),
        original=path.name,
        solver="geometric" if replica else "hybrid",
    )
    proxies = collision_scene(free, lo, res, meta)
    print(path, robot, sources, len(nodes), len(proxies.parts), flush=True)
    sim = au.Simulation(
        scene.room(),
        [au.Source(sources[0], name="s")],
        [au.Receiver(nodes[0], name="r")],
        mode="advanced",
        transition_hz=250,
        ir_length=0.25,
        ambisonic_order=2,
        open_scene=replica,
        engine={
            "fs": 16000,
            "n_rays": 12000,
            "ism_order": 2,
            "wave_ambi_order": 0 if replica else 2,
            "fdtd": not replica,
            "tail_seed": "fixed",
            "engine": "gpu",
        },
    )
    field = sim.bake_field(sources, nodes, ambisonic_order=2)
    if not np.isfinite(field.responses).all() or not field.responses.any():
        raise ValueError("Invalid transfer field")
    out.mkdir(parents=True, exist_ok=False)
    proxies.save(out / "apartment.usdc")
    (out / "field.scene.json").write_text(json.dumps(meta, indent=2) + "\n")
    field.save(out / "field.npz")
    np.savez(out / "scan.npz", free=free, lo=lo, res=res)
    print("saved", out, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("scene", type=Path)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    prepare(args.scene, args.out)
