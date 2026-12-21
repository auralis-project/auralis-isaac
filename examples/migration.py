"""Evaluate native Auralis APIs against frozen Isaac assets without modifying them."""

import argparse
import json
from pathlib import Path

import auralis as au
import numpy as np
import torch

from auralis_isaac.learn import features
from auralis_isaac.orient import policy
from auralis_isaac.spatial import SpatialSensor
from auralis_isaac.validation import FREQ, compare, hutubs_report, spectrum, sphere_transfer
from examples.sphere import sphere


def solve(mesh, archive, directions, solver):
    device = au.Device(mesh)
    for name, pos in zip(("left", "right"), archive["offsets"], strict=True):
        device.add_microphone(name, pos)
    return device.compute_drtf(
        directions=directions,
        sample_rate=int(archive["fs"]),
        taps=128,
        distance=float(archive["radius"]),
        speed_of_sound=344,
        solver=solver,
        engine="native" if solver == "sphere" else "gpu",
    )


def devices(args):
    import trimesh

    results = {}
    with np.load(args.sphere) as data:
        mesh = sphere().parts[0][2].triangles
        query = data["test_directions"]
        reference = sphere_transfer(query, data["offsets"], FREQ, distance=float(data["radius"]))
        for solver in ("sphere", "bem"):
            result = solve(mesh, data, query, solver)
            results[solver] = compare(spectrum(result.ir, result.sample_rate), reference)
    with np.load(args.head) as data:
        mesh = trimesh.load_mesh("runs/validation/head.ply")
        result = solve(mesh.triangles, data, data["directions"], "bem")
        head = args.out / "head.npz"
        np.savez(
            head,
            directions=result.directions,
            response=result.ir.transpose(1, 0, 2),
            fs=result.sample_rate,
            radius=result.distance,
            offsets=result.positions,
        )
    results["hutubs"] = hutubs_report(head, "runs/validation/pp1_HRIRs_measured.sofa")["head"]
    return results


def inputs(args):
    from auralis_isaac.assets import load_device, load_field

    return load_field(args.field)[0], load_device(args.device)[0]


def stream(args):
    field, drtf = inputs(args)
    sofa = args.out / "array.sofa"
    drtf.save(sofa)
    loaded = au.DRTF.load(sofa)
    for key in ("ir", "positions", "directions", "latency_samples", "distance", "sample_rate"):
        np.testing.assert_allclose(getattr(loaded, key), getattr(drtf, key), atol=1e-7)
    assert loaded.names == drtf.names
    count = 512
    net = policy().cuda().eval()
    net.load_state_dict(torch.load(args.policy, map_location="cuda", weights_only=True))
    torch.manual_seed(42)
    xyz = torch.rand(count, 4, device="cuda")
    src = xyz[:, :3] * xyz.new_tensor([0.25, 2, 0.6]) + xyz.new_tensor([1, 2, 1.1])
    pos = xyz.new_tensor([3.5, 3, 1.25]).expand(count, 3)
    angle = torch.pi + (xyz[:, 3] - 0.5) * 1.1
    zero = torch.zeros_like(angle)
    q = torch.stack((zero, zero, (angle / 2).sin(), (angle / 2).cos()), 1)
    dry = torch.randn(5, count, 320, device="cuda")
    hybrid = SpatialSensor(args.field, args.device, count, slots=1, device="cuda")
    results = {"sofa_roundtrip": True}
    for mode in ("hybrid", "nearest", "first_order"):
        if mode == "hybrid":

            def step(x):
                return hybrid.render(pos, q, src[:, None], x[:, None])

            reset = hybrid.reset
        else:
            sensor = au.AcousticSensor(
                field,
                loaded,
                batch_size=count,
                block_size=320,
                device_id="cuda",
                cuda_graph=True,
                directional=mode == "first_order",
            )

            def step(x, sensor=sensor):
                return sensor.step(src, pos, q, x)

            reset = sensor.reset
        audio = torch.cat([step(x) for x in dry], dim=-1)
        if not audio.isfinite().all() or audio.shape != (count, 4, 1600):
            raise ValueError("Invalid audio")
        action = net(features(audio)[:, :-1])[:, :3].argmax(1)
        if mode == "hybrid":
            reference = action
        mask = torch.arange(count, device="cuda") % 2 == 0
        reset(mask)
        silence = step(torch.zeros_like(dry[0]))
        if silence[mask].abs().max() > 1e-6 or silence[~mask].abs().max() == 0:
            raise ValueError("Partial reset failed")
        for _ in range(10):
            step(dry[0])
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        start.record()
        for _ in range(100):
            step(dry[0])
        end.record()
        end.synchronize()
        results[mode] = {
            "matches": int((action == reference).sum()),
            "total": count,
            "ms_per_block": start.elapsed_time(end) / 100,
        }
    return results


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--sphere", required=True)
    p.add_argument("--head", required=True)
    p.add_argument("--field", default="runs/hoa/field.npz")
    p.add_argument("--device", default="runs/g1-dense.npz")
    p.add_argument("--policy", default="runs/orient-dense42/policy.pt")
    p.add_argument("--out", type=Path, default=Path("runs/migration"))
    args = p.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    with torch.no_grad():
        for fn in (devices, stream):
            data = fn(args)
            print(data, flush=True)
            (args.out / (fn.__name__ + ".json")).write_text(json.dumps(data, indent=2) + "\n")
