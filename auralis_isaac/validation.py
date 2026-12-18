"""Reproducible rigid sphere, HUTUBS and GPU validation."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from .spatial import DirectionalIR, SpatialSensor

FREQ = np.arange(250, 7750, 125)
BANDS = ((250, 1250), (1250, 2500), (2500, 5000), (5000, 7750))


def sphere_transfer(directions, offsets, frequencies, radius=0.0875, distance=1.0, terms=48):
    """Finite-distance Neumann sphere, e^(i wt), normalized to the free-field centre."""
    from scipy.special import eval_legendre
    from scipy.special import spherical_jn as j
    from scipy.special import spherical_yn as y

    r = np.linalg.norm(offsets, axis=1)
    if np.any(r < radius) or distance <= max(r) or min(frequencies) <= 0:
        raise ValueError("Expected exterior receivers and a more distant source")
    cosine = directions @ (offsets / r[:, None]).T
    k = 2 * np.pi * np.asarray(frequencies) / 344
    n = np.arange(terms)[:, None]

    def outgoing(x):
        return j(n, x) - 1j * y(n, x)

    derivative = j(n, k * radius, True)
    scatter = derivative / (derivative - 1j * y(n, k * radius, True))
    source = -1j * k * distance * np.exp(1j * k * distance) * (2 * n + 1) * outgoing(k * distance)
    result = []
    for i, ri in enumerate(r):
        radial = j(n, k * ri) - scatter * outgoing(k * ri)
        result.append(eval_legendre(n, cosine[:, i]).T @ (source * radial))
    return np.stack(result, axis=1)


def spectrum(ir, fs):
    time = np.arange(ir.shape[-1]) / fs
    return ir @ np.exp(-2j * np.pi * time[:, None] * FREQ)


def db(x):
    return 20 * np.log10(abs(x).clip(1e-8))


def cues(value):
    ratio = value[:, 0] * value[:, 1].conj()
    low = FREQ < 1250
    phase = np.unwrap(np.angle(ratio[:, low]), axis=1)
    slope = np.polyfit(FREQ[low], phase.T, 1)[0]
    return -1e6 * slope / (2 * np.pi), db(value[:, 0]) - db(value[:, 1])


def compare(pred, target):
    if pred.shape != target.shape or not np.isfinite([pred, target]).all():
        raise ValueError("Invalid spectra")
    itd, ild = cues(pred)
    dt, dl = cues(target)

    def directional(x):
        return db(x) - db(x).mean(0)

    err = abs(directional(pred) - directional(target))
    result = {
        "count": len(pred),
        "itd_mae_us": float(abs(itd - dt).mean()),
        "ild_mae_db": float(abs(ild - dl).mean()),
        "directional_mae_db": float(err.mean()),
    }
    for lo, hi in BANDS:
        mask = (FREQ >= lo) & (FREQ < hi)
        result[f"directional_{lo}_{hi}_db"] = float(err[..., mask].mean())
        result[f"ild_{lo}_{hi}_db"] = float(abs(ild - dl)[..., mask].mean())
    return result


def lookup(data, query, indices):
    dirs = torch.tensor(data["directions"][indices], dtype=torch.float64)
    filters = torch.tensor(data["response"][:, indices], dtype=torch.float64)
    return DirectionalIR(dirs, filters)(torch.tensor(query, dtype=torch.float64)).numpy()


def sphere_report(path):
    with np.load(path) as data:
        query = data["test_directions"]
        reference = sphere_transfer(query, data["offsets"], FREQ, distance=float(data["radius"]))
        test = spectrum(data["test_response"].transpose(1, 0, 2), int(data["fs"]))
        results = {
            "transition_hz": float(data["transition"]),
            "solver_vs_theory": compare(test, reference),
            "magnitude_mae_db": float(abs(db(test) - db(reference)).mean()),
        }
        # Nested farthest-point sampling, independent of validation directions.
        dirs = data["directions"]
        chosen = [0]
        nearest = np.full(len(dirs), np.inf)
        for _ in range(len(dirs) - 1):
            nearest = np.minimum(nearest, 1 - dirs @ dirs[chosen[-1]])
            chosen.append(int(nearest.argmax()))
        for count in (16, 32, 64, 128):
            if count > len(dirs):
                continue
            prediction = spectrum(lookup(data, query, chosen[:count]), int(data["fs"]))
            results[str(count)] = {
                "vs_solver": compare(prediction, test),
                "vs_theory": compare(prediction, reference),
            }
        return results


def hutubs_report(path, sofa):
    import h5py

    with h5py.File(sofa) as f, np.load(path) as data:
        if np.any(f["Data.Delay"][:] != 0):
            raise ValueError("This benchmark requires zero SOFA delays")
        az, el, dist = f["SourcePosition"][:].T
        np.testing.assert_allclose(dist, data["radius"], rtol=1e-4)
        az, el = np.deg2rad(az), np.deg2rad(el)
        query = np.stack((np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)), axis=1)
        ir = f["Data.IR"][:]
        rate = float(f["Data.SamplingRate"][0])
        measured = spectrum(ir, rate)
        # Isolate interpolation from the head geometry and solver errors.
        hold = np.arange(len(query)) % 5 == 0
        interp = DirectionalIR(
            torch.tensor(query[~hold]), torch.tensor(ir[~hold].transpose(1, 0, 2))
        )
        reconstructed = spectrum(interp(torch.tensor(query[hold])).numpy(), rate)
        prediction = spectrum(lookup(data, query, slice(None)), float(data["fs"]))
        direct = np.linalg.norm(query[:, None] * dist[:, None, None] - data["offsets"], axis=2)
        free = np.exp(-2j * np.pi * direct[..., None] * FREQ / 344) / direct[..., None]
        return {
            "head": compare(prediction, measured),
            "free_field_same_array": compare(free, measured),
            "measured_interpolation": compare(reconstructed, measured[hold]),
        }


def benchmark(field, device_ir, batch=256, steps=50):
    torch.cuda.reset_peak_memory_stats()
    sensor = SpatialSensor(field, device_ir, batch, slots=1, device="cuda")
    src = torch.tensor([1.5, 3.0, 1.4], device="cuda").expand(batch, 1, 3)
    pos = torch.tensor([3.5, 3.0, 1.2], device="cuda").expand(batch, 3)
    q = torch.nn.functional.normalize(torch.randn(batch, 4, device="cuda"), dim=-1)
    samples = torch.randn(batch, 1, sensor.block, device="cuda")
    for _ in range(10):
        sensor.render(pos, q, src, samples)
    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(steps):
        audio = sensor.render(pos, q, src, samples)
    end.record()
    end.synchronize()
    if sensor.outside.any() or not audio.isfinite().all() or audio.abs().max() == 0:
        raise RuntimeError("Invalid benchmark output")
    ms = start.elapsed_time(end) / steps
    return {
        "gpu": torch.cuda.get_device_name(),
        "channels": sensor.channels,
        "batch": batch,
        "steps": steps,
        "ms_per_block": ms,
        "streams_realtime": batch * sensor.block * 1000 / (sensor.fs * ms),
        "peak_mib": torch.cuda.max_memory_allocated() / 2**20,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--sphere", nargs="+", type=Path, required=True)
    p.add_argument("--head", required=True)
    p.add_argument("--sofa", default="runs/validation/pp1_HRIRs_measured.sofa")
    p.add_argument("--field", default="runs/hoa/field.npz")
    p.add_argument("--out", type=Path, default=Path("runs/validation/results.json"))
    args = p.parse_args()
    report = {
        "sphere": [sphere_report(path) for path in args.sphere],
        "hutubs_pp1": hutubs_report(args.head, args.sofa),
        "gpu": [benchmark(args.field, args.sphere[0], batch) for batch in (1, 256, 1024)],
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(args.out)
