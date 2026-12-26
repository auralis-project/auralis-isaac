"""Measure the standalone Auralis CUDA stream without Kit."""

import argparse
import itertools
import json

import numpy as np
import torch

from auralis_isaac.spatial import SpatialSensor


def run(args, n):
    sensor = SpatialSensor(args.field, args.device_ir, n, slots=1, device="cuda:0", neighbors=1)
    src = torch.tensor([0.0, 0.0, 1.0], device="cuda").repeat(n, 1, 1)
    src[:, 0, 1] = torch.linspace(-4, 4, n, device="cuda")
    mic = torch.tensor([-2.0, 0.0, 1.31], device="cuda").repeat(n, 1)
    q = torch.tensor([0.0, 0.0, 0.0, 1.0], device="cuda").repeat(n, 1)
    dry = torch.randn(n, 1, 320, device="cuda")
    for _ in range(10):
        sensor.render(mic, q, src, dry)
    events = [torch.cuda.Event(enable_timing=True) for _ in range(101)]
    events[0].record()
    for e in events[1:]:
        block = sensor.render(mic, q, src, dry)
        e.record()
    torch.cuda.synchronize()
    assert block.isfinite().all() and block.abs().amax() > 0
    times = [a.elapsed_time(b) for a, b in itertools.pairwise(events)]
    print(
        json.dumps(
            {
                "device": torch.cuda.get_device_name(),
                "count": n,
                "p50_ms": float(np.median(times)),
                "p95_ms": float(np.percentile(times, 95)),
            }
        ),
        flush=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("field")
    parser.add_argument("device_ir")
    args = parser.parse_args()
    for n in [1, 16, 256, 1024, 4096]:
        run(args, n)
