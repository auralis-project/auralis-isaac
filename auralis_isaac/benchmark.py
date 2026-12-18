"""Measure steady state microphone rendering on one shared field."""

import argparse
import time

import torch

from .sensor import Microphones


def benchmark(field, device, batch, steps):
    sensor = Microphones(field, batch, device)
    indices = torch.arange(batch, device=device) % len(sensor.points)
    xy = sensor.points[indices, :2]
    yaw = torch.rand(batch, device=device) * 6.28
    dry = torch.randn(batch, sensor.block, device=device)
    for _ in range(5):
        sensor.render(xy, yaw, dry)
    if xy.is_cuda:
        torch.cuda.synchronize(xy.device)
    start = time.perf_counter()
    for _ in range(steps):
        audio = sensor.render(xy, yaw, dry)
    if xy.is_cuda:
        torch.cuda.synchronize(xy.device)
    elapsed = time.perf_counter() - start
    assert torch.isfinite(audio).all()
    print(f"{batch} arrays, {sensor.block} samples per channel, {steps} steps")
    print(f"{elapsed * 1000 / steps:.2f} ms per batch, {batch * steps / elapsed:.0f} arrays/s")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("field")
    p.add_argument("--device", default="cuda")
    p.add_argument("--batch", type=int, default=2048)
    p.add_argument("--steps", type=int, default=50)
    benchmark(**vars(p.parse_args()))
