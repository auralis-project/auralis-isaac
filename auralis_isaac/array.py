"""Streaming Auralis device responses and microphone electronics."""

from collections import deque

import numpy as np


def sphere(rate):
    """Approximate the G1 head by a rigid sphere."""
    import auralis as au
    from auralis.engine.rendering.ambidecode import virtual_layout

    from .device import MICS

    directions = virtual_layout(96)
    angles = np.arccos(np.clip(directions @ (MICS / 0.104).T, -1, 1))
    frequency = np.fft.rfftfreq(128, 1 / rate)
    response = au.rigid_sphere_response(frequency, angles.flatten(), 0.104, 1.0, 0.104, 344.0)
    relative = response * np.exp(2j * np.pi * frequency * (1 / 344.0 - 32 / rate))
    ir = np.fft.irfft(relative).reshape(len(directions), 4, 128)
    return au.DRTF(directions, ir, rate, MICS, ["front", "left", "rear", "right"], 32)


class Array:
    """One moving array with a fixed native block size."""

    def __init__(self, rate, preset, device_ir, device, block, calibration, electronics, seed):
        from .assets import load_device

        if preset != "g1" and device_ir is None:
            raise ValueError("Provide a device response or preset='g1'")
        self.drtf = sphere(rate) if device_ir is None else load_device(device_ir)[0]
        self.channels = len(self.drtf.positions)
        if self.drtf.sample_rate != rate or block < 1:
            raise ValueError("Check device rate and block size")
        self.block, self.device, self.seed = block, device, seed
        self.fir = None
        if calibration:
            with np.load(calibration) as data:
                self.fir = data["fir"]
                if (
                    int(data["fs"]) != rate
                    or self.fir.ndim != 2
                    or len(self.fir) != self.channels
                    or not self.fir.size
                    or not np.isfinite(self.fir).all()
                ):
                    raise ValueError("Invalid calibration")
        self.electronics = electronics
        if electronics and (
            electronics.clock_ppm
            or electronics.sample_rate != rate
            or electronics.directivity != "omni"
        ):
            raise ValueError("Use the device directivity and a synchronous converter")
        self.stream = None
        self.reset()

    def reset(self):
        if self.stream is not None:
            self.stream.reset()
        self.history = deque()
        self.pending = self.available = None
        self.rng = np.random.default_rng(self.seed)
        if self.fir is not None:
            self.state = np.zeros((self.channels, self.fir.shape[1] - 1))

    def render(self, field, src, center, rotation, dry):
        import auralis as au
        import torch
        from scipy.signal import lfilter

        def tensor(x):
            return torch.as_tensor(x, device=self.device, dtype=torch.float32).unsqueeze(0)

        if self.stream is None or self.field is not field:
            self.stream = au.AcousticSensor(
                field,
                self.drtf,
                num_sources=len(src),
                device_id=self.device,
                block_size=self.block,
                cuda_graph=str(self.device).startswith("cuda"),
                hybrid=True,
                ambisonic_order=2,
                neighbors=1,
            )
            self.field = field
            # Warm the replacement filter with previous input to preserve reverb.
            self.history = deque(
                self.history,
                maxlen=1 + (field.responses.shape[2] + self.drtf.ir.shape[2]) // self.block,
            )
            for block in self.history:
                self.stream.step(tensor(src), tensor(center), tensor(rotation), tensor(block))
        n = dry.shape[-1]
        if self.pending is None:
            self.pending = dry[:, :0]
            self.available = np.zeros(
                (self.channels, 0 if n % self.block == 0 else self.block), np.float32
            )
        x = np.hstack((self.pending, dry))
        outputs = [self.available]
        for j in range(0, x.shape[-1] - self.block + 1, self.block):
            out = self.stream.step(
                tensor(src), tensor(center), tensor(rotation), tensor(x[:, j : j + self.block])
            )
            self.history.append(x[:, j : j + self.block].copy())
            outputs.append(out[0].cpu().numpy())
        self.pending = x[:, x.shape[-1] // self.block * self.block :].copy()
        ready = np.hstack(outputs)
        if ready.shape[1] < n:
            ready = np.pad(ready, ((0, 0), (self.block, 0)))
        self.available = ready[:, n:].copy()
        result = ready[:, :n].copy()
        for i, y in enumerate(result):
            if self.fir is not None:
                result[i], self.state[i] = lfilter(self.fir[i], [1.0], y, zi=self.state[i])
            if self.electronics:
                result[i] = self.electronics.record(result[i], seed=self.rng)
        return result
