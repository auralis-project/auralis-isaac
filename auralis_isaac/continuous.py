"""Stateful G1 listening at the control rate, including moving knee motors."""

import torch
from torch.nn import functional as F

from .g1 import G1Audio


class Continuous:
    def __init__(self, base, args, sources, gains, generator, signals=None):
        self.audio = G1Audio(
            base,
            args.scene / "field.npz",
            args.device_ir,
            slots=2,
            neighbors=2,
            motor_gain=args.motor_gain,
        )
        self.sources = sources
        self.gains = gains[..., None]
        self.gen = generator
        self.signals = signals
        n = base.num_envs
        if self.audio.sensor.block != 320:
            raise ValueError("Expected a 20 ms G1 control step")
        self.tail = gains.new_zeros(n, 10)
        self.window = gains.new_zeros(n, 4, 1920)
        self.clock = torch.zeros(n, device=gains.device, dtype=torch.long)
        self.energy = gains.new_zeros(2)
        self.frames = 0

    def reset(self, ids):
        self.audio.reset(ids)
        self.clock[ids] = 0
        self.window[ids] = 0
        self.tail[ids] = 0

    def step(self):
        if self.signals is None:
            dry = torch.randn(
                len(self.sources), 2, 320, device=self.sources.device, generator=self.gen
            )
            raw = torch.cat([self.tail, dry[:, 1]], 1)
            self.tail = raw[:, -10:].clone()
            dry[:, 1] = F.avg_pool1d(raw[:, None], 11, 1).squeeze(1) * 11**0.5
        else:
            dry = self.signals[self.clock]
        block = self.audio.observe(self.sources, dry * self.gains)
        self.window = torch.cat([self.window[..., 320:], block], -1)
        self.clock = (self.clock + 1) % 6
        self.energy += torch.stack([block.square().mean(), self.audio.motor_audio.square().mean()])
        self.frames += 1
        return block

    def metrics(self):
        rms = (self.energy / self.frames).sqrt()
        if not rms.isfinite().all():
            raise ValueError("Non-finite audio")
        return {"audio_blocks": self.frames, "mic_rms": float(rms[0]), "motor_rms": float(rms[1])}
