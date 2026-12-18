"""Batched microphone rendering for planar robots."""

import math

import numpy as np
import torch


class Microphones:
    """One shared static field. Each row owns an independent dry signal history."""

    def __init__(self, path, count, device="cpu", block=1600):
        with np.load(path, allow_pickle=False) as data:
            self.fs = int(data["fs"])
            self.points = torch.tensor(data["points"], device=device, dtype=torch.float32)
            self.source = torch.tensor(data["source"], device=device, dtype=torch.float32)
            ir = torch.tensor(data["ir"], device=device, dtype=torch.float32)
        if ir.shape[:2] != (len(self.points), 4) or block < 1 or count < 1:
            raise ValueError("Expected four channels per point and positive block and count")
        self.block = block
        self.n = block + ir.size(-1) - 1
        self.filters = torch.fft.rfft(ir, n=self.n)
        self.history = ir.new_zeros(count, ir.size(-1) - 1)
        self.channels = torch.arange(4, device=device)

    def reset(self, ids=None):
        if ids is None:
            self.history.zero_()
        else:
            self.history[ids] = 0

    def locate(self, xy, yaw):
        """Map local metres and counterclockwise radians to the closest measured pose."""
        if xy.shape != (len(self.history), 2) or yaw.shape != (len(xy),):
            raise ValueError("Expected xy [N,2] and yaw [N]")
        cells = ((xy[:, None] - self.points[None, :, :2]) ** 2).sum(-1).argmin(-1)
        turns = torch.round(yaw * (2 / math.pi)).long() % 4
        return cells, turns

    def render(self, xy, yaw, dry):
        """Return [N,4,block] in front, left, back, right order. No channel normalization."""
        if dry.shape != (len(self.history), self.block):
            raise ValueError("Expected one mono audio block per environment")
        cells, turns = self.locate(xy, yaw)
        h = self.filters[cells[:, None], (turns[:, None] + self.channels) % 4]
        window = torch.cat((self.history, dry.float()), dim=-1)
        self.history.copy_(window[:, self.block :].detach())
        spectrum = torch.fft.rfft(window)[:, None] * h
        return torch.fft.irfft(spectrum, n=self.n)[..., -self.block :].contiguous()

    def from_lab(self, scene, dry, robot="robot", body=None, origin_xy=(0.0, 0.0)):
        """Read Isaac Lab 2.x poses (wxyz). Supply the link at the array centre."""
        data = scene[robot].data
        if body is None:
            pos, q = data.root_pos_w, data.root_quat_w
        else:
            pos, q = data.body_pos_w[:, body], data.body_quat_w[:, body]
        xy = (pos - scene.env_origins)[:, :2] - pos.new_tensor(origin_xy)
        w, x, y, z = q.unbind(-1)
        yaw = torch.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
        return self.render(xy, yaw, dry)
