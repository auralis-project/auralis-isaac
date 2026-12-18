"""Moving source and receiver convolution with second-order Auralis room and device fields."""

import json
import math

import numpy as np
import torch
from torch.nn import functional as F


def harmonics(d):
    """ACN/SN3D basis, matching Auralis world directions."""
    x, y, z = d.unbind(-1)
    k = math.sqrt(3.0)
    return torch.stack(
        (
            torch.ones_like(x),
            y,
            z,
            x,
            k * x * y,
            k * y * z,
            (3 * z * z - 1) * 0.5,
            k * x * z,
            k * 0.5 * (x * x - y * y),
        ),
        -1,
    )


def rotation(q):
    """Active local-to-world rotation from Isaac Lab 3 xyzw quaternions."""
    x, y, z, w = F.normalize(q, dim=-1).unbind(-1)
    return torch.stack(
        (
            1 - 2 * (y * y + z * z),
            2 * (x * y - z * w),
            2 * (x * z + y * w),
            2 * (x * y + z * w),
            1 - 2 * (x * x + z * z),
            2 * (y * z - x * w),
            2 * (x * z - y * w),
            2 * (y * z + x * w),
            1 - 2 * (x * x + y * y),
        ),
        -1,
    ).reshape(*q.shape[:-1], 3, 3)


class Grid:
    """Six-dimensional simplex interpolation on a Cartesian source/receiver product."""

    def __init__(self, sources, receivers, device):
        axes = []
        for points in (sources, receivers):
            xyz = [np.unique(axis) for axis in points.T]
            expected = np.stack(np.meshgrid(*xyz, indexing="ij"), -1).reshape(-1, 3)
            if not np.array_equal(points, expected):
                raise ValueError("Expected Cartesian grid in xyz order")
            for axis in xyz:
                if len(axis) < 2 or not np.allclose(np.diff(axis), axis[1] - axis[0]):
                    raise ValueError("Each grid axis needs at least two regularly spaced points")
            axes.extend(xyz)
        self.lo = torch.tensor([a[0] for a in axes], device=device, dtype=torch.float32)
        self.step = torch.tensor([a[1] - a[0] for a in axes], device=device, dtype=torch.float32)
        sizes = torch.tensor(list(map(len, axes)), device=device)
        self.last = sizes - 1
        self.stride = torch.tensor(
            [math.prod(map(len, axes[i + 1 :])) for i in range(6)], device=device
        )

    def locate(self, points):
        scaled = (points - self.lo) / self.step
        outside = ((scaled < -1e-5) | (scaled > self.last + 1e-5)).any(-1)
        p = scaled.clamp_min(0).minimum(self.last)
        base = p.long().minimum(self.last - 1)
        frac, order = (p - base).sort(descending=True)
        origin = (base * self.stride).sum(-1, keepdim=True)
        ids = origin + F.pad(self.stride[order].cumsum(-1), (1, 0))
        weights = F.pad(frac, (1, 0), value=1.0) - F.pad(frac, (0, 1))
        return ids, weights, outside, self.lo + p * self.step


class DirectionalIR:
    """Interpolate short device responses in head coordinates on the unit sphere."""

    def __init__(self, directions, responses):
        if (
            responses.ndim != 3
            or responses.shape[1] != len(directions)
            or responses.shape[0] < 1
            or len(directions) < 6
        ):
            raise ValueError("Invalid directional microphone responses")
        self.directions = directions
        self.responses = responses.transpose(0, 1).contiguous()

    def __call__(self, local):
        # Taper to zero at the sixth neighbour so changes of support are continuous.
        score, ids = (F.normalize(local, dim=-1) @ self.directions.T).topk(6)
        dist = (1 - score).clamp_min(1e-7)
        weights = (1 / dist[..., :-1] - 1 / dist[..., -1:]).clamp_min(0)
        weights = F.normalize(weights + 1e-10, p=1, dim=-1)
        return (self.responses[ids[..., :-1]] * weights[..., None, None]).sum(-3)


class SpatialSensor:
    """Stateful multichannel overlap-save renderer. Keep source slots stable across calls."""

    def __init__(self, field, device_ir, count, slots=2, block=320, device="cpu", chunk=1024):
        if min(count, slots, block, chunk) < 1:
            raise ValueError("Expected positive batch, slots, block and chunk sizes")

        def tensor(a):
            return torch.as_tensor(a, device=device, dtype=torch.float32)

        with np.load(field) as f, np.load(device_ir) as d:
            self.fs = int(f["fs"])
            self.scene = json.loads(str(f.get("scene", "{}")))
            if self.fs != int(d["fs"]):
                raise ValueError("Mismatched sampling rates")
            src, rcv = f["sources"], f["receivers"]
            self.grid = Grid(src, rcv, device)
            h = tensor(f["ir"])
            decoder = tensor(d["decoder"])
            self.offsets = tensor(d["offsets"])
            self.mount = tensor(d.get("mount", [0.0, 0.0, 0.409]))
            self.latency = int(d["latency"])
            self.directions = tensor(d["directions"])
            self.direct = (
                DirectionalIR(self.directions, tensor(d["response"]))
                if bool(d.get("direct_lookup", False))
                else None
            )
        if h.shape[:3] != (len(src), len(rcv), 9) or decoder.ndim != 3 or decoder.shape[1] != 9:
            raise ValueError("Expected order two")
        self.channels, self.taps = decoder.size(0), decoder.size(-1)
        if self.channels < 1 or self.offsets.shape != (self.channels, 3):
            raise ValueError("Invalid microphone offsets")
        if self.direct is not None and self.direct.responses.shape[1:] != (
            self.channels,
            self.taps,
        ):
            raise ValueError("Mismatched device responses")
        self.block, self.chunk = block, chunk
        # A small full-rank set suffices for rotating the order-two room field.
        self.rotation_dirs = self.directions[:: max(1, len(self.directions) // 32)]
        self.projection = torch.linalg.pinv(harmonics(self.rotation_dirs))
        distance = torch.cdist(tensor(src), tensor(rcv))
        # Remove travel time before interpolation to keep the direct wavefront coherent.
        self.n = (
            math.ceil(
                (h.size(-1) + decoder.size(-1) + block + float(distance.max()) * self.fs / 344)
                / 256
            )
            * 256
        )
        self.omega = -2 * math.pi * self.fs / 344 * torch.fft.rfftfreq(self.n, device=device)
        if self.direct is not None:
            # Extract the measured wavefront before grid interpolation. Subtract
            # only its plane-wave component, retaining the remaining room field.
            delta = tensor(src)[:, None] - tensor(rcv)
            time = torch.arange(h.size(-1), device=device)
            offset = time - distance[..., None] * self.fs / 344
            gate = ((10 - offset.abs()) / 6).clamp(0, 1)
            early = gate * h[:, :, 0]
            basis = harmonics(F.normalize(delta, dim=-1))
            residual = h - basis[..., None] * early[:, :, None]
            h = torch.cat((residual, early[:, :, None]), 2)
        aligned = torch.fft.rfft(h, n=self.n) * torch.exp(
            -1j * distance[..., None, None] * self.omega
        )
        self.table = torch.view_as_real(aligned).reshape(len(src) * len(rcv), -1)
        self.decoder = torch.fft.rfft(decoder, n=self.n)
        self.history = h.new_zeros(count, slots, self.n - block)
        self.old = aligned.new_zeros(count, slots, self.channels, len(self.omega))
        self.valid = torch.zeros(count, device=device, dtype=torch.bool)
        self.outside = torch.zeros(count, slots, device=device, dtype=torch.bool)
        self.fade = torch.linspace(0, 1, block, device=device)

    def reset(self, ids=None):
        rows = slice(None) if ids is None else ids
        self.history[rows] = 0
        self.old[rows] = 0
        self.valid[rows] = False
        self.outside[rows] = False

    def filters(self, pos, q, sources):
        n, m = sources.shape[:2]
        points = torch.cat((sources, pos[:, None].expand_as(sources)), -1).flatten(0, 1)
        ids, w, outside, p = self.grid.locate(points)
        mixed = F.embedding_bag(ids, self.table, mode="sum", per_sample_weights=w)
        channels = 10 if self.direct is not None else 9
        field = torch.view_as_complex(mixed.view(n, m, channels, -1, 2))
        hoa = field[:, :, :9]
        delay = (p[:, :3] - p[:, 3:]).norm(dim=-1).view(n, m, 1, 1)
        head = rotation(q)
        local = self.rotation_dirs @ head
        rot = (self.projection @ harmonics(local)).transpose(-1, -2)
        local_hoa = torch.matmul(rot[:, None].to(hoa.dtype), hoa)
        response = torch.stack([(local_hoa * channel).sum(2) for channel in self.decoder], 2)
        if self.direct is not None:
            bearing = (p[:, :3] - p[:, 3:]).view(n, m, 3) @ head
            response += field[:, :, 9:] * torch.fft.rfft(self.direct(bearing), n=self.n)
        return response * torch.exp(1j * delay * self.omega), outside.view(n, m)

    @torch.no_grad()
    def render(self, pos, q, sources, dry):
        """Metres [B,3], xyzw [B,4], world sources [B,S,3], mono blocks [B,S,T]."""
        n, m = self.history.shape[:2]
        if (
            pos.shape != (n, 3)
            or q.shape != (n, 4)
            or sources.shape != (n, m, 3)
            or dry.shape != (n, m, self.block)
        ):
            raise ValueError("Invalid pose, source or audio shape")
        outputs = []
        for start in range(0, n, self.chunk):
            rows = slice(start, start + self.chunk)
            filters, self.outside[rows] = self.filters(pos[rows], q[rows], sources[rows])
            window = torch.cat((self.history[rows], dry[rows].float()), -1)
            self.history[rows] = window[..., self.block :]
            x = torch.fft.rfft(window)[:, :, None]

            def apply(h, x=x):
                return torch.fft.irfft((x * h).sum(1), n=self.n)[..., -self.block :]

            current = apply(filters)
            previous = apply(self.old[rows])
            alpha = torch.where(self.valid[rows, None, None], self.fade, 1.0)
            outputs.append(torch.lerp(previous, current, alpha))
            self.old[rows] = filters
        self.valid.fill_(True)
        return torch.cat(outputs)
