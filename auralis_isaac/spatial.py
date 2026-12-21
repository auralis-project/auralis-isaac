"""Moving source and receiver convolution with second-order Auralis room and device fields."""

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
    """Preserve the out-of-bounds observation independently of native clamping."""

    def __init__(self, sources, receivers, device):
        self.lo = torch.tensor(
            np.r_[sources.min(0), receivers.min(0)], device=device, dtype=torch.float32
        )
        self.hi = torch.tensor(
            np.r_[sources.max(0), receivers.max(0)], device=device, dtype=torch.float32
        )

    def outside(self, points):
        return ((points < self.lo - 1e-5) | (points > self.hi + 1e-5)).any(-1)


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
    """Isaac pose, bounds and reset adapter for the native Auralis stream."""

    def __init__(
        self,
        field,
        device_ir,
        count,
        slots=2,
        block=320,
        device="cpu",
        chunk=1024,
        *,
        cuda_graph=None,
        neighbors=None,
    ):
        import auralis as au

        from .assets import load_device, load_field

        if min(count, slots, block, chunk) < 1:
            raise ValueError("Expected positive batch, slots, block and chunk sizes")
        room, self.scene, window = load_field(field)
        drtf, mount, dense = load_device(device_ir)
        self.drtf = drtf
        self.fs = room.sample_rate
        self.count, self.slots, self.block = count, slots, block
        self.channels = len(drtf.positions)
        self.latency = drtf.latency_samples
        self.offsets = torch.tensor(drtf.positions, device=device, dtype=torch.float32)
        self.mount = self.offsets.new_tensor(mount)
        self.outside = torch.zeros(count, slots, device=device, dtype=torch.bool)
        self.grid = Grid(room.source_grid, room.receiver_grid, device)
        self.graph = self.offsets.is_cuda if cuda_graph is None else cuda_graph
        self.streams = []
        for start in range(0, count, chunk):
            end = min(start + chunk, count)
            stream = au.AcousticSensor(
                room,
                drtf,
                batch_size=end - start,
                num_sources=slots,
                block_size=block,
                device_id=device,
                cuda_graph=self.graph,
                ambisonic_order=2,
                hybrid=dense,
                interpolation="simplex" if neighbors is None else "idw",
                neighbors=1 if neighbors is None else neighbors,
                direct_window=window if dense else None,
                crossfade=True,
            )
            self.streams.append((slice(start, end), stream))

    def reset(self, ids=None):
        if ids is None or (isinstance(ids, slice) and ids == slice(None)):
            self.outside.zero_()
            for _, stream in self.streams:
                stream.reset()
            return
        mask = torch.zeros(self.count, device=self.outside.device, dtype=torch.bool)
        mask[ids] = True
        self.outside[mask] = False
        for rows, stream in self.streams:
            stream.reset(mask[rows])

    @torch.no_grad()
    def render(self, pos, q, sources, dry):
        n, m = self.count, self.slots
        if (
            pos.shape != (n, 3)
            or q.shape != (n, 4)
            or sources.shape != (n, m, 3)
            or dry.shape != (n, m, self.block)
        ):
            raise ValueError("Invalid pose, source or audio shape")
        points = torch.cat((sources, pos[:, None].expand_as(sources)), dim=-1)
        self.outside.copy_(self.grid.outside(points))
        blocks = [
            stream.step(sources[rows], pos[rows], q[rows], dry[rows])
            for rows, stream in self.streams
        ]
        return blocks[0] if len(blocks) == 1 else torch.cat(blocks)
