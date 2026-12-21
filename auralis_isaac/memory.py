"""Per-robot occupancy and beacon evidence in a frame fixed at the first scan."""

import math

import torch
from torch.nn import functional as F


class SpatialMemory:
    resolution = 0.15
    radius = 72

    def __init__(self, count, device):
        v = torch.arange(-self.radius, self.radius + 1, device=device) * self.resolution
        y, x = torch.meshgrid(v, v, indexing="ij")
        self.grid = torch.stack([x, y], -1)
        self.width = len(v)
        self.occupancy = v.new_zeros(count, len(v), len(v))
        self.evidence = torch.zeros_like(self.occupancy)
        self.visits = torch.zeros_like(self.occupancy)
        self.pose = v.new_zeros(count, 3)
        self.rows = torch.arange(count, device=device)
        self.confirm = torch.zeros_like(self.rows)
        self.offset = torch.tensor([[i, j] for i in [-1, 0, 1] for j in [-1, 0, 1]], device=device)
        self.offset = self.offset[:, 0] * self.width + self.offset[:, 1]

    def reset(self, ids):
        for x in (self.occupancy, self.evidence, self.visits, self.pose, self.confirm):
            x[ids] = 0

    def integrate(self, delta):
        """Forward and lateral metres in the previous body frame, then yaw increment."""
        theta = self.pose[:, 2]
        x, y, a = delta.unbind(1)
        self.pose += torch.stack(
            [x * theta.cos() - y * theta.sin(), x * theta.sin() + y * theta.cos(), a], 1
        )

    def update(self, scan, bearing, estimate, lag, strength):
        x, y, yaw = self.pose[:, :, None, None].unbind(1)
        dx = self.grid[..., 0] - x
        dy = self.grid[..., 1] - y
        d = (dx.square() + dy.square()).sqrt()
        angle = torch.atan2(dy, dx) - yaw
        ray = (angle * (scan.shape[1] / (2 * math.pi))).round().long() % scan.shape[1]
        depth = scan.gather(1, ray.flatten(1)).reshape_as(d)
        hit = (depth < 3) & ((d - depth).abs() < 0.09)
        free = d < depth - 0.09
        self.occupancy.add_(hit.float() * 3 - free.float()).clamp_(-6, 9)
        self.visits.add_((d < 0.65).float() * 0.12).clamp_max_(4)
        # A synchronized direct pulse normally peaks about 11 samples after flight time.
        flight = ((lag - 11) * 344 / 16000).clamp(0.15, 15)
        reliable = ((flight - estimate).abs() < (0.55 + 0.16 * estimate)) & (
            strength * flight > 0.062
        )
        r = torch.where(reliable, flight, estimate).clamp(0.2, 10)[:, None, None]
        ux, uy = F.normalize(bearing, dim=1)[:, :, None, None].unbind(1)
        projection = (dx * yaw.cos() + dy * yaw.sin()) * ux + (dy * yaw.cos() - dx * yaw.sin()) * uy
        alignment = projection / d.clamp_min(0.1)
        # Accumulate soft range rings. Reflections should not erase a direct observation.
        direct = -((d - r) / (0.32 + 0.09 * r)).square().clamp_max(10) + 5 * (alignment - 1)
        indirect = (
            -0.45 * ((d - r) / 1.5).square().clamp_max(8) + 0.5 * alignment - 2 * free.float()
        )
        good = reliable[:, None, None]
        self.evidence.mul_(torch.where(good, 0.72, 0.93)).add_(torch.where(good, direct, indirect))
        self.evidence.sub_(self.evidence.amax((1, 2), keepdim=True))
        near = reliable & (flight < 0.73) & (estimate < 1.1)
        self.confirm = torch.where(near, self.confirm + 1, 0)
        return d, reliable

    def plan(self, d, reliable, advice=None):
        """Propagate costs through free and unknown cells, inflating sensed obstacles."""
        wall = self.occupancy > 0

        def expand(x, k):
            return F.max_pool2d(x.float(), k, 1, k // 2)

        blocked = expand(wall, 5) > 0
        unknown = self.occupancy == 0
        score = self.evidence - self.visits - 3 * wall.float()
        score -= torch.where(reliable[:, None, None], 0.0, 4.0 * (self.occupancy < 0))
        goal = score.flatten(1).argmax(1)
        target = self.grid.view(-1, 2)[goal]
        cost = 1.0 + unknown.float() * 1.8 + 0.65 * expand(wall, 7)
        cost.masked_fill_(blocked & (d > 0.32), 1e4)
        # Seed all plausible goals, so an unreachable peak cannot block exploration.
        # A weak echo can point at a wall. Prefer the edge of observed free
        # space where a new measurement could expose the hidden source.
        frontier = (self.occupancy < 0) & (expand(unknown, 5) > 0) & ~blocked
        explore = frontier.float() * (1 - expand(wall, 7)) * (d > 0.6)
        value = score * 6 + torch.where(reliable[:, None, None], 0.0, explore * 35)
        if advice is not None:
            logits, visible = advice[:2]
            use_direction = advice[2] if len(advice) == 3 else visible < 0.5
            x, y, a = self.pose[:, :, None, None].unbind(1)
            angle = torch.atan2(self.grid[..., 1] - y, self.grid[..., 0] - x) - a
            bins = (angle * (logits.shape[1] / (2 * math.pi))).round().long() % logits.shape[1]
            relative = (logits - logits.amax(1, keepdim=True)).clamp_min(-8)
            direction = relative.gather(1, bins.flatten(1)).reshape_as(d)
            # Seek an unvisited listening point near unexplored space.
            information = F.avg_pool2d(unknown.float(), 11, 1, 5)
            merit = 6 * direction - 18 * (d - 1.2).abs() + 8 * information - 1.5 * self.visits
            valid = ~(blocked | unknown) & (d >= 0.45) & (d <= 2)
            merit.masked_fill_(~valid, -1e4)
            seek = use_direction & valid.flatten(1).any(1) & (self.confirm == 0)
            value = torch.where(seek[:, None, None], merit, value)
        value.masked_fill_(blocked, -1e4)
        for _ in range(52):
            value = torch.maximum(value, expand(value, 3) - cost)
        px, py = (self.pose[:, :2] / self.resolution).round().long().unbind(1)
        width = self.width
        cell = (py + self.radius).clamp(1, width - 2) * width + (px + self.radius).clamp(
            1, width - 2
        )
        flat = value.flatten(1)
        for _ in range(4):
            candidates = cell[:, None] + self.offset
            vals = flat.gather(1, candidates)
            # Several neighbours often have identical Chebyshev cost. Break
            # ties towards the acoustic peak instead of a fixed compass corner.
            remaining = (self.grid.view(-1, 2)[candidates] - target[:, None]).norm(dim=2)
            best = (vals - 0.15 * remaining).argmax(1)
            cell = torch.where(
                vals[self.rows, best] > flat[self.rows, cell], candidates[self.rows, best], cell
            )
            cell = (cell // width).clamp(1, width - 2) * width + (cell % width).clamp(1, width - 2)
        waypoint = self.grid.view(-1, 2)[cell]
        return target, waypoint

    def step(self, delta, scan, bearing, estimate, lag, strength, advice=None):
        self.integrate(delta)
        d, reliable = self.update(scan, bearing, estimate, lag, strength)
        target, waypoint = self.plan(d, reliable, advice)
        x, y = (waypoint - self.pose[:, :2]).unbind(1)
        a = self.pose[:, 2]
        f = x * a.cos() + y * a.sin()
        side = y * a.cos() - x * a.sin()
        # A tracked chord can cut across an inside corner of the grid path.
        # Project it away from the nearest jamb as the robot approaches.
        gap, index = scan.min(1)
        normal = index * (2 * math.pi / scan.shape[1])
        nx, ny = normal.cos(), normal.sin()
        excess = (f * nx + side * ny - 1.6 * (gap - 0.39)).clamp_min(0)
        f -= nx * excess
        side -= ny * excess
        angle = torch.atan2(side, f)
        command = torch.stack(
            [(1.4 * f).clamp(0, 0.64), (1.2 * side).clamp(-0.3, 0.3), (1.8 * angle).clamp(-1, 1)], 1
        )
        return command, self.confirm >= 2, torch.cat([self.pose, target, waypoint], 1)
