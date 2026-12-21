"""Train a high-level PPO policy in batched Auralis listening episodes."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch
from torch.distributions import Categorical

from .beacon import codes, model, signature
from .exploration import INTERVAL, Explorer, observation, steer
from .generalize import TRAIN, Ensemble, walking_graph
from .homing import RangeSensor
from .indirect import inputs
from .memory import SpatialMemory
from .nav import Listening
from .spatial import rotation

DT = 0.12 * INTERVAL


def distances(free, res, sources):
    """Shortest clear walking distance for the reward only."""
    from scipy.ndimage import distance_transform_edt
    from scipy.sparse.csgraph import dijkstra

    safe = distance_transform_edt(free) * res > 0.30
    graph, cells = walking_graph(safe, res)
    y, x = np.where(safe)
    points = np.stack([x, y], 1)
    targets = ((points[None] - sources[:, None]) ** 2).sum(2).argmin(1)
    d = dijkstra(graph, directed=False, indices=cells[y[targets], x[targets]])
    return d.reshape(-1, *free.shape)


class Room:
    def __init__(self, args, path):
        n = args.envs
        self.listener = l = Listening(path, args.device_ir, n, "cuda:0", neighbors=2)
        self.scanner = s = RangeSensor(path, "cuda:0")
        grid = distances(
            s.free.cpu().numpy(), s.res, ((l.sources[:, :2] - s.lo) / s.res).cpu().numpy()
        )
        self.dist = torch.as_tensor(grid, device="cuda", dtype=torch.float32)
        self.origin = torch.tensor(l.meta["robot"][:2], device="cuda", dtype=torch.float32)
        self.n = n
        self.signal = codes("cuda")
        self.memory = SpatialMemory(n, "cuda")
        self.fractions = torch.linspace(0.2, 1, 5, device="cuda")

    def index(self, xy):
        x, y = ((xy - self.scanner.lo) / self.scanner.res).round().long().unbind(-1)
        return y.clamp(0, self.dist.shape[1] - 1), x.clamp(0, self.dist.shape[2] - 1)

    @torch.no_grad()
    def rollout(self, net, bearing, ensemble, steps, greedy=False):
        n, l = self.n, self.listener
        device = "cuda"
        count = len(l.sources)
        row = torch.arange(n, device=device)
        start = self.origin.expand(n, 2).clone()
        eligible = torch.where((l.sources[:, :2] - self.origin).norm(dim=1) > 1)[0]
        goal = eligible[row % len(eligible)]
        other = (goal + torch.randint(1, count, (n,), device=device)) % count
        query = (row // len(eligible)) % 2
        pair = torch.where(
            query[:, None].bool(), torch.stack([other, goal], 1), torch.stack([goal, other], 1)
        )
        sources = l.sources[pair]
        dry = self.signal[None] * (0.7 + 0.6 * torch.rand(n, 2, 1, device=device))
        ref = self.signal[query]
        xy = start
        yaw = torch.rand(n, device=device) * 6.283185
        zeros = torch.zeros(n, device=device)
        delta = torch.zeros(n, 3, device=device)
        previous = torch.full_like(row, -1)
        self.memory.reset(slice(None))
        done = torch.zeros(n, dtype=torch.bool, device=device)
        success = done.clone()
        dist = self.dist[(goal,) + self.index(xy)]
        if not dist.isfinite().all():
            raise ValueError("Unreachable start")
        initial = dist
        records = []
        total = zeros.clone()
        for _ in range(steps):
            quat = torch.stack([zeros, zeros, (yaw / 2).sin(), (yaw / 2).cos()], 1)
            position = torch.cat([xy, (zeros + 1.25)[:, None]], 1)
            scan = self.scanner.scan(xy, rotation(quat))
            l.sensor.reset()
            for _ in range(3):
                audio = l.sensor.step(sources, position, quat, dry)
            features = signature(audio, ref)
            pred = bearing(features)
            estimate = pred[:, 2].exp()
            lag = features[:, -1].exp()
            strength = (2 * features[:, 164:168].mean(1)).exp()
            prediction = ensemble(inputs(audio, ref, scan, features, pred, zeros))
            state = observation(
                scan, prediction, estimate, lag, strength, previous, delta[:, :2].norm(dim=1)
            )
            logits, value = net(state)
            policy = Categorical(logits=logits)
            action = logits.argmax(1) if greedy else policy.sample()
            command, stop, _ = self.memory.step(
                delta, scan, pred[:, :2], estimate, lag, strength, steer(prediction, action)
            )
            f, side, turn = (command * DT).unbind(1)
            offset = torch.stack(
                [yaw.cos() * f - yaw.sin() * side, yaw.sin() * f + yaw.cos() * side], 1
            )
            trial = xy[:, None] + offset[:, None] * self.fractions[None, :, None]
            costs = self.dist[(goal[:, None],) + self.index(trial)]
            free = costs.isfinite().long().cumprod(1).sum(1)
            moving = ~(stop | done)
            fraction = free.float() / len(self.fractions) * moving
            new_xy = xy + offset * fraction[:, None]
            next_dist = torch.where(moving & (free > 0), costs[row, free - 1], dist)
            hit = stop & ((xy - l.sources[goal, :2]).norm(dim=1) < 0.85)
            reward = (
                2 * (dist - next_dist) - 0.04 - 0.12 * (free == 0) + 4 * hit - 2 * (stop & ~hit)
            )
            reward = reward * (~done)
            total += reward
            records.append(
                (state, action, policy.log_prob(action), value, reward, ~done, stop | done)
            )
            success |= hit & ~done
            done |= stop
            xy = new_xy
            delta = torch.stack([f * fraction, side * fraction, turn * moving], 1)
            yaw = yaw + delta[:, 2]
            previous = action
            dist = next_dist
        metrics = torch.stack([total.mean(), success.float().mean(), (initial - dist).mean()])
        return tuple(map(torch.stack, zip(*records))), metrics


def advantages(rewards, values, ends):
    adv = torch.zeros_like(values)
    last = torch.zeros_like(values[0])
    following = last
    for t in reversed(range(len(values))):
        last = rewards[t] - values[t] + 0.98 * (~ends[t]) * (following + 0.95 * last)
        adv[t] = last
        following = values[t]
    return adv


def update(net, opt, records):
    x, actions, old, values, rewards, active, ends = records
    advantage = advantages(rewards, values, ends)
    returns = advantage + values
    x, actions, old, advantage, returns = [y[active] for y in (x, actions, old, advantage, returns)]
    advantage = (advantage - advantage.mean()) / advantage.std().clamp_min(1e-6)
    stats = []
    for _ in range(4):
        for ids in torch.randperm(len(x), device=x.device).split(1024):
            logits, v = net(x[ids])
            policy = Categorical(logits=logits)
            ratio = (policy.log_prob(actions[ids]) - old[ids]).exp()
            actor = -torch.minimum(
                ratio * advantage[ids], ratio.clamp(0.8, 1.2) * advantage[ids]
            ).mean()
            critic = (returns[ids] - v).square().mean()
            entropy = policy.entropy().mean()
            opt.zero_grad()
            # Preserve stable direct tracking while allowing alternatives after a stall.
            steady = (x[ids, 0] > 0.9) & (x[ids, 8] > 0.35)
            anchor = -(policy.logits[:, 0] * steady).mean()
            (actor + 0.2 * critic - 0.025 * entropy + 0.06 * anchor).backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 0.5, error_if_nonfinite=True)
            opt.step()
            stats.append(torch.stack([actor, critic, entropy]).detach())
    return torch.stack(stats).mean(0)


def load(net, path):
    net.load_state_dict(torch.load(path, weights_only=True, map_location="cuda"))
    return net.cuda().eval()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--envs", type=int, default=128)
    p.add_argument("--steps", type=int, default=40)
    p.add_argument("--rounds", type=int, default=5)
    p.add_argument("--device-ir", default="runs/g1-bem.sofa")
    p.add_argument("--bearing", default="runs/phase7/beacon/bearing.pt")
    p.add_argument("--ensemble", default="runs/phase10/model/ensemble.pt")
    args = p.parse_args()
    if min(args.envs, args.steps, args.rounds) < 1 or args.envs < 2:
        p.error("Expected positive counts and at least two environments")
    torch.manual_seed(111)
    rng = np.random.default_rng(111)
    net = Explorer().cuda()
    bearing = load(model(), args.bearing)
    ensemble = load(Ensemble(), args.ensemble)
    opt = torch.optim.Adam(net.parameters(), lr=0.001)
    args.out.mkdir(parents=True, exist_ok=False)
    root = Path("runs/phase6/scenes")
    imports = Path("runs/phase10")
    train = [root / str(i) for i in range(12)] + [imports / f"proc{i}" for i in TRAIN]
    val = [root / "101", root / "102", imports / "proc84"]
    (args.out / "config.json").write_text(
        json.dumps(dict(vars(args), train=train, validation=val, seed=111), default=str, indent=2)
    )
    with (args.out / "history.csv").open("w") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "update",
                "split",
                "scene",
                "reward",
                "success",
                "progress_m",
                "actor_loss",
                "value_loss",
                "entropy",
            ]
        )
        step = 0
        best = -float("inf")
        for epoch in range(args.rounds + 1):
            if epoch:
                for idx in rng.permutation(len(train)):
                    path = train[idx]
                    room = Room(args, path)
                    records, metrics = room.rollout(net, bearing, ensemble, args.steps)
                    stats = update(net, opt, records)
                    step += 1
                    writer.writerow([step, "train", path.name, *metrics.tolist(), *stats.tolist()])
                    f.flush()
                    print(step, path.name, metrics.tolist(), flush=True)
                    del room
            scores = []
            for path in val:
                room = Room(args, path)
                with torch.random.fork_rng(devices=[0]):
                    torch.manual_seed(112)
                    _, metrics = room.rollout(net, bearing, ensemble, args.steps, greedy=True)
                scores.append(metrics)
                writer.writerow([step, "validation", path.name, *metrics.tolist(), "", "", ""])
                f.flush()
                del room
            mean = torch.stack(scores).mean(0)
            print("validation", step, mean.tolist(), flush=True)
            torch.save(net.state_dict(), args.out / f"update-{step}.pt")
            if epoch and float(mean[0]) > best:
                best = float(mean[0])
                torch.save(net.state_dict(), args.out / "explorer.pt")
                (args.out / "selected.json").write_text(
                    json.dumps({"update": step, "reward": best})
                )


if __name__ == "__main__":
    main()
