"""Map-free G1 homing with continuous coded audio and simulated local ranging."""

import argparse
import json
import math
import wave
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from .beacon import codes, model, signature
from .continuous import Continuous
from .exploration import INTERVAL, Explorer, observation, steer
from .indirect import Listener
from .indirect import inputs as listening_inputs
from .memory import SpatialMemory
from .nav_lab import simulation, walk_policy
from .spatial import rotation


def directions(device):
    a = torch.arange(72, device=device) * (2 * math.pi / 72)
    return torch.stack([a.cos(), a.sin()], 1)


class RangeSensor:
    """Simulator-side planar ray casts. Only ranges are passed to the controller."""

    def __init__(self, scene, device):
        if (scene / "scan.npz").exists():
            with np.load(scene / "scan.npz") as data:
                free, lo, res = data["free"], data["lo"], float(data["res"])
        else:
            from .transfer import raster
            from .usd import load_usd

            free, lo, res = raster(load_usd(scene / "apartment.usdc"), 0.05)
        self.free = torch.as_tensor(free, device=device)
        self.lo = torch.as_tensor(lo, device=device, dtype=torch.float32)
        self.res = res
        self.rays = directions(device)
        self.depth = torch.arange(1, 61, device=device) * 0.05

    def scan(self, xy, rot):
        rays = self.rays @ rot[:, :2, :2].transpose(1, 2)
        samples = xy[:, None, None] + rays[:, :, None] * self.depth[:, None]
        x, y = ((samples - self.lo) / self.res).round().long().unbind(-1)
        h, w = self.free.shape
        clear = self.free[y.clamp(0, h - 1), x.clamp(0, w - 1)]
        return torch.where(clear, 3.0, self.depth).amin(-1)


def guide(bearing, ranges, rays, estimate):
    """Select a turn with space for the body, favouring the acoustic bearing."""
    dot = rays @ rays.T
    along = ranges[:, None] * dot
    side = ranges[:, None] * (1 - dot.square()).clamp_min(0).sqrt()
    obstacle = (along > 0) & (side < 0.30) & (ranges[:, None] < 3.0)
    reach = torch.where(obstacle, along - (0.30**2 - side.square()).clamp_min(0).sqrt(), 3.0).amin(
        -1
    )
    align = F.normalize(bearing, dim=1) @ rays.T
    open_space = reach.clamp_min(0).minimum((estimate[:, None] - 0.45).clamp(0.65, 2.7))
    score = align + 0.78 * open_space + 0.46 * rays[:, 0] - 2 * (reach < 0.42).float()
    index = score.argmax(1)
    direction = rays[index]
    angle = torch.atan2(direction[:, 1], direction[:, 0])
    speed = (reach.gather(1, index[:, None]).squeeze(1) * 0.8).clamp(0.05, 0.58)
    return torch.stack(
        [speed * direction[:, 0].clamp_min(0), 0.28 * direction[:, 1], (1.7 * angle).clamp(-1, 1)],
        1,
    )


@torch.no_grad()
def trial(env, args, net, actor, scanner, mode, advisor=None, explorer=None):
    base = env.unwrapped
    device = base.device
    n = base.num_envs
    meta = json.loads((args.scene / "field.scene.json").read_text())
    points = torch.tensor(meta["emitters"], device=device, dtype=torch.float32)
    origin = torch.tensor(meta["robot"][:2], device=device, dtype=torch.float32)
    start = (points[:, :2] - origin).norm(dim=1) > 1
    options = torch.where(start)[0]
    if len(options) < 2:
        raise ValueError("Need at least two remote emitters")
    obs, _ = env.reset(seed=args.seed)
    gen = torch.Generator(device=device).manual_seed(args.seed)
    row = torch.arange(n, device=device)
    # Pairs share the same scene and signals, querying different codes.
    i = (row // 2) % len(options)
    j = (i + 1 + (row // (2 * len(options))) % (len(options) - 1)) % len(options)
    pair = torch.stack([options[i], options[j]], 1)
    gain = (0.7 + 0.6 * torch.rand((n + 1) // 2, 2, device=device, generator=gen))[row // 2]
    reference = codes(device)
    signals = reference.reshape(2, 6, 320).transpose(0, 1).contiguous()
    stream = Continuous(base, args, points[pair], gain, gen, signals)
    query = row % 2
    goal = pair[row, query]
    if mode == "swap":
        query = 1 - query
    command = torch.zeros(n, 3, device=device)
    stopped = torch.zeros(n, dtype=torch.bool, device=device)
    failed = stopped.clone()
    near = torch.zeros_like(goal)
    robot = base.scene["robot"]
    trace = []
    clips = []
    steps = torch.zeros_like(goal)
    target = points[goal, :2]
    initial = (origin - target).norm(dim=1)
    distance = initial.clone()
    closest = initial.clone()
    memory = None
    last_root = None
    planner = SpatialMemory(n, device) if args.memory else None
    plans = []
    predictions = []
    confidence = []
    strategies = []
    strategy = torch.full_like(row, -1)
    last_decision = None
    scans = []
    last_pose = None
    for tick in range(args.steps):
        active = ~(stopped | failed)
        if not active.any():
            break
        data = robot.data
        xy = data.root_link_pos_w.torch[:, :2] - base.scene.env_origins[:, :2] + origin
        distance = torch.where(active, (target - xy).norm(dim=1), distance)
        closest = torch.minimum(distance, closest)
        block = stream.step()
        if active[0]:
            clips.append(block[0].clone())
        if tick % 6 == 5:
            root = rotation(data.root_link_quat_w.torch)
            head = rotation(data.body_link_quat_w.torch[:, stream.audio.head])
            ranges = scanner.scan(xy, root)
            window = stream.window if mode != "mute" else torch.zeros_like(stream.window)
            features = signature(window, reference[query])
            pred = net(features)
            local = (root.transpose(1, 2) @ head)[:, :2, :2] @ pred[:, :2, None]
            estimate = pred[:, 2].exp()
            if planner is not None:
                yaw = torch.atan2(root[:, 1, 0], root[:, 0, 0])
                if last_pose is None:
                    delta = torch.zeros_like(command)
                else:
                    old_xy, old_yaw = last_pose
                    dx, dy = (xy - old_xy).unbind(1)
                    delta = torch.stack(
                        [
                            dx * old_yaw.cos() + dy * old_yaw.sin(),
                            dy * old_yaw.cos() - dx * old_yaw.sin(),
                            yaw - old_yaw,
                        ],
                        1,
                    )
                last_pose = xy, yaw
                advice = None
                if advisor is not None:
                    relative = root.transpose(1, 2) @ head
                    head_yaw = torch.atan2(relative[:, 1, 0], relative[:, 0, 0])
                    result = advisor(
                        listening_inputs(window, reference[query], ranges, features, pred, head_yaw)
                    )
                    if args.generalize:
                        logits, probability, trust, concentration, upper = result
                        confidence.append(torch.stack([trust, concentration, upper], 1))
                        advice = logits, probability, trust
                    else:
                        logits, direct = result
                        probability = direct.sigmoid()
                        advice = logits, probability
                    predictions.append(torch.cat([logits, probability[:, None]], 1))
                if tick >= 17:
                    strength = (2 * features[:, 164:168].mean(1)).exp()
                    if explorer is not None:
                        if (tick - 17) % (6 * INTERVAL) == 0:
                            displacement = (
                                (xy - last_decision).norm(dim=1)
                                if last_decision is not None
                                else torch.zeros_like(estimate)
                            )
                            state = observation(
                                ranges,
                                result,
                                estimate,
                                features[:, -1].exp(),
                                strength,
                                strategy,
                                displacement,
                            )
                            strategy = explorer(state)[0].argmax(1)
                            last_decision = xy
                        advice = steer(result, strategy)
                    command, finish, plan = planner.step(
                        delta,
                        ranges,
                        local.squeeze(-1),
                        estimate,
                        features[:, -1].exp(),
                        strength,
                        advice,
                    )
                    stopped |= active & finish
                else:
                    planner.integrate(delta)
                    plan = torch.cat([planner.pose, planner.pose[:, :2], planner.pose[:, :2]], 1)
                plans.append(plan)
                if explorer is not None:
                    strategies.append(strategy)
                scans.append(ranges)
            elif tick >= 17:
                bearing = local.squeeze(-1)
                if memory is not None:
                    delta = (root.transpose(1, 2) @ last_root)[:, :2, :2]
                    bearing = 0.38 * bearing + 0.62 * (delta @ memory[:, :, None]).squeeze(2)
                last_root = root
                memory = bearing
                command = guide(bearing, ranges, scanner.rays, estimate)
                near = torch.where(estimate < 0.78, near + 1, 0)
                stopped |= active & (near >= 2)
            trace.append(
                torch.stack(
                    [
                        *xy.unbind(1),
                        torch.atan2(root[:, 1, 0], root[:, 0, 0]),
                        estimate,
                        stopped,
                        failed,
                    ],
                    1,
                )
            )
        active = ~(stopped | failed)
        inputs = obs["policy"].clone()
        inputs[:, 9:12] = torch.where(active[:, None], command, 0.0)
        obs, _, term, trunc, _ = env.step(actor(inputs))
        failed |= active & (term | trunc)
        steps += active.long()
        if (term | trunc).any():
            stream.reset(term | trunc)
            if planner is not None:
                planner.reset(term | trunc)
    success = stopped & ~failed & (distance < 0.85)
    if not torch.isfinite(distance).all():
        raise ValueError("Non-finite G1 position")
    torch.save(
        {
            "trace": torch.stack(trace).cpu(),
            **(
                {"plans": torch.stack(plans).cpu(), "scans": torch.stack(scans).cpu()}
                if plans
                else {}
            ),
            "goal": goal.cpu(),
            **({"advice": torch.stack(predictions).cpu()} if predictions else {}),
            **({"confidence": torch.stack(confidence).cpu()} if confidence else {}),
            **({"strategy": torch.stack(strategies).cpu()} if strategies else {}),
            "pair": pair.cpu(),
            "distance": distance.cpu(),
            "initial": initial.cpu(),
            "success": success.cpu(),
            "steps": steps.cpu(),
            "closest": closest.cpu(),
            "failed": failed.cpu(),
        },
        args.out / (mode + ".pt"),
    )
    audio = torch.cat(clips, 1)
    with wave.open(str(args.out / (mode + ".wav")), "wb") as wav:
        wav.setparams((4, 2, 16000, 0, "NONE", "NONE"))
        wav.writeframes(
            (audio / audio.abs().max().clamp_min(1e-10) * 30000)
            .short()
            .T.cpu()
            .numpy()
            .astype("<i2")
            .tobytes()
        )
    return {
        **stream.metrics(),
        "episodes": n,
        "success": int(success.sum()),
        "reached": int((closest < 0.85).sum()),
        "resets": int(failed.sum()),
        "false_stops": int((stopped & ~success).sum()),
        "timeouts": int((~stopped & ~failed).sum()),
        "initial_m": float(initial.mean()),
        "final_m": float(distance.mean()),
        "best_m": float(closest.mean()),
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--scene", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--walk", type=Path, default=Path("runs/phase6/gait/model_300.pt"))
    p.add_argument("--bearing", type=Path, default=Path("runs/phase7/beacon/bearing.pt"))
    p.add_argument("--usd", type=Path, default=Path("runs/g1/robot.usd"))
    p.add_argument("--device-ir", default="runs/g1-bem.sofa")
    p.add_argument("--motor-gain", type=float, default=0.003)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--num-envs", type=int, default=24)
    p.add_argument("--steps", type=int, default=1200)
    p.add_argument(
        "--memory", action="store_true", help="Build a local map from scans and relative odometry"
    )
    p.add_argument("--modes", nargs="+", choices=["trained", "swap", "mute"], default=["trained"])
    p.add_argument(
        "--active", action="store_true", help="Choose listening points for occluded beacons"
    )
    p.add_argument("--listener", type=Path, default=Path("runs/phase9/model/listener.pt"))
    p.add_argument(
        "--generalize", action="store_true", help="Gate active listening by ensemble confidence"
    )
    p.add_argument("--ensemble", type=Path, default=Path("runs/phase10/model/ensemble.pt"))
    p.add_argument("--explore", action="store_true", help="Choose listening strategies with PPO")
    p.add_argument("--explorer", type=Path, default=Path("runs/phase11/model/explorer.pt"))
    args = p.parse_args()
    args.generalize |= args.explore
    args.active |= args.generalize
    args.memory |= args.active
    if args.out.exists() or args.steps < 18 or args.num_envs < 2:
        p.error("Choose a fresh output directory, at least 18 steps and two robots")
    with simulation(args) as env:
        device = env.unwrapped.device
        actor = walk_policy(args.walk, device)
        net = model().to(device).eval()
        net.load_state_dict(torch.load(args.bearing, weights_only=True, map_location=device))
        scanner = RangeSensor(args.scene, device)
        advisor = None
        explorer = None
        if args.explore:
            explorer = Explorer().to(device).eval()
            explorer.load_state_dict(
                torch.load(args.explorer, weights_only=True, map_location=device)
            )
        if args.generalize:
            from .generalize import Ensemble

            advisor = Ensemble().to(device).eval()
            advisor.load_state_dict(
                torch.load(args.ensemble, weights_only=True, map_location=device)
            )
        elif args.active:
            advisor = Listener().to(device).eval()
            advisor.load_state_dict(
                torch.load(args.listener, weights_only=True, map_location=device)
            )
        args.out.mkdir(parents=True)
        (args.out / "config.json").write_text(json.dumps(vars(args), default=str, indent=2))
        results = {}
        for mode in args.modes:
            results[mode] = trial(env, args, net, actor, scanner, mode, advisor, explorer)
            print(mode, results[mode], flush=True)
            (args.out / "metrics.json").write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    main()
