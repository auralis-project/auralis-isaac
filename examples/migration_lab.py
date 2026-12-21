"""Replay the frozen G1 policy with each device and streaming mode."""

import argparse
import json
import math
from pathlib import Path

import auralis as au
import torch

from auralis_isaac.orient import Task, metrics, policy, run
from examples.migration import inputs


class NativeRoom:
    """Keep Isaac's bounds check and motor model during the renderer comparison."""

    def __init__(self, base, field, drtf, mode):
        self.offsets, self.outside = base.offsets, base.outside
        self.block, self.grid = base.block, base.grid
        self.stream = au.AcousticSensor(
            field,
            drtf,
            batch_size=len(base.outside),
            device_id=str(self.offsets.device),
            block_size=self.block,
            num_sources=base.outside.size(1),
            directional=mode == "first_order",
            cuda_graph=True,
        )

    def reset(self, ids):
        self.stream.reset(ids)
        self.outside[ids] = False

    def render(self, pos, q, sources, dry):
        points = torch.cat((sources, pos[:, None].expand_as(sources)), dim=-1)
        self.outside.copy_(self.grid.outside(points))
        return self.stream.step(sources, pos, q, dry)


def compare(env, args):
    net = policy().cuda().eval()
    net.load_state_dict(torch.load(args.policy, map_location="cuda", weights_only=True))
    results = {}
    for label, path in (("original", args.device), ("bem", args.bem)):
        args.device_ir = args.device = path
        field, drtf = inputs(args)
        task = Task(env, args)
        base = task.audio.sensor
        for mode in ("hybrid", "nearest", "first_order"):
            task.audio.sensor = base if mode == "hybrid" else NativeRoom(base, field, drtf, mode)
            data = torch.cat([task.episode(net, i, "trained")[1] for i in (1000042, 1000043)])
            key = label + "_" + mode
            results[key] = metrics(data)
            print(key, results[key], flush=True)
            (args.out / "episodes.json").write_text(json.dumps(results, indent=2) + "\n")


def retrain(env, args):
    args.device = args.device_ir = args.bem
    args.out = args.out / "bem-nearest-42"
    if args.out.exists():
        raise FileExistsError(args.out)
    args.seed, args.updates, args.eval_batches, args.num_envs = 42, 60, 2, 512
    task = Task(env, args)
    field, drtf = inputs(args)
    task.audio.sensor = NativeRoom(task.audio.sensor, field, drtf, "nearest")
    run(env, args, task=task)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--retrain", action="store_true")
    p.add_argument("--out", type=Path, default=Path("runs/migration"))
    p.add_argument("--bem", type=Path, default=Path("runs/g1-bem.sofa"))
    p.add_argument("--field", default="runs/hoa/field.npz")
    p.add_argument("--device", default="runs/g1-dense.npz")
    p.add_argument("--policy", default="runs/orient-dense42/policy.pt")
    p.add_argument("--usd", type=Path, default=Path("runs/g1/robot.usd"))
    args = p.parse_args()
    args.calibration = None
    args.out.mkdir(exist_ok=True, parents=True)
    import warp as wp

    wp.config.enable_backward = False
    import gymnasium as gym
    from isaaclab.app import launch_simulation
    from isaaclab_tasks.utils import resolve_task_config

    name = "Isaac-Velocity-Flat-G1"
    cfg, _ = resolve_task_config(name, "", overrides=[])
    cfg.scene.num_envs = 512
    cfg.sim.device = "cuda:0"
    cfg.seed = 42
    cfg.scene.robot.spawn.usd_path = str(args.usd.resolve(strict=True))
    cfg.events.reset_base.params["pose_range"] = {"yaw": (math.pi - 0.55, math.pi + 0.55)}
    cfg.events.reset_base.params["velocity_range"] = {}
    with launch_simulation(cfg, {"visualizer": ["none"], "device": cfg.sim.device}):
        env = gym.make(name, cfg=cfg)
        try:
            if args.retrain:
                retrain(env, args)
            else:
                compare(env, args)
        finally:
            env.close()


if __name__ == "__main__":
    main()
