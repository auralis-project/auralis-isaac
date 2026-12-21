"""Train an audio-only G1 torso controller with PPO in Isaac Lab 3 and Newton."""

import argparse
import json
import math
import time
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from .g1 import G1Audio, balance
from .learn import features
from .spatial import rotation

DECISIONS = 6
TICKS = 5
INCREMENT = 0.18


def policy():
    # Keep absolute sound level out of the bearing estimate.
    return nn.Sequential(
        nn.LayerNorm(126),
        nn.Linear(126, 64),
        nn.Tanh(),
        nn.Linear(64, 32),
        nn.Tanh(),
        nn.Linear(32, 4),
    )


def error(position, quaternion, source):
    heading = rotation(quaternion)[:, :2, 0]
    target = source[:, :2] - position[:, :2]
    return torch.atan2(
        heading[:, 0] * target[:, 1] - heading[:, 1] * target[:, 0], (heading * target).sum(-1)
    ).abs()


def update(net, opt, trajectory):
    x, actions, old_log, values, rewards, active = map(torch.stack, zip(*trajectory))
    advantage = torch.zeros_like(values)
    carry = 0
    for i in reversed(range(len(trajectory))):
        next_value = values[i + 1] * active[i + 1] if i + 1 < len(trajectory) else 0
        delta = rewards[i] + 0.98 * next_value - values[i]
        carry = (delta + 0.98 * 0.85 * carry) * active[i]
        advantage[i] = carry
    returns = (advantage + values)[active]
    adv = advantage[active]
    adv = (adv - adv.mean()) / (adv.std(unbiased=False) + 1e-6)
    observations = x[active]
    for _ in range(4):
        pred = net(observations)
        logp = F.log_softmax(pred[:, :3], dim=1)
        ratio = (logp.gather(1, actions[active][:, None]).squeeze(1) - old_log[active]).exp()
        surrogate = torch.minimum(ratio * adv, ratio.clamp(0.8, 1.2) * adv)
        entropy = -(logp.exp() * logp).sum(1)
        loss = -surrogate.mean() + 0.5 * F.mse_loss(pred[:, 3], returns) - 0.01 * entropy.mean()
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(), 0.5)
        opt.step()
    return float(loss.detach())


class Task:
    def __init__(self, env, args):
        self.env = env
        base = env.unwrapped
        self.robot = base.scene["robot"]
        self.joint = self.robot.joint_names.index("torso_joint")
        self.audio = G1Audio(
            base, args.field, args.device_ir, slots=1, calibration=args.calibration
        )
        self.control = torch.zeros(env.action_space.shape, device=base.device)
        self.n = base.num_envs
        self.device = base.device

    @torch.no_grad()
    def episode(self, net, seed, mode):
        train = mode == "train"
        self.env.reset(seed=seed)
        self.audio.reset()
        self.control.zero_()
        gen = torch.Generator(device=self.device).manual_seed(seed)
        u = torch.rand(self.n, 4, generator=gen, device=self.device)
        x = 1.35 + 0.65 * u[:, 0] if train else 1.0 + 0.25 * u[:, 0]
        source = torch.stack((x, 2.0 + 2 * u[:, 1], 1.1 + 0.6 * u[:, 2]), 1)
        gain = (0.4 + u[:, 3]).reshape(-1, 1, 1)
        yaw = self.control.new_zeros(self.n)
        failed = torch.zeros_like(yaw, dtype=torch.bool)
        clipped = failed.clone()

        def advance():
            chunks = []
            for _ in range(TICKS):
                balance(self.robot, self.control)
                self.control[:, self.joint] = yaw * 2
                _, _, term, trunc, _ = self.env.step(self.control)
                failed.logical_or_(term | trunc)
                dry = torch.randn(
                    self.n, 1, self.audio.sensor.block, device=self.device, generator=gen
                )
                chunks.append(self.audio.observe(source[:, None], dry * gain))
                clipped.logical_or_(self.audio.sensor.outside[:, 0])
            quat = self.robot.data.body_link_quat_w.torch[:, self.audio.head]
            angle = error(self.audio.mic_positions.mean(1), quat, source)
            return torch.cat(chunks, -1), angle

        audio, initial = advance()
        before = initial
        trajectory = []
        for _ in range(DECISIONS):
            active = ~failed
            if mode == "mute":
                audio = torch.zeros_like(audio)
            if mode == "shuffle":
                audio = audio.roll(1, 0)
            obs = features(audio)[:, :-1]
            pred = net(obs)
            logits = pred[:, :3]
            choice = (
                torch.multinomial(logits.softmax(1), 1).squeeze(1) if train else logits.argmax(1)
            )
            if mode == "hold":
                choice = torch.ones_like(choice)
            logp = logits.log_softmax(1).gather(1, choice[:, None]).squeeze(1)
            yaw = (yaw + (choice - 1) * INCREMENT).clamp(-0.9, 0.9)
            audio, after = advance()
            reward = 4 * (before - after) - 0.2 * after - 0.015 * (choice - 1).abs()
            reward = torch.where(failed, -2.0, reward)
            trajectory.append((obs, choice, logp, pred[:, 3], reward, active))
            before = after
        if not torch.isfinite(after).all():
            raise RuntimeError("Non-finite orientation error")
        return trajectory, torch.stack((initial, after, failed.float(), clipped.float()), 1)


def metrics(data):
    initial, final, failed, clipped = data.unbind(1)
    return {
        "count": len(final),
        "initial_deg": initial.mean().rad2deg().item(),
        "final_deg": final.mean().rad2deg().item(),
        "median_deg": final.median().rad2deg().item(),
        "success_pct": 100
        * ((final < math.radians(10)) & (failed == 0) & (clipped == 0)).float().mean().item(),
        "resets": int(failed.sum()),
        "outside": int(clipped.sum()),
    }


def run(env, args, *, task=None):
    if task is None:
        task = Task(env, args)
    torch.manual_seed(args.seed)
    net = policy().to(task.device)
    opt = torch.optim.Adam(net.parameters(), lr=0.002)
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_text(json.dumps(vars(args), default=str, indent=2))
    torch.save(net.state_dict(), out / "initial.pt")
    start = time.monotonic()
    with (out / "train.jsonl").open("w") as log:
        for i in range(args.updates):
            trajectory, data = task.episode(net, args.seed + i, "train")
            loss = update(net, opt, trajectory)
            row = dict(update=i + 1, loss=loss, seconds=time.monotonic() - start, **metrics(data))
            print(json.dumps(row), file=log, flush=True)
            if i == 0 or (i + 1) % 10 == 0 or i + 1 == args.updates:
                print(row, flush=True)
                torch.save(net.state_dict(), out / "policy.pt")
    evaluate(task, args)


def evaluate(task, args):
    results = {}
    net = policy().to(task.device).eval()
    for mode in ("initial", "hold", "trained", "mute", "shuffle"):
        weights = "initial.pt" if mode == "initial" else "policy.pt"
        net.load_state_dict(
            torch.load(args.out / weights, map_location=task.device, weights_only=True)
        )
        data = torch.cat(
            [task.episode(net, 1000000 + args.seed + i, mode)[1] for i in range(args.eval_batches)]
        )
        torch.save(data.cpu(), args.out / (mode + "-episodes.pt"))
        results[mode] = metrics(data)
        print(mode, results[mode], flush=True)
    (args.out / "metrics.json").write_text(json.dumps(results, indent=2))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--field", default="runs/hoa/field.npz")
    p.add_argument("--device-ir", default="runs/g1-bem.sofa")
    p.add_argument("--calibration", type=Path)
    p.add_argument("--usd", type=Path, default=Path("runs/g1/robot.usd"))
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--num-envs", type=int, default=512)
    p.add_argument("--updates", type=int, default=60)
    p.add_argument("--eval-batches", type=int, default=2)
    p.add_argument("--evaluate", action="store_true")
    args = p.parse_args()
    if min(args.updates, args.eval_batches, args.num_envs) < 1:
        p.error("Expected positive counts")
    if not args.evaluate and args.out.exists():
        p.error("Choose a new output directory")
    import warp as wp

    wp.config.enable_backward = False
    import gymnasium as gym
    from isaaclab.app import launch_simulation
    from isaaclab_tasks.utils import resolve_task_config

    name = "Isaac-Velocity-Flat-G1"
    cfg, _ = resolve_task_config(name, "", overrides=[])
    cfg.scene.num_envs = args.num_envs
    cfg.sim.device = "cuda:0"
    cfg.seed = args.seed
    cfg.scene.robot.spawn.usd_path = str(args.usd.resolve(strict=True))
    cfg.events.reset_base.params["pose_range"] = {"yaw": (math.pi - 0.55, math.pi + 0.55)}
    cfg.events.reset_base.params["velocity_range"] = {}
    with launch_simulation(cfg, {"visualizer": ["none"], "device": cfg.sim.device}):
        env = gym.make(name, cfg=cfg)
        try:
            if args.evaluate:
                evaluate(Task(env, args), args)
            else:
                run(env, args)
        finally:
            env.close()


if __name__ == "__main__":
    main()
