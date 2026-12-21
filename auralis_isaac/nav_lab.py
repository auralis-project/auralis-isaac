"""Close the loop from acoustic room decisions to G1 velocity commands in Newton."""

import argparse
import json
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from torch import nn

from .nav import Listening, accumulate, emitters, network
from .spatial import rotation


def walk_policy(path, device):
    if path.name == "policy.pt":
        return torch.jit.load(str(path), map_location=device).eval()
    state = torch.load(path, map_location=device, weights_only=True)["actor_state_dict"]
    actor = nn.Sequential(
        nn.Linear(123, 256),
        nn.ELU(),
        nn.Linear(256, 128),
        nn.ELU(),
        nn.Linear(128, 128),
        nn.ELU(),
        nn.Linear(128, 37),
    )
    actor.load_state_dict(
        {k.removeprefix("mlp."): v for k, v in state.items() if k.startswith("mlp.")}
    )
    return actor.to(device).eval()


def steer(delta, yaw):
    """Body-frame forward, lateral and yaw rates for a planar waypoint."""
    x, y = delta.unbind(1)
    forward = x * yaw.cos() + y * yaw.sin()
    lateral = y * yaw.cos() - x * yaw.sin()
    angle = torch.atan2(lateral, forward)
    return torch.stack(
        (
            (1.6 * forward).clamp(0, 0.7),
            (1.3 * lateral).clamp(-0.36, 0.36),
            (1.8 * angle).clamp(-1, 1),
        ),
        1,
    )


def configure(cfg, folder, temp):
    from isaaclab.assets import AssetBaseCfg
    from isaaclab.sim import UsdFileCfg

    from .usd import load_usd

    scene = load_usd(folder / "apartment.usdc")
    if scene.metadata != json.loads((folder / "field.scene.json").read_text()):
        raise ValueError("Mismatched apartment and acoustic probes")
    scene.parts = [p for p in scene.parts if p.name != "shell_floor"]
    collision = Path(temp) / "collisions.usdc"
    scene.save(collision)
    cfg.sim.physics.solver_cfg.nconmax = 48
    cfg.sim.physics.solver_cfg.njmax = 192
    bounds = torch.tensor([p.vertices.tolist() for p in scene.parts]).reshape(-1, 3)
    span = (bounds.amax(0) - bounds.amin(0)).max().item()
    cfg.scene.env_spacing = max(scene.metadata.get("size", [span])) * 2 + 1
    cfg.scene.apartment = AssetBaseCfg(
        prim_path="{ENV_REGEX_NS}/Apartment",
        spawn=UsdFileCfg(usd_path=str(collision)),
        init_state=AssetBaseCfg.InitialStateCfg(pos=tuple(-x for x in scene.metadata["robot"])),
    )
    cfg.events.reset_base.params["pose_range"] = {}
    cfg.events.reset_base.params["velocity_range"] = {}
    cfg.observations.policy.enable_corruption = False


@torch.no_grad()
def trial(env, args, listener, net, actor, mode):
    base = env.unwrapped
    n, device = base.num_envs, base.device
    robot = base.scene["robot"]
    head = robot.body_names.index("head_link")
    obs, _ = env.reset(seed=args.seed)
    gen = torch.Generator(device=device).manual_seed(args.seed)
    goal = 1 + torch.arange(n, device=device) % 3
    _, noise, gain = emitters(n, device, gen, goal)
    stream = None
    if args.continuous:
        from .continuous import Continuous

        stream = Continuous(base, args, listener.sources[torch.stack([goal, noise], 1)], gain, gen)
    node = torch.zeros_like(goal)
    stopped = torch.zeros_like(goal, dtype=torch.bool)
    failed = stopped.clone()
    posterior = torch.zeros(n, 4, device=device)
    first = torch.full_like(goal, -1)
    listens = torch.zeros_like(goal)
    clips = []
    origin = listener.nodes[0, :2]
    trace = []
    steps = torch.zeros_like(goal)
    for tick in range(args.steps + 1):
        data = robot.data
        xy = data.root_link_pos_w.torch[:, :2] - base.scene.env_origins[:, :2] + origin
        forward = rotation(data.root_link_quat_w.torch)[:, :2, 0]
        yaw = torch.atan2(forward[:, 1], forward[:, 0])
        if stream is not None and tick < args.steps:
            block = stream.step()
            if not (failed[0] | stopped[0]):
                clips.append(block[0].clone())
        if tick % 6 == 0:
            arrival = (xy - listener.nodes[node, :2]).norm(dim=1) < 0.22
            listen = arrival & ~(failed | stopped)
            if listen.any() and (stream is None or tick >= 12):
                quat = data.body_link_quat_w.torch[:, head]
                heading = rotation(quat)[:, :2, 0]
                angle = torch.atan2(heading[:, 1], heading[:, 0])
                # Probe the array at the reached map node, with the articulated head rotation.
                audio = (
                    listener.listen(node, goal, noise, angle, gain, gen, quat=quat)
                    if stream is None
                    else stream.window.clone()
                )
                if mode == "mute":
                    audio.zero_()
                if stream is None and listen[0]:
                    clips.append(audio[0].clone())
                posterior = torch.where(
                    listen[:, None], accumulate(net, posterior, audio, angle, node), posterior
                )
                choice = goal if mode == "oracle" else posterior.argmax(1)
                first = torch.where(listen & (listens == 0), choice, first)
                listens += listen.long()
                stopped |= listen & (node == choice)
                node = torch.where(listen, listener.hops[node, choice], node)
            trace.append(torch.stack([*xy.unbind(1), yaw, node, failed, stopped], 1))
        active = ~(stopped | failed)
        if tick == args.steps or not active.any():
            break
        delta = listener.nodes[node, :2] - xy
        command = steer(delta, yaw)
        if stream is not None and tick < 12:
            command.zero_()
        inputs = obs["policy"].clone()
        if inputs.shape != (n, 123):
            raise ValueError("Unexpected G1 observation layout")
        inputs[:, 9:12] = torch.where(active[:, None], command, 0.0)
        obs, _, term, trunc, _ = env.step(actor(inputs))
        failed |= active & (term | trunc)
        if stream is not None and (term | trunc).any():
            stream.reset(term | trunc)
        steps += active.long()
    trace = torch.stack(trace)
    # Score the first stop. Other environments may continue stepping after it.
    t = trace[:, :, 5].argmax(0)
    end = trace[t, torch.arange(n, device=device), :2]
    distance = (end - listener.sources[goal, :2]).norm(dim=1)
    success = stopped & ~failed & (node == goal) & (distance < 0.65)
    if clips:
        import wave

        audio = torch.cat(clips, 1)
        pcm = (audio / audio.abs().max().clamp_min(1e-10) * 30000).short().T.cpu().numpy()
        with wave.open(str(args.out / (mode + ".wav")), "wb") as wav:
            wav.setparams((4, 2, 16000, 0, "NONE", "NONE"))
            wav.writeframes(pcm.astype("<i2").tobytes())
    blocked = ~listener.visible[goal, 0]
    torch.save(
        {
            "trace": trace.cpu(),
            "goal": goal.cpu(),
            "noise": noise.cpu(),
            "success": success.cpu(),
            "first": first.cpu(),
            "listens": listens.cpu(),
            "occluded": blocked.cpu(),
            "steps": steps.cpu(),
            "failed": failed.cpu(),
        },
        args.out / (mode + ".pt"),
    )
    return {
        **(stream.metrics() if stream is not None else {}),
        "episodes": n,
        "success": int(success.sum()),
        "resets": int(failed.sum()),
        "first_correct": int((first == goal).sum()),
        "occluded": int(blocked.sum()),
        "occluded_success": int((blocked & success).sum()),
        "mean_seconds": float(steps.float().mean() * base.step_dt),
        "wrong_stops": int((stopped & ~success).sum()),
        "timeouts": int((~failed & ~stopped).sum()),
        "by_room": [int((success & (goal == i)).sum()) for i in [1, 2, 3]],
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--scene", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--walk", type=Path, default=Path("runs/phase6/gait/model_300.pt"))
    p.add_argument("--rooms", type=Path, required=True)
    p.add_argument("--usd", type=Path, default=Path("runs/g1/robot.usd"))
    p.add_argument("--device-ir", default="runs/g1-bem.sofa")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--num-envs", type=int, default=48)
    p.add_argument("--steps", type=int, default=1200)
    p.add_argument("--continuous", action="store_true")
    p.add_argument("--motor-gain", type=float, default=0.003)
    p.add_argument(
        "--modes",
        nargs="+",
        choices=["trained", "oracle", "mute"],
        default=["trained", "oracle", "mute"],
    )
    args = p.parse_args()
    if args.out.exists() or min(args.num_envs, args.steps) < 1:
        p.error("Choose a new directory and positive counts")
    with simulation(args) as env:
        device = env.unwrapped.device
        listener = Listening(args.scene, args.device_ir, args.num_envs, device)
        net = network().to(device).eval()
        net.load_state_dict(torch.load(args.rooms, map_location=device, weights_only=True))
        actor = walk_policy(args.walk, device)
        args.out.mkdir(parents=True)
        (args.out / "config.json").write_text(json.dumps(vars(args), default=str, indent=2))
        results = {}
        for mode in args.modes:
            results[mode] = trial(env, args, listener, net, actor, mode)
            print(mode, results[mode], flush=True)
            (args.out / "metrics.json").write_text(json.dumps(results, indent=2) + "\n")


@contextmanager
def simulation(args):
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
    cfg.episode_length_s = args.steps * 0.02 + 1
    cfg.scene.robot.spawn.usd_path = str(args.usd.resolve(strict=True))
    with TemporaryDirectory() as temp:
        configure(cfg, args.scene, temp)
        with launch_simulation(cfg, {"visualizer": ["none"], "device": cfg.sim.device}):
            env = gym.make(name, cfg=cfg)
            try:
                yield env
            finally:
                env.close()


if __name__ == "__main__":
    main()
