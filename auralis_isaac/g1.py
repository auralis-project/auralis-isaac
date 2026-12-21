"""Kitless Isaac Lab 3 G1 microphone observations and Newton smoke run."""

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch

from .assets import device_rate
from .spatial import SpatialSensor, rotation


def motor_stream(sensor, count):
    """An anechoic unit impulse supplies a direct-only path for moving emitters."""
    import auralis as au

    # Align one reference pulse to an integer sample beyond the 3 m motor range.
    # IDW with one node retains the actual moving vector for delay and bearing.
    delay = math.ceil(3 * sensor.fs / 344)
    ir = np.zeros((1, 1, delay + 1, 9), dtype=np.float32)
    # A recorded plane wave needs all nine components for exact subtraction.
    from auralis.engine.rendering.ir_synthesis import sh_sn3d

    ir[0, 0, delay] = sh_sn3d(np.array([[1.0, 0.0, 0.0]]), 2)[0]
    room = au.AcousticField(
        [[delay * 344 / sensor.fs, 0, 0]],
        [[0.0, 0.0, 0.0]],
        ir,
        sensor.fs,
        344.0,
        np.empty((0, 4)),
        {},
    )
    return au.AcousticSensor(
        room,
        sensor.drtf,
        batch_size=sensor.count,
        num_sources=count,
        device_id=str(sensor.offsets.device),
        block_size=sensor.block,
        cuda_graph=sensor.graph,
        hybrid=True,
        ambisonic_order=2,
        direct_window=(1, 2),
        neighbors=1,
        crossfade=False,
    )


class JointMotors:
    """Synthetic gear harmonics and direct propagation from moving links."""

    def __init__(self, sensor, gain, count=2):
        self.fs = sensor.fs
        self.block = sensor.block
        self.gain = gain

        self.phase = sensor.offsets.new_zeros(sensor.count, count)
        self.speed = torch.zeros_like(self.phase)
        self.t = torch.arange(self.block, device=self.phase.device) / self.fs
        self.stream = motor_stream(sensor, count)
        self.origin = self.phase.new_zeros(sensor.count, 3)
        self.identity = self.phase.new_tensor([0, 0, 0, 1]).expand(sensor.count, 4)

    def reset(self, ids):
        self.phase[ids] = 0
        self.stream.reset(ids)
        self.speed[ids] = 0

    def render(self, velocity, relative):
        speed = velocity.abs().clamp_max(20.0)
        ramp = self.t * (self.fs / self.block)
        speed_block = torch.lerp(self.speed[..., None], speed[..., None], ramp)
        phase = self.phase[..., None] + torch.cumsum(
            (130 + 55 * speed_block) * (2 * math.pi / self.fs), -1
        )
        self.phase.copy_((phase[..., -1]) % (2 * math.pi))
        self.speed.copy_(speed)
        signal = (torch.sin(phase) + 0.25 * torch.sin(2 * phase)) * speed_block * self.gain
        d = relative.norm(dim=-1, keepdim=True).clamp_min(0.1)
        return self.stream.step(relative, self.origin, self.identity, signal / d)


class MicrophoneFIR:
    """Optional causal transducer/electronics responses, after acoustic mixing."""

    def __init__(self, path, sensor):
        with np.load(path) as data:
            if int(data["fs"]) != sensor.fs:
                raise ValueError("Calibration and renderer sampling rates differ")
            fir = sensor.offsets.new_tensor(data["fir"])
        if fir.ndim != 2 or fir.size(0) != sensor.channels or fir.size(1) < 1:
            raise ValueError("Expected FIR taps [channels, samples]")
        if not fir.isfinite().all() or not fir.abs().amax(1).gt(0).all():
            raise ValueError("Invalid microphone FIR")
        self.block = sensor.block
        self.n = self.block + fir.size(1) - 1
        self.response = torch.fft.rfft(fir, n=self.n)
        self.history = fir.new_zeros(sensor.count, sensor.channels, fir.size(1) - 1)

    def reset(self, ids):
        self.history[ids] = 0

    def __call__(self, audio):
        window = torch.cat((self.history, audio), -1)
        self.history.copy_(window[..., self.block :])
        y = torch.fft.irfft(torch.fft.rfft(window) * self.response, n=self.n)
        return y[..., -self.block :]


class RobotAudio:
    """Attach the array to one moving link. Inputs are in each acoustic room's local frame."""

    def __init__(
        self,
        env,
        field,
        device_ir,
        slots=2,
        motor_gain=0.003,
        mount=None,
        calibration=None,
        *,
        link,
        emitters=(),
        asset="robot",
        neighbors=None,
    ):
        self.scene = env.scene
        self.asset = asset
        robot = self.scene[self.asset]
        self.head = robot.body_names.index(link)
        self.links = [robot.body_names.index(body) for body, joint in emitters]
        self.joints = [robot.joint_names.index(joint) for body, joint in emitters]
        samples = device_rate(device_ir) * env.step_dt
        if abs(samples - round(samples)) > 1e-5:
            raise ValueError("Control step must contain an integer number of samples")
        self.sensor = SpatialSensor(
            field, device_ir, env.num_envs, slots, round(samples), env.device, neighbors=neighbors
        )
        self.motors = JointMotors(self.sensor, motor_gain, len(emitters)) if emitters else None
        self.mics = MicrophoneFIR(calibration, self.sensor) if calibration else None
        self.mount = self.sensor.mount if mount is None else self.sensor.offsets.new_tensor(mount)
        self.origin = self.mount.new_tensor(self.sensor.scene.get("robot", [3.5, 3.0, 0.0]))

    def reset(self, ids=slice(None)):
        self.sensor.reset(ids)
        if self.motors is not None:
            self.motors.reset(ids)
        if self.mics is not None:
            self.mics.reset(ids)

    @torch.no_grad()
    def observe(self, sources, dry):
        data = self.scene[self.asset].data
        xyz = data.body_link_pos_w.torch
        q = data.body_link_quat_w.torch[:, self.head]
        rot = rotation(q)
        center = xyz[:, self.head] + (rot @ self.mount)
        pos = center - self.scene.env_origins + self.origin
        self.mic_positions = pos[:, None] + self.sensor.offsets @ rot.transpose(1, 2)
        audio = self.sensor.render(pos, q, sources, dry)
        if self.motors is None:
            return self.mics(audio) if self.mics is not None else audio
        relative = (xyz[:, self.links] - center[:, None]) @ rot
        self.motor_audio = self.motors.render(data.joint_vel.torch[:, self.joints], relative)
        mixed = audio + self.motor_audio
        return self.mics(mixed) if self.mics is not None else mixed


class G1Audio(RobotAudio):
    def __init__(self, env, field, device_ir, *args, **kwargs):
        emitters = [(f"{side}_knee_link", f"{side}_knee_joint") for side in ("left", "right")]
        super().__init__(
            env, field, device_ir, *args, link="head_link", emitters=emitters, **kwargs
        )
        if self.sensor.channels != 4:
            raise ValueError("G1 policy requires four microphones")
        if Path(device_ir).suffix.lower() == ".sofa":
            if (
                not Path(device_ir).with_suffix(".mount.json").exists()
                and kwargs.get("mount") is None
            ):
                raise ValueError("G1 requires a mount manifest or explicit mount")
            if list(self.sensor.drtf.names) != ["front", "left", "rear", "right"]:
                raise ValueError("Expected G1 channel order front, left, rear, right")


def balance(robot, action):
    """Keep the projected centre of mass near the midpoint of the ankles."""
    data = robot.data
    feet = [robot.body_names.index(side + "_ankle_roll_link") for side in ("left", "right")]
    centre = data.body_link_pos_w.torch[:, feet].mean(1)
    mass = data.body_mass.torch.reshape(len(action), -1, 1)
    weights = mass / mass.sum(1, keepdim=True)
    offset = ((data.body_com_pos_w.torch - centre[:, None]) * weights).sum(1)
    speed = (data.body_com_lin_vel_w.torch * weights).sum(1)
    horizontal = 14 * offset[:, :2] + 3.2 * speed[:, :2]
    axes = rotation(data.root_link_quat_w.torch)[:, :2, :2]
    torque = (horizontal[:, None] @ axes).squeeze(1)
    pitch = (torque[:, 0] - 0.2).clamp(-0.85, 0.85)
    roll = (-torque[:, 1]).clamp(-0.4, 0.4)
    for side in ("left", "right"):
        action[:, robot.joint_names.index(side + "_ankle_pitch_joint")] = pitch * 2
        action[:, robot.joint_names.index(side + "_ankle_roll_joint")] = roll * 2


def trial(env, args):
    from .lab import AcousticG1

    base = env.unwrapped
    robot = base.scene["robot"]
    print("G1", base.num_envs, base.step_dt, len(robot.joint_names), flush=True)
    action = torch.zeros(env.action_space.shape, device=base.device)
    dry = action.new_empty(args.num_envs, 2, round(16000 * base.step_dt))
    sources = dry.new_tensor([[1.25, 2.4, 1.3], [1.8, 3.8, 1.65]]).repeat(args.num_envs, 1, 1)
    if args.apartment:
        sources[:] = dry.new_tensor(args.emitter)
        sources[:, 1, 1] += 0.1
    centre_x = sources[:, 0, 0].clone()

    offset = torch.arange(dry.size(-1), device=base.device)

    def signal(clock, block):
        sources[:, 0, 0] = centre_x + (0.1 if args.apartment else 0.2) * torch.sin(
            2 * math.pi * clock / 16000
        )
        t = (clock[:, None] + offset) / 16000
        # A sweeping beacon moves independently of a quieter stationary broadband source.
        dry[:, 0] = torch.sin(2 * math.pi * 740 * t + 90 * torch.sin(2 * math.pi * 3 * t))
        dry[:, 1].normal_(std=0.12)
        return sources, dry

    env = AcousticG1(
        env,
        args.field,
        args.device_ir,
        signal,
        motor_gain=args.motor_gain,
        calibration=args.calibration,
    )
    audio = env.audio
    sensor = audio.sensor
    obs, _ = env.reset()
    assert obs["microphones"].shape == env.observation_space["microphones"].shape
    recording = []
    bounds = []
    resets = dry.new_zeros(())
    clipped = dry.new_zeros(())
    total = dry.new_zeros(())
    motors = dry.new_zeros(())
    initial = robot.data.joint_pos.torch.clone()
    with torch.inference_mode():
        for i in range(args.steps + 5):
            if i == 5:
                torch.cuda.synchronize()
                if args.sync:
                    torch.distributed.barrier()
                start = time.perf_counter()
            if not args.passive:
                balance(robot, action)
            obs, _, terminated, truncated, _ = env.step(action)
            bounds.append(audio.mic_positions.mean(1))
            resets += (terminated | truncated).sum()
            if args.record:
                recording.append(obs["microphones"][0].clone())
            total += obs["microphones"].square().mean()
            motors += audio.motor_audio.square().mean()
            clipped += sensor.outside.any(-1).float().mean()
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - start
    if recording:
        import wave

        samples = torch.cat(recording, dim=-1).T
        with wave.open(args.record, "wb") as stream:
            stream.setparams((4, 2, sensor.fs, 0, "NONE", "NONE"))
            stream.writeframes(
                (samples * 30000 / samples.abs().amax().clamp_min(1e-8))
                .short()
                .cpu()
                .numpy()
                .astype("<i2")
                .tobytes()
            )
    delta = (robot.data.joint_pos.torch - initial).abs().max().item()
    locations = torch.cat(bounds)
    if not (torch.isfinite(total) and total > 0 and delta > 0):
        raise RuntimeError("Invalid physics or audio")
    print(
        "RESULT",
        {
            "envs": args.num_envs,
            "steps": args.steps,
            "shape": list(obs["microphones"].shape),
            "step_ms": elapsed * 1000 / args.steps,
            "joint_delta": delta,
            "minimum_xyz": locations.amin(0).tolist(),
            "maximum_xyz": locations.amax(0).tolist(),
            "audio_rms": (total / (args.steps + 5)).sqrt().item(),
            "motor_rms": (motors / (args.steps + 5)).sqrt().item(),
            "clipped_fraction": clipped.item() / (args.steps + 5),
            "resets": int(resets.item()),
            "peak_gib": torch.cuda.max_memory_allocated() / 2**30,
        },
        flush=True,
    )


def configure_apartment(cfg, args, directory):
    import numpy as np
    from isaaclab.assets import AssetBaseCfg
    from isaaclab.sim import UsdFileCfg

    from .field import fingerprint
    from .usd import load_usd

    scene = load_usd(args.apartment)
    with np.load(args.field) as field:
        if scene.metadata.get("kind") != "apartment" or fingerprint(scene) != str(
            field["geometry"]
            if "geometry" in field
            else json.loads(Path(args.field).with_suffix(".scene.json").read_text()).get("geometry")
        ):
            raise ValueError("The apartment and baked acoustic field must match")
    args.emitter = scene.metadata["source"]
    start = scene.metadata["robot"]
    # The velocity task already supplies the ground plane.
    scene.parts = [p for p in scene.parts if p.name != "shell_floor"]
    collision = Path(directory) / "collisions.usdc"
    scene.save(collision)
    cfg.sim.physics.solver_cfg.nconmax = 48
    cfg.sim.physics.solver_cfg.njmax = 192
    cfg.events.reset_base.params["pose_range"] = {"yaw": (-math.pi, math.pi)}
    cfg.scene.env_spacing = max(scene.metadata["size"]) * 2 + 1
    cfg.scene.apartment = AssetBaseCfg(
        prim_path="{ENV_REGEX_NS}/Apartment",
        spawn=UsdFileCfg(usd_path=str(collision)),
        init_state=AssetBaseCfg.InitialStateCfg(pos=tuple(-x for x in start)),
    )


def main():
    from tempfile import TemporaryDirectory

    with TemporaryDirectory() as directory:
        run(directory)


def run(directory):
    import warp as wp

    wp.config.enable_backward = False
    import gymnasium as gym
    from isaaclab.app import launch_simulation
    from isaaclab_tasks.utils import resolve_task_config

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("field")
    p.add_argument("device_ir")
    p.add_argument("--num-envs", type=int, default=8)
    p.add_argument("--steps", type=int, default=10)
    p.add_argument("--motor-gain", type=float, default=0.003)
    p.add_argument("--calibration", type=Path)
    p.add_argument("--record")
    p.add_argument("--passive", action="store_true", help="Disable ankle corrections")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--usd")
    p.add_argument("--apartment", type=Path)
    p.add_argument(
        "--random-velocity",
        action="store_true",
        help="Keep the task's randomized initial velocities",
    )
    p.add_argument("--sync", type=Path)
    p.add_argument("--rank", type=int, default=0)
    p.add_argument("--world-size", type=int, default=1)
    args = p.parse_args()
    if args.steps < 1 or args.num_envs < 1:
        p.error("Expected positive step and environment counts")
    task = "Isaac-Velocity-Flat-G1"
    cfg, _ = resolve_task_config(task, "", overrides=[])
    cfg.scene.num_envs = args.num_envs
    cfg.sim.device = "cuda:0"
    cfg.seed = args.seed
    if not args.random_velocity:
        cfg.events.reset_base.params["velocity_range"] = {}
    if args.usd:
        cfg.scene.robot.spawn.usd_path = str(Path(args.usd).resolve(strict=True))
    if args.apartment:
        configure_apartment(cfg, args, directory)
    if args.sync:
        torch.distributed.init_process_group(
            "gloo",
            init_method=args.sync.resolve().as_uri(),
            rank=args.rank,
            world_size=args.world_size,
        )
    with launch_simulation(cfg, {"visualizer": ["none"], "device": cfg.sim.device}):
        env = gym.make(task, cfg=cfg)
        try:
            trial(env, args)
        finally:
            env.close()
            if args.sync:
                torch.distributed.destroy_process_group()


if __name__ == "__main__":
    main()
