"""Attach microphones to Isaac Lab robots."""

import math
from pathlib import Path

import numpy as np
import torch

from .assets import device_rate
from .spatial import SpatialSensor, rotation


def motor_stream(sensor, count):
    """Render direct sound from moving motors."""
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
    """Filter each microphone after mixing."""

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
    """Render room-local sources on a moving link."""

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
        ambisonic_order=2,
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
            field,
            device_ir,
            env.num_envs,
            slots,
            round(samples),
            env.device,
            neighbors=neighbors,
            ambisonic_order=ambisonic_order,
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
            raise ValueError("G1 requires four microphones")
        if Path(device_ir).suffix.lower() == ".sofa":
            if (
                not Path(device_ir).with_suffix(".mount.json").exists()
                and kwargs.get("mount") is None
            ):
                raise ValueError("G1 requires a mount manifest or explicit mount")
            if list(self.sensor.drtf.names) != ["front", "left", "rear", "right"]:
                raise ValueError("Expected G1 channel order front, left, rear, right")
