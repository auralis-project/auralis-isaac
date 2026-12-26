"""Isaac Lab sensor for batched microphone arrays."""

from dataclasses import MISSING, dataclass

import torch
import warp as wp
from isaaclab.sensors import SensorBase, SensorBaseCfg
from isaaclab.utils import configclass

from .g1 import RobotAudio


@dataclass
class MicrophoneData:
    waveform: torch.Tensor
    sample_rate: int


class Microphone(SensorBase):
    """Render one continuous block per control step."""

    _audio = None

    def _initialize_impl(self):
        super()._initialize_impl()
        self._elapsed = 0.0

    def bind(self, env, signal):
        """Bind a callback returning room positions and dry audio for each batch."""
        cfg = self.cfg
        if not self.is_initialized or env.num_envs != self._num_envs:
            raise ValueError("Initialize the scene and match its environment count before binding")
        if cfg.update_period and abs(cfg.update_period - env.step_dt) > 1.0e-7:
            raise ValueError("Use the control step as the microphone period")
        self._audio = RobotAudio(
            env,
            cfg.field,
            cfg.device_ir,
            slots=cfg.slots,
            asset=cfg.asset,
            link=cfg.link,
            emitters=cfg.emitters,
            calibration=cfg.calibration,
            neighbors=cfg.neighbors,
            ambisonic_order=cfg.ambisonic_order,
        )
        sensor = self._audio.sensor
        self._data = MicrophoneData(
            sensor.offsets.new_zeros(env.num_envs, sensor.channels, sensor.block), sensor.fs
        )
        self._env, self._signal, self._elapsed = env, signal, 0.0
        return self

    @property
    def data(self):
        if self._audio is None:
            raise RuntimeError("Call bind(env, signal) after initialization")
        return self._data

    def reset(self, env_ids=None, env_mask=None):
        super().reset(env_ids, env_mask)
        if self._audio is None:
            return
        if env_mask is not None:
            env_ids = wp.to_torch(env_mask).nonzero().flatten()
        elif isinstance(env_ids, wp.array):
            env_ids = wp.to_torch(env_ids).long()
        if env_ids is None:
            env_ids = slice(None)
            self._elapsed = 0.0
        self._audio.reset(env_ids)
        self._data.waveform[env_ids] = 0.0

    def update(self, dt, force_recompute=False):
        if self._audio is None or not self.is_initialized:
            return
        super().update(dt, force_recompute=False)
        self._elapsed += dt
        while self._elapsed + 1.0e-9 >= self._env.step_dt:
            self._update_buffers_impl(self._ALL_ENV_MASK)
            self._elapsed -= self._env.step_dt

    def _update_buffers_impl(self, env_mask):
        positions, dry = self._signal(self._env)
        self._data.waveform.copy_(self._audio.observe(positions, dry))


@configclass
class MicrophoneCfg(SensorBaseCfg):
    """Add this entry to an InteractiveSceneCfg."""

    class_type: type = Microphone
    field: str = MISSING
    device_ir: str = MISSING
    link: str = MISSING
    asset: str = "robot"
    slots: int = 1
    neighbors: int | None = None
    ambisonic_order: int = 2
    emitters: tuple = ()
    calibration: str | None = None
