"""Gymnasium wrapper for the vectorized Isaac Lab 3 G1 task."""

import gymnasium as gym
import numpy as np
import torch

from .g1 import G1Audio, RobotAudio


class AcousticEnv(gym.Wrapper):
    """Add microphone blocks to observations with Isaac Lab same-step auto-reset.

    The signal callback receives the per-environment sample clock and block size.
    It returns room-space positions [N,S,3] and dry samples [N,S,T].
    """

    sensor_type = RobotAudio

    def __init__(self, env, field, device_ir, signal, **options):
        super().__init__(env)
        base = env.unwrapped
        self.audio = self.sensor_type(base, field, device_ir, **options)
        self.signal = signal
        self.clock = torch.zeros(base.num_envs, dtype=torch.long, device=base.device)
        space = gym.spaces.Box(
            -np.inf, np.inf, (self.audio.sensor.channels, self.audio.sensor.block), np.float32
        )
        self.single_observation_space = gym.spaces.Dict(
            {**base.single_observation_space.spaces, "microphones": space}
        )
        self.observation_space = gym.vector.utils.batch_space(
            self.single_observation_space, base.num_envs
        )

    def _observe(self, obs):
        block = self.audio.sensor.block
        positions, samples = self.signal(self.clock, block)
        microphones = self.audio.observe(positions, samples)
        self.clock += block
        return {**obs, "microphones": microphones}

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        self.audio.reset()
        self.clock.zero_()
        return self._observe(obs), info

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        done = terminated | truncated
        self.audio.reset(done)
        self.clock.masked_fill_(done, 0)
        return self._observe(obs), reward, terminated, truncated, info


class AcousticG1(AcousticEnv):
    sensor_type = G1Audio
