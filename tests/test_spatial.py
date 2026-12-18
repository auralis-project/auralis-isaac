"""Numerical checks for moving microphones, acoustic sources and joint noise."""

import itertools

import numpy as np
import pytest
import torch

from auralis_isaac.g1 import JointMotors
from auralis_isaac.spatial import Grid, SpatialSensor, harmonics, rotation


@pytest.fixture
def scene(tmp_path):
    field = tmp_path / "field.npz"
    device = tmp_path / "device.npz"
    src = np.array(list(itertools.product([0.0, 1.0], repeat=3)))
    rcv = src + [2.0, 0, 0]
    h = np.zeros((8, 8, 9, 180), np.float32)
    for i, s in enumerate(src):
        for j, r in enumerate(rcv):
            delta = s - r
            distance = np.linalg.norm(delta)
            h[i, j, :, round(distance * 16000 / 344)] = harmonics(
                torch.tensor(delta / distance)
            ).numpy()
    np.savez(field, sources=src, receivers=rcv, ir=h, fs=16000)
    decoder = np.zeros((4, 9, 128), np.float32)
    decoder[:, 0, 0] = 1
    decoder[0, 3, 0] = 1
    decoder[1, 1, 0] = 1
    decoder[2, 3, 0] = -1
    decoder[3, 1, 0] = -1
    directions = np.random.default_rng(42).standard_normal((24, 3))
    directions /= np.linalg.norm(directions, axis=1, keepdims=True)
    np.savez(
        device,
        decoder=decoder,
        latency=0,
        fs=16000,
        directions=directions,
        offsets=np.zeros((4, 3)),
    )
    return field, device


def test_interpolation():
    points = np.array(list(itertools.product([0.0, 1.0], repeat=3)))
    grid = Grid(points, points, "cpu")
    xy = torch.rand(30, 6)
    xy[0, 0] = 2
    ids, w, out, bounded = grid.locate(xy)
    table = torch.tensor(list(itertools.product([0.0, 1.0], repeat=6)))
    torch.testing.assert_close((table[ids] * w[..., None]).sum(1), bounded)
    assert out.sum() == 1 and out[0]
    torch.testing.assert_close(bounded, xy.clamp_max(1))


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_convolution_rotation_and_reset(scene, device):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    sensor = SpatialSensor(*scene, 3, slots=2, block=64, device=device, chunk=2)
    src = torch.zeros(3, 2, 3, device=device)
    pos = src[:, 0].clone()
    pos[:, 0] = 2
    q = src.new_tensor([[0, 0, 0, 1], [0, 0, 1, 1], [0, 0, 0, 1]])
    x = src.new_zeros(3, 2, 64)
    x[:, :, 0] = 1.0
    y = sensor.render(pos, q, src, x)
    assert y.abs().max() < 1e-4
    sensor.reset([2])
    y = sensor.render(pos, q, src, x * 0)
    torch.testing.assert_close(
        y[:, :, 29], x.new_tensor([[0, 2, 4, 2], [2, 4, 2, 0], [0, 0, 0, 0]]), atol=2e-5, rtol=1e-5
    )
    assert y[2].abs().max() == 0


def test_rotation_and_motion(scene):
    sensor = SpatialSensor(*scene, 1, slots=1, block=64)
    q = torch.tensor([[0.1, 0.2, 0.3, 0.9]])
    d = torch.nn.functional.normalize(torch.randn(1, 3))
    matrix = sensor.projection @ harmonics(sensor.directions @ rotation(q))
    torch.testing.assert_close(
        harmonics(d) @ matrix[0], harmonics((d[:, None] @ rotation(q))[:, 0])
    )
    pos = torch.tensor([[2.1, 0.2, 0.4]])
    src = torch.tensor([[[0.3, 0.5, 0.5]]])
    a, _ = sensor.filters(pos, q, src)
    b, _ = sensor.filters(pos + 0.00001, q, src + 0.00002)
    assert 0 < (a - b).abs().mean() < 0.01


def test_motors(scene):
    sensor = SpatialSensor(*scene, 2, block=80)
    motors = JointMotors(sensor, 0.01)
    p = torch.tensor([[[0, 0.1, -0.8], [0, -0.1, -0.8]]]).repeat(2, 1, 1)
    v = torch.tensor([[1.0, 2.0], [0, 0]])
    audio = motors.render(v, p)
    assert audio[0].abs().max() > 0 and audio[1].abs().max() == 0
    motors.reset([0])
    torch.testing.assert_close(audio, motors.render(v, p))


def test_gym_observation_and_partial_reset(scene):
    from types import SimpleNamespace

    import gymnasium as gym

    from auralis_isaac.lab import AcousticG1

    class Task(gym.Env):
        num_envs = 2
        device = "cpu"
        step_dt = 0.02
        single_observation_space = gym.spaces.Dict({"policy": gym.spaces.Box(-1, 1, (3,))})

        def reset(self, **kwargs):
            return {"policy": torch.zeros(2, 3)}, {}

        def step(self, action):
            return (
                self.reset()[0],
                torch.zeros(2),
                torch.tensor([True, False]),
                torch.zeros(2, dtype=torch.bool),
                {},
            )

    class Scene(dict):
        env_origins = torch.tensor([[0.0, 0.0, 0.0], [8.0, 0.0, 0.0]])

    pos = torch.tensor([[-1.0, -2.5, 0.5], [-1.0, -2.4, -0.2], [-1.0, -2.6, -0.2]])
    data = SimpleNamespace(
        body_link_pos_w=SimpleNamespace(torch=pos + Scene.env_origins[:, None]),
        body_link_quat_w=SimpleNamespace(torch=torch.tensor([0.0, 0.0, 0.0, 1.0]).repeat(2, 3, 1)),
        joint_vel=SimpleNamespace(torch=torch.zeros(2, 2)),
    )
    env = Task()
    env.scene = Scene(
        robot=SimpleNamespace(
            data=data,
            body_names=["head_link", "left_knee_link", "right_knee_link"],
            joint_names=["left_knee_joint", "right_knee_joint"],
        )
    )

    def signal(clock, block):
        return torch.zeros(2, 1, 3), torch.ones(2, 1, block)

    wrapper = AcousticG1(env, *scene, signal, slots=1, mount=(0, 0, 0))
    first, _ = wrapper.reset()
    obs, *_ = wrapper.step(None)
    assert wrapper.observation_space["microphones"].shape == (2, 4, 320)
    assert wrapper.clock.tolist() == [320, 640]
    torch.testing.assert_close(first["microphones"][0], obs["microphones"][0])
    assert not torch.allclose(first["microphones"][1], obs["microphones"][1])
    assert not wrapper.audio.sensor.outside.any()


@pytest.mark.parametrize("backend", ["cpu", "cuda"])
def test_dense_direct_and_room_tail(scene, backend):
    if backend == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    field, device = scene
    with np.load(field) as f:
        room = dict(f)
    room["ir"][:, :, 0, 160] = 0.3
    np.savez(field, **room)
    with np.load(device) as d:
        data = dict(d)
    data["directions"][:2] = [[-1, 0, 0], [0, 1, 0]]
    response = np.zeros((4, 24, 128), np.float32)
    response[2, 0, 3] = 1
    response[1, 1, 5] = 1
    np.savez(device, **data, direct_lookup=True, response=response)
    sensor = SpatialSensor(field, device, 2, slots=1, block=192, device=backend)
    src = torch.zeros(2, 1, 3, device=backend)
    pos = src[:, 0].clone()
    pos[:, 0] = 2
    q = src.new_tensor([[0, 0, 0, 1], [0, 0, 1, 1]])
    x = src.new_zeros(2, 1, 192)
    x[:, :, 0] = 1
    y = sensor.render(pos, q, src, x)
    expected = torch.zeros_like(y)
    expected[0, 2, 96] = 1
    expected[1, 1, 98] = 1
    expected[:, :, 160] = 0.3
    torch.testing.assert_close(y, expected, atol=1e-4, rtol=1e-4)


def test_mic_calibration_across_blocks(scene, tmp_path):
    from auralis_isaac.g1 import MicrophoneFIR

    sensor = SpatialSensor(*scene, 2, block=8)
    path = tmp_path / "mic.npz"
    np.savez(path, fs=16000, fir=np.diag([1, 2, 3, 4]))
    mics = MicrophoneFIR(path, sensor)
    x = torch.zeros(2, 4, 8)
    x[:, :, -1] = 1
    y = mics(x)
    torch.testing.assert_close(y[:, :, -1], torch.tensor([[1.0, 0, 0, 0]]).repeat(2, 1))
    mics.reset([1])
    z = mics(torch.zeros_like(x))
    expected = torch.zeros_like(z)
    expected[0, 1:, :3] = torch.diag(torch.tensor([2.0, 3.0, 4.0]))
    torch.testing.assert_close(z, expected)
    np.savez(path, fs=48000, fir=np.eye(4))
    with pytest.raises(ValueError, match="sampling rates"):
        MicrophoneFIR(path, sensor)


def test_device_validation_excludes_probes(scene):
    from auralis_isaac.check_device import compare

    _, path = scene
    with np.load(path) as d:
        data = dict(d)
    data["geometry"] = "test"
    data["mount"] = np.zeros(3)
    data["response"] = np.ones((4, 24, 128), np.float32)
    data["test_response"] = np.ones((4, 1, 128), np.float32)
    data["test_directions"] = -data["directions"][:1]
    np.savez(path, **data)
    result = compare(path, path)
    assert result["dense_interpolation"]["relative_l2"] < 1e-6
    data["test_directions"] = data["directions"][:1]
    np.savez(path, **data)
    with pytest.raises(ValueError, match="overlap"):
        compare(path, path)
