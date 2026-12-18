"""Check signal timing, poses and shared room geometry."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from auralis_isaac.bake import MATERIALS, OFFSETS
from auralis_isaac.sensor import Microphones


@pytest.fixture
def field(tmp_path):
    path = tmp_path / "field.npz"
    ir = np.zeros((2, 4, 9), dtype=np.float32)
    ir[:, :, 0] = np.arange(1, 9).reshape(2, 4)
    ir[:, :, 6] = 0.5
    np.savez(
        path,
        ir=ir,
        fs=16000,
        source=[2.5, 2.5, 1.2],
        points=[[1, 1, 1.2], [2, 1, 1.2]],
        dims=[4, 4, 3],
        offsets=OFFSETS,
        **MATERIALS,
    )
    return path


def test_stream_and_reset(field):
    sensor = Microphones(field, 2, block=4)
    xy = sensor.points[:, :2]

    def render(x):
        return sensor.render(xy, torch.zeros(2), x)

    x = torch.zeros(2, 4)
    x[:, 0] = 1
    y = render(x)
    torch.testing.assert_close(y[:, :, 0], torch.arange(1, 9).float().reshape(2, 4))
    sensor.reset([0])
    y = render(torch.zeros_like(x))
    torch.testing.assert_close(y[0], torch.zeros_like(y[0]))
    torch.testing.assert_close(y[1, :, 2], torch.full((4,), 0.5))


def test_lab(field):
    sensor = Microphones(field, 2, block=4)

    class Scene(dict):
        env_origins = torch.tensor([[10.0, 0.0, 0.0], [0.0, 20.0, 0.0]])

    q = 2**-0.5
    scene = Scene(
        robot=SimpleNamespace(
            data=SimpleNamespace(
                root_pos_w=Scene.env_origins + sensor.points,
                root_quat_w=torch.tensor([[q, 0.0, 0.0, q], [q, 0.0, 0.0, -q]]),
            )
        )
    )
    y = sensor.from_lab(scene, torch.ones(2, 4))
    torch.testing.assert_close(
        y[:, :, 0], torch.tensor([[2.0, 3.0, 4.0, 1.0], [8.0, 5.0, 6.0, 7.0]])
    )


def test_stage(field):
    from pxr import Usd, UsdGeom

    from auralis_isaac.stage import build

    stage = Usd.Stage.CreateInMemory()
    _, _, yaw = build(stage, field)
    yaw.Set(90.0)
    mic = stage.GetPrimAtPath("/World/Robot/Mic0")
    xyz = UsdGeom.XformCache().GetLocalToWorldTransform(mic).ExtractTranslation()
    np.testing.assert_allclose(xyz, [1, 1.09, 1.2])
    assert (
        stage.GetPrimAtPath("/World/Panel2_0").GetAttribute("auralis:material").Get() == "parquet"
    )


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_reference_convolution(field, device):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    sensor = Microphones(field, 1, device, block=7)
    x = torch.randn(1, 35, device=device)
    output = torch.cat(
        [
            sensor.render(sensor.points[:1, :2], torch.zeros(1, device=device), b)
            for b in x.split(7, dim=-1)
        ],
        dim=-1,
    )
    expected = np.convolve(x.cpu().numpy()[0], np.load(field)["ir"][0, 2])[:35]
    np.testing.assert_allclose(output.cpu().numpy()[0, 2], expected, atol=2e-6)
