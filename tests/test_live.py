"""Exercise live USD audio without Kit."""

import numpy as np
import pytest
from pxr import Usd, UsdGeom, UsdPhysics
from scipy.io.wavfile import write

from auralis_isaac import AcousticScene
from auralis_isaac.usd import load_usd


@pytest.fixture
def live(tmp_path):
    stage = Usd.Stage.CreateInMemory()
    UsdGeom.SetStageMetersPerUnit(stage, 0.01)
    UsdGeom.SetStageUpAxis(stage, "Y")
    floor = UsdGeom.Cube.Define(stage, "/Room/Concrete")
    floor.AddScaleOp().Set((300, 10, 300))
    UsdGeom.Cube.Define(stage, "/Other")
    mic = UsdGeom.Xform.Define(stage, "/Head")
    mic.AddTranslateOp().Set((0, 100, 0))
    mic.AddRotateYOp().Set(90.0)
    motor = UsdGeom.Cube.Define(stage, "/Room/Motor")
    UsdPhysics.RigidBodyAPI.Apply(motor.GetPrim())
    op = motor.AddTranslateOp()
    op.Set((200, 100, 0))
    op.Set((200, 100, 0), 0)
    op.Set((300, 100, 0), 10)
    path = tmp_path / "input.wav"
    write(path, 8000, np.full((80, 2), 4096, np.int16))
    scene = AcousticScene.from_stage(stage, scope="/Room")
    scene.add_microphone("/Head", offset=(0.1, 0, 0))
    scene.add_source("/Room/Motor", audio=path, loop=False)
    return scene


def test_positions(live):
    s, m = live.positions(5)
    np.testing.assert_allclose(s, [[2.5, 0, 1]])
    np.testing.assert_allclose(m, [[0, 0.1, 1]], atol=1.0e-7)
    room = load_usd(live.stage, scope=live.scope, static_only=True)
    assert len(room.parts) == 1 and room.parts[0].material == "concrete"
    assert len(live.sources[0].clip) == 160
    assert not live.sources[0].samples(160, 20).any()
    with pytest.raises(ValueError):
        live.add_microphone("/missing")
    with pytest.raises(ValueError):
        live.step(-1)


def test_stream(live):
    live.add_microphone("/Head", offset=(-0.1, 0, 0))
    blocks = [live.step(1 / 60) for _ in range(60)]
    assert np.hstack(blocks).shape == (2, 16000)
    assert np.max(np.abs(blocks[0])) > 0
    assert np.max(np.abs(blocks[-1])) < 1.0e-6
    live.reset()
    np.testing.assert_allclose(live.step(0.02), np.hstack(blocks)[:, :320], atol=1.0e-5)
    old = live.field
    live.step(0.02, time=10)
    assert live.field is not old
    live.rebuild()
    assert live.field is None and live.cursor == 0


def test_mix(live, tmp_path):
    clip = tmp_path / "input.wav"
    live.add_source("/Room/Motor", audio=clip, gain=-1, loop=False)
    live.bake(*live.positions())
    assert np.abs(live.step(0.02)).max() < 1.0e-6
