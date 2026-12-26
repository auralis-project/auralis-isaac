"""Compare live audio with geometric and free-field predictions."""

import numpy as np
import pytest
from pxr import Usd, UsdGeom
from scipy.io.wavfile import write
from scipy.signal import periodogram

from auralis_isaac import AcousticScene
from auralis_isaac.usd import load_usd


@pytest.fixture
def setup(tmp_path):
    stage = Usd.Stage.CreateInMemory()
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    UsdGeom.SetStageUpAxis(stage, "Z")
    floor = UsdGeom.Cube.Define(stage, "/Concrete")
    floor.AddTranslateOp().Set((0, 0, -0.1))
    floor.AddScaleOp().Set((15, 15, 0.1))
    UsdGeom.Xform.Define(stage, "/Mic").AddTranslateOp().Set((0, 0, 2))
    op = UsdGeom.Xform.Define(stage, "/Motor").AddTranslateOp()
    op.Set((2, 0, 2))
    clip = tmp_path / "motor.wav"
    write(clip, 16000, np.sin(2 * np.pi * 500 * np.arange(16000) / 16000).astype("f"))
    scene = AcousticScene(stage)
    scene.add_source("/Motor", audio=clip)
    return scene, op


def test_arrival_reflection_and_spreading(setup):
    scene, _ = setup
    distances = np.array([1.0, 2.0, 4.0])
    scene.bake([[d, 0, 2] for d in distances], [[0, 0, 2]])
    pulses = scene.field.responses[:, 0, :, 0]
    scale = 16000 / scene.field.speed
    direct = abs(pulses).argmax(-1)
    reflection = np.array([abs(h[t + 32 :]).argmax() + t + 32 for h, t in zip(pulses, direct)])
    gain = np.array([np.linalg.norm(h[t - 14 : t + 15]) for h, t in zip(pulses, direct)])
    db = 20 * np.log10(gain[1:] / gain[:-1])
    print("arrival", direct, "echo", reflection, "dB per doubling", db)
    np.testing.assert_allclose(direct, distances * scale, atol=1.0)
    np.testing.assert_allclose(reflection, np.hypot(distances, 4) * scale, atol=1.0)
    np.testing.assert_allclose(db, -6.02, atol=1.0)


def test_doppler(setup):
    scene, op = setup
    scene.add_microphone("/Mic")
    scene.bake([[d, 0, 2] for d in range(1, 10)], [[0, 0, 2]])
    op.Set((9, 0, 2), 0)
    op.Set((2, 0, 2), 200)
    x = np.hstack([scene.step(0.005, time=i) for i in range(200)])[0, 1600:]
    f, p = periodogram(x, 16000, nfft=64000, window="hann")
    measured = f[p.argmax()]
    expected = 500 / (1 - 7 / scene.field.speed)
    print("Doppler Hz", measured, expected)
    assert abs(measured - expected) < 1.0


def test_door_and_pattern(setup):
    scene, _ = setup
    door = UsdGeom.Cube.Define(scene.stage, "/Door")
    door.AddTranslateOp().Set((1, 0, 2))
    yaw = door.AddRotateZOp()
    door.AddScaleOp().Set((0.05, 0.8, 1))
    scene.add_obstacle("/Door", loss_db=20)
    scene.add_microphone("/Mic")
    scene.add_microphone("/Mic", pattern="cardioid")
    yaw.Set(0)
    closed = scene.step(0.2)
    assert np.allclose(closed[0], closed[1])
    door.GetPrim().GetAttribute("xformOp:translate").Set((1, 0.5, 2))
    yaw.Set(90)
    opened = scene.step(0.2)
    loss = 20 * np.log10(np.linalg.norm(closed[0, -320:]) / np.linalg.norm(opened[0, -320:]))
    print("Door dB", loss)
    assert abs(loss + 20) < 0.5
    UsdGeom.Xformable(scene.stage.GetPrimAtPath("/Mic")).AddRotateZOp().Set(180)
    scene.step(0.02)
    assert abs(scene.step(0.02)[1]).max() < 1.0e-6


def test_array(setup, tmp_path):
    import auralis as au

    scene, _ = setup
    cfg = au.Microphone(sample_rate=16000, self_noise_dba=23, adc_bits=24)
    np.savez(tmp_path / "cal.npz", fs=16000, fir=np.array([[1.0, 0.1]] * 4))
    scene.add_microphone_array(
        "/Mic", preset="g1", electronics=cfg, calibration=tmp_path / "cal.npz"
    )

    def render():
        return np.hstack([scene.step(1 / 60) for _ in range(12)])

    x = render()
    assert x.shape == (4, 3200) and np.isfinite(x).all()
    assert np.max(abs(x[0] - x[2])) > 1.0e-4
    scene.reset()
    np.testing.assert_allclose(render(), x, atol=1.0e-6)


def test_cache(setup):
    scene, op = setup
    scene.add_microphone("/Mic")
    scene.step(0.02)
    original = scene.field
    op.Set((4, 0, 2))
    scene.step(0.02)
    op.Set((2, 0, 2))
    scene.step(0.02)
    assert scene.field is original
    scene.rebuild()
    assert not scene._fields


def test_instancer(setup):
    stage = setup[0].stage
    obj = UsdGeom.PointInstancer.Define(stage, "/Racks")
    cube = UsdGeom.Cube.Define(stage, "/Racks/Steel")
    obj.CreatePrototypesRel().SetTargets([cube.GetPath()])
    obj.CreatePositionsAttr([(0, 0, 1), (4, 0, 1)])
    obj.CreateProtoIndicesAttr([0, 0])
    room = load_usd(stage, scope="/Racks", proxy=True, bounds=([-1, -1, 0], [1, 1, 2]))
    assert len(room.parts) == 1
    np.testing.assert_allclose(room.parts[0].vertices, [[-1, -1, 0], [1, 1, 2]])


def test_dynamic_snapshots(setup):
    from auralis_isaac.motion import render_motion

    scene, op = setup
    scene.add_microphone("/Mic")
    door = UsdGeom.Cube.Define(scene.stage, "/Door")
    slide = door.AddTranslateOp()
    slide.Set((1.0, 0.0, 2.0), 0)
    slide.Set((1.0, 3.0, 2.0), scene.stage.GetTimeCodesPerSecond() * 0.1)
    door.AddScaleOp().Set((0.05, 0.8, 1))
    op.Set((2, 0, 2), 0)
    op.Set((3, 0, 2), scene.stage.GetTimeCodesPerSecond() * 0.2)
    wave = render_motion(scene, [0, 0.1, 0.2], geometry_times=[0, 0.1])
    assert wave.shape[0] == 2 and wave.shape[1] >= 3200 and np.isfinite(wave).all()
    assert abs(wave).max() > 0
