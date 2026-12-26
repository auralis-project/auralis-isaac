from types import SimpleNamespace

import numpy as np
import pytest
import torch

from auralis_isaac import AcousticRobot
from auralis_isaac.field import grid


def test_urdf_frames_and_materials(tmp_path):
    import trimesh

    trimesh.creation.box().export(tmp_path / "part.stl")
    path = tmp_path / "robot.urdf"
    path.write_text("""<robot name="test"><link name="base"><collision>
    <geometry><box size=".1 .1 .1"/></geometry></collision></link>
    <link name="head"><visual><origin xyz="0 .02 0"/>
    <geometry><mesh filename="package://assets/part.stl" scale=".1 .1 .1"/></geometry>
    <material name="steel"/></visual></link>
    <joint type="fixed" name="neck"><parent link="base"/><child link="head"/>
    <origin xyz=".2 0 0" rpy="0 0 1.57079632679"/></joint></robot>""")
    robot = AcousticRobot.from_urdf(path, {"assets": tmp_path})
    robot.add_microphone("head", [0, 0, 0.1])
    robot.set_material("steel", 0.12)
    _, _, parts = robot.geometry(["base", "head"])
    np.testing.assert_allclose(parts[0][0].mean(0), [0, 0.2, -0.1], atol=1e-6)
    np.testing.assert_allclose(parts[1][0].mean(0), [0, 0.02, -0.1], atol=1e-6)
    assert parts[1][2] == (0.12, 0.05)
    with pytest.raises(ValueError):
        robot.add_microphone("base", [0, 0, 0])


def test_usd_rigid_body(tmp_path):
    from pxr import Usd, UsdGeom, UsdPhysics

    path = tmp_path / "bot.usda"
    stage = Usd.Stage.CreateNew(str(path))
    UsdGeom.SetStageMetersPerUnit(stage, 0.01)
    link = UsdGeom.Xform.Define(stage, "/bot/head")
    UsdPhysics.RigidBodyAPI.Apply(link.GetPrim())
    link.AddTranslateOp().Set((30, 20, 10))
    cube = UsdGeom.Cube.Define(stage, "/bot/head/visuals/box")
    cube.CreateSizeAttr(10)
    cube.AddTranslateOp().Set((0, 2, 0))
    stage.GetRootLayer().Save()
    r = AcousticRobot.from_usd(path)
    r.add_microphone("head", [0, 0, 0.1])
    np.testing.assert_allclose(r.geometry()[2][0][0].mean(0), [0, 0.02, -0.1], atol=1e-6)


@pytest.mark.parametrize("channels", [1, 2, 6])
def test_attach_and_motors(tmp_path, channels):
    from examples.sphere import sphere

    robot = sphere()
    robot.add_motor("head", "neck")
    pts = grid([[0.0, 1.0]] * 3)
    h = np.zeros((8, 8, 9, 128), np.float32)
    h[:, :, 0, 0] = 1
    field = tmp_path / "room.npz"
    np.savez(field, ir=h, fs=16000, sources=pts, receivers=pts + 2)
    robot.device_ir = tmp_path / "device.npz"
    filters = np.zeros((channels, 9, 128), np.float32)
    filters[:, 0, 0] = 1
    np.savez(
        robot.device_ir,
        decoder=filters,
        fs=16000,
        directions=np.eye(3),
        latency=0,
        offsets=np.zeros((channels, 3)),
    )
    data = SimpleNamespace(
        body_link_pos_w=SimpleNamespace(torch=torch.zeros(1, 1, 3)),
        body_link_quat_w=SimpleNamespace(torch=torch.tensor([[[0.0, 0.0, 0.0, 1.0]]])),
        joint_vel=SimpleNamespace(torch=torch.ones(1, 1)),
    )

    class Scene(dict):
        env_origins = torch.zeros(1, 3)

    scene = Scene(robot=SimpleNamespace(data=data, body_names=["head"], joint_names=["neck"]))
    env = SimpleNamespace(
        unwrapped=SimpleNamespace(device="cpu", num_envs=1, scene=scene, step_dt=0.02)
    )
    audio = robot.attach(env, field, slots=1)
    result = audio.observe(torch.zeros(1, 1, 3), torch.zeros(1, 1, 320))
    assert result.shape == (1, channels, 320) and result.abs().max() > 0
    audio.reset()
    assert audio.motors.phase.count_nonzero() == 0
    data.joint_vel.torch.zero_()
    assert audio.observe(torch.zeros(1, 1, 3), torch.zeros(1, 1, 320)).count_nonzero() == 0


def test_cache_follows_acoustic_inputs(tmp_path, monkeypatch):
    import sys

    from auralis_isaac import device
    from examples.sphere import sphere

    calls = []

    def measure(path, *args, **kwargs):
        calls.append(path)
        np.savez(path, test=True)

    monkeypatch.setitem(
        sys.modules,
        "auralis",
        SimpleNamespace(
            __version__="test", Room=lambda *args: None, Material=lambda *args, **kwargs: None
        ),
    )
    monkeypatch.setattr(device, "measure", measure)
    robot = sphere()
    robot.set_material("rigid", 0.001, 0)
    first = robot.bake(tmp_path)
    assert robot.bake(tmp_path, workers=2) == first
    robot.add_motor("head", "neck")
    assert robot.bake(tmp_path) == first and len(calls) == 1
    robot.set_material("rigid", 0.1)
    assert robot.device_ir is None
    second = robot.bake(tmp_path)
    robot.add_microphone("head", [0.13, 0, 0])
    third = robot.bake(tmp_path)
    assert len({first, second, third}) == 3 and len(calls) == 3
