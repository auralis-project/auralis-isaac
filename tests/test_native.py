import json

import numpy as np
import pytest

from auralis_isaac import AcousticRobot
from auralis_isaac.assets import device_rate, load_device, load_field


@pytest.mark.parametrize("channels", [1, 2])
def test_native_bake(tmp_path, channels):
    path = tmp_path / "robot.urdf"
    path.write_text("""<robot name="test"><link name="head"><visual>
    <geometry><box size=".05 .05 .05"/></geometry></visual></link></robot>""")
    robot = AcousticRobot.from_urdf(path)
    for y in [0.1, -0.1][:channels]:
        robot.add_microphone("head", [0.03, y, 0.02])
    options = {"directions": 12, "holdout": 3, "engine": "native"}
    sofa = robot.bake(tmp_path, **options)
    assert sofa.suffix == ".sofa" and device_rate(sofa) == 16000
    drtf, mount, dense = load_device(sofa)
    assert dense and drtf.ir.shape == (12, channels, 128)
    assert np.isfinite(drtf.ir).all() and np.abs(drtf.ir).max() > 0
    np.testing.assert_allclose(mount, robot.geometry()[0])
    with np.load(sofa.with_suffix(".probes.npz")) as probes:
        assert probes["test_response"].shape == (channels, 3, 128)
    stamp = sofa.stat().st_mtime_ns
    assert robot.bake(tmp_path, **options).stat().st_mtime_ns == stamp
    sofa.with_suffix(".mount.json").write_text(json.dumps({"channels": ["wrong"]}))
    with pytest.raises(ValueError, match="channel order"):
        load_device(sofa)
    robot.set_material("head", 0.1)
    with pytest.raises(ValueError, match="rigid"):
        robot.bake(tmp_path, solver="bem")


def test_native_field(tmp_path):
    import auralis as au

    field = au.AcousticField(
        np.array([[1.0, 0, 0]]),
        np.zeros((1, 3)),
        np.zeros((1, 1, 128, 9)),
        16000,
        344.0,
        np.empty((0, 4)),
        {"keys": np.empty((0, 6), int), "offsets": np.array([0]), "samples": np.empty(0)},
    )
    path = tmp_path / "field.npz"
    field.save(path)
    path.with_suffix(".scene.json").write_text('{"geometry":"test"}')
    restored, scene, window = load_field(path)
    assert scene["geometry"] == "test" and window is None
    np.testing.assert_array_equal(restored.responses, field.responses)
