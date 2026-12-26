"""Run in the Isaac Lab Python environment."""

from pathlib import Path
from tempfile import TemporaryDirectory


def run(root):
    import numpy as np
    import omni.kit.app
    import omni.timeline
    import omni.usd
    from pxr import UsdGeom, UsdPhysics
    from scipy.io.wavfile import write

    from auralis_isaac import AcousticScene
    from auralis_isaac.lab_sensor import MicrophoneCfg

    cfg = MicrophoneCfg(prim_path="/World/Head", field="field", device_ir="device", link="Head")
    assert cfg.class_type.__name__ == "Microphone"
    app = omni.kit.app.get_app()
    manager = app.get_extension_manager()
    manager.add_path(str(Path(__file__).resolve().parents[1] / "exts"))
    manager.refresh_registry()
    app.update()
    manager.set_extension_enabled_immediate("auralis.isaac", True)
    assert manager.is_extension_enabled("auralis.isaac")
    from auralis_kit import Extension

    context = omni.usd.get_context()
    context.new_stage()
    stage = context.get_stage()
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    UsdGeom.SetStageUpAxis(stage, "Z")
    UsdPhysics.Scene.Define(stage, "/World/Physics")
    UsdGeom.Cube.Define(stage, "/World/Concrete")
    UsdGeom.Xform.Define(stage, "/World/Head").AddTranslateOp().Set((3.0, 0.0, 2.0))
    body = UsdGeom.Cube.Define(stage, "/World/Body")
    body.AddTranslateOp().Set((0.0, 0.0, 4.0))
    UsdPhysics.RigidBodyAPI.Apply(body.GetPrim())
    UsdPhysics.CollisionAPI.Apply(body.GetPrim())
    clip = root / "test.wav"
    write(clip, 16000, np.ones(64, np.float32))
    scene = AcousticScene.from_stage()
    scene.add_microphone("/World/Head")
    scene.add_source("/World/Body", audio=clip)
    scene.bake([[0, 0, 4], [0, 0, 2]], [[3, 0, 2]])
    blocks, heights = [], []
    import omni.physx

    def collect(block):
        blocks.append(block)
        heights.append(scene.positions(physics=omni.physx.get_physx_interface())[0][0, 2])

    scene.start(collect)
    timeline = omni.timeline.get_timeline_interface()
    timeline.play()
    for _ in range(30):
        app.update()
    print("physx", len(blocks), heights[:2], heights[-2:])
    assert len(blocks) > 1 and min(heights) < max(heights) and np.abs(np.hstack(blocks)).max() > 0
    timeline.stop()
    for _ in range(3):
        app.update()
    assert scene.cursor == 0
    scene.stop()
    from scipy.io.wavfile import read

    panel = Extension()
    panel.on_startup("test")
    try:
        panel.source.set_value("/World/Body")
        panel.mic.set_value("/World/Head")
        panel.clip.set_value(str(clip))
        panel.output.set_value(str(root / "output.wav"))
        panel.record()
        assert panel.writer is not None, panel.status.text
        for _ in range(6):
            app.update()
        path = panel.monitor.path
        assert stage.GetPrimAtPath(path + "/Direct").GetAttribute("points").Get()
        assert panel.meter.as_float > 0
        panel.stop()
        assert not stage.GetPrimAtPath(path)
        timeline.stop()
        rate, samples = read(root / "output.wav")
        assert rate == 16000 and samples.any()
        print("WAV captured", len(samples))
    finally:
        panel.on_shutdown()
    manager.set_extension_enabled_immediate("auralis.isaac", False)
    print("Kit smoke passed")


if __name__ == "__main__":
    from isaaclab.app import launch_simulation

    with (
        TemporaryDirectory() as tmp,
        launch_simulation(
            None,
            {
                "require_kit": True,
                "headless": True,
                "device": "cpu",
                "multi_gpu": False,
                "enable_cameras": True,
                "kit_args": "--/app/extensions/registryEnabled=false",
            },
        ),
    ):
        run(Path(tmp))
