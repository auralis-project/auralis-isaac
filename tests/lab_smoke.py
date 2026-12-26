"""Exercise the microphone in an Isaac Lab scene with two head poses."""

from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace


def run(root):
    import torch
    from isaaclab.scene import InteractiveScene, InteractiveSceneCfg
    from isaaclab.sim import build_simulation_context
    from isaaclab.utils import configclass
    from test_spatial import make_scene

    from auralis_isaac.lab_sensor import MicrophoneCfg

    field, device = make_scene(root)

    @configclass
    class SceneCfg(InteractiveSceneCfg):
        microphones: MicrophoneCfg = MicrophoneCfg(
            prim_path="{ENV_REGEX_NS}/Head", field=str(field), device_ir=str(device), link="head"
        )

    with build_simulation_context(device="cpu", dt=0.01) as sim:
        scene = InteractiveScene(SceneCfg(num_envs=2, env_spacing=8.0))
        sim.reset()
        pos = scene.env_origins + torch.tensor([-1.0, -2.5, 0.5])
        data = SimpleNamespace(
            body_link_pos_w=SimpleNamespace(torch=pos[:, None]),
            body_link_quat_w=SimpleNamespace(
                torch=torch.tensor([0.0, 0.0, 0.0, 1.0]).repeat(2, 1, 1)
            ),
        )
        scene.extras["robot"] = SimpleNamespace(body_names=["head"], data=data)
        env = SimpleNamespace(scene=scene, step_dt=0.02, num_envs=2, device="cpu")

        def signal(env):
            return torch.zeros(2, 1, 3), torch.ones(2, 1, 320)

        mic = scene["microphones"].bind(env, signal)
        scene.update(0.01)
        assert not mic.data.waveform.any()
        scene.update(0.01)
        out = mic.data.waveform.clone()
        assert out.shape == (2, 4, 320) and out[0].abs().max() > 0
        mic.reset([0])
        assert not mic.data.waveform[0].any()
        torch.testing.assert_close(mic.data.waveform[1], out[1])
        scene.update(0.02)
        torch.testing.assert_close(mic.data.waveform[0], out[0])
        print("Lab smoke passed", out.shape)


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
            },
        ),
    ):
        run(Path(tmp))
