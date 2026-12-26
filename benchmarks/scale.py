"""Measure Isaac Lab sensor updates with controlled head poses."""

import argparse
import json
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace


def benchmark(args):
    import numpy as np
    import torch
    from isaaclab.scene import InteractiveScene, InteractiveSceneCfg
    from isaaclab.sim import build_simulation_context
    from isaaclab.utils import configclass

    from auralis_isaac.lab_sensor import MicrophoneCfg

    @configclass
    class SceneCfg(InteractiveSceneCfg):
        microphones: MicrophoneCfg = MicrophoneCfg(
            prim_path="{ENV_REGEX_NS}/Head",
            field=str(args.field),
            device_ir=str(args.device_ir),
            link="head",
            neighbors=1,
            ambisonic_order=args.order,
        )

    n = args.count
    device = "cuda:0"
    with build_simulation_context(device=device, dt=0.02) as sim:
        scene = InteractiveScene(SceneCfg(num_envs=n, env_spacing=12.0))
        sim.reset()
        pos = scene.env_origins + torch.tensor([-5.5, -3.0, 0.9], device=device)
        data = SimpleNamespace(
            body_link_pos_w=SimpleNamespace(torch=pos[:, None]),
            body_link_quat_w=SimpleNamespace(
                torch=torch.tensor([0.0, 0.0, 0.0, 1.0], device=device).repeat(n, 1, 1)
            ),
        )
        scene.extras["robot"] = SimpleNamespace(body_names=["head"], data=data)
        env = SimpleNamespace(scene=scene, step_dt=0.02, num_envs=n, device=device)
        source = torch.tensor([0.0, 0.0, 1.0], device=device).repeat(n, 1, 1)
        source[:, 0, 1] = torch.linspace(-4, 4, n, device=device)
        dry = torch.randn(n, 1, 320, device=device)
        mic = scene["microphones"].bind(env, lambda e: (source, dry))
        for _ in range(10):
            scene.update(0.02)
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        times = []
        for _ in range(args.steps):
            begin = perf_counter()
            scene.update(0.02)
            torch.cuda.synchronize()
            times.append((perf_counter() - begin) * 1000)
        wave = mic.data.waveform
        assert wave.shape == (n, 4, 320) and wave.isfinite().all() and wave.abs().amax() > 0
        assert not mic._audio.sensor.outside.any()
        stats = {
            "order": args.order,
            "count": n,
            "device": torch.cuda.get_device_name(),
            "samples": args.steps,
            "p50_ms": float(np.median(times)),
            "p95_ms": float(np.percentile(times, 95)),
            "torch_peak_mib": torch.cuda.max_memory_allocated() / 2**20,
            "realtime_fraction": float(np.mean(np.array(times) <= 20)),
        }
        args.output.mkdir(parents=True, exist_ok=True)
        (args.output / f"{n}.json").write_text(json.dumps(stats, indent=2))
        print("BENCH", stats)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("count", type=int)
    parser.add_argument("field", type=Path)
    parser.add_argument("device_ir", type=Path)
    parser.add_argument("--steps", type=int, default=100)
    parser.add_argument("--order", type=int, choices=(1, 2), default=2)
    parser.add_argument("--output", type=Path, default=Path("runs/scale"))
    args = parser.parse_args()
    from isaaclab.app import launch_simulation

    with launch_simulation(
        None, {"require_kit": True, "headless": True, "device": "cuda:0", "multi_gpu": False}
    ):
        benchmark(args)
