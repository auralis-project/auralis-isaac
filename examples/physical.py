"""Drive a PhysX G1 using only array pressure for the stop decision."""

import argparse
from pathlib import Path


def run(args):
    import numpy as np
    import omni.usd
    from auralis_policy.physx_g1 import Walker
    from pxr import UsdGeom, UsdPhysics
    from scipy.io.wavfile import write

    from auralis_isaac import AcousticScene

    from .crossing import geometry

    stage = omni.usd.get_context().get_stage()
    geometry(stage)
    UsdPhysics.CollisionAPI.Apply(stage.GetPrimAtPath("/World/Acoustics/MetalPartition"))
    body = UsdGeom.Xform.Define(stage, "/World/Forklift")
    body.AddTranslateOp().Set((0, 5.9, 0))
    UsdPhysics.RigidBodyAPI.Apply(body.GetPrim()).CreateKinematicEnabledAttr(True)
    for name, p, size in [
        ("Body", (0, 0.58, 1.08), (1.22, 2.31, 2.13)),
        ("Fork", (0, -1.11, 0.115), (1.16, 1.27, 0.13)),
    ]:
        obj = UsdGeom.Cube.Define(stage, "/World/Forklift/" + name)
        obj.CreateSizeAttr(1.0)
        obj.AddTranslateOp().Set(p)
        obj.AddScaleOp().Set(size)
        UsdPhysics.CollisionAPI.Apply(obj.GetPrim())

    root = args.output
    root.mkdir(exist_ok=True, parents=True)
    t = np.arange(args.steps * 320) / 16000
    rng = np.random.default_rng(36)
    x = 0.22 * np.sin(2 * np.pi * (93 * t + t * t)) + 0.09 * rng.normal(size=len(t))
    write(root / "motor.wav", 16000, (x * np.clip((t - 0.3) * 2, 0, 1)).astype("f"))
    w = Walker(stage, [-3.65, 0.0])
    try:
        truck = w.view.create_rigid_body_view("/World/Forklift")
        scene = AcousticScene(stage)
        scene.add_microphone_array(
            "/World/G1/torso_link", device_ir=args.device_ir, offset=(0, 0, 0.409), device="cuda:0"
        )
        scene.add_source(
            "/World/Forklift",
            audio=root / "motor.wav",
            offset=(0, 0, 1),
            gain=0.0 if args.silent else 1.0,
        )
        scene.load_field(args.field)
        refs = w.stride.plan(0, 0)
        for i in range(20):
            w.tick(refs[i : i + 50])
        y = 5.9
        blocks, states, commands, vehicles = [], [], [], []
        stopped = False
        passed = False
        peak = level = 0.0
        quiet = 0
        for i in range(args.steps):
            q = w.state().qpos
            block = scene.step(0.02, physics=w.physx)
            s, m = scene.last_positions
            eye, r = w.eye()
            if (
                np.linalg.norm(m[0] - (eye - r @ [0.13, 0, 0.001])) > 0.01
                or abs(s[0, 1] - y) > 0.01
            ):
                raise RuntimeError(f"Stale pose at {i}: {s} {m} {eye} vs {y}")
            rms = float(np.sqrt(np.mean(block**2)))
            level = 0.8 * level + 0.2 * rms
            peak = max(peak, level)
            if not passed and level > max(args.threshold, peak * 0.52):
                if not stopped:
                    from auralis_isaac.motion import Poses

                    hidden = Poses(stage, None, None).blocked(
                        "/World/Acoustics/MetalPartition", s, m
                    )
                    print("brake", hidden, i / 50, "mic", m[0], "truck", s[0], "rms", rms)
                stopped = True
                quiet = 0
            elif stopped:
                quiet += 1
                if quiet >= 35:
                    stopped = False
                    passed = True
                    print("resume", i / 50)
            if i % 10 == 0:
                speed = 0.0 if stopped or q[0] >= 2.6 else 1.15
                refs = w.stride.plan(speed, 0.0, ticks=10)
            blocks.append(block)
            states.append(q.copy())
            vehicles.append(y)
            commands.append(speed)
            if i % 25 == 0:
                print(i, q[:3].round(2), round(y, 2), round(rms, 5), speed)
            dy = max(-1.85, (-5.95 - y) / 0.02)
            q = w.tick(refs[i % 10 : i % 10 + 50], (truck, y, dy))
            y += 0.02 * dy
            if not np.isfinite(q).all() or q[2] < 0.48:
                if not args.silent:
                    raise RuntimeError(f"Fall at {i}")
                print("Silent control fall", i / 50)
                break
        audio = np.hstack(blocks).T
        write(root / "array.wav", 16000, audio)
        write(root / "microphones.wav", 16000, audio[:, [1, 3]])
        np.savez(root / "trace.npz", qpos=states, y=vehicles, speed=commands)
        print("Finished", q[:3], audio.shape)
    finally:
        w.physx.reset_simulation()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=520)
    parser.add_argument("--threshold", type=float, default=0.003)
    parser.add_argument("--silent", action="store_true")
    parser.add_argument("--field", default="runs/crossing.npz")
    parser.add_argument("--device-ir", default="runs/g1-bem.sofa")
    parser.add_argument("--output", type=Path, default=Path("runs/physical"))
    args = parser.parse_args()
    from isaaclab.app import launch_simulation

    with launch_simulation(
        None,
        {
            "require_kit": True,
            "headless": True,
            "device": "cpu",
            "enable_cameras": True,
            "multi_gpu": False,
        },
    ):
        run(args)
