"""Stop a walking G1 when a hidden forklift becomes audible."""

import argparse
from pathlib import Path


def prepare(stage, directory):
    import numpy as np
    from pxr import Gf, UsdGeom, UsdLux
    from scipy.io.wavfile import write
    from scipy.signal import butter, sosfilt

    from auralis_isaac import AcousticScene

    for name in ("east_pelvis", "east_forklift"):
        stage.RemovePrim("/World/Actors/" + name)
    for light in stage.GetPrimAtPath("/World/Lighting").GetChildren():
        if light.HasAPI(UsdLux.LightAPI):
            UsdLux.LightAPI(light).CreateExposureAttr().Set(4.0)

    def box(name, lo, hi, color):
        obj = UsdGeom.Cube.Define(stage, "/World/Acoustics/" + name)
        obj.CreateSizeAttr(1.0)
        obj.AddTranslateOp().Set(Gf.Vec3d(*((np.array(lo) + hi) / 2)))
        obj.AddScaleOp().Set(Gf.Vec3f(*map(float, np.subtract(hi, lo))))
        obj.CreateDisplayColorAttr([color])

    box("ConcreteFloor", (10, 20, -0.25), (30, 45, -0.03), (0.22, 0.23, 0.25))
    lo, hi = (16.0, 31.55, 0.0), (18.65, 35.8, 2.4)
    box("MetalPartition", lo, hi, (0.13, 0.22, 0.29))
    for z in (0.2, 2.2):
        box(
            "MetalTrim" + str(int(z * 10)),
            (16.0, 31.53, z),
            (18.65, 31.55, z + 0.07),
            (0.93, 0.43, 0.04),
        )

    # Synthetic engine with a repeatable start and broadband fan noise.
    t = np.arange(80000) / 16000
    phase = 2 * np.pi * (78 * t + 1.6 * t * t)
    noise = sosfilt(
        butter(3, 1800, fs=16000, output="sos"), np.random.default_rng(35).standard_normal(len(t))
    )
    engine = (0.24 * np.sin(phase) + 0.1 * np.sin(phase * 3) + 0.2 * noise) * np.clip(
        (t - 0.35) / 0.8, 0, 1
    )
    write(directory / "motor.wav", 16000, engine.astype(np.float32))
    scene = AcousticScene(stage, scope="/World/Acoustics")
    motor = scene.add_source(
        "/World/Actors/forklift/Part_80", audio=directory / "motor.wav", loop=False
    )
    actor = stage.GetPrimAtPath("/World/Actors/pelvis")
    scene.add_microphone(str(actor.GetPath()) + "/Part_48", offset=(0, 0, 0.08))
    scene.add_microphone(str(actor.GetPath()) + "/Part_48", offset=(0, -0.12, 0.08))
    # Align the uninterrupted walk with the recorded approach to the crossing.
    shift = Gf.Vec3d(-1.5, 0, 0)
    sources = [scene.positions(time=i)[0] for i in range(0, 251, 20)]
    receivers = [scene.positions(time=i)[1] + np.array(shift) for i in range(280, 531, 30)]
    scene.bake(np.vstack(sources), np.vstack(receivers))
    ops = [
        op for child in actor.GetChildren() for op in UsdGeom.Xformable(child).GetOrderedXformOps()
    ]
    motion = [[op.Get(i) for op in ops] for i in range(531)]
    camera = UsdGeom.Xformable(stage.GetPrimAtPath("/World/Follow")).GetOrderedXformOps()[0]
    camera.GetAttr().Clear()
    camera.Set(
        Gf.Matrix4d()
        .SetLookAt(Gf.Vec3d(18.45, 25.65, 2.52), Gf.Vec3d(18.25, 31.0, 1.08), Gf.Vec3d(0, 0, 1))
        .GetInverse()
    )
    stage.SetStartTimeCode(0)
    stage.SetEndTimeCode(249)
    stage.SetTimeCodesPerSecond(50)

    def replay(threshold, gain=1.0):
        scene.reset()
        motor.gain = gain
        return simulate(scene, motion, ops, threshold, lo, hi, directory, shift)

    return replay


def simulate(scene, motion, ops, threshold, lo, hi, directory, shift):
    import numpy as np
    from pxr import Gf
    from scipy.io.wavfile import write

    blocks, trigger = [], None
    start = delta = None
    feet = [
        j
        for j, op in enumerate(ops)
        if j % 2 == 0 and op.GetAttr().GetPrim().GetName() in ("Part_22", "Part_37")
    ]
    for i in range(250):
        walk = motion[280 + i]
        if trigger is not None:
            elapsed = i - trigger
            # Shorten the stationary portion, preserving the recorded start and stop.
            frame = start + elapsed
            if frame >= 200:
                frame += 80
            blend = min(1.0, elapsed / 15)
            blend = blend * blend * (3 - 2 * blend)
        for j, (op, value) in enumerate(zip(ops, walk)):
            if j % 2 == 0:
                value = value + shift
            if trigger is not None:
                target = motion[frame][j]
                if j % 2 == 0:
                    value = Gf.Lerp(blend, value, target + delta)
                else:
                    value = Gf.Slerp(blend, value, target)
            op.Set(value, i)
        block = scene.step(0.02, time=i)
        blocks.append(block)
        rms = float(np.sqrt(np.mean(block**2)))
        if i % 25 == 0:
            print("level", i, rms)
        if rms >= threshold and trigger is None:
            trigger = i
            s, m = scene.positions(time=i)
            ray = s[0] - m[0]
            a, b = (np.array(lo) - m[0]) / ray, (np.array(hi) - m[0]) / ray
            hidden = max(0, np.minimum(a, b).max()) < min(1, np.maximum(a, b).min())
            print("brake", i / 50, "seconds, occluded", hidden, "rms", rms)

            # Match the two feet relative to the pelvis before blending clips.
            def distance(k, walk=walk):
                return sum(
                    ((motion[k][j] - motion[k][0]) - (walk[j] - walk[0])).GetLength() for j in feet
                )

            start = min(range(80, 121), key=distance)
            delta = walk[0] + shift - motion[start][0]
    audio = np.hstack(blocks).T
    write(directory / "microphones.wav", 16000, audio)
    if trigger is None:
        print("No stop")
    return trigger


def interactive(app, timeline, replay, threshold, trigger):
    from omni import ui
    from omni.kit.viewport.utility import get_active_viewport

    get_active_viewport().camera_path = "/World/Follow"
    window = ui.Window("Forklift crossing", width=350, height=145)

    def status(frame):
        return "No stop" if frame is None else f"Stop at {frame / 50:.2f} s"

    def restart(gain):
        timeline.pause()
        label.text = status(replay(level.as_float, gain))
        timeline.set_current_time(0.0)
        timeline.play()

    with window.frame, ui.VStack(spacing=4):
        ui.Label("Microphone RMS threshold")
        level = ui.FloatDrag(min=0.0001, max=0.25, step=0.0001, precision=4).model
        level.set_value(threshold)
        with ui.HStack():
            ui.Button("Engine on", clicked_fn=lambda: restart(1.0))
            ui.Button("Engine off", clicked_fn=lambda: restart(0.0))
        label = ui.Label(status(trigger))
    timeline.play()
    while app.is_running():
        app.update()


def run(args):
    import omni.kit.app
    import omni.usd

    app = omni.kit.app.get_app()
    context = omni.usd.get_context()
    context.open_stage(str(args.stage.resolve()))
    for _ in range(12):
        app.update()
    stage = context.get_stage()
    replay = prepare(stage, args.output)
    if args.headless and replay(args.threshold, 0.0) is not None:
        raise RuntimeError("Unexpected stop during silent control")
    trigger = replay(args.threshold)
    stage.GetRootLayer().Export(str(args.output / "warehouse.usdc"))
    import omni.timeline

    timeline = omni.timeline.get_timeline_interface()
    timeline.pause()
    if not args.headless:
        return interactive(app, timeline, replay, args.threshold, trigger)
    movie(app, timeline, args.output, 250)


def movie(app, timeline, output, frames):
    import subprocess

    import numpy as np
    import omni.replicator.core as rep

    product = rep.create.render_product("/World/Follow", (1920, 1080))
    rgb = rep.AnnotatorRegistry.get_annotator("rgb")
    rgb.attach([product])
    rep.orchestrator.set_capture_on_play(False)
    cmd = [
        "ffmpeg",
        "-loglevel",
        "error",
        "-y",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        "1920x1080",
        "-r",
        "25",
        "-i",
        "-",
        "-i",
        str(output / "microphones.wav"),
        "-c:v",
        "libx264",
        "-threads",
        "3",
        "-crf",
        "17",
        "-pix_fmt",
        "yuv420p",
        "-c:a",
        "aac",
        "-movflags",
        "+faststart",
        str(output / "warehouse.mp4"),
    ]
    with subprocess.Popen(cmd, stdin=subprocess.PIPE) as writer:
        for i in range(0, frames, 2):
            timeline.set_current_time(i / 50)
            for _ in range(30 if i == 0 else 5):
                app.update()
            frame = np.asarray(rgb.get_data())[:, :, :3]
            if frame.shape != (1080, 1920, 3):
                raise RuntimeError("Missing RTX frame")
            writer.stdin.write(frame.tobytes())
        writer.stdin.close()
        if writer.wait():
            raise RuntimeError("Video encoding failed")
    rgb.detach()
    product.destroy()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", type=Path)
    parser.add_argument("--output", type=Path, default=Path("runs/warehouse"))
    parser.add_argument("--headless", action="store_true")
    parser.add_argument("--threshold", type=float, default=0.004)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    from isaaclab.app import launch_simulation

    with launch_simulation(
        None,
        {
            "require_kit": True,
            "headless": args.headless,
            "device": "cpu",
            "enable_cameras": True,
            "multi_gpu": False,
            "kit_args": "--/renderer/multiGpu/activeCudaGpus=0,",
        },
    ):
        run(args)
