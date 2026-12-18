"""Build a matching Z-up USD stage and run a kinematic robot on it."""

import argparse
import math
import wave

import numpy as np


def build(stage, field):
    from pxr import Gf, Sdf, UsdGeom, UsdPhysics

    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    root = UsdGeom.Xform.Define(stage, "/World")
    stage.SetDefaultPrim(root.GetPrim())

    def box(path, pos, size, color):
        obj = UsdGeom.Cube.Define(stage, "/World/" + path)
        obj.CreateSizeAttr(1.0)
        obj.AddTranslateOp().Set(Gf.Vec3d(*map(float, pos)))
        obj.AddScaleOp().Set(Gf.Vec3f(*map(float, size)))
        obj.CreateDisplayColorAttr([color])
        return obj.GetPrim()

    with np.load(field) as data:
        dims = data["dims"]
        for axis in range(3):
            for side in range(2):
                size = dims.astype(float)
                size[axis] = 0.1
                pos = dims * 0.5
                pos[axis] = dims[axis] + 0.05 if side else -0.05
                mat = ("floor", "ceiling")[side] if axis == 2 else "walls"
                prim = box(f"Panel{axis}_{side}", pos, size, (0.56, 0.62, 0.65))
                UsdPhysics.CollisionAPI.Apply(prim)
                prim.CreateAttribute("auralis:material", Sdf.ValueTypeNames.String).Set(
                    str(data[mat])
                )
        box("Sound", data["source"], (0.16,) * 3, (1.0, 0.35, 0.04))
        robot = UsdGeom.Xform.Define(stage, "/World/Robot")
        pos = robot.AddTranslateOp()
        pos.Set(Gf.Vec3d(*map(float, data["points"][0])))
        angle = robot.AddRotateZOp()
        angle.Set(0.0)
        box("Robot/Base", (0, 0, -0.62), (0.36, 0.3, 1.14), (0.05, 0.25, 0.6))
        for i, d in enumerate(data["offsets"]):
            box(f"Robot/Mic{i}", d, (0.035,) * 3, (0.2, 1.0, 0.6))
    return robot, pos, angle


def run(stage, args, advance):
    import torch
    from pxr import Usd, UsdGeom

    from .learn import action, features, model, rotate
    from .sensor import Microphones

    sensor = Microphones(args.field, 1, args.device)
    net = model(args.device, args.weights).eval()
    robot, pos, angle = build(stage, args.field)
    angle.Set(args.yaw)
    advance()
    generator = torch.Generator(device=args.device).manual_seed(7)
    stage.SetTimeCodesPerSecond(10)
    stage.SetStartTimeCode(0)
    if args.wav:
        with wave.open(args.wav, "rb") as sound:
            if (sound.getnchannels(), sound.getsampwidth(), sound.getframerate()) != (1, 2, 16000):
                raise ValueError("Expected mono PCM16 at 16 kHz")
            samples = np.frombuffer(sound.readframes(12 * sensor.block), dtype="<i2").astype(
                np.float32
            )
        if len(samples) != 12 * sensor.block or not samples.any():
            raise ValueError("Supply at least 1.2 seconds with audible content")
        blocks = sensor.points.new_tensor(samples / np.sqrt(np.mean(samples**2))).reshape(12, -1)
    recording = []
    for frame in range(12):
        transform = UsdGeom.XformCache(Usd.TimeCode.Default()).GetLocalToWorldTransform(
            robot.GetPrim()
        )
        p = transform.ExtractTranslation()
        pos.Set(p, frame)
        stage.SetEndTimeCode(frame)
        forward = transform.TransformDir((1.0, 0.0, 0.0))
        xy = sensor.points.new_tensor([[p[0], p[1]]])
        yaw = xy.new_tensor([math.atan2(forward[1], forward[0])])
        if args.wav:
            dry = blocks[frame : frame + 1]
        else:
            dry = torch.randn(1, sensor.block, device=args.device, generator=generator)

        with torch.no_grad():
            audio = sensor.render(xy, yaw, dry)
            step, stop = action(net(features(audio)))
        if args.record:
            recording.append(audio[0].T.cpu().numpy())
        print(f"xy {xy.tolist()} stop {stop.item()}")
        if stop.item():
            break
        target = (xy + rotate(step, yaw).round()).clamp(
            sensor.points[:, :2].amin(0), sensor.points[:, :2].amax(0)
        )
        x, y = target[0].tolist()
        pos.Set((x, y, p[2]))
        advance()
    if recording:
        signal = np.concatenate(recording)
        with wave.open(args.record, "wb") as out:
            out.setparams((4, 2, sensor.fs, 0, "NONE", "NONE"))
            out.writeframes(
                (signal * (30000 / max(abs(signal).max(), 1e-8))).astype("<i2").tobytes()
            )
    if not stop.item():
        raise RuntimeError("No stop within 12 observations")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("field")
    parser.add_argument("weights")
    parser.add_argument("--isaac", action="store_true")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--yaw", type=float, choices=[0, 90, 180, 270], default=0)
    parser.add_argument("--save")
    parser.add_argument("--wav")
    parser.add_argument("--record")
    args = parser.parse_args()
    app = None
    if args.isaac:
        from isaacsim import SimulationApp

        app = SimulationApp({"headless": True})
    try:
        if app:
            import omni.usd
            from isaacsim.core.api import World

            world = World(stage_units_in_meters=1.0, physics_dt=1 / 60)
            stage = omni.usd.get_context().get_stage()
            world.reset()

            def advance():
                for _ in range(6):
                    world.step(render=False)
        else:
            from pxr import Usd

            stage = Usd.Stage.CreateInMemory()

            def advance():
                pass

        run(stage, args, advance)
        if args.save:
            stage.GetRootLayer().Export(args.save)
    finally:
        if app:
            app.close()


if __name__ == "__main__":
    main()
