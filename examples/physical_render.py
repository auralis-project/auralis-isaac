"""Render the recorded PhysX trajectory in the RTX warehouse."""

import argparse
from pathlib import Path


def run(root):
    import mujoco as mj
    import numpy as np
    import omni.kit.app
    import omni.timeline
    import omni.usd
    from pxr import Gf, UsdGeom, UsdLux
    from scipy.spatial.transform import Rotation

    from .crossing import geometry
    from .warehouse import movie

    app = omni.kit.app.get_app()
    context = omni.usd.get_context()
    context.open_stage(str(Path("runs/phase24/Factory.usdc").resolve()))
    for _ in range(12):
        app.update()
    stage = context.get_stage()
    for name in ("east_pelvis", "east_forklift"):
        stage.RemovePrim("/World/Actors/" + name)
    for light in stage.GetPrimAtPath("/World/Lighting").GetChildren():
        if light.HasAPI(UsdLux.LightAPI):
            UsdLux.LightAPI(light).CreateExposureAttr().Set(4.0)
    origin = np.array([19.928308655, 30.587, 0.0])
    UsdGeom.Xform.Define(stage, "/World/Acoustics").AddTranslateOp().Set(Gf.Vec3d(*origin))
    geometry(stage)

    def ops(prim):
        values = UsdGeom.Xformable(prim).GetOrderedXformOps()
        for v in values:
            v.GetAttr().Clear()
        return values

    actor = stage.GetPrimAtPath("/World/Actors/pelvis")
    parts = [(int(p.GetName().split("_")[-1]) - 8, *ops(p)) for p in actor.GetChildren()]
    model = mj.MjModel.from_xml_path("runs/phase13/mjcf/g1.xml")
    data = mj.MjData(model)
    truck = []
    for shape in stage.GetPrimAtPath("/World/Actors/forklift").GetChildren():
        offset = np.array(shape.GetAttribute("xformOp:translate").Get(0)) - [0, 36.092049185, 0]
        rot = shape.GetAttribute("xformOp:orient").Get(0)
        pos, orient = ops(shape)
        orient.Set(rot)
        truck.append((pos, offset))
    (camera,) = ops(stage.GetPrimAtPath("/World/Follow"))
    trace = np.load(root / "trace.npz")
    frames = len(trace["qpos"])
    stage.SetStartTimeCode(0)
    stage.SetEndTimeCode(frames - 1)
    stage.SetTimeCodesPerSecond(50)
    for t, (q, y) in enumerate(zip(trace["qpos"], trace["y"])):
        data.qpos[:] = q
        mj.mj_forward(model, data)
        for g, pos, orient in parts:
            pos.Set(Gf.Vec3d(*(origin + data.geom_xpos[g])), t)
            r = Rotation.from_matrix(data.geom_xmat[g].reshape(3, 3)).as_quat()
            orient.Set(Gf.Quatf(float(r[3]), Gf.Vec3f(*map(float, r[:3]))), t)
        for pos, offset in truck:
            pos.Set(Gf.Vec3d(*(offset + [0, origin[1] + y, 0])), t)
        x = origin[0] + q[0] * 0.63
        camera.Set(
            Gf.Matrix4d()
            .SetLookAt(Gf.Vec3d(x + 0.25, 26.35, 2.1), Gf.Vec3d(x, 30.88, 0.97), Gf.Vec3d(0, 0, 1))
            .GetInverse(),
            t,
        )
    stage.GetRootLayer().Export(str(root / "warehouse.usdc"))
    timeline = omni.timeline.get_timeline_interface()
    timeline.pause()
    movie(app, timeline, root, frames)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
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
        run(args.output)
