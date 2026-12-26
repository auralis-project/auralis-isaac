"""Build a USD stage from an acoustic field."""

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
