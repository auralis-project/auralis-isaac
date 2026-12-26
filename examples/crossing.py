"""Build the acoustic geometry for the forklift crossing."""

from pathlib import Path


def geometry(stage):
    import numpy as np
    from pxr import Gf, UsdGeom

    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    UsdGeom.SetStageUpAxis(stage, "Z")
    for name, lo, hi in (
        ("ConcreteFloor", (-10, -10, -0.25), (10, 10, -0.01)),
        ("MetalPartition", (-3.9, 0.95, 0), (-1.28, 5.2, 2.4)),
    ):
        obj = UsdGeom.Cube.Define(stage, "/World/Acoustics/" + name)
        obj.CreateSizeAttr(1.0)
        obj.AddTranslateOp().Set(Gf.Vec3d(*((np.array(lo) + hi) / 2)))
        obj.AddScaleOp().Set(Gf.Vec3f(*map(float, np.subtract(hi, lo))))
        obj.CreateDisplayColorAttr([(0.13, 0.22, 0.29)])


def bake(path, ir_length=0.12):
    import numpy as np
    from pxr import Usd

    from auralis_isaac import AcousticScene

    stage = Usd.Stage.CreateInMemory()
    geometry(stage)
    scene = AcousticScene(stage, scope="/World/Acoustics", ir_length=ir_length)
    sources = [[0, y, 1.0] for y in range(-6, 7)]
    receivers = [[x, y, z] for x in range(-4, 5) for y in (-0.35, 0.35) for z in (1.1, 1.5)]
    scene.bake(np.array(sources), np.array(receivers))
    path.parent.mkdir(parents=True, exist_ok=True)
    scene.field.save(path)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--length", type=float, default=0.12)
    parser.add_argument("--output", type=Path, default=Path("runs/crossing.npz"))
    args = parser.parse_args()
    bake(args.output, args.length)
