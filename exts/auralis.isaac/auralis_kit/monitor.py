"""Show the straight source-to-microphone path in the viewport."""

import numpy as np
from pxr import Usd, UsdGeom


class Monitor:
    def __init__(self, stage):
        self.stage = stage
        self.layer = stage.GetSessionLayer()
        self.path = omni_path(stage)
        self.unit = UsdGeom.GetStageMetersPerUnit(stage)
        self.y_up = UsdGeom.GetStageUpAxis(stage) == "Y"
        self.positions = []
        with Usd.EditContext(stage, self.layer):
            root = UsdGeom.Xform.Define(stage, self.path)
            root.CreatePurposeAttr("guide")
            for name, color in (("Source", (1.0, 0.55, 0.05)), ("Microphone", (0.05, 0.7, 1.0))):
                obj = UsdGeom.Sphere.Define(stage, self.path + "/" + name)
                obj.CreateRadiusAttr(0.065 / self.unit)
                obj.CreateDisplayColorAttr([color])
                self.positions.append(obj.AddTranslateOp())
            line = UsdGeom.BasisCurves.Define(stage, self.path + "/Direct")
            line.CreateTypeAttr("linear")
            line.CreateCurveVertexCountsAttr([2])
            line.CreateWidthsAttr([0.02 / self.unit] * 2)
            self.points = line.CreatePointsAttr([(0., 0., 0.)] * 2)
            self.color = line.CreateDisplayColorAttr([(0.2, 1.0, 0.55)])

    def update(self, scene):
        points = np.array([v[0] for v in scene.last_positions]) / self.unit
        if self.y_up:
            points = points[:, [0, 2, 1]] * [1, 1, -1]
        with Usd.EditContext(self.stage, self.layer):
            for op, p in zip(self.positions, points):
                op.Set(tuple(map(float, p)))
            self.points.Set([tuple(map(float, p)) for p in points])
            self.color.Set(
                [(1.0, 0.15, 0.05) if scene.transmission[0, 0] < 1 else (0.2, 1.0, 0.55)]
            )

    def close(self):
        with Usd.EditContext(self.stage, self.layer):
            self.stage.RemovePrim(self.path)


def omni_path(stage):
    index = 0
    while stage.GetPrimAtPath(f"/AuralisMonitor_{index}"):
        index += 1
    return f"/AuralisMonitor_{index}"
