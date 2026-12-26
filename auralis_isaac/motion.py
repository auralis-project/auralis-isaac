"""Sample USD and PhysX poses in the acoustic frame."""

import numpy as np


class Poses:
    def __init__(self, stage, time, physics):
        from pxr import Usd, UsdGeom

        self.stage, self.physics = stage, physics
        self.unit = UsdGeom.GetStageMetersPerUnit(stage)
        self.axes = (
            np.eye(3)
            if UsdGeom.GetStageUpAxis(stage) == "Z"
            else np.array([[1.0, 0, 0], [0, 0, 1], [0, -1, 0]])
        )
        self.time = Usd.TimeCode.Default() if time is None else Usd.TimeCode(time)
        self.cache = UsdGeom.XformCache(self.time)

    def matrix(self, path):
        from pxr import Gf, UsdPhysics

        prim = self.stage.GetPrimAtPath(path)
        if not prim:
            raise ValueError(f"Detached prim {path}")
        mat = self.cache.GetLocalToWorldTransform(prim)
        if self.physics is not None:
            body = prim
            while body and not body.HasAPI(UsdPhysics.RigidBodyAPI):
                body = body.GetParent()
            if body:
                pose = self.physics.get_rigidbody_transformation(str(body.GetPath()))
                if pose["ret_val"]:
                    q = pose["rotation"]
                    world = Gf.Matrix4d(1).SetRotate(Gf.Quatd(float(q[3]), Gf.Vec3d(*q[:3])))
                    world.SetTranslateOnly(Gf.Vec3d(*pose["position"]))
                    mat = mat * self.cache.GetLocalToWorldTransform(body).GetInverse() * world
        return mat

    def pose(self, path, offset):
        mat = self.matrix(path)
        rot = np.asarray(mat.ExtractRotationMatrix().GetOrthonormalized()) @ self.axes
        return np.asarray(mat.ExtractTranslation()) @ self.axes * self.unit + offset @ rot, rot.T

    def blocked(self, path, sources, receivers):
        from pxr import UsdGeom

        inv = np.asarray(self.matrix(path).GetInverse())
        cache = UsdGeom.BBoxCache(self.time, ["default", "render", "proxy"])
        box = cache.ComputeUntransformedBound(self.stage.GetPrimAtPath(path)).ComputeAlignedRange()
        if box.IsEmpty():
            raise ValueError(f"Missing obstacle geometry {path}")

        def local(v):
            return v @ self.axes.T @ inv[:3, :3] / self.unit + inv[3, :3]

        a = local(sources)[:, None]
        ray = local(receivers)[None] - a
        small = np.abs(ray) < 1.0e-10
        lo = np.asarray(box.GetMin()) - a
        hi = np.asarray(box.GetMax()) - a
        ends = np.stack([lo, hi]) / np.where(small, 1.0, ray)
        near = np.where(small, -np.inf, ends.min(0)).max(-1)
        far = np.where(small, np.inf, ends.max(0)).min(-1)
        return (np.maximum(0, near) < np.minimum(1, far)) & ~np.any(
            small & ((lo > 0) | (hi < 0)), axis=-1
        )


def render_motion(scene, times, *, geometry_times=None, doppler=True, hop=512):
    """Render a USD animation at the first receiver with Auralis room snapshots."""
    import auralis as au
    from auralis.engine.rendering.motion import Trajectory

    from .usd import load_usd

    if scene.array or len(scene.microphones) != 1 or scene.patterns != ["omni"]:
        raise ValueError("DynamicScene expects one omnidirectional listener")
    times = np.asarray(times, float)
    if (
        times.ndim != 1
        or len(times) < 2
        or times[0] != 0
        or not np.isfinite(times).all()
        or np.any(np.diff(times) <= 0)
    ):
        raise ValueError("Use increasing seconds from zero")
    keys = np.asarray(times if geometry_times is None else geometry_times, float)
    if (
        keys.ndim != 1
        or not keys.size
        or not np.isfinite(keys).all()
        or keys[0] != 0
        or np.any(np.diff(keys) <= 0)
        or keys[-1] > times[-1]
    ):
        raise ValueError("Use increasing geometry keys within the recording")
    rate = scene.stage.GetTimeCodesPerSecond()
    frames = [scene.positions(t * rate) for t in times]
    sources = np.stack([s for s, m in frames])
    receivers = np.stack([m[0] for s, m in frames])
    omit = scene.exclude + [s.path for s in scene.sources] + [scene.microphones[0][0]]

    def room(t):
        return load_usd(
            scene.stage,
            scope=scene.scope,
            time=t * rate,
            exclude=omit,
            mapping=scene.mapping,
            **scene.geometry,
        ).room()

    sim = au.Simulation(
        room(0),
        [au.Source(p, name=f"s{i}") for i, p in enumerate(sources[0])],
        [au.Receiver(receivers[0], name="listener")],
        mode="advanced",
        ir_length=scene.ir_length,
        engine={
            "fs": scene.sample_rate,
            "n_rays": 600,
            "ism_order": 1,
            "fdtd": False,
            "diffraction": True,
            "max_edges": 8,
            "tail_seed": "fixed",
            "engine": "native",
        },
    )
    dynamic = au.DynamicScene(sim)
    for t in keys[1:]:
        dynamic.add_room(t, room(t))
    x = np.stack([s.samples(0, round(times[-1] * scene.sample_rate)) for s in scene.sources])
    tracks = [Trajectory(times, p) for p in sources.transpose(1, 0, 2)]
    return dynamic.render(
        x,
        source_tracks=tracks,
        receiver_track=Trajectory(times, receivers),
        doppler=doppler,
        hop=hop,
    ).T
