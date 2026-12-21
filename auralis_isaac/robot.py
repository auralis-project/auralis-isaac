"""Bake rigid microphone arrays from robot assets and attach them in Isaac Lab."""

import hashlib
import json
import tempfile
from pathlib import Path
from xml.etree import ElementTree

import numpy as np


def vector(value):
    v = np.asarray(value, dtype=float)
    if v.shape != (3,) or not np.isfinite(v).all():
        raise ValueError("Expected a finite 3D vector")
    return v


def xyz(text):
    return vector((text or "0 0 0").split())


def urdf_parts(path, packages):
    import trimesh
    from scipy.spatial.transform import Rotation

    root = ElementTree.parse(path).getroot()
    poses = {}
    links = {node.attrib["name"]: node for node in root.findall("link")}
    for joint in root.findall("joint"):
        poses[joint.find("child").attrib["link"]] = (
            joint.find("parent").attrib["link"],
            joint.find("origin"),
        )

    def transform(origin):
        matrix = np.eye(4)
        if origin is not None:
            matrix[:3, 3] = xyz(origin.get("xyz"))
            matrix[:3, :3] = Rotation.from_euler("xyz", xyz(origin.get("rpy"))).as_matrix()
        return matrix

    frames = {}
    for link in links:
        seen = set()
        frame = np.eye(4)
        parent = link
        while parent in poses:
            if parent in seen:
                raise ValueError("Cyclic URDF")
            seen.add(parent)
            parent, origin = poses[parent]
            frame = transform(origin) @ frame
        if parent not in links:
            raise ValueError("Unknown URDF parent")
        frames[link] = frame
    parts = []
    for link, node in links.items():
        for visual in node.findall("visual") or node.findall("collision"):
            shape = visual.find("geometry")[0]
            if shape.tag == "box":
                mesh = trimesh.creation.box(xyz(shape.get("size")))
            elif shape.tag == "sphere":
                mesh = trimesh.creation.icosphere(
                    subdivisions=2, radius=float(shape.attrib["radius"])
                )
            elif shape.tag == "cylinder":
                mesh = trimesh.creation.cylinder(
                    float(shape.attrib["radius"]), float(shape.attrib["length"])
                )
            elif shape.tag == "mesh":
                name = shape.attrib["filename"]
                if name.startswith("package://"):
                    package, relative = name[10:].split("/", 1)
                    name = Path(packages[package]) / relative
                mesh = trimesh.load_scene(path.parent / name).to_geometry()
                mesh.apply_scale(xyz(shape.get("scale", "1 1 1")))
            else:
                raise ValueError(f"Unknown URDF shape {shape.tag}")
            mat = visual.find("material")
            mesh.apply_transform(frames[link] @ transform(visual.find("origin")))
            parts.append((link, mat.get("name", "default") if mat is not None else "default", mesh))
    return frames, parts


def usd_parts(path, limit):
    from pxr import Usd, UsdGeom, UsdPhysics

    from .usd import load_usd

    stage = Usd.Stage.Open(str(path))
    unit = UsdGeom.GetStageMetersPerUnit(stage)
    cache = UsdGeom.XformCache()
    frames = {}
    parts = []
    for part in load_usd(path, limit, use_paths=True).parts:
        prim = stage.GetPrimAtPath(part.name)
        parent = prim.GetParent()
        while prim and not prim.IsPseudoRoot() and not prim.HasAPI(UsdPhysics.RigidBodyAPI):
            prim = prim.GetParent()
        if not prim or prim.IsPseudoRoot():
            prim = parent if not parent.IsPseudoRoot() else stage.GetPrimAtPath(part.name)
        name = prim.GetName()
        frame = np.asarray(cache.GetLocalToWorldTransform(prim)).T.copy()
        frame[:3, 3] *= unit
        frame[:3, :3] /= np.linalg.norm(frame[:3, :3], axis=0)
        if UsdGeom.GetStageUpAxis(stage) == "Y":
            frame = frame[[0, 2, 1, 3]] * np.array([[1], [-1], [1], [1]])
        if name in frames and not np.allclose(frames[name], frame):
            raise ValueError(f"Ambiguous link {name}")
        frames[name] = frame
        parts.append((name, part.material, part.mesh()))
    return frames, parts


class AcousticRobot:
    """One rigid array, in metres relative to a named link at its reference pose."""

    def __init__(self, frames, parts):
        self.frames = frames
        self.parts = parts
        self.link = None
        self.mics = []
        self.materials = {}
        self.emitters = []
        self.device_ir = None

    @classmethod
    def from_urdf(cls, path, packages=None):
        return cls(*urdf_parts(Path(path), packages or {}))

    @classmethod
    def from_usd(cls, path, limit=600):
        return cls(*usd_parts(path, limit))

    def add_microphone(self, link, position):
        if link not in self.frames or self.link not in (None, link):
            raise ValueError("Use one known rigid link per array")
        pos = vector(position)
        if any(np.allclose(pos, p) for p in self.mics):
            raise ValueError("Duplicate microphone")
        self.link = link
        self.mics.append(pos.copy())
        self.device_ir = None

    def add_motor(self, link, joint):
        self.emitters.append((link, joint))

    def set_material(self, label, absorption, scattering=0.05):
        if not (0 <= absorption <= 1 and 0 <= scattering <= 1):
            raise ValueError("Invalid material coefficients")
        if label not in {s for link, mat, _ in self.parts for s in (link, mat)}:
            raise ValueError("Unknown link or material")
        self.materials[label] = (float(absorption), float(scattering))
        self.device_ir = None

    def geometry(self, links=None):
        if not self.mics:
            raise ValueError("Add microphones before baking")
        mount = np.mean(self.mics, axis=0)
        inverse = np.linalg.inv(self.frames[self.link])
        selected = set(links) if links is not None else {self.link}
        if not selected or selected - {p[0] for p in self.parts}:
            raise ValueError("Missing acoustic geometry for selected links")
        blocks = []
        for link, mat, mesh in self.parts:
            if link in selected:
                local = mesh.copy().apply_transform(inverse)
                coefficients = self.materials.get(link, self.materials.get(mat, (0.05, 0.05)))
                blocks.append((local.vertices - mount, np.asarray(local.faces), coefficients))
        return mount, np.asarray(self.mics) - mount, blocks

    def bake(
        self,
        cache="runs/devices",
        directions=128,
        holdout=0,
        workers=1,
        links=None,
        radius=1.0,
        transition=1700,
        solver="auto",
        engine="gpu",
    ):
        import auralis as au

        from .assets import bake_rigid
        from .device import measure

        if solver == "auto":
            solver = "material" if self.materials else "bem"
        if solver not in ("material", "bem") or engine not in ("native", "gpu"):
            raise ValueError("Unknown device solver or engine")
        if solver == "bem" and self.materials:
            raise ValueError(
                "BEM assumes rigid surfaces. Use the material solver for explicit coefficients"
            )
        if solver == "material" and engine != "gpu":
            raise ValueError("The material bake uses the GPU engine")

        mount, offsets, blocks = self.geometry(links)
        if (
            directions < 12
            or holdout < 0
            or workers < 1
            or not 0.5 <= radius <= 3
            or not 0 < transition <= 8000
        ):
            raise ValueError("Invalid bake parameters")
        vertices = np.vstack([b[0] for b in blocks])
        aperture = np.linalg.norm(offsets, axis=1).max()
        if (
            not np.isfinite(vertices).all()
            or max(aperture, np.linalg.norm(vertices, axis=1).max()) >= radius
        ):
            raise ValueError("Probe sphere must enclose the array and selected geometry")
        if aperture >= 0.007 * 344:
            raise ValueError("Array exceeds the 7 ms device response window")
        faces = []
        labels = []
        materials = {}
        start = 0
        for i, (v, f, (a, s)) in enumerate(blocks):
            faces.append(f + start)
            labels.extend([i] * len(f))
            materials[f"part{i}"] = au.Material(a, scattering=s)
            start += len(v)
        faces = np.vstack(faces)
        params = [
            2,
            solver,
            engine,
            16000,
            344,
            au.__version__,
            directions,
            holdout,
            radius,
            transition,
            [b[2] for b in blocks],
        ]
        key = hashlib.sha256(json.dumps(params).encode())
        for data in (mount, offsets, vertices, faces, np.asarray(labels)):
            key.update(str(data.shape).encode())
            key.update(data.tobytes())
        target = Path(cache) / (key.hexdigest() + (".sofa" if solver == "bem" else ".npz"))
        if solver == "bem":
            files = [target.with_suffix(".mount.json")]
            if holdout:
                files.append(target.with_suffix(".probes.npz"))
            if not all(p.is_file() for p in [target, *files]):
                target.parent.mkdir(parents=True, exist_ok=True)
                with tempfile.TemporaryDirectory(dir=target.parent) as temp:
                    work = Path(temp) / target.name
                    bake_rigid(
                        work,
                        vertices[faces],
                        offsets,
                        mount,
                        directions=directions,
                        holdout=holdout,
                        radius=radius,
                        engine=engine,
                        geometry=key.hexdigest(),
                    )
                    for sidecar in files:
                        (Path(temp) / sidecar.name).replace(sidecar)
                    work.replace(target)
        elif not target.is_file():
            target.parent.mkdir(parents=True, exist_ok=True)
            room = au.Room(vertices, faces, np.asarray(labels), list(materials), materials)
            with tempfile.TemporaryDirectory(dir=target.parent) as temp:
                work = Path(temp) / "device.npz"
                measure(
                    work,
                    room,
                    offsets,
                    mount,
                    key.hexdigest(),
                    directions,
                    holdout,
                    workers,
                    radius=radius,
                    transition=transition,
                    reference_z=float(vertices[:, 2].max() + 0.3),
                )
                work.replace(target)
        self.device_ir = target
        return target

    def attach(self, env, field="runs/hoa/field.npz", **options):
        from .g1 import RobotAudio

        if self.device_ir is None:
            raise ValueError("Bake this array before attachment")
        return RobotAudio(
            env.unwrapped, field, self.device_ir, link=self.link, emitters=self.emitters, **options
        )
