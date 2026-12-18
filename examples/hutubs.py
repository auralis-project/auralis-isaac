"""Prepare the HUTUBS pp1 proxy. See docs/validation.md for attribution."""

import hashlib
from pathlib import Path
from urllib.request import urlopen

from auralis_isaac import AcousticRobot

ROOT = Path("runs/validation")
FILES = {
    "pp1_3DheadMesh.ply": "6b71b4bd5d55d5ae51ba2e747b5a33e064edad0fa6adf72c1165bfaf33cdf80e",
    "pp1_HRIRs_measured.sofa": "f626d335c590db687608fff5992972725230d594067b2e6906893bddc85e5173",
}


def prepare():
    import trimesh

    ROOT.mkdir(parents=True, exist_ok=True)
    for name, digest in FILES.items():
        path = ROOT / name
        if not path.exists():
            with urlopen(
                "https://sofacoustics.org/data/database/hutubs/" + name, timeout=60
            ) as stream:
                raw = stream.read()
            if hashlib.sha256(raw).hexdigest() != digest:
                raise ValueError(name)
            path.write_bytes(raw)
        if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            raise ValueError(name)
    mesh = trimesh.load_mesh(ROOT / "pp1_3DheadMesh.ply")
    import manifold3d as md
    import numpy as np

    solid = md.Manifold(
        md.Mesh(np.array(mesh.vertices, dtype="f"), np.array(mesh.faces, dtype="uint32"))
    )
    reduced = solid.simplify(0.003).to_mesh()
    mesh = trimesh.Trimesh(reduced.vert_properties, reduced.tri_verts)
    if not mesh.is_volume:
        raise ValueError("Simplified head must be closed")
    mesh.export(ROOT / "head.ply")
    path = ROOT / "head.urdf"
    path.write_text(
        '<robot name="pp1"><link name="head"><visual><geometry><mesh filename="head.ply"/></geometry></visual></link></robot>'
    )
    robot = AcousticRobot.from_urdf(path)
    for sign in [1, -1]:
        robot.add_microphone("head", [0, sign * 0.13, 0])
    robot.set_material("head", 0.05)
    return robot


if __name__ == "__main__":
    print(prepare().bake(directions=128, workers=5, radius=1.47))
