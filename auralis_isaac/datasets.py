"""Static ReplicaCAD and ProcTHOR readers. Inputs remain in their native datasets."""

import gzip
import json
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from .scenes import Part, Scene
from .usd import preset, reduce_mesh


def _pose(xyz, rotation):
    mat = np.eye(4)
    mat[:3, 3] = xyz
    mat[:3, :3] = rotation.as_matrix()
    return mat


def _origin(node):
    def numbers(value):
        return np.fromstring(value.replace(",", " "), sep=" ")

    origin = node.find("origin")
    if origin is None:
        return np.eye(4)
    return _pose(
        numbers(origin.get("xyz", "0 0 0")),
        Rotation.from_euler("xyz", numbers(origin.get("rpy", "0 0 0"))),
    )


def _visuals(path):
    tree = ET.parse(path)
    parents = {
        j.find("child").get("link"): (j.find("parent").get("link"), _origin(j))
        for j in tree.findall("joint")
    }
    for link in tree.findall("link"):
        pose = np.eye(4)
        name = link.get("name")
        visited = set()
        while name in parents:
            if name in visited:
                raise ValueError("Cycle in URDF")
            visited.add(name)
            name, transform = parents[name]
            pose = transform @ pose
        for visual in link.findall("visual"):
            mesh = visual.find("geometry/mesh")
            if mesh is None:
                raise ValueError("Expected ReplicaCAD mesh visual")
            scale = np.fromstring(mesh.get("scale", "1 1 1").replace(",", " "), sep=" ")
            yield (
                path.parent / mesh.get("filename"),
                pose @ _origin(visual) @ np.diag([*scale, 1.0]),
            )


def replica(path, root=None, limit=750):
    """Load Habitat wxyz placements, GLB node transforms and URDF rest poses."""
    import trimesh

    path = Path(path)
    root = Path(root or path.parents[2]).resolve()
    doc = json.loads(path.read_text())
    scene = Scene(metadata={"kind": "replica", "id": path.name, "source_faces": 0})
    up = _pose([0, 0, 0], Rotation.from_euler("x", 90, degrees=True))

    def add(asset, matrix, label):
        asset = asset.resolve()
        if not asset.is_relative_to(root) or asset.suffix.lower() != ".glb":
            raise ValueError(f"Unexpected ReplicaCAD asset {asset}")
        model = trimesh.load_scene(asset, skip_materials=True)
        for node in model.graph.nodes_geometry:
            xf, key = model.graph[node]
            mesh = model.geometry[key].copy()
            mesh.apply_transform(matrix @ xf)
            scene.metadata["source_faces"] += len(mesh.faces)
            v, f = reduce_mesh(mesh.vertices, mesh.faces, limit)
            mat = preset(label + " " + node)
            scene.parts.append(Part(label, mat, v, f))

    for group, instances in (
        ("stages", [doc["stage_instance"]]),
        ("objects", doc.get("object_instances", [])),
        ("urdf", doc.get("articulated_object_instances", [])),
    ):
        for obj in instances:
            name = obj["template_name"]
            if Path(name).name != name:
                raise ValueError("Expected a ReplicaCAD template name")
            w, x, y, z = obj.get("rotation", [1, 0, 0, 0])
            xf = up @ _pose(obj.get("translation", [0, 0, 0]), Rotation.from_quat([x, y, z, w]))
            xf[:3, :3] *= float(obj.get("uniform_scale", 1))
            if group == "urdf":
                paths = list((root / group).glob(f"*/{name}.urdf"))
                if len(paths) != 1:
                    raise ValueError(f"Need one URDF for {name}")
                for mesh, transform in _visuals(paths[0]):
                    add(mesh, xf @ transform, name)
            else:
                config = (
                    root
                    / "configs"
                    / group
                    / (
                        name
                        + (".stage_config.json" if group == "stages" else ".object_config.json")
                    )
                )
                cfg = json.loads(config.read_text())
                xf[:3, :3] = xf[:3, :3] @ np.diag(cfg.get("scale", [1, 1, 1]))
                if obj.get("translation_origin", "COM") == "COM":
                    xf[:3, 3] -= xf[:3, :3] @ np.array(cfg.get("COM", [0, 0, 0]))
                add(config.parent / cfg["render_asset"], xf, name)
    return scene


def houses(path):
    path = Path(path)
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8") as file:
        if path.name.endswith((".json", ".json.gz")):
            data = json.load(file)
            yield from data if isinstance(data, list) else [data]
        else:
            for line in file:
                if line.strip():
                    yield json.loads(line)


# AI2-THOR object ids do not embed meshes. Only model large known furniture.
SIZES = {
    "sofa": (1.8, 0.78, 0.85),
    "bed": (1.45, 2, 0.62),
    "armchair": (0.8, 0.75, 0.9),
    "chair": (0.48, 0.5, 0.9),
    "diningtable": (1.4, 0.85, 0.75),
    "desk": (1.2, 0.65, 0.76),
    "coffeetable": (0.95, 0.55, 0.42),
    "sidetable": (0.48, 0.48, 0.5),
    "shelvingunit": (0.85, 0.32, 1.7),
    "fridge": (0.85, 0.77, 1.8),
    "dresser": (1.1, 0.5, 0.87),
    "tvstand": (1.4, 0.5, 0.6),
}


def procthor(doc):
    """Convert orthogonal Unity houses to Z-up static surfaces with wall openings."""
    import trimesh
    from shapely.geometry import Polygon

    scene = Scene(
        metadata={"kind": "procthor", "rooms": len(doc["rooms"]), "proxies": 0, "omitted": 0}
    )
    walls = {w["id"]: w for w in doc["walls"]}
    height = max(p["y"] for w in walls.values() for p in w["polygon"])

    def xy(p):
        return np.array([p["x"], p["z"]], float)

    for room in doc["rooms"]:
        poly = Polygon([xy(p) for p in room["floorPolygon"]])
        mat = preset(str(room.get("floorMaterial", "")) + " floor")
        for z, material in [(-0.08, mat), (height, "plaster")]:
            mesh = trimesh.creation.extrude_polygon(poly, 0.08, engine="earcut")
            mesh.apply_translation([0, 0, z])
            label = room["id"]
            if not label.startswith("room|"):
                label = "room|" + label
            scene.parts.append(Part(label, material, mesh.vertices, mesh.faces))

    def bounds(w):
        a, b = map(xy, w["polygon"][:2])
        return np.minimum(a, b), np.maximum(a, b)

    cuts = {}
    for group in ("doors", "windows"):
        for item in doc.get(group, []):
            wall = walls[item["wall0"]]
            a, b = map(xy, wall["polygon"][:2])
            axis = int(abs(b - a).argmax())
            low, high = item["holePolygon"]
            x, y = sorted(a[axis] + np.sign(b[axis] - a[axis]) * p["x"] for p in (low, high))
            mat = (
                "glass_window"
                if group == "windows"
                else ("door_wood" if item.get("openness", 1) < 0.5 else None)
            )
            cuts.setdefault(tuple(np.ravel(bounds(wall))), []).append(
                (x, y, low["y"], high["y"], mat)
            )
    seen = set()
    for w in walls.values():
        lo, hi = bounds(w)
        key = tuple(np.ravel((lo, hi)))
        if key in seen or w.get("empty") or w["id"].startswith("wall|exterior|"):
            continue
        seen.add(key)
        axis = int((hi - lo).argmax())
        if hi[1 - axis] != lo[1 - axis]:
            raise ValueError("Non-orthogonal ProcTHOR wall")
        a, b = lo[axis], hi[axis]

        def panel(u, v, z0, z1, material, lo=lo, hi=hi, axis=axis, w=w):
            if v - u < 1e-5 or z1 - z0 < 1e-5:
                return
            start = lo.copy()
            end = hi.copy()
            start[axis], end[axis] = u, v
            start[1 - axis] -= 0.04
            end[1 - axis] += 0.04
            scene.box(w["id"], material, (*start, z0), (*end, z1))

        wall_mat = preset(str(w.get("material", "")) + " wall")
        for u, v, z0, z1, mat in sorted(cuts.get(key, [])):
            u, v = max(a, u), min(v, b)
            panel(a, u, 0, height, wall_mat)
            panel(u, v, 0, z0, wall_mat)
            panel(u, v, z1, height, wall_mat)
            if mat:
                panel(u, v, z0, z1, mat)
            a = max(a, v)
        panel(a, b, 0, height, wall_mat)
    for obj in doc.get("objects", []):
        name = obj["id"].split("|")[0].lower()
        if name not in SIZES:
            scene.metadata["omitted"] += 1
            continue
        size = SIZES[name]
        mesh = trimesh.creation.box(size)
        mesh.apply_transform(
            _pose(
                [*xy(obj["position"]), size[2] / 2],
                Rotation.from_euler("z", -obj["rotation"]["y"], degrees=True),
            )
        )
        scene.parts.append(Part(name, preset(name), mesh.vertices, mesh.faces))
        scene.metadata["proxies"] += 1
    return scene
