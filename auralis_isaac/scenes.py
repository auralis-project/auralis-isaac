"""Static room geometry in metres, Z up, shared by USD, Newton and Auralis."""

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

COLORS = {
    "carpet_heavy": (0.16, 0.36, 0.42),
    "wood_panel": (0.46, 0.26, 0.12),
    "door_wood": (0.32, 0.16, 0.08),
    "parquet": (0.65, 0.48, 0.30),
    "metal_panel": (0.35, 0.39, 0.42),
    "glass_window": (0.32, 0.7, 0.84),
}


@dataclass
class Part:
    name: str
    material: str
    vertices: np.ndarray
    faces: np.ndarray | None = None

    def mesh(self):
        import trimesh

        if self.faces is None:
            lo, hi = self.vertices
            return trimesh.creation.box(hi - lo).apply_translation((hi + lo) / 2)
        return trimesh.Trimesh(self.vertices, self.faces, process=False)


@dataclass
class Scene:
    parts: list = field(default_factory=list)
    metadata: dict = field(default_factory=dict)

    def box(self, name, material, lo, hi):
        bounds = np.round(np.array([lo, hi], float), 6)
        if not np.isfinite(bounds).all() or np.any(bounds[0] >= bounds[1]):
            raise ValueError(f"Invalid bounds for {name}: {bounds}")
        self.parts.append(Part(name, material, bounds))

    def surfaces(self):
        """Cut solid furniture and partitions out of the air for procedural interiors."""
        if self.metadata.get("kind") == "procthor":
            return self._house_air()
        if self.metadata.get("kind") == "apartment":
            import trimesh

            size = np.asarray(self.metadata["size"])
            space = trimesh.creation.box(size).apply_translation(size / 2)
            inside = [p for p in self.parts if not p.name.startswith("shell_")]
            mesh = trimesh.boolean.difference(
                [space] + [p.mesh() for p in inside], engine="manifold"
            )
            if not mesh.is_volume:
                raise ValueError("Air volume is not watertight")
            # Auralis expects room normals facing into the air.
            centers = mesh.triangles_center
            labels = np.full(len(centers), "", dtype=object)
            for part in self.parts:
                lo, hi = part.vertices
                mask = ((centers >= lo - 1e-5) & (centers <= hi + 1e-5)).all(axis=1)
                labels[mask] = part.material
            if (labels == "").any():
                raise ValueError("Unclassified air boundary")
            return mesh.vertices, mesh.faces[:, ::-1], labels.astype(str)
        vertices, faces, labels = [], [], []
        offset = 0
        for part in self.parts:
            mesh = part.mesh()
            vertices.append(mesh.vertices)
            faces.append(mesh.faces + offset)
            labels.extend([part.material] * len(mesh.faces))
            offset += len(mesh.vertices)
        if not vertices:
            raise ValueError("No supported geometry")
        return np.vstack(vertices), np.vstack(faces), np.asarray(labels)

    def _house_air(self):
        """Union floor footprints, then subtract partitions and furniture in one pass."""
        import manifold3d as md

        materials = {}
        air, solids = [], []
        # Match the micrometre rounding of wall panels to avoid a hairline
        # gap between their tops and the ceiling after welding in Auralis.
        height = round(
            float(max(p.vertices[:, 2].min() for p in self.parts if p.name.startswith("room|"))), 6
        )
        for part in self.parts:
            floor = part.name.startswith("room|")
            if floor and part.vertices[:, 2].min() > 0:
                continue
            mesh = part.mesh()
            vertices = np.array(mesh.vertices, dtype=np.float32)
            if floor:
                vertices[:, 2] = np.where(vertices[:, 2] < 0, 0, height)
            obj = md.Manifold(
                md.Mesh(vertices, np.array(mesh.faces, dtype=np.uint32))
            ).as_original()
            if obj.is_empty():
                raise ValueError(f"Invalid solid {part.name}")
            materials[obj.original_id()] = part.material
            (air if floor else solids).append(obj)
        volume = md.Manifold.batch_boolean(air, md.OpType.Add)
        boundary = md.Manifold.batch_boolean([volume, *solids], md.OpType.Subtract).to_mesh()
        vertices = boundary.vert_properties[:, :3].copy()
        faces = boundary.tri_verts[:, ::-1].astype(int)
        names = np.repeat(
            [materials[i] for i in boundary.run_original_id], np.diff(boundary.run_index) // 3
        ).astype(object)
        names[np.isclose(vertices[faces, 2], height).all(axis=1)] = "plaster"
        return vertices, faces, names.astype(str)

    def room(self):
        import auralis as au

        vertices, faces, labels = self.surfaces()
        names, ids = np.unique(labels, return_inverse=True)
        return au.Room(vertices, faces, ids, names, {str(n): str(n) for n in names})

    def save(self, path):
        """Write collision geometry with explicit acoustic presets and a metadata sidecar."""
        from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics

        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        stage = Usd.Stage.CreateInMemory()
        UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
        UsdGeom.SetStageMetersPerUnit(stage, 1.0)
        root = UsdGeom.Xform.Define(stage, "/Apartment").GetPrim()
        stage.SetDefaultPrim(root)

        def attr(prim, key, value):
            prim.CreateAttribute("auralis:" + key, Sdf.ValueTypeNames.String).Set(value)

        attr(root, "metadata", json.dumps(self.metadata, sort_keys=True))
        for i, p in enumerate(self.parts):
            key = f"/Apartment/part_{i}"
            if p.faces is None:
                obj = UsdGeom.Cube.Define(stage, key)
                obj.CreateSizeAttr(1.0)
                a, b = p.vertices
                obj.AddTranslateOp().Set(Gf.Vec3d(*((a + b) / 2)))
                obj.AddScaleOp(UsdGeom.XformOp.PrecisionDouble).Set(Gf.Vec3d(*(b - a)))
            else:
                obj = UsdGeom.Mesh.Define(stage, key)
                obj.CreatePointsAttr(p.vertices.astype("f").tolist())
                obj.CreateFaceVertexCountsAttr([3] * len(p.faces))
                obj.CreateFaceVertexIndicesAttr(p.faces.ravel().tolist())
                obj.CreateSubdivisionSchemeAttr("none")
            obj.CreateDisplayColorAttr([COLORS.get(p.material, (0.78, 0.76, 0.71))])
            prim = obj.GetPrim()
            UsdPhysics.CollisionAPI.Apply(prim)
            attr(prim, "material", p.material)
            attr(prim, "name", p.name)
        if not stage.GetRootLayer().Export(str(path)):
            raise OSError(path)
        path.with_suffix(".json").write_text(json.dumps(self.metadata, indent=2) + "\n")


def apartment(seed=0, area=None, doors="open"):
    """Build four furnished rooms along a central passage with independent doors."""
    rng = np.random.default_rng(seed)
    area = float(area if area is not None else rng.uniform(20, 150))
    if not 20 <= area <= 150 or doors not in ("open", "closed", "random"):
        raise ValueError("Expected 20 to 150 square metres and open, closed or random doors")
    w = round(np.sqrt(area * rng.uniform(1.05, 1.32)), 6)
    d = round(area / w, 6)
    h = round(rng.uniform(2.5, 3.2), 4)
    t = round(rng.uniform(0.09, 0.17), 4)
    hall = round(rng.uniform(1.0, 1.22), 4)
    left, right = (w - hall) / 2, (w + hall) / 2
    split = round(d * rng.uniform(0.46, 0.54), 6)
    wall = str(rng.choice(["plaster", "drywall", "brick"]))
    floor = str(rng.choice(["parquet", "wood_floor", "carpet_thin"]))
    ceiling = str(rng.choice(["plaster", "acoustic_tile"]))
    scene = Scene(
        metadata={
            "kind": "apartment",
            "seed": int(seed),
            "size": [w, d, h],
            "thickness": t,
            "area": area,
            "doors": [],
            "rooms": [],
            "hall": [left, right],
        }
    )
    box = scene.box
    box("shell_floor", floor, (0, 0, -t), (w, d, 0))
    box("shell_ceiling", ceiling, (0, 0, h), (w, d, h + t))
    for x in [-t, w]:
        box("shell_side", wall, (x, 0, 0), (x + t, d, h))
    for y in [-t, d]:
        box("shell_end", wall, (0, y, 0), (w, y + t, h))
    for x0, x1 in [(0, left - t), (right + t, w)]:
        box("partition", wall, (x0, split - t / 2, 0), (x1, split + t / 2, h))
    types = list(rng.permutation(["living", "bedroom", "kitchen", "study"]))
    for side, (a, b, x) in enumerate([(0, left - t, left - t), (right + t, w, right)]):
        for row, (c, e) in enumerate([(0, split - t / 2), (split + t / 2, d)]):
            kind = str(types.pop())
            depth = e - c
            door_width = min(1.0, depth * 0.55)
            cy = c + depth * rng.uniform(0.46, 0.54)
            low, high = cy - door_width / 2, cy + door_width / 2
            box("jamb", wall, (x, c, 0), (x + t, low, h))
            box("jamb", wall, (x, high, 0), (x + t, e, h))
            box("lintel", wall, (x, low, 2.1), (x + t, high, h))
            closed = doors == "closed" or (doors == "random" and rng.random() < 0.5)
            if closed:
                box("door", "door_wood", (x, low, 0), (x + t, high, 2.1))
            scene.metadata["doors"].append(
                {"center": [x + t / 2, cy], "width": door_width, "closed": closed}
            )
            scene.metadata["rooms"].append({"name": kind, "bounds": [a, c, b, e]})
            # Reserve the inner half of each room for the robot and emitter.
            length = min(2.0, depth * 0.82)
            width = min(0.89, (b - a) * 0.37)
            start = c + 0.08
            edge = a + 0.03 if not side else b - 0.03 - width

            def furnish(name, mat, x0, x1, y0, y1, z0, z1, edge=edge, start=start):
                box(name, mat, (edge + x0, start + y0, z0), (edge + x1, start + y1, z1))

            wood = "wood_panel"
            if kind in ("living", "bedroom"):
                couch = kind == "living"
                furnish("sofa" if couch else "bed", "carpet_heavy", 0, width, 0, length, 0, 0.46)
                if couch:
                    back = 0 if not side else width - 0.13
                    furnish("back", "carpet_heavy", back, back + 0.13, 0, length, 0.46, 0.91)
                else:
                    furnish("headboard", wood, 0, width, 0, 0.1, 0.46, 0.84)
            elif kind == "kitchen":
                furnish("counter", wood, 0, width, 0, length, 0, 0.85)
                furnish("worktop", "marble", 0, width, 0, length, 0.85, 0.9)
            else:
                furnish("shelf", wood, 0, width * 0.6, 0, length * 0.35, 0, 1.95)
                furnish("table", wood, 0, width, length * 0.43, length, 0.72, 0.79)
                for u in [0.04, width - 0.10]:
                    for v in [length * 0.43 + 0.04, length - 0.10]:
                        furnish("leg", wood, u, u + 0.055, v, v + 0.055, 0, 0.72)
            cx = a + (b - a) * (0.68 if not side else 0.32)
            pos = [cx, cy]
            scene.metadata["rooms"][-1]["anchor"] = pos
    # Cover the small wall junctions beside both cross walls.
    for x in (left - t, right):
        box("junction", wall, (x, split - t / 2, 0), (x + t, split + t / 2, h))
    r, s = scene.metadata["rooms"][0], scene.metadata["rooms"][-1]

    def axes(room, heights):
        u, v = room["anchor"]
        return [[u - 0.12, u + 0.12], [v - 0.16, v + 0.16], heights]

    scene.metadata.update(
        sources=axes(s, [1.25, 1.65]),
        receivers=axes(r, [1.0, 1.4]),
        robot=[*r["anchor"], 0],
        source=[*s["anchor"], 1.45],
    )
    return scene
