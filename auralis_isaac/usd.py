"""Import USD geometry and acoustic materials."""

import json
import warnings

import numpy as np

from .scenes import Part, Scene


def preset(name, mapping=None):
    text = name.lower()
    for key, value in (mapping or {}).items():
        if key.lower() in text:
            return value
    for keys, material in [
        ("window glass", "glass_window"),
        ("curtain", "curtain_heavy"),
        ("rug carpet sofa couch cushion mattress bed fabric", "carpet_heavy"),
        ("tile ceiling", "acoustic_tile"),
        ("brick", "brick"),
        ("concrete cement", "concrete"),
        ("door", "door_wood"),
        ("metal steel fridge", "metal_panel"),
        ("marble", "marble"),
        ("floor parquet", "parquet"),
        ("cabinet table chair wood shelf drawer desk", "wood_panel"),
        ("wall plaster drywall", "plaster"),
    ]:
        if any(k in text for k in keys.split()):
            return material
    return "default"


def reduce_mesh(vertices, faces, limit):
    import trimesh

    mesh = trimesh.Trimesh(vertices, faces, process=False)
    mesh.update_faces(mesh.nondegenerate_faces() & mesh.unique_faces())
    mesh.remove_unreferenced_vertices()
    if limit and len(mesh.faces) > limit:
        mesh = mesh.simplify_quadric_decimation(face_count=limit)
    if not len(mesh.faces) or not np.isfinite(mesh.vertices).all():
        raise ValueError("Invalid or empty mesh after simplification")
    return np.asarray(mesh.vertices), np.asarray(mesh.faces)


def triangles(vertices, counts, indices, holes):
    if sum(counts) != len(indices) or np.any(indices < 0) or np.any(indices >= len(vertices)):
        raise ValueError("Invalid polygon indices")
    if np.all(counts == 3) and not holes:
        return indices.reshape(-1, 3), np.arange(len(counts))
    import mapbox_earcut

    out, ids = [], []
    offset = 0
    for i, n in enumerate(counts):
        loop = indices[offset : offset + n]
        offset += n
        if i in holes or n < 3:
            continue
        v = vertices[loop]
        normal = np.cross(v, np.roll(v, -1, axis=0)).sum(0)
        flat = np.delete(v, np.abs(normal).argmax(), axis=1)
        tri = loop[mapbox_earcut.triangulate_float64(flat, np.array([n], dtype=np.uint32))].reshape(
            -1, 3
        )
        if len(tri):
            a, b, c = vertices[tri[0]]
            if np.dot(np.cross(b - a, c - a), normal) < 0:
                tri = tri[:, ::-1]
            out.extend(tri)
            ids.extend([i] * len(tri))
    return np.asarray(out, dtype=int), np.asarray(ids, dtype=int)


def load_usd(
    path,
    limit=3000,
    mapping=None,
    use_paths=False,
    *,
    scope="/",
    exclude=(),
    time=None,
    static_only=False,
    proxy=False,
    bounds=None,
    min_size=0.0,
):
    """Read a file or a live stage, optionally restricted to a static subtree."""
    import trimesh
    from pxr import Usd, UsdGeom, UsdPhysics, UsdShade

    stage = path if isinstance(path, Usd.Stage) else Usd.Stage.Open(str(path))
    start = stage.GetPrimAtPath(scope)
    if not start:
        raise ValueError(f"Unknown acoustic scope {scope}")
    time = Usd.TimeCode.Default() if time is None else Usd.TimeCode(time)
    unit = UsdGeom.GetStageMetersPerUnit(stage)
    axis = UsdGeom.GetStageUpAxis(stage)
    root = stage.GetDefaultPrim()
    meta = root.GetAttribute("auralis:metadata").Get() if root else None
    scene = Scene(metadata=json.loads(meta) if meta else {"kind": "usd"})
    cache = UsdGeom.XformCache(time)
    boxes = UsdGeom.BBoxCache(time, ["default", "render", "proxy"])
    if proxy:
        scene.metadata = {"kind": "usd", "proxy": True}

    def region(box):
        bounds3d = box.ComputeAlignedRange()
        if bounds3d.IsEmpty():
            return None
        corners = np.array([bounds3d.GetMin(), bounds3d.GetMax()]) * unit
        if axis == "Y":
            corners = corners[:, [0, 2, 1]] * [1, -1, 1]
        lo, hi = np.sort(corners, axis=0)
        if bounds is not None and (np.any(lo > bounds[1]) or np.any(hi < bounds[0])):
            return None
        if np.max(hi - lo) < min_size:
            return None
        return lo, np.maximum(hi, lo + 0.001)

    def material(prim):
        explicit = prim.GetAttribute("auralis:material").Get()
        if explicit:
            return explicit
        bound, _ = UsdShade.MaterialBindingAPI(prim).ComputeBoundMaterial()
        label = bound.GetPrim().GetName() if bound else ""
        if use_paths and label:
            return label
        return preset(label + " " + str(prim.GetPath()), mapping)

    skipped = set()
    traversal = iter(Usd.PrimRange(start, Usd.TraverseInstanceProxies()))
    for prim in traversal:
        if any(prim.GetPath().HasPrefix(p) for p in exclude) or (
            static_only and prim.HasAPI(UsdPhysics.RigidBodyAPI)
        ):
            traversal.PruneChildren()
            continue
        if prim.IsA(UsdGeom.PointInstancer):
            if proxy:
                obj = UsdGeom.PointInstancer(prim)
                if obj.ComputeVisibility(time) != "invisible" and obj.ComputePurpose() != "guide":
                    ids = range(len(obj.GetProtoIndicesAttr().Get(time)))
                    mask = obj.ComputeMaskAtTime(time)
                    for i, box in enumerate(boxes.ComputePointInstanceWorldBounds(obj, list(ids))):
                        extent = region(box)
                        if extent and (not len(mask) or mask[i]):
                            scene.box(f"{prim.GetPath()}_{i}", material(prim), *extent)
            else:
                skipped.add(str(prim.GetPath()))
            traversal.PruneChildren()
            continue
        if not prim.IsA(UsdGeom.Gprim):
            continue
        obj = UsdGeom.Imageable(prim)
        if obj.ComputeVisibility(time) == "invisible" or obj.ComputePurpose() == "guide":
            continue
        if proxy or bounds is not None or min_size:
            extent = region(boxes.ComputeWorldBound(prim))
            if not extent:
                continue
            if proxy:
                scene.box(str(prim.GetPath()), material(prim), *extent)
                continue
        matrix = np.array(cache.GetLocalToWorldTransform(prim))
        name = (
            str(prim.GetPath())
            if use_paths
            else prim.GetAttribute("auralis:name").Get() or str(prim.GetPath())
        )
        mat = material(prim)
        reverse = False
        if prim.IsA(UsdGeom.Sphere):
            mesh = trimesh.creation.icosphere(
                subdivisions=2, radius=prim.GetAttribute("radius").Get()
            )
            vertices, faces = mesh.vertices, mesh.faces
        elif prim.GetTypeName() in ("Cylinder", "Cone", "Capsule"):
            radius = prim.GetAttribute("radius").Get()
            height = prim.GetAttribute("height").Get()
            if prim.IsA(UsdGeom.Cone):
                mesh = trimesh.creation.cone(radius, height).apply_translation([0, 0, -height / 2])
            elif prim.IsA(UsdGeom.Capsule):
                mesh = trimesh.creation.capsule(radius=radius, height=height)
            else:
                mesh = trimesh.creation.cylinder(radius, height)
            direction = np.eye(3)["XYZ".index(prim.GetAttribute("axis").Get())]
            mesh.apply_transform(trimesh.geometry.align_vectors([0, 0, 1], direction))
            vertices, faces = mesh.vertices, mesh.faces
        elif prim.IsA(UsdGeom.Cube):
            mesh = trimesh.creation.box([UsdGeom.Cube(prim).GetSizeAttr().Get()] * 3)
            vertices, faces = mesh.vertices, mesh.faces
        elif prim.IsA(UsdGeom.Mesh):
            obj = UsdGeom.Mesh(prim)
            vertices = np.array(obj.GetPointsAttr().Get(time), float)
            reverse = obj.GetOrientationAttr().Get() == "leftHanded"
        else:
            skipped.add(str(prim.GetPath()))
            continue
        vertices = (vertices @ matrix[:3, :3] + matrix[3, :3]) * unit
        if axis == "Y":
            vertices = vertices[:, [0, 2, 1]] * [1, -1, 1]
        if not prim.IsA(UsdGeom.Mesh):
            if prim.IsA(UsdGeom.Cube) and np.allclose(
                np.sort(abs(matrix[:3, :3]), axis=1)[:, :2], 0, atol=1e-10
            ):
                scene.box(name, mat, vertices.min(0), vertices.max(0))
                continue
            materials = np.full(len(faces), mat, dtype=object)
        else:
            counts = np.asarray(obj.GetFaceVertexCountsAttr().Get())
            faces, groups = triangles(
                vertices,
                counts,
                np.asarray(obj.GetFaceVertexIndicesAttr().Get()),
                set(obj.GetHoleIndicesAttr().Get() or []),
            )
            materials = np.full(len(counts), mat, dtype=object)
            for subset in UsdShade.MaterialBindingAPI(prim).GetMaterialBindSubsets():
                materials[list(subset.GetIndicesAttr().Get())] = material(subset.GetPrim())
            materials = materials[groups]
        if reverse != (np.linalg.det(matrix[:3, :3]) < 0):
            faces = faces[:, ::-1]
        for label in np.unique(materials):
            v, f = reduce_mesh(vertices, faces[materials == label], limit)
            scene.parts.append(Part(name, label, v, f))
    if skipped:
        warnings.warn(f"Unsupported USD geometry: {sorted(skipped)[:8]}")
    if not scene.parts:
        raise ValueError("No supported visible USD geometry")
    if scene.metadata.get("kind") == "apartment" and any(p.faces is not None for p in scene.parts):
        scene.metadata["kind"] = "usd"
    return scene
