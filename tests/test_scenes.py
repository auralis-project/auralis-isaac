"""Check USD and acoustic geometry."""

import numpy as np
import pytest

pytest.importorskip("trimesh")
pytest.importorskip("manifold3d")
from auralis_isaac.field import fingerprint
from auralis_isaac.scenes import apartment
from auralis_isaac.usd import load_usd, reduce_mesh


@pytest.mark.parametrize("area", [20, 48, 150])
def test_air_mesh(area, tmp_path):
    import trimesh

    a = apartment(3, area)
    assert a.metadata == apartment(3, area).metadata
    assert a.metadata != apartment(4, area).metadata
    path = tmp_path / "test.usdc"
    a.save(path)
    restored = load_usd(path)
    assert fingerprint(a) == fingerprint(restored)
    volumes = []
    for scene in [restored, apartment(3, area, "closed")]:
        v, f, m = scene.surfaces()
        mesh = trimesh.Trimesh(v, f[:, ::-1])
        assert mesh.is_volume
        assert len(m) == len(f)
        volumes.append(mesh.volume)
        for key in ["robot", "source"]:
            p = scene.metadata[key]
            for part in scene.parts:
                lo, hi = part.vertices
                assert not np.all((lo < [p[0], p[1], 1.2]) & (hi > [p[0], p[1], 1.2]))
    expected = sum(d["width"] * 2.1 * a.metadata["thickness"] for d in a.metadata["doors"])
    assert volumes[0] - volumes[1] == pytest.approx(expected, abs=0.0002)


def test_usd_world_transform_and_mapping(tmp_path):
    from pxr import Usd, UsdGeom, UsdShade

    stage = Usd.Stage.CreateInMemory()
    UsdGeom.SetStageMetersPerUnit(stage, 0.01)
    UsdGeom.SetStageUpAxis(stage, "Y")
    parent = UsdGeom.Xform.Define(stage, "/World")
    parent.AddTranslateOp().Set((100, 200, 300))
    obj = UsdGeom.Mesh.Define(stage, "/World/Panel")
    obj.CreatePointsAttr([(0, 0, 0), (100, 0, 0), (100, 0, 100), (50, 0, 50), (0, 0, 100)])
    obj.CreateFaceVertexCountsAttr([5])
    obj.CreateFaceVertexIndicesAttr([0, 1, 2, 3, 4])
    material = UsdShade.Material.Define(stage, "/Mat/Oak")
    UsdShade.MaterialBindingAPI.Apply(obj.GetPrim()).Bind(material)
    hidden = UsdGeom.Cube.Define(stage, "/World/Hidden")
    hidden.MakeInvisible()
    path = tmp_path / "y.usda"
    stage.GetRootLayer().Export(str(path))
    scene = load_usd(path, mapping={"oak": "wood_panel"})
    assert len(scene.parts) == 1
    assert scene.parts[0].material == "wood_panel"
    mesh = scene.parts[0].mesh()
    np.testing.assert_allclose(mesh.bounds, [[1, -4, 2], [2, -3, 2]])
    assert mesh.area == pytest.approx(0.75)


def test_reduce():
    import trimesh

    mesh = trimesh.creation.icosphere(subdivisions=3)
    v, f = reduce_mesh(mesh.vertices, mesh.faces, 80)
    assert 0 < len(f) <= 80 and np.isfinite(v).all()


def test_usd_instancing_and_primitives(tmp_path):
    from pxr import Usd, UsdGeom

    stage = Usd.Stage.CreateInMemory()
    UsdGeom.SetStageUpAxis(stage, "Z")
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    cylinder = UsdGeom.Cylinder.Define(stage, "/Pipe")
    cylinder.CreateAxisAttr("X")
    cylinder.CreateRadiusAttr(0.5)
    cylinder.CreateHeightAttr(4.0)
    UsdGeom.PointInstancer.Define(stage, "/Instances")
    UsdGeom.Sphere.Define(stage, "/Instances/Prototype")
    path = tmp_path / "test.usda"
    stage.GetRootLayer().Export(str(path))
    with pytest.warns(UserWarning, match="Instances"):
        scene = load_usd(path)
    assert len(scene.parts) == 1
    np.testing.assert_allclose(scene.parts[0].mesh().extents, [4, 1, 1])


def test_merge_refuses_mixed_rooms(tmp_path):
    from auralis_isaac.field import merge

    np.savez(tmp_path / "source0.npz", geometry="unknown")
    with pytest.raises(ValueError, match="Incompatible"):
        merge(tmp_path, scene=apartment())
