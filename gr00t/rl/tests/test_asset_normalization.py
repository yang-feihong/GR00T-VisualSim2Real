"""Offline CAD baking must preserve surfaces, orientation and parent frames."""
import numpy as np
import pytest

pytest.importorskip('pxr')
from pxr import Gf, Usd, UsdGeom

from gr00t.rl.vlnverse_doors.asset_normalization import normalize_meshes


@pytest.mark.parametrize('scale', [(0.001, 0.002, 0.003), (-0.001, 0.002, 0.003)])
def test_baking_preserves_world_vertices_normals_and_winding(scale):
    stage = Usd.Stage.CreateInMemory()
    parent = UsdGeom.Xform.Define(stage, '/Parent')
    parent.AddTranslateOp().Set((4., -3., 2.))
    mesh = UsdGeom.Mesh.Define(stage, '/Parent/Mesh')
    mesh.CreatePointsAttr([(0., 0., 0.), (100., 0., 0.), (0., 100., 100.)])
    mesh.CreateFaceVertexCountsAttr([3])
    mesh.CreateFaceVertexIndicesAttr([0, 1, 2])
    mesh.CreateNormalsAttr([(0., -1., 1.)])
    mesh.AddRotateZOp().Set(27.)
    mesh.AddScaleOp().Set(Gf.Vec3f(*scale))
    points = np.asarray(mesh.GetPointsAttr().Get(), dtype=float)
    before = np.asarray(UsdGeom.XformCache().GetLocalToWorldTransform(mesh.GetPrim()))
    world = points @ before[:3, :3] + before[3, :3]
    normal = np.asarray(mesh.GetNormalsAttr().Get(), dtype=float) @ np.linalg.inv(before[:3, :3]).T
    normal /= np.linalg.norm(normal, axis=1, keepdims=True)
    audit = normalize_meshes(stage)
    after = np.asarray(UsdGeom.XformCache().GetLocalToWorldTransform(mesh.GetPrim()))
    actual = np.asarray(mesh.GetPointsAttr().Get(), dtype=float) @ after[:3, :3] + after[3, :3]
    actual_normal = np.asarray(mesh.GetNormalsAttr().Get(), dtype=float) @ np.linalg.inv(after[:3, :3]).T
    actual_normal /= np.linalg.norm(actual_normal, axis=1, keepdims=True)
    np.testing.assert_allclose(actual, world, atol=1e-6)
    np.testing.assert_allclose(actual_normal, normal, atol=1e-6)
    np.testing.assert_allclose(mesh.GetLocalTransformation(), np.eye(4))
    assert list(mesh.GetFaceVertexIndicesAttr().Get()) == [0, 1, 2]
    assert mesh.GetOrientationAttr().Get() == ('leftHanded' if scale[0] < 0 else 'rightHanded')
    assert audit['max_world_vertex_error_m'] < 1e-6
