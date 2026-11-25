"""Static CAD geometry stays exact; active rigid bodies keep SDF ownership."""
import pytest

pytest.importorskip('pxr')
from pxr import Gf, Usd, UsdGeom, UsdPhysics

from gr00t.rl.simulator.isaacsim.scene_physics import normalize_static_sdf_colliders


def _mesh(stage, path):
    mesh = UsdGeom.Mesh.Define(stage, path)
    mesh.CreatePointsAttr([(0, 0, 0), (1, 0, 0), (0, 1, 0)])
    mesh.CreateFaceVertexCountsAttr([3])
    mesh.CreateFaceVertexIndicesAttr([0, 1, 2])
    mesh.AddTranslateOp().Set(Gf.Vec3d(2, 3, 4))
    UsdPhysics.CollisionAPI.Apply(mesh.GetPrim())
    UsdPhysics.MeshCollisionAPI.Apply(mesh.GetPrim()).CreateApproximationAttr('sdf')
    return mesh


def test_static_reference_uses_source_triangles_without_editing_asset_geometry():
    source = Usd.Stage.CreateInMemory()
    UsdGeom.Xform.Define(source, '/Asset')
    original = _mesh(source, '/Asset/mesh')
    stage = Usd.Stage.CreateInMemory()
    root = UsdGeom.Xform.Define(stage, '/Room').GetPrim()
    root.GetReferences().AddReference(source.GetRootLayer().identifier, '/Asset')
    mesh = UsdGeom.Mesh(stage.GetPrimAtPath('/Room/mesh'))
    points, indices = mesh.GetPointsAttr().Get(), mesh.GetFaceVertexIndicesAttr().Get()
    world = UsdGeom.XformCache().GetLocalToWorldTransform(mesh.GetPrim())
    assert normalize_static_sdf_colliders(stage, [('/Room', 'asset')]) == ['/Room/mesh']
    assert UsdPhysics.MeshCollisionAPI(mesh).GetApproximationAttr().Get() == 'none'
    assert mesh.GetPointsAttr().Get() == points
    assert mesh.GetFaceVertexIndicesAttr().Get() == indices
    assert UsdGeom.XformCache().GetLocalToWorldTransform(mesh.GetPrim()) == world
    assert UsdPhysics.CollisionAPI(mesh).GetCollisionEnabledAttr().Get() is True
    assert UsdPhysics.MeshCollisionAPI(original).GetApproximationAttr().Get() == 'sdf'
    assert normalize_static_sdf_colliders(stage, [('/Room', 'asset')]) == []


@pytest.mark.parametrize('kinematic', [False, True])
@pytest.mark.parametrize('body_on_mesh', [False, True])
def test_enabled_rigid_body_keeps_sdf(kinematic, body_on_mesh):
    stage = Usd.Stage.CreateInMemory()
    root = UsdGeom.Xform.Define(stage, '/Room').GetPrim()
    mesh = _mesh(stage, '/Room/mesh')
    body = UsdPhysics.RigidBodyAPI.Apply(mesh.GetPrim() if body_on_mesh else root)
    body.CreateKinematicEnabledAttr(kinematic)
    assert normalize_static_sdf_colliders(stage, [('/Room', 'asset')]) == []
    assert UsdPhysics.MeshCollisionAPI(mesh).GetApproximationAttr().Get() == 'sdf'


def test_same_asset_rows_check_each_rows_physics_owner():
    stage = Usd.Stage.CreateInMemory()
    for path in ['/Dynamic', '/Static']:
        UsdGeom.Xform.Define(stage, path)
        _mesh(stage, path + '/mesh')
    UsdPhysics.RigidBodyAPI.Apply(stage.GetPrimAtPath('/Dynamic'))
    assert normalize_static_sdf_colliders(stage, [('/Dynamic', 'same'), ('/Static', 'same')]) == ['/Static/mesh']


def test_disabled_colliders_are_untouched_and_disabled_bodies_are_static():
    stage = Usd.Stage.CreateInMemory()
    UsdGeom.Xform.Define(stage, '/Room')
    disabled = _mesh(stage, '/Room/disabled')
    UsdPhysics.CollisionAPI(disabled).GetCollisionEnabledAttr().Set(False)
    static = _mesh(stage, '/Room/static')
    UsdPhysics.RigidBodyAPI.Apply(static.GetPrim()).CreateRigidBodyEnabledAttr(False)
    assert normalize_static_sdf_colliders(stage, [('/Room', 'asset')]) == ['/Room/static']
    assert UsdPhysics.MeshCollisionAPI(disabled).GetApproximationAttr().Get() == 'sdf'
