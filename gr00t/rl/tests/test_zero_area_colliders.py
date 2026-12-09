"""Uncookable collinear CAD triangles have no physical surface to retain."""
from pxr import Usd, UsdGeom, UsdPhysics
import pytest

from gr00t.rl.simulator.isaacsim.scene_physics import disable_zero_area_triangle_colliders


def mesh(stage, path, points=None, indices=None):
    m=UsdGeom.Mesh.Define(stage,path)
    m.CreatePointsAttr(points if points is not None else [(-545.9500122070312,107.25,90.),(-545.9500122070312,107.25,270.),(-545.9500122070312,107.25,210.)])
    m.CreateFaceVertexCountsAttr([3])
    m.CreateFaceVertexIndicesAttr(indices if indices is not None else [0,1,2])
    UsdPhysics.CollisionAPI.Apply(m.GetPrim())
    UsdPhysics.MeshCollisionAPI.Apply(m.GetPrim()).CreateApproximationAttr('none')
    return m


@pytest.mark.parametrize('enabled',[True,False])
def test_exact_failed_triangle_disabled_in_local_layer_only(enabled):
    source=Usd.Stage.CreateInMemory();UsdGeom.Xform.Define(source,'/Root');original=mesh(source,'/Root/mesh')
    UsdPhysics.CollisionAPI(original).CreateCollisionEnabledAttr(enabled)
    stage=Usd.Stage.CreateInMemory();root=UsdGeom.Xform.Define(stage,'/Room').GetPrim();root.GetReferences().AddReference(source.GetRootLayer().identifier,'/Root')
    before=source.GetRootLayer().ExportToString()
    assert disable_zero_area_triangle_colliders(stage,[('/Room','asset')])==['/Room/mesh']
    target=UsdGeom.Mesh(stage.GetPrimAtPath('/Room/mesh'))
    assert UsdPhysics.CollisionAPI(target).GetCollisionEnabledAttr().Get() is False
    assert not target.GetPrim().HasAPI(UsdPhysics.CollisionAPI)
    assert not target.GetPrim().HasAPI(UsdPhysics.MeshCollisionAPI)
    assert target.GetPointsAttr().Get()==original.GetPointsAttr().Get()
    assert target.GetFaceVertexIndicesAttr().Get()==original.GetFaceVertexIndicesAttr().Get()
    assert source.GetRootLayer().ExportToString()==before
    assert disable_zero_area_triangle_colliders(stage,[('/Room','asset')])==[]


@pytest.mark.parametrize('height',[1.,1.e-10])
def test_any_positive_area_is_retained(height):
    stage=Usd.Stage.CreateInMemory();UsdGeom.Xform.Define(stage,'/Room');m=mesh(stage,'/Room/mesh',[(0,0,0),(1,0,0),(0,height,0)])
    assert disable_zero_area_triangle_colliders(stage,[('/Room','asset')])==[]
    assert UsdPhysics.CollisionAPI(m).GetCollisionEnabledAttr().Get() is True


@pytest.mark.parametrize('indices',[[0,1,9],[0,1],[-1,1,2]])
def test_malformed_mesh_is_left_to_integrity_checks(indices):
    stage=Usd.Stage.CreateInMemory();UsdGeom.Xform.Define(stage,'/Room');mesh(stage,'/Room/mesh',indices=indices)
    assert disable_zero_area_triangle_colliders(stage,[('/Room','asset')])==[]


def test_zero_area_mesh_removed_without_changing_rigid_body_or_valid_sibling():
    stage=Usd.Stage.CreateInMemory()
    for path in ['/Dynamic','/Static']:
        root=UsdGeom.Xform.Define(stage,path).GetPrim();mesh(stage,path+'/mesh')
        UsdPhysics.RigidBodyAPI.Apply(root).CreateRigidBodyEnabledAttr(path=='/Dynamic')
        mesh(stage,path+'/valid',[(0,0,0),(1,0,0),(0,1,0)])
    assert disable_zero_area_triangle_colliders(stage,[('/Dynamic','same'),('/Static','same')])==['/Dynamic/mesh','/Static/mesh']
    for path in ['/Dynamic','/Static']:
        root=stage.GetPrimAtPath(path)
        assert root.HasAPI(UsdPhysics.RigidBodyAPI)
        assert UsdPhysics.RigidBodyAPI(root).GetRigidBodyEnabledAttr().Get()==(path=='/Dynamic')
        assert stage.GetPrimAtPath(path+'/valid').HasAPI(UsdPhysics.CollisionAPI)


@pytest.mark.parametrize('dynamic',[False,True])
def test_explicitly_empty_mesh_collision_removed_in_reference_layer_only(dynamic):
    source=Usd.Stage.CreateInMemory();root=UsdGeom.Xform.Define(source,'/Root').GetPrim()
    if dynamic:
        UsdPhysics.RigidBodyAPI.Apply(root).CreateRigidBodyEnabledAttr(True)
    m=mesh(source,'/Root/empty',[],[]);m.GetFaceVertexCountsAttr().Set([])
    before=source.GetRootLayer().ExportToString()
    stage=Usd.Stage.CreateInMemory();room=UsdGeom.Xform.Define(stage,'/Room').GetPrim()
    room.GetReferences().AddReference(source.GetRootLayer().identifier,'/Root')
    assert disable_zero_area_triangle_colliders(stage,[('/Room','asset')])==['/Room/empty']
    target=stage.GetPrimAtPath('/Room/empty')
    assert not target.HasAPI(UsdPhysics.CollisionAPI)
    assert not target.HasAPI(UsdPhysics.MeshCollisionAPI)
    assert len(UsdGeom.Mesh(target).GetPointsAttr().Get())==0
    assert room.HasAPI(UsdPhysics.RigidBodyAPI)==dynamic
    assert source.GetRootLayer().ExportToString()==before


@pytest.mark.parametrize('attribute',['points','faceVertexCounts','faceVertexIndices'])
def test_incomplete_empty_mesh_is_left_to_integrity_checks(attribute):
    stage=Usd.Stage.CreateInMemory();UsdGeom.Xform.Define(stage,'/Room')
    m=mesh(stage,'/Room/mesh',[],[]);m.GetFaceVertexCountsAttr().Set([])
    m.GetPrim().RemoveProperty(attribute)
    assert disable_zero_area_triangle_colliders(stage,[('/Room','asset')])==[]
    assert m.GetPrim().HasAPI(UsdPhysics.CollisionAPI)


def test_one_valid_triangle_prevents_disabling_entire_mesh():
    stage=Usd.Stage.CreateInMemory();UsdGeom.Xform.Define(stage,'/Room');m=mesh(stage,'/Room/mesh',[(0,0,0),(1,0,0),(2,0,0),(0,1,0)])
    m.GetFaceVertexCountsAttr().Set([3,3]);m.GetFaceVertexIndicesAttr().Set([0,1,2,0,1,3])
    assert disable_zero_area_triangle_colliders(stage,[('/Room','asset')])==[]
