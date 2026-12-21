"""New delta-only clearance preserves moving bodies and visible source CAD."""
import numpy as np
import pytest
from pxr import Usd, UsdGeom, UsdPhysics

from gr00t.rl.vlnverse_doors.clearance_revision import (
    protected_collider, subtract_union, verify_outside, write_collision, verify_preserved)


def test_union_subtraction_leaves_other_surfaces_and_protects_moving_roles():
    tris=np.array([[[-2,-1,1],[2,-1,1],[0,2,1]], [[4,4,1],[5,4,1],[4,5,1]]],float)
    boxes=[dict(asset_id=str(i),basis=np.eye(3).tolist(),cut_low=[x,-.3,0],
                cut_high=[x+.3,.3,2]) for i,x in enumerate((-.5,.1))]
    out,edits=subtract_union(tris,boxes)
    assert len(edits)==2
    verify_outside(out,boxes)
    assert any(np.array_equal(t,tris[1]) for t in out)
    s=Usd.Stage.CreateInMemory()
    for path,expected in [('/Root/InteractiveDoors/Door_a/door_panel/mesh',True),
                          ('/Root/InteractiveDoors/Door_a/door_handle/mesh',True),
                          ('/Root/InteractiveDoors/Door_a/latch/mesh',True),
                          ('/Root/InteractiveDoors/Door_a/source_frame/mesh',False),
                          ('/Root/Meshes/wall/mesh',False)]:
        p=UsdGeom.Mesh.Define(s,path).GetPrim()
        assert protected_collider(p)==expected
    body=UsdGeom.Xform.Define(s,'/Root/Furniture').GetPrim()
    UsdPhysics.RigidBodyAPI.Apply(body).CreateRigidBodyEnabledAttr(True)
    assert protected_collider(UsdGeom.Mesh.Define(s,'/Root/Furniture/mesh').GetPrim())


def test_visible_mesh_is_preserved_and_delta_can_be_reopened(tmp_path):
    base=tmp_path/'base.usda'
    stage=Usd.Stage.CreateNew(str(base))
    mesh=UsdGeom.Mesh.Define(stage,'/Root/Wall')
    mesh.CreatePointsAttr([(-1,-1,1),(1,-1,1),(0,1,1)])
    mesh.CreateFaceVertexCountsAttr([3]);mesh.CreateFaceVertexIndicesAttr([0,1,2])
    UsdPhysics.CollisionAPI.Apply(mesh.GetPrim())
    stage.GetRootLayer().Save()
    delta=tmp_path/'delta.usda'
    from pxr import Sdf
    layer=Sdf.Layer.CreateNew(str(delta));layer.subLayerPaths=[str(base)];layer.Save()
    edited=Usd.Stage.Open(str(delta));edited.SetEditTarget(layer)
    cut=np.array([[[-1,-1,1],[0,-1,1],[-.5,0,1]]],float)
    result=write_collision(edited,edited.GetPrimAtPath('/Root/Wall'),cut)
    layer.Save()
    reopened=Usd.Stage.Open(str(delta))
    assert np.array_equal(np.asarray(UsdGeom.Mesh(reopened.GetPrimAtPath('/Root/Wall')).GetPointsAttr().Get()),
                          np.asarray(mesh.GetPointsAttr().Get()))
    assert result['collision']=='/Root/Wall/__CollisionSimplified1mm'
    assert verify_preserved(stage,reopened,[result])['visible_geometry_materials_other_physics_preserved']
    with pytest.raises(ValueError,match='Unexpected attribute'):
        UsdGeom.Mesh(reopened.GetPrimAtPath('/Root/Wall')).GetPointsAttr().Set([(0,0,0)]*3)
        verify_preserved(stage,reopened,[result])
