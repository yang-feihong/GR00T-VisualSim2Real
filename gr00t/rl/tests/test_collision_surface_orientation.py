"""USD orientation and reflected frames must preserve the physical top side."""
import numpy as np
import pytest
import torch


@pytest.mark.parametrize('left,mirror', [(False,False),(False,True),(True,False),(True,True)])
def test_effective_winding_and_raw_serialization_are_separate(tmp_path,left,mirror):
    from pxr import Usd,UsdGeom,Gf,UsdPhysics
    from gr00t.rl.scene.collision_grid import mesh_triangles,oriented_mesh_triangles
    from gr00t.rl.simulator.isaacsim.collision_mesh import indexed_world_mesh,oriented_world_mesh
    from gr00t.rl.scene.scene_geometry import _flatten_scene_triangles
    source=tmp_path/'scene.usda';stage=Usd.Stage.CreateNew(str(source))
    root=UsdGeom.Xform.Define(stage,'/root')
    root.AddScaleOp().Set(Gf.Vec3f(-.001 if mirror else .001,.001,.001))
    inner=UsdGeom.Xform.Define(stage,'/root/inner');inner.AddTranslateOp().Set((10,20,30))
    mesh=UsdGeom.Mesh.Define(stage,'/root/inner/table')
    mesh.CreatePointsAttr([(0,0,500),(100,0,500),(100,100,500),(0,100,500)])
    mesh.CreateFaceVertexCountsAttr([4])
    mesh.CreateFaceVertexIndicesAttr([0,3,2,1] if left else [0,1,2,3])
    mesh.CreateOrientationAttr('leftHanded' if left else 'rightHanded')
    UsdPhysics.CollisionAPI.Apply(mesh.GetPrim()).CreateCollisionEnabledAttr(True)
    stage.GetRootLayer().Save();cache=UsdGeom.XformCache();prim=mesh.GetPrim()
    raw=mesh_triangles(prim,cache);t=oriented_mesh_triangles(prim,cache)
    assert (np.cross(t[:,1]-t[:,0],t[:,2]-t[:,0])[:,2]>0).all()
    points,faces=oriented_world_mesh(prim,cache)
    np.testing.assert_array_equal(points[faces],t)
    rp,rf=indexed_world_mesh(prim,cache)
    np.testing.assert_array_equal(rp[rf],raw)
    # Source-frame serialization must retain the authored point/index order.
    np.testing.assert_allclose((rp-np.asarray(cache.GetLocalToWorldTransform(prim))[3,:3]) @
        np.linalg.inv(np.asarray(cache.GetLocalToWorldTransform(prim))[:3,:3]),
        np.asarray(mesh.GetPointsAttr().Get()),atol=1e-10)
    relative=oriented_mesh_triangles(prim,cache,relative_to=root.GetPrim())
    assert (np.cross(relative[:,1]-relative[:,0],relative[:,2]-relative[:,0])[:,2]>0).all()
    p,f,_=_flatten_scene_triangles(source)
    assert (np.cross(p[f][:,1]-p[f][:,0],p[f][:,2]-p[f][:,0])[:,2]>0).all()


@pytest.mark.parametrize('device',['cpu',pytest.param('cuda:0',marks=pytest.mark.skipif(
    not torch.cuda.is_available(),reason='CUDA'))])
def test_mirrored_real_support_survives_source_probe(tmp_path,device):
    from pxr import Usd,UsdGeom,UsdPhysics,Gf
    from gr00t.rl.scene.source_support_geometry import read_source_support
    source=tmp_path/'source.usda';stage=Usd.Stage.CreateNew(str(source))
    mesh=UsdGeom.Mesh.Define(stage,'/table')
    mesh.CreatePointsAttr([(-100,-100,500),(100,-100,500),(100,100,500),(-100,100,500)])
    mesh.CreateFaceVertexCountsAttr([4]);mesh.CreateFaceVertexIndicesAttr([0,1,2,3])
    mesh.AddScaleOp().Set(Gf.Vec3f(-.001,.001,.001))
    UsdPhysics.CollisionAPI.Apply(mesh.GetPrim()).CreateCollisionEnabledAttr(True)
    stage.GetRootLayer().Save()
    mask,evidence=read_source_support(source,[dict(id='/table',source_primitives=['/table'])],
        dict(objects=[dict(asset='/table',owner_id=0,raw_class='table')]),
        np.array([[0]]),np.array([[.5]]),0,0,.00625,device=device)
    assert mask.item()
    assert evidence['geometry_reader_sha256']
