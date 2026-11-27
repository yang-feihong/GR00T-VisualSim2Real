import numpy as np
import pytest
from gr00t.rl.scene.collision_grid import above_ground_surface_mask
from gr00t.rl.vlnverse_doors.room_geometry import _ground_filtered_faces

@pytest.mark.parametrize('translation',[-100.,0.,12.5])
def test_ground_rule_translation_and_orientation(translation):
    # Low top, low vertical skirt, raised top, crossing wall, sloping riser.
    triangles=np.array([[[0,0,-.01],[1,0,-.01],[0,1,-.01]],
                        [[0,0,-.03],[1,0,-.03],[0,0,-.01]],
                        [[0,0,.8],[1,0,.8],[0,1,.8]],
                        [[0,0,-.1],[1,0,-.1],[0,0,1.]],
                        [[0,0,-.02],[1,0,.02],[0,1,.02]]],dtype=np.float64)
    triangles[...,2]+=translation
    keep=above_ground_surface_mask(triangles,translation)
    assert keep.tolist()==[False,False,True,True,True]
    points=triangles.reshape(-1,3);faces=np.arange(len(points)).reshape(-1,3)
    indexed,_=_ground_filtered_faces(points,faces,translation)
    assert np.array_equal(indexed,faces[keep])

def test_ground_boundary_does_not_erase_raised_obstacle():
    triangles=np.zeros((2,3,3));triangles[0,:,2]=.002
    triangles[1,:,2]=np.nextafter(.002,np.inf)
    assert above_ground_surface_mask(triangles,.002).tolist()==[False,True]

def test_nonfinite_geometry_is_retained_for_downstream_rejection():
    triangles=np.full((1,3,3),np.nan)
    assert above_ground_surface_mask(triangles,0.).tolist()==[True]

@pytest.mark.parametrize('world_z',[-10.,7.])
def test_authored_meshes_and_primitives_share_ground_rule(world_z):
    import torch
    from pxr import Usd, UsdGeom, UsdPhysics, Gf
    from gr00t.rl.robot_control.scene_collision import authored_subtree_collision
    stage=Usd.Stage.CreateInMemory();root=UsdGeom.Xform.Define(stage,'/World').GetPrim()
    def enabled(prim):
        UsdPhysics.CollisionAPI.Apply(prim).CreateCollisionEnabledAttr(True)
    for name,z,size in [('low',world_z-.01,.01),('raised',world_z+.3,.1)]:
        cube=UsdGeom.Cube.Define(stage,'/World/'+name);cube.CreateSizeAttr(size)
        UsdGeom.Xformable(cube).AddTranslateOp().Set(Gf.Vec3d(0,0,z));enabled(cube.GetPrim())
    for name,z0,z1 in [('skirt',world_z-.02,world_z),('wall',world_z-.02,world_z+.3)]:
        mesh=UsdGeom.Mesh.Define(stage,'/World/'+name)
        mesh.CreatePointsAttr([(1,0,z0),(1,1,z0),(1,0,z1)])
        mesh.CreateFaceVertexCountsAttr([3]);mesh.CreateFaceVertexIndicesAttr([0,1,2]);enabled(mesh.GetPrim())
    scene=authored_subtree_collision(stage,[root],torch.zeros((1,3)),ground_z=torch.tensor([world_z],dtype=torch.float64))
    mesh_scene,box_scene=scene.components
    assert mesh_scene.geometries[0].indices.numel()==3
    assert box_scene.half.shape[1]==1
    signs=torch.tensor([[x,y,z]for x in(-1,1)for y in(-1,1)for z in(-1,1)],dtype=torch.float64)
    # Raised object must still reject; low surface must not invent a blockage.
    corners=signs[None,None]*.001+torch.tensor([[[[0.,0.,world_z+.3]]]])
    assert not bool(scene.clear(torch.tensor([0]),corners,torch.zeros(3)).all())
    corners[...,2]-=.31
    assert bool(scene.clear(torch.tensor([0]),corners,torch.zeros(3)).all())
