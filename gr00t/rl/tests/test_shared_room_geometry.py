"""Shared BVHs retain the exact per-door surface union and support exclusions."""
from pathlib import Path
import numpy as np
import torch
from pxr import Usd, UsdGeom, UsdPhysics
from gr00t.rl.vlnverse_doors.room_geometry import grouped_room_geometries, room_triangles, RoomGeometry


def _mesh(stage, path, x, *, enabled=True):
    mesh=UsdGeom.Mesh.Define(stage,path)
    mesh.CreatePointsAttr([(x,-.5,.1),(x,.5,.1),(x,.5,1.5),(x,-.5,1.5)])
    mesh.CreateFaceVertexCountsAttr([3,3]);mesh.CreateFaceVertexIndicesAttr([0,1,2,0,2,3])
    UsdPhysics.CollisionAPI.Apply(mesh.GetPrim()).CreateCollisionEnabledAttr(enabled)


def test_common_bvh_preserves_each_omitted_door_and_changed_wall(tmp_path):
    source=tmp_path/'start_result_navigation.usd'
    stage=Usd.Stage.CreateNew(str(source));root=UsdGeom.Xform.Define(stage,'/Root')
    stage.SetDefaultPrim(root.GetPrim())
    for path,x in [('wall',0.),('D1',1.),('D2',2.)]:_mesh(stage,'/Root/'+path,x)
    _mesh(stage,'/Root/disabled',3.,enabled=False)
    stage.GetRootLayer().Save()
    override=tmp_path/'changed.usda'
    variant=Usd.Stage.CreateNew(str(override));variant.GetRootLayer().subLayerPaths=[str(source)]
    _mesh(variant,'/Root/D1',1.2)
    variant.GetRootLayer().Save()
    records=[dict(scene_id='same',source_usd=str(source),source_prim='/Root/D1',center=[0.,0.,0.]),
             dict(scene_id='same',source_usd=str(source),collision_scene_usd=str(override),source_prim='/Root/D2',center=[0.,0.,0.])]
    groups=grouped_room_geometries(records,'cpu')
    assert len(groups)==2
    assert groups[0][0].components[0] is groups[1][0].components[0]
    signs=torch.tensor([[x,y,z] for x in (-1,1) for y in (-1,1) for z in (-1,1)]).float()
    centers=torch.tensor([[x,0.,.8] for x in (0.,1.,1.2,2.,3.,5.)])
    boxes=centers[:,None]+.04*signs
    expected=[[False,True,True,False,True,True],[False,True,False,True,True,True]]
    for (shared,owners),record,values in zip(groups,records,expected):
        baseline=RoomGeometry(room_triangles(record,cache=False),'cpu')
        torch.testing.assert_close(shared.clear(boxes,margin=0.),baseline.clear(boxes,margin=0.))
        assert shared.clear(boxes,margin=0.).tolist()==values
        pairs,strict=shared.clear_pairs(boxes,margin=0.)
        torch.testing.assert_close(pairs.all(-1)&strict,shared.clear(boxes,margin=0.))
    # Query sharing must not change either source layer or its active door.
    assert Usd.Stage.Open(str(source)).GetPrimAtPath('/Root/D1').IsActive()


def test_indexed_triangle_query_matches_expanded_vertices():
    points=np.array([[0.,-.5,0.],[0.,.5,0.],[0.,.5,2.],[0.,-.5,2.]],dtype=np.float32)
    indices=np.array([[0,1,2],[0,2,3]],dtype=np.int32)
    expanded=RoomGeometry(points[indices],'cpu');indexed=RoomGeometry(points,'cpu',indices=indices)
    rng=np.random.default_rng(3)
    centers=torch.tensor(rng.uniform(-1.,1.,(200,3)),dtype=torch.float32)
    signs=torch.tensor([[x,y,z] for x in (-1,1) for y in (-1,1) for z in (-1,1)]).float()
    boxes=centers[:,None]+.06*signs
    torch.testing.assert_close(indexed.clear(boxes),expanded.clear(boxes))
    # The expanded-input constructor also interns its repeated vertices.
    # Both input formats retain exactly the four source vertices.
    assert indexed.points.numel()==expanded.points.numel()==points.size


def test_two_meshes_in_one_bvh_keep_independent_departure_pairs():
    from gr00t.rl.robot_control.scene_collision import MeshSceneCollision
    from gr00t.rl.robot_control.path_acceptance import SceneContactDeparture
    vertices=np.array([[[x,-.5,.1],[x,.5,.1],[x,.5,1.5]] for x in (0.,.2)],dtype=np.float32)
    mesh=RoomGeometry(vertices,'cpu',face_groups=[0,1],group_count=2)
    scene=MeshSceneCollision([mesh],torch.tensor([0]),torch.zeros(1,3))
    signs=torch.tensor([[x,y,z]for x in(-1,1)for y in(-1,1)for z in(-1,1)],dtype=torch.float64)
    boxes=signs[None,None]*.02+torch.tensor([0.,0.,.8])
    history=SceneContactDeparture(scene,torch.tensor([0]),boxes,torch.zeros(3),4)
    assert history.initial_pairs.tolist()==[[False,True]]
    moved=boxes.expand(4,-1,-1,-1).clone();moved[:,:,:,0]+=torch.tensor([0.,.08,.2,.3])[:,None,None]
    history.observe(torch.zeros(4,dtype=torch.long),torch.arange(4),moved,torch.zeros(3),.02)
    # The second mesh was never part of the initial contact, despite one BVH.
    assert history.sample_acceptance(torch.tensor([4]),.02).tolist()==[[True,True,False,True]]
    torch.testing.assert_close(mesh.clear_pairs(moved[:,0],margin=0.).all(-1),mesh.clear(moved[:,0],margin=0.))


def test_distance_margin_union_preserves_labels_and_anonymous_strict_geometry():
    from gr00t.rl.robot_control.scene_collision import MeshSceneCollision
    from gr00t.rl.vlnverse_doors.room_geometry import SharedRoomGeometry
    from gr00t.rl.robot_control.triangle_collision import TriangleCollision
    signs=torch.tensor([[x,y,z]for x in(-1,1)for y in(-1,1)for z in(-1,1)],dtype=torch.float64)
    # Vertical surfaces avoid native floor exclusions in this interface test.
    first=torch.tensor([[[0.,-.5,0.],[0.,.5,0.],[0.,0.,1.]]])
    second=first+torch.tensor([.4,0.,0.])
    labelled=TriangleCollision(first,'cpu',face_groups=[0],group_count=1)
    anonymous=TriangleCollision(second,'cpu')
    union=SharedRoomGeometry([labelled,anonymous])
    centers=torch.tensor([[.2,0.,.5],[.04,0.,.5],[.36,0.,.5]],dtype=torch.float64)
    corners=centers[:,None,None]+signs[None,None]*.01
    margin=torch.tensor([.05,.05,.025],dtype=torch.float64)
    expected=labelled.clear_distance_margin(corners,margin)&anonymous.clear_distance_margin(corners,margin)
    assert union.clear_distance_margin(corners,margin).equal(expected)
    scene=MeshSceneCollision([union],torch.zeros(3,dtype=torch.long),torch.zeros(3,3))
    pairs,strict=scene.clear_distance_margin(torch.arange(3),corners,margin,return_pairs=True)
    assert pairs.shape==(3,1,1)
    assert (pairs.all(-1)&strict).equal(expected)
    assert expected[:,0].tolist()==[True,False,False]
