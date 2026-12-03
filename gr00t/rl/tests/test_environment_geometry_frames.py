"""Environment placement must not alter immutable geometry identity or query batches."""
import json
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pytest
import torch
from pxr import Gf, Usd, UsdGeom, UsdPhysics


@pytest.fixture(params=['cpu','cuda'])
def device(request):
    if request.param=='cuda' and not torch.cuda.is_available():pytest.skip('CUDA unavailable')
    return request.param


def test_seed2_first_contact_is_rejected_in_authored_environment_frame(device):
    from gr00t.rl.auto_open.joint_grasp_scene import GraspScene
    from gr00t.rl.robot_control.convex_mesh_collision import ConvexParts,OriginalMeshScene
    f=json.loads((Path(__file__).parent/'data/vlnverse_seed2_first_frame_contact.json').read_text())
    stage=Usd.Stage.CreateInMemory()
    parent=UsdGeom.Xform.Define(stage,'/World/envs/env_2')
    parent.AddTranslateOp().Set(Gf.Vec3d(*f['environment_origin']))
    root=UsdGeom.Xform.Define(stage,str(parent.GetPath())+'/door')
    root.AddTransformOp().Set(Gf.Matrix4d(f['door_root_transform']))
    panel=UsdGeom.Xform.Define(stage,str(root.GetPath())+'/panel')
    UsdPhysics.RigidBodyAPI.Apply(panel.GetPrim())
    frame=UsdGeom.Mesh.Define(stage,str(root.GetPath())+'/source_0043')
    frame.CreatePointsAttr(f['frame_points_root_local'])
    frame.CreateFaceVertexCountsAttr([3]*len(f['frame_triangle_indices']))
    frame.CreateFaceVertexIndicesAttr(np.array(f['frame_triangle_indices']).reshape(-1).tolist())
    UsdPhysics.CollisionAPI.Apply(frame.GetPrim())
    transform=UsdGeom.XformCache().GetLocalToWorldTransform(panel.GetPrim())
    q=transform.ExtractRotationQuat()
    pose=torch.tensor([[[*transform.ExtractTranslation(),q.GetReal(),*q.GetImaginary()]]],device=device)
    env=SimpleNamespace(num_envs=1,device=device,sim=SimpleNamespace(stage=stage),
        scene=SimpleNamespace(env_origins=torch.tensor([f['environment_origin']],device=device)),
        door=SimpleNamespace(body_names=['panel'],prim_path_for_env=lambda row:str(root.GetPath())))
    controller=SimpleNamespace(panel_body_idx=0,robot_side=1,handle_collider_path='')
    scene=GraspScene(env,[controller],{'door_body_state_w':pose},include_handle=True)
    points=torch.tensor(f['hand_vertices_environment_local'],device=device,dtype=torch.float64)
    points+=points.new_tensor(f['environment_origin'])
    spec=ConvexParts([points])
    signs=points.new_tensor([[x,y,z] for x in (0,1) for y in (0,1) for z in (0,1)])
    carriers=points.amin(0)+signs*(points.amax(0)-points.amin(0))
    checker=OriginalMeshScene(scene,spec)
    assert not checker.clear(torch.tensor([0],device=device),carriers[None,None],f['margin_m']).item()


def test_translated_references_share_sampling_and_single_batched_mesh_query(tmp_path,device,monkeypatch):
    from gr00t.rl.auto_open import handle_surfaces
    from gr00t.rl.robot_control.scene_collision import authored_subtree_collision
    source=Usd.Stage.CreateNew(str(tmp_path/'geometry.usda'))
    root=UsdGeom.Xform.Define(source,'/Asset');source.SetDefaultPrim(root.GetPrim())
    handle=UsdGeom.Xform.Define(source,'/Asset/handle')
    mesh=UsdGeom.Mesh.Define(source,'/Asset/handle/surface')
    mesh.CreatePointsAttr([(0.,-.0173,.98),(0.,.0237,.98),(0.,.0237,1.02),(0.,-.0173,1.02)])
    mesh.CreateFaceVertexCountsAttr([4]);mesh.CreateFaceVertexIndicesAttr([0,1,2,3])
    UsdPhysics.CollisionAPI.Apply(mesh.GetPrim());source.GetRootLayer().Save()
    stage=Usd.Stage.CreateInMemory();roots=[]
    offsets=[(i*81.125-1160.,i*3.47-80.,i*.2) for i in range(16)]
    for i,shift in enumerate(offsets):
        parent=UsdGeom.Xform.Define(stage,f'/env_{i}')
        parent.AddTranslateOp().Set(Gf.Vec3d(*shift))
        root=UsdGeom.Xform.Define(stage,f'/env_{i}/asset')
        root.GetPrim().GetReferences().AddReference(str(tmp_path/'geometry.usda'))
        root.AddTranslateOp().Set(Gf.Vec3d(.0123,-.0456,0.))
        root.AddRotateZOp().Set(37.)
        root.AddScaleOp().Set(Gf.Vec3f(1.2,.8,1.))
        roots.append(root.GetPrim())
    calls=[];sample=handle_surfaces.sample_triangles
    def recorded(triangles):calls.append(len(triangles));return sample(triangles)
    monkeypatch.setattr(handle_surfaces,'sample_triangles',recorded)
    sample_cache={};surfaces=[]
    for root in roots:
        path=str(root.GetPath())+'/handle/surface'
        cloud,tri=handle_surfaces.read_handle_surfaces(stage,[path],str(root.GetPath())+'/handle',sample_cache=sample_cache)
        surfaces.append(tri)
    assert len(sample_cache)==len(calls)==1
    assert all(np.array_equal(surfaces[0],tri) for tri in surfaces)
    offsets=torch.tensor(offsets,device=device,dtype=torch.float64)
    cache={};scene=authored_subtree_collision(stage,roots,offsets,mesh_cache=cache,ground_z=offsets[:,2])
    component=scene.components[0]
    assert len(cache)==len(component.geometries)==1
    assert (component.scene_indices==0).all()
    geometry=component.geometries[0];query=geometry.clear;batch=[]
    def counted(corners,**kw):batch.append(len(corners));return query(corners,**kw)
    monkeypatch.setattr(geometry,'clear',counted)
    signs=offsets.new_tensor([[x,y,z] for x in (-1,1) for y in (-1,1) for z in (-1,1)])
    center=offsets+offsets.new_tensor([.0123,-.0456,1.])
    corners=center[:,None,None]+signs[None,None]*.005
    rows=torch.arange(15,-1,-1,device=device)
    assert not scene.clear(rows,corners[rows],0.).any()
    assert batch==[16]  # One BVH and one query call containing every owner.
    batch.clear()
    assert scene.clear(rows,corners[rows]+offsets.new_tensor([.1,0,0]),0.).all()
    assert batch==[16]
    # Editing actual geometry must still create another cache entry.
    changed=UsdGeom.Mesh(stage.GetPrimAtPath(str(roots[-1].GetPath())+'/handle/surface'))
    changed.GetPointsAttr().Set([(x+.01,y,z) for x,y,z in changed.GetPointsAttr().Get()])
    authored_subtree_collision(stage,roots,offsets,mesh_cache=cache,ground_z=offsets[:,2])
    assert len(cache)==2


def test_relative_transform_preserves_reset_stack_world_semantics():
    from gr00t.rl.simulator.isaacsim.collision_mesh import indexed_relative_mesh
    stage=Usd.Stage.CreateInMemory();root=UsdGeom.Xform.Define(stage,'/Root')
    root.AddTranslateOp().Set(Gf.Vec3d(17,23,0))
    mesh=UsdGeom.Mesh.Define(stage,'/Root/reset')
    mesh.AddTranslateOp().Set(Gf.Vec3d(2,3,0));mesh.SetResetXformStack(True)
    mesh.CreatePointsAttr([(0.,0.,0.),(1.,0.,0.),(0.,1.,0.)])
    mesh.CreateFaceVertexCountsAttr([3]);mesh.CreateFaceVertexIndicesAttr([0,1,2])
    points,_=indexed_relative_mesh(mesh.GetPrim(),UsdGeom.XformCache(),root.GetPrim())
    np.testing.assert_allclose(points[0],[-15,-20,0])

    sibling=UsdGeom.Xform.Define(stage,'/Other')
    sibling.AddTranslateOp().Set(Gf.Vec3d(1,2,3))
    points,_=indexed_relative_mesh(mesh.GetPrim(),UsdGeom.XformCache(),sibling.GetPrim())
    np.testing.assert_allclose(points[0],[1,1,-3])
