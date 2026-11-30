"""Both asset adapters expose complete grasp surfaces to the same consumers."""
from types import SimpleNamespace
import numpy as np
import pytest
import torch
from pxr import Usd, UsdGeom, UsdPhysics
from gr00t.rl.auto_open.handle_surfaces import selected_handle_surface_paths, read_handle_surfaces

ROOT='/World/envs/env_0/door'
BODY=ROOT+'/door_handle'


def capsule(stage, name, xyz, axis='Y', enabled=True):
    p=UsdGeom.Capsule.Define(stage,BODY+'/'+name)
    p.GetRadiusAttr().Set(.01);p.GetHeightAttr().Set(.08);p.GetAxisAttr().Set(axis)
    UsdGeom.Xformable(p).AddTranslateOp().Set(xyz)
    UsdPhysics.CollisionAPI.Apply(p.GetPrim()).GetCollisionEnabledAttr().Set(enabled)
    return p.GetPrim()


def analytic_stage():
    stage=Usd.Stage.CreateInMemory();UsdGeom.Xform.Define(stage,ROOT)
    body=UsdGeom.Xform.Define(stage,BODY);UsdPhysics.RigidBodyAPI.Apply(body.GetPrim())
    capsule(stage,'handle_outside',(.1,.1,.8))
    capsule(stage,'arbitrary_bent_extension',(.07,.14,.8),'X')
    stage.GetPrimAtPath(BODY+'/arbitrary_bent_extension').SetTypeName('Cylinder')
    capsule(stage,'handle_inside',(-.1,.1,.8))
    # Give the axle a positive-x center: its semantic exclusion is deliberate.
    capsule(stage,'axle',(.02,.02,.8),'X')
    capsule(stage,'disabled_extension',(.1,.1,.9),enabled=False)
    return stage


def fixture(stage,side='positive_x',primary='handle_outside'):
    env=SimpleNamespace(num_envs=1,device='cpu',sim=SimpleNamespace(stage=stage),
        scene=SimpleNamespace(env_origins=torch.zeros(1,3)),
        door=SimpleNamespace(body_names_for_env=lambda row:['door_handle']))
    controller=SimpleNamespace(robot_side=side,handle_collider_path=BODY+'/'+primary,panel_body_idx=0)
    state={'door_body_state_w':torch.tensor([[[0.,0.,0.,1.,0.,0.,0.]]])}
    return env,[controller],state


def small_box(xyz):
    signs=torch.tensor([[x,y,z]for x in (-1,1)for y in (-1,1)for z in (-1,1)])
    return (torch.tensor(xyz)+signs*.002)[None,None]


def test_analytic_adapter_uses_whole_selected_side_without_hook_name_rule():
    stage=analytic_stage()
    paths=selected_handle_surface_paths(stage,ROOT,'positive_x',BODY+'/handle_outside')
    assert set(paths)=={BODY+'/handle_outside',BODY+'/arbitrary_bent_extension'}
    assert selected_handle_surface_paths(stage,ROOT,'negative_x',BODY+'/handle_inside')==(BODY+'/handle_inside',)
    cloud,tri=read_handle_surfaces(stage,paths,BODY)
    assert len(cloud)>0 and len(tri)>0
    # The target genuinely contains the extension, not just its path exemption.
    assert cloud[:,0].min()<.04
    # Do not replace separate parts with a convex hull filling the gap to an axle.
    assert np.min(tri[...,1])>.049


def test_contact_and_environment_share_surface_paths_and_keep_axle_obstacle():
    from gr00t.rl.auto_open.joint_grasp_scene import GraspScene
    from gr00t.rl.auto_open.joint_grasp_lever import LeverSurfaces
    stage=analytic_stage();env,controllers,state=fixture(stage)
    g=dict(handle_body_idx=0,handle_center_local=torch.tensor([[.1,.1,.8]]),
        handle_axis_local=torch.tensor([[0.,1.,0.]]),handle_half_length=torch.tensor([.04]),
        handle_radius=torch.tensor([.01]))
    lever=LeverSurfaces.from_env(env,controllers,state,g)
    paths=selected_handle_surface_paths(stage,ROOT,'positive_x',BODY+'/handle_outside')
    assert lever.surface_paths==(paths,)
    assert lever.points[0,:lever.length[0],0].min()<.04
    scene=GraspScene(env,controllers,state)
    assert scene.clear(torch.tensor([0]),small_box((.07,.14,.8)),torch.zeros(3)).item()
    assert not scene.clear(torch.tensor([0]),small_box((.02,.02,.8)),torch.zeros(3)).item()
    assert not scene.clear(torch.tensor([0]),small_box((-.1,.1,.8)),torch.zeros(3)).item()
    # Retraction/traversal scenes still include the full handle.
    full=GraspScene(env,controllers,state,include_handle=True)
    assert not full.clear(torch.tensor([0]),small_box((.07,.14,.8)),torch.zeros(3)).item()


@pytest.mark.parametrize('replacement',[False,True])
def test_cad_adapter_selects_all_handle_meshes_on_side_without_shape_classification(replacement):
    from gr00t.rl.auto_open.joint_grasp_lever import LeverSurfaces
    from gr00t.rl.auto_open.joint_grasp_scene import GraspScene
    analytic=analytic_stage()
    stage=Usd.Stage.CreateInMemory();root=UsdGeom.Xform.Define(stage,ROOT).GetPrim()
    root.SetCustomDataByKey('native_cad_mode','complete_source_cad_v1')
    body=UsdGeom.Xform.Define(stage,BODY);UsdPhysics.RigidBodyAPI.Apply(body.GetPrim())
    targets=[]
    # The CAD role, not a straight/curved name, identifies graspable surfaces.
    for name,source,role in [('curved_A','handle_outside','handle'),
                             ('curved_B','arbitrary_bent_extension','handle'),
                             ('other_face','handle_inside','handle'),('mount','axle','axle')]:
        _,tri=read_handle_surfaces(analytic,(BODY+'/'+source,),BODY)
        mesh=UsdGeom.Mesh.Define(stage,BODY+'/'+name)
        mesh.GetPointsAttr().Set(tri.reshape(-1,3).tolist())
        mesh.GetFaceVertexCountsAttr().Set([3]*len(tri))
        mesh.GetFaceVertexIndicesAttr().Set(list(range(tri.size//3)))
        mesh.GetPrim().SetCustomDataByKey('native_cad_role',role)
        UsdPhysics.CollisionAPI.Apply(mesh.GetPrim())
        if replacement and role=='handle':
            # Preserve semantic/visible CAD and replace only physical collision.
            # Arbitrary child name ensures no dependency on one release suffix.
            mesh.GetPrim().GetAttribute('physics:collisionEnabled').Set(False)
            child=UsdGeom.Mesh.Define(stage,str(mesh.GetPath())+'/physical_surface')
            child.GetPointsAttr().Set((tri.reshape(-1,3)+[.0001,0,0]).tolist())
            child.GetFaceVertexCountsAttr().Set([3]*len(tri))
            child.GetFaceVertexIndicesAttr().Set(list(range(tri.size//3)))
            UsdPhysics.CollisionAPI.Apply(child.GetPrim())
            target_path=str(child.GetPath())
        else:
            target_path=str(mesh.GetPath())
        if role=='handle' and name!='other_face':targets.append(target_path)
    env,controllers,state=fixture(stage,primary='curved_A')
    paths=selected_handle_surface_paths(stage,ROOT,'positive_x',BODY+'/curved_A')
    assert set(paths)==set(targets)
    cloud,tri=read_handle_surfaces(stage,paths,BODY)
    assert cloud[:,0].min()<.04
    if replacement:
        assert all(path.endswith('/physical_surface') for path in paths)
    g=dict(handle_body_idx=0,handle_center_local=torch.tensor([[.1,.1,.8]]),
        handle_axis_local=torch.tensor([[0.,1.,0.]]),handle_half_length=torch.tensor([.04]),
        handle_radius=torch.tensor([.01]))
    lever=LeverSurfaces.from_env(env,controllers,state,g)
    assert lever.surface_paths==(paths,)
    scene=GraspScene(env,controllers,state)
    assert scene.clear(torch.tensor([0]),small_box((.07,.14,.8)),torch.zeros(3)).item()
    assert not scene.clear(torch.tensor([0]),small_box((.02,.02,.8095)),torch.zeros(3)).item()
    # Only the selected side is exempt. Its active replacement remains an
    # obstacle for full-hand retraction scenes, as does the opposite handle.
    full=GraspScene(env,controllers,state,include_handle=True)
    assert not full.clear(torch.tensor([0]),small_box((.07,.14,.8095)),torch.zeros(3)).item()
    assert not scene.clear(torch.tensor([0]),small_box((-.1,.1,.8095)),torch.zeros(3)).item()


def test_extension_remains_subject_to_signed_contact_and_penetration_query():
    from scipy.spatial import ConvexHull
    from gr00t.rl.auto_open.joint_grasp import MeshDistance
    from gr00t.rl.auto_open.joint_grasp_lever import LeverSurfaces
    stage=analytic_stage();env,controllers,state=fixture(stage)
    g=dict(handle_body_idx=0,handle_center_local=torch.tensor([[.1,.1,.8]]),
        handle_axis_local=torch.tensor([[0.,1.,0.]]),handle_half_length=torch.tensor([.04]),
        handle_radius=torch.tensor([.01]))
    full=LeverSurfaces.from_env(env,controllers,state,g)
    shaft_points,_=read_handle_surfaces(stage,(BODY+'/handle_outside',),BODY)
    shaft=LeverSurfaces([shaft_points],0,'cpu')
    shaft.update(state)
    vertices=np.array([[x,y,z]for x in (-.008,.008)for y in (-.008,.008)for z in (-.008,.008)])+np.array([.033,.14,.8])
    hull=ConvexHull(vertices);tri=vertices[hull.simplices].copy()
    flip=(np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0])*hull.equations[:,:3]).sum(-1)<0
    tri[flip]=tri[flip][:,[0,2,1]]
    surface=MeshDistance(tri,'cpu')
    model=SimpleNamespace(fixed=surface,moving=surface,pivot=torch.zeros(3,dtype=torch.float64),
        moving_pose=lambda a:torch.tensor([[1.,0.,0.,0.]],dtype=torch.float64).expand(len(a),-1))
    args=(torch.tensor([0]),model,torch.zeros(1,3,dtype=torch.float64),
          torch.tensor([[1.,0.,0.,0.]],dtype=torch.float64),torch.zeros(1,dtype=torch.float64))
    assert full.gaps(*args)[0].item()<0  # The extension penetrates the test jaw.
    assert shaft.gaps(*args)[0].item()>.03  # The straight shaft is far away.
