"""Each heterogeneous environment resolves its own rigid-body names."""
from types import SimpleNamespace
import torch
import pytest


def test_scene_uses_environment_specific_body_names(monkeypatch):
    from pxr import Usd, UsdGeom, UsdPhysics
    from gr00t.rl.auto_open.joint_grasp_scene import GraspScene
    import gr00t.rl.vlnverse_doors.native_measurements as native
    import gr00t.rl.robot_control.robot_collision_model as geometry
    stage = Usd.Stage.CreateInMemory()
    for row, name in enumerate(('panel_A', 'panel_B')):
        body = UsdGeom.Xform.Define(stage, f'/World/envs/env_{row}/door/{name}')
        UsdPhysics.RigidBodyAPI.Apply(body.GetPrim())
    observed = []
    def parts(stage, body, **kwargs):
        observed.append(str(body.GetPath()))
        return []
    monkeypatch.setattr(native, 'native_handle_measurements', lambda *args: None)
    monkeypatch.setattr(geometry, 'collider_boxes', parts)
    env = SimpleNamespace(num_envs=2, device='cpu', sim=SimpleNamespace(stage=stage),
        scene=SimpleNamespace(env_origins=torch.zeros(2, 3)),
        door=SimpleNamespace(body_names_for_env=lambda row: [('panel_A', 'panel_B')[row]]))
    controllers = [SimpleNamespace(robot_side=1, handle_collider_path='', panel_body_idx=0)
                   for _ in range(2)]
    pose = torch.tensor([[[0., 0., 0., 1., 0., 0., 0.]]]).expand(2, 1, 7).clone()
    scene = GraspScene(env, controllers, {'door_body_state_w': pose})
    assert observed == ['/World/envs/env_0/door/panel_A', '/World/envs/env_1/door/panel_B',
                        '/World/envs/env_0/door', '/World/envs/env_1/door']
    assert scene.clear(torch.arange(2), torch.zeros(2, 1, 8, 3), .003).all()


def test_capsule_surface_includes_both_hemispherical_ends():
    import numpy as np
    from gr00t.rl.auto_open.joint_grasp_lever import capsule_surface
    points = capsule_surface(.012, .05, 1)
    assert abs(points[:, 1].max() - .062) < 1e-10
    assert abs(points[:, 1].min() + .062) < 1e-10
    axial = np.clip(points[:, 1], -.05, .05)
    offset = points.copy(); offset[:, 1] -= axial
    assert np.allclose(np.linalg.norm(offset, axis=1), .012)


def test_world_box_cache_preserves_queries_after_snapshot_and_metadata_edits():
    from gr00t.rl.auto_open.joint_grasp_scene import GraspScene
    for change in ('body_edit', 'body_replace', 'update', 'center', 'axes', 'half'):
        scene = GraspScene.__new__(GraspScene)
        scene.body = torch.tensor([[[0., 0., 0., 1., 0., 0., 0.]]], dtype=torch.float64)
        scene.room, scene.mesh_groups = None, []
        center = torch.zeros(1, 1, 3, dtype=torch.float64)
        axes = torch.eye(3, dtype=torch.float64)[None, None].clone()
        half = torch.tensor([[[.1, .8, .1]]], dtype=torch.float64)
        scene.box_groups = [(0, center, axes, half)]
        signs = torch.tensor([[x,y,z] for x in (-1,1) for y in (-1,1)
                              for z in (-1,1)], dtype=torch.float64)
        corners = (signs*.05 + torch.tensor([.7, 0., 0.]))[None,None]
        rows, margin = torch.tensor([0]), torch.tensor([.05,.05,.025], dtype=torch.float64)
        for distance in (False, True):
            assert scene.clear_pairs(rows,corners,margin,distance_margin=distance)[0].all()
        if change == 'body_edit':
            scene.body[...,0] = .7
        elif change == 'body_replace':
            scene.body = scene.body.clone()
            scene.body[...,0] = .7
        elif change == 'update':
            body = scene.body.clone(); body[...,0] = .7
            scene.update({'door_body_state_w':body})
        elif change == 'center':
            center[...,0] = .7
        elif change == 'axes':
            axes[:] = torch.tensor([[0.,-1.,0.],[1.,0.,0.],[0.,0.,1.]])
        else:
            half[...,0] = .8
        for distance in (False, True):
            pairs, strict = scene.clear_pairs(rows,corners,margin,distance_margin=distance)
            assert not pairs.all(), change
            # A fresh, independently transformed scene must agree exactly.
            from gr00t.rl.robot_control.scene_collision import BoxSceneCollision
            from gr00t.rl.robot_control.planning_geometry import _quat_rotate
            pose=scene.body[:,0,:7]
            world=pose[:,None,:3]+_quat_rotate(pose[:,None,3:7],center)
            rotation=_quat_rotate(pose[:,None,None,3:7],axes.transpose(-1,-2)).transpose(-1,-2)
            direct=BoxSceneCollision(world,rotation,half)
            expected=(direct.clear_distance_margin(rows,corners,margin,return_pairs=True)
                      if distance else direct.clear_pairs(rows,corners,margin))
            assert torch.equal(pairs,expected)
            assert strict.all()


def test_world_box_cache_does_not_reuse_unversioned_inference_tensors():
    from gr00t.rl.auto_open.joint_grasp_scene import GraspScene
    with torch.inference_mode():
        scene=GraspScene.__new__(GraspScene)
        scene.body=torch.tensor([[[0.,0.,0.,1.,0.,0.,0.]]],dtype=torch.float64)
        center=torch.zeros(1,1,3,dtype=torch.float64)
        axes=torch.eye(3,dtype=torch.float64)[None,None]
        half=torch.full((1,1,3),.1,dtype=torch.float64)
        assert scene._world_box(0,center,axes,half).centers[...,0] == 0.
        scene.body[...,0] = .7
        assert scene._world_box(0,center,axes,half).centers[...,0] == .7


@pytest.mark.parametrize("device", ["cpu", "cuda"])
@pytest.mark.parametrize("mesh", [False, True])
@pytest.mark.parametrize("state_width", [7, 13])
def test_static_task_colliders_are_checked_without_rigid_body_and_stay_fixed(mesh,state_width,device):
    """USD world transforms already include the environment parent placement."""
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    from pxr import Usd, UsdGeom, UsdPhysics, Gf
    from copy import copy
    from gr00t.rl.auto_open.joint_grasp_scene import GraspScene
    stage = Usd.Stage.CreateInMemory()
    origins = [(0.,0.,0.),(-1160.,-80.,0.)]
    roots = []
    for row, origin in enumerate(origins):
        parent = UsdGeom.Xform.Define(stage, f'/World/envs/env_{row}')
        parent.AddTranslateOp().Set(Gf.Vec3d(*origin))
        root = UsdGeom.Xform.Define(stage, f'{parent.GetPath()}/door')
        root.AddTranslateOp().Set(Gf.Vec3d(-5.5,-.25,.007))
        root.AddRotateZOp().Set(37.)
        roots.append(root.GetPrim())
        for name in ('panel', 'panel/child'):
            body = UsdGeom.Xform.Define(stage, str(root.GetPath())+'/'+name)
            UsdPhysics.RigidBodyAPI.Apply(body.GetPrim())
        for name, x, enabled in [('fixture', 2., True), ('disabled', 4., False),
                                 ('panel/solid', 6., True), ('panel/child/solid', 8., True)]:
            if mesh:
                cube = UsdGeom.Mesh.Define(stage, str(root.GetPath())+'/'+name)
                cube.CreatePointsAttr([(0.,-.2,-.2),(0.,.2,-.2),(0.,.2,.2),(0.,-.2,.2)])
                cube.CreateFaceVertexCountsAttr([4])
                cube.CreateFaceVertexIndicesAttr([0,1,2,3])
            else:
                cube = UsdGeom.Cube.Define(stage, str(root.GetPath())+'/'+name)
                cube.CreateSizeAttr(.4)
            cube.AddTranslateOp().Set(Gf.Vec3d(x,0.,1.))
            UsdPhysics.CollisionAPI.Apply(cube.GetPrim()).CreateCollisionEnabledAttr(enabled)
    env = SimpleNamespace(num_envs=2, device=device, sim=SimpleNamespace(stage=stage),
        scene=SimpleNamespace(env_origins=torch.tensor(origins,device=device)),
        door=SimpleNamespace(body_names_for_env=lambda row: ['panel','child']))
    controllers = [SimpleNamespace(robot_side=1,handle_collider_path='',panel_body_idx=0)
                   for _ in roots]
    # Independent reference: physics body poses and queries both use USD world
    # transforms, as the live simulator does; never add env_origins a second time.
    cache=UsdGeom.XformCache()
    pose=torch.zeros(2,2,state_width,device=device,dtype=torch.float64)
    centers=[]
    for row,root in enumerate(roots):
        transform=cache.GetLocalToWorldTransform(root)
        quat=transform.ExtractRotationQuat()
        pose[row,:,:7]=pose.new_tensor([*transform.ExtractTranslation(),
                                        quat.GetReal(),*quat.GetImaginary()])
        centers.append([list(transform.Transform(Gf.Vec3d(x,0.,1.))) for x in (2.,4.,6.,8.)])
    if state_width==13:pose[...,7:]=.25
    scene=GraspScene(env,controllers,{'door_body_state_w':pose},include_handle=True)
    torch.testing.assert_close(scene.body[:,:2],pose)
    torch.testing.assert_close(scene.body[:,scene.static_body_index,:7],pose[:,0,:7])
    assert not scene.body[:,scene.static_body_index,7:].any()
    if mesh:
        assert not scene.box_groups
        assert all(len(g.geometries)==1 for _,g in scene.mesh_groups)
    signs=pose.new_tensor([[x,y,z] for x in (-1,1) for y in (-1,1) for z in (-1,1)])
    corners=pose.new_tensor(centers)[:,:,None]+signs*.05
    rows=torch.arange(2,device=device);margin=pose.new_zeros(3)
    expected=torch.tensor([[False,True,False,False]],device=device).expand(2,-1)
    assert torch.equal(scene.clear(rows,corners,margin),expected)
    assert torch.equal(scene.clear_distance_margin(rows,corners,margin),expected)
    pairs,strict=scene.clear_pairs(rows,corners,margin)
    assert torch.equal(strict & pairs.all(-1),expected)
    task=copy(scene);task.room=None
    assert not task.clear(rows,corners[:,:1],margin).any()
    pose=pose.clone();pose[...,1]+=3.
    scene.update({'door_body_state_w':pose})
    assert not scene.clear(rows,corners[:,:1],margin).any()
    assert scene.clear(rows,corners[:,2:],margin).all()
    pairs,strict=scene.clear_pairs_at_panel_angle(rows,corners[:,:1],margin,
        pose.new_zeros(2,3),pose.new_ones(2),0)
    assert not (strict & pairs.all(-1)).any()
