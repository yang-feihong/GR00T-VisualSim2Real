"""Each heterogeneous environment resolves its own rigid-body names."""
from types import SimpleNamespace
import torch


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
        door=SimpleNamespace(body_names_for_env=lambda row: [('panel_A', 'panel_B')[row]]))
    controllers = [SimpleNamespace(robot_side=1, handle_collider_path='', panel_body_idx=0)
                   for _ in range(2)]
    pose = torch.tensor([[[0., 0., 0., 1., 0., 0., 0.]]]).expand(2, 1, 7).clone()
    scene = GraspScene(env, controllers, {'door_body_state_w': pose})
    assert observed == ['/World/envs/env_0/door/panel_A', '/World/envs/env_1/door/panel_B']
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
