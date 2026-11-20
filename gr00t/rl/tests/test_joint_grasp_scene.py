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
