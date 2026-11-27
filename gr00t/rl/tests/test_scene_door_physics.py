"""Bolt parameters and passive damping are independent of lock constraints."""
from dataclasses import asdict
from types import SimpleNamespace
import pytest
import torch
from gr00t.rl.scene.door_physics import DoorPhysics, NativeLatchCfg


def test_empty_scene_never_creates_tensors_or_force_requests():
    driver = DoorPhysics([])
    driver.step()
    assert driver.groups == []


def test_asset_owned_parameters_are_read_in_sdk_order():
    default = asdict(NativeLatchCfg(unlocked_damping_nm_s_per_rad=.5))
    other = dict(default, unlocked_damping_nm_s_per_rad=1.)
    data = SimpleNamespace(joint_pos=torch.tensor([[.1, 0.], [.1, 0.]]),
                           joint_vel=torch.tensor([[.2, 0.], [.2, 0.]]))
    forces = []
    asset = SimpleNamespace(data=data, joint_names=['hinge_joint', 'handle_joint'],
        root_physx_view=SimpleNamespace(prim_paths=['/Room/B', '/Room/A/root_left']),
        set_joint_effort_target=lambda value: forces.append(value.clone()))
    driver = DoorPhysics([asset], {'/Room/A': default, '/Room/B': other})
    driver.step()
    torch.testing.assert_close(forces[-1][:, 0], torch.tensor([-.2, -.1]))
    buffer = driver.groups[0][-1]
    driver.step()
    assert driver.groups[0][-1] is buffer


def test_old_asset_spring_parameters_are_discarded_only_at_read_boundary():
    parameters = dict(asdict(NativeLatchCfg()), lock_stiffness_nm_per_rad=5000.,
                      lock_damping_nm_s_per_rad=100.)
    config = NativeLatchCfg.from_parameters(parameters)
    assert asdict(config) == asdict(NativeLatchCfg())
    assert not hasattr(config, 'lock_stiffness_nm_per_rad')
    with pytest.raises(TypeError):
        NativeLatchCfg.from_parameters(dict(parameters, unknown_setting=1.))
