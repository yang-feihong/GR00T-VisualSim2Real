"""The shared passive driver preserves the task's previous GPU torque law."""
from types import SimpleNamespace

import pytest
import torch

from gr00t.rl.scene.door_physics import DoorPhysics, NativeLatch, NativeLatchCfg


@pytest.mark.parametrize('device', ['cpu', 'cuda'])
def test_shared_batched_driver_matches_previous_force_requests(device):
    if device == 'cuda' and not torch.cuda.is_available():
        pytest.skip('CUDA device is not available')
    assets = []
    expected = []
    recorded = []
    for count in (3, 5):
        data = SimpleNamespace(joint_pos=torch.zeros((count, 3), device=device),
                               joint_vel=torch.zeros((count, 3), device=device))
        requests = []
        def capture(effort, requests=requests):
            requests.append(effort.clone())
        assets.append(SimpleNamespace(data=data, joint_names=['hinge_joint', 'handle_joint', 'latch_joint'],
                                      set_joint_effort_target=capture))
        expected.append(NativeLatch(NativeLatchCfg(unlocked_damping_nm_s_per_rad=0.)))
        recorded.append(requests)
    driver = DoorPhysics(assets)
    phases = [(0., 0., 0.), (.05, .2, 0.), (.2, .1, .7), (.4, -.3, 0.), (.001, 0., 0.)]
    for hinge, velocity, handle in phases:
        for asset in assets:
            asset.data.joint_pos[:, 0] = hinge
            asset.data.joint_pos[:, 1] = handle
            asset.data.joint_vel[:, 0] = velocity
        driver.step()
        for asset, latch, requests in zip(assets, expected, recorded, strict=True):
            # This is the previous VlnverseDoorEnvironment._apply_action law.
            state = latch.step(asset.data.joint_pos[:, 0], asset.data.joint_vel[:, 0], asset.data.joint_pos[:, 1])
            effort = torch.zeros_like(asset.data.joint_pos)
            effort[:, 0] = state['hinge_effort_nm']
            assert torch.equal(requests[-1], effort)
    assert torch.equal(recorded[0][1][:, 0], torch.full((3,), -270., device=device))
    assert torch.count_nonzero(recorded[0][2]) == 0
    assert torch.count_nonzero(recorded[0][3]) == 0
    assert torch.equal(recorded[0][4][:, 0], torch.full((3,), -5., device=device))
    buffers = [group[-1] for group in driver.groups]
    driver.step()
    assert all(group[-1] is buffer for group, buffer in zip(driver.groups, buffers, strict=True))


def test_empty_scene_never_creates_tensors_or_force_requests():
    driver = DoorPhysics([])
    driver.step()
    assert driver.groups == []


def test_asset_owned_passive_parameters_are_read_in_sdk_order():
    from dataclasses import asdict
    default = asdict(NativeLatchCfg(unlocked_damping_nm_s_per_rad=0.))
    other = dict(default, lock_stiffness_nm_per_rad=2500., lock_damping_nm_s_per_rad=50.)
    data = SimpleNamespace(joint_pos=torch.tensor([[.1, 0.], [.1, 0.]]), joint_vel=torch.zeros((2, 2)))
    forces = []
    asset = SimpleNamespace(data=data, joint_names=['hinge_joint', 'handle_joint'],
        root_physx_view=SimpleNamespace(prim_paths=['/Room/B', '/Room/A/root_left']),
        set_joint_effort_target=lambda value: forces.append(value.clone()))
    driver = DoorPhysics([asset], {'/Room/A': default, '/Room/B': other})
    driver.step()
    assert torch.equal(forces[-1][:, 0], torch.tensor([-250., -500.]))
