"""Virtual bolt limits must block opening and release each batched door independently."""
import math
from types import SimpleNamespace

import pytest
import torch

from gr00t.rl.vlnverse_doors.physics import VlnverseDoorPhysics


def asset_fixture(initial_hinge=(0., 0.)):
    # Both opening directions, different maximum angles, and unrelated handle
    # limits: unlocking must restore the asset, not a hard-coded 90 degrees.
    limits = torch.tensor([[[0., 1.2], [0., .785]], [[-.9, 0.], [0., .785]]])
    writes = []
    def set_limits(value, indices):
        assert value.device.type == indices.device.type == 'cpu'
        limits.copy_(value)
        writes.append(value.clone())
    asset = SimpleNamespace(
        joint_names=['hinge_joint', 'handle_joint'],
        data=SimpleNamespace(joint_pos=torch.tensor([[initial_hinge[0], 0.], [initial_hinge[1], 0.]]),
                             joint_vel=torch.zeros((2, 2))),
        root_physx_view=SimpleNamespace(get_dof_limits=lambda: limits.clone(), set_dof_limits=set_limits),
        set_joint_effort_target=lambda value: None)
    return asset, limits, writes


def test_independent_release_hysteresis_return_and_relock():
    asset, limits, writes = asset_fixture()
    original = limits.clone()
    driver = VlnverseDoorPhysics([asset])
    driver.step()
    torch.testing.assert_close(limits[:, 0], torch.zeros((2, 2)))
    torch.testing.assert_close(limits[:, 1], original[:, 1])
    # 29 degrees is below our existing 30-degree release, despite visual's
    # separate 20-degree configuration. No write while lock states are stable.
    asset.data.joint_pos[:, 1] = math.radians(29.)
    driver.step()
    assert len(writes) == 1
    asset.data.joint_pos[0, 1] = math.radians(31.)
    driver.step()
    torch.testing.assert_close(limits[0], original[0])
    torch.testing.assert_close(limits[1, 0], torch.zeros(2))
    # Stay released below the release threshold until near-closed AND bolt
    # retraction <=1mm, as in the existing VLNVerse configuration.
    asset.data.joint_pos[0, 1] = math.radians(29.)
    driver.step()
    assert len(writes) == 2
    asset.data.joint_pos[1, 1] = math.radians(31.)
    driver.step()
    torch.testing.assert_close(limits, original)
    asset.data.joint_pos[:, 0] = torch.tensor([.2, -.2])
    asset.data.joint_pos[:, 1] = 0.
    driver.step()
    torch.testing.assert_close(limits, original)
    asset.data.joint_pos[:, 0] = 0.
    driver.step()
    torch.testing.assert_close(limits[:, 0], torch.zeros((2, 2)))
    torch.testing.assert_close(limits[:, 1], original[:, 1])


def test_initially_open_doors_are_not_forced_closed():
    asset, limits, _ = asset_fixture((.2, -.2))
    original = limits.clone()
    driver = VlnverseDoorPhysics([asset])
    driver.step()
    torch.testing.assert_close(limits, original)
    assert not driver.groups[0][1].locked.any()


def test_door_without_a_closed_zero_endpoint_is_rejected():
    asset, limits, _ = asset_fixture()
    limits[0, 0] = torch.tensor([-.2, .5])
    with pytest.raises(ValueError, match='zero closed endpoint'):
        VlnverseDoorPhysics([asset]).step()


def test_empty_vlnverse_scene():
    driver = VlnverseDoorPhysics([])
    driver.step()
    assert driver.groups == []
