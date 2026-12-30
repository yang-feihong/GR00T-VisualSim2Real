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
    efforts = []
    asset = SimpleNamespace(
        joint_names=['hinge_joint', 'handle_joint'],
        data=SimpleNamespace(joint_pos=torch.tensor([[initial_hinge[0], 0.], [initial_hinge[1], 0.]]),
                             joint_vel=torch.zeros((2, 2))),
        root_physx_view=SimpleNamespace(get_dof_limits=lambda: limits.clone(), set_dof_limits=set_limits,
            get_generalized_mass_matrices=lambda: torch.diag(torch.tensor([1.6,.001])).expand(2,-1,-1).clone()),
        efforts=efforts, set_joint_effort_target=lambda value: efforts.append(value.clone()))
    return asset, limits, writes


def test_independent_release_hysteresis_return_and_relock():
    asset, limits, writes = asset_fixture()
    original = limits.clone()
    driver = VlnverseDoorPhysics([asset], closing_angles=[[.05]*2])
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
    # Fully compress the finite strike stroke, then finish closing.
    asset.data.joint_pos[:, 0] = torch.tensor([.03, -.03])
    driver.step()
    torch.testing.assert_close(limits, original)
    asset.data.joint_vel.zero_()
    asset.data.joint_pos[:, 0] = 0.
    driver.step()
    torch.testing.assert_close(limits[:, 0], torch.zeros((2, 2)))
    torch.testing.assert_close(limits[:, 1], original[:, 1])


def test_initially_open_doors_are_not_forced_closed():
    asset, limits, _ = asset_fixture((.2, -.2))
    original = limits.clone()
    driver = VlnverseDoorPhysics([asset], closing_angles=[[.05]*2])
    driver.step()
    torch.testing.assert_close(limits, original)
    assert not driver.groups[0][1].locked.any()


def test_door_without_a_closed_zero_endpoint_is_rejected():
    asset, limits, _ = asset_fixture()
    limits[0, 0] = torch.tensor([-.2, .5])
    with pytest.raises(ValueError, match='zero closed endpoint'):
        VlnverseDoorPhysics([asset], closing_angles=[[.05]*2]).step()


def test_empty_vlnverse_scene():
    driver = VlnverseDoorPhysics([])
    driver.step()
    assert driver.groups == []


def test_uncompressed_strike_prevents_relock_without_hard_joint_stops():
    asset, limits, _ = asset_fixture((.2, -.2))
    original=limits.clone()
    driver = VlnverseDoorPhysics([asset], closing_angles=[[.005, .006]])
    driver.step()
    # Both rows are within the old 0.5-degree relock band but have not yet
    # compressed the finite stroke. Only finite opposing torque is applied.
    asset.data.joint_pos[:, 0] = torch.tensor([.0035, -.004])
    driver.step()
    torch.testing.assert_close(limits, original)
    assert not driver.groups[0][1].locked.any()
    effort=asset.efforts[-1][:,0]
    assert effort[0]>0 and effort[1]<0 and torch.isfinite(effort).all()


def test_partial_reset_clears_only_reset_rows_admission_and_relocks_closed_door():
    asset, limits, _ = asset_fixture((.051, -.061))
    driver = VlnverseDoorPhysics([asset], closing_angles=[[.05, .06]])
    driver.step()
    asset.data.joint_pos[:,0]=torch.tensor([.03,-.04])
    driver.step()
    assert driver._closing_resistance[0].passed.all()
    asset.data.joint_pos[0, 0] = 0.
    asset.data.joint_pos[1, 0] = -.04  # The untouched door has crossed its strike.
    asset.data.joint_vel.zero_()
    driver.reset([torch.tensor([3, 1])], torch.tensor([3]))
    driver.step()
    assert driver.groups[0][1].locked.tolist() == [True, False]
    assert driver._closing_resistance[0].passed.tolist() == [True, True]
    torch.testing.assert_close(limits[0, 0], torch.zeros(2))


def test_closed_door_handle_bypass_then_reopen_rearms_strike():
    asset, limits, _ = asset_fixture()
    driver = VlnverseDoorPhysics([asset], closing_angles=[[.05, .06]])
    driver.step()
    asset.data.joint_pos[:, 1] = math.radians(35.)
    driver.step()
    asset.data.joint_pos[:, 0] = torch.tensor([.1, -.1])
    asset.data.joint_vel[:, 0] = torch.tensor([1., -1.])
    driver.step()
    # Releasing the handle before returning to the strike restores the resistance.
    asset.data.joint_pos[:, 1] = 0.
    driver.step()
    assert asset.efforts[-1][:,0].abs().max()==0.
    asset.data.joint_pos[:,0]=torch.tensor([.04,-.05])
    driver.step()
    assert (asset.efforts[-1][:,0].abs()>0).all()
    assert not driver.groups[0][1].locked.any()
