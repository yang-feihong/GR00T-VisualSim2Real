"""The two-joint manual door uses the shared physical hinge lock."""
from types import SimpleNamespace
import math

import torch

from gr00t.rl.vlnverse_doors.physics import VlnverseDoorPhysics


def test_two_joint_manual_door_requires_actual_handle_depression_and_relocks():
    limits = torch.tensor([[[0., math.pi / 2], [0., math.pi / 2]]])
    applied = []
    view = SimpleNamespace(
        get_dof_limits=lambda: limits.clone(),
        get_generalized_mass_matrices=lambda: torch.diag(torch.tensor([1.6,.001])).unsqueeze(0),
        set_dof_limits=lambda value, indices: applied.append(value.clone()),
    )
    asset = SimpleNamespace(
        joint_names=['hinge_joint', 'handle_joint'],
        root_physx_view=view,
        data=SimpleNamespace(joint_pos=torch.zeros(1, 2), joint_vel=torch.zeros(1, 2)),
        set_joint_effort_target=lambda value: None,
    )
    physics = VlnverseDoorPhysics([asset], closing_angles=[[.05]*1])
    physics.step()
    torch.testing.assert_close(applied[-1][0, 0], torch.zeros(2))
    asset.data.joint_pos[0, 1] = math.radians(29.)
    physics.step()
    assert physics.groups[0][1].locked.item()
    asset.data.joint_pos[0, 1] = math.radians(31.)
    physics.step()
    assert not physics.groups[0][1].locked.item()
    torch.testing.assert_close(applied[-1], limits)
    # Returning the lever does not relock an open door.
    asset.data.joint_pos[:] = torch.tensor([[math.radians(20.), 0.]])
    physics.step()
    assert not physics.groups[0][1].locked.item()
    # Full compression passes the strike, regardless of arrival velocity.
    asset.data.joint_pos[0, 0] = .03
    physics.step()
    asset.data.joint_vel.zero_()
    asset.data.joint_pos.zero_()
    physics.step()
    assert physics.groups[0][1].locked.item()
    torch.testing.assert_close(applied[-1][0, 0], torch.zeros(2))
    torch.testing.assert_close(applied[-1][0, 1], limits[0, 1])


def test_manual_collector_records_virtual_bolt_distance_in_meters():
    from gr00t.rl.data_collection.auto_open_collector import AutoOpenStandardEpisodeCollector
    collector = AutoOpenStandardEpisodeCollector.__new__(AutoOpenStandardEpisodeCollector)
    collector.controller = SimpleNamespace(latch_joint_idx=-1, handle_joint_idx=1)
    position = collector._door_latch_position([0., math.radians(30.)])
    assert abs(position - .02) < 1.e-9
