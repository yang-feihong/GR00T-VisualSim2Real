import torch

from gr00t.rl.auto_open.contact_surface import separating_rear_contact, audit_separating_rear_contacts
from gr00t.rl.robot_control.geometry import ROBOT_COLLIDER_SPECS


def test_contact_geometry_includes_backstop_while_grasp_geometry_stays_distal():
    scopes = {key: tokens for _, key, tokens in ROBOT_COLLIDER_SPECS}
    for path, contact_key, grasp_key in (
        (
            "/world/robot/link06/collisions/fixed_convex_001",
            "fixed_contact_surfaces",
            "fixed_finger",
        ),
        (
            "/world/robot/grippermover/collisions/moving_convex_015",
            "moving_contact_surfaces",
            "moving_finger",
        ),
    ):
        assert any(token in path for token in scopes[contact_key])
        assert not any(token in path for token in scopes[grasp_key])


def _surfaces():
    return torch.tensor(
        [
            [[1.0, -1, -1], [1, 1, -1], [1, 1, 1]],
            [[1.0, -1, -1], [1, 1, 1], [1, -1, 1]],
            [[-1.0, -1, 1], [1, -1, 1], [1, 1, 1]],
            [[-1.0, -1, 1], [1, 1, 1], [-1, 1, 1]],
            [[-1.0, -1, -1], [1, 1, -1], [1, -1, -1]],
            [[-1.0, -1, -1], [-1, 1, -1], [1, 1, -1]],
            [[-1.0, -1, -1], [-1, -1, 1], [-1, 1, 1]],
            [[-1.0, -1, -1], [-1, 1, 1], [-1, 1, -1]],
        ]
    )


def test_audit_rear_labels_use_raw_interval_points_when_last_substep_sensor_is_empty():
    from types import SimpleNamespace
    from gr00t.rl.data_collection.door_acceptance import _contact_acceptance_summary
    pose = torch.tensor([0., 0., 0., 1., 0., 0., 0.])
    state = dict(ee_orn=pose[3:][None].expand(4, -1),
                 robot_body_state_w=pose[None, None].expand(4, 2, -1),
                 handle_finger_contact_forces_w=torch.zeros(4, 2, 3))
    normal = torch.tensor([[-1., 0., 0.]]).expand(4, -1)
    def contact(frame, point=(1., 0., 0.)):
        return dict(frame_index=frame, body_a_path='/World/Robot/link06',
                    body_b_path='/World/door/door_handle', max_contact_force=4.,
                    max_normal_impulse=.02, max_penetration_depth=0., contact_point_world=point)
    flags = audit_separating_rear_contacts(state, {3: [contact(0)], 1: [contact(1, (0., 0., 1.))]},
        torch.tensor([3, 1]), (0, 1), (_surfaces(), _surfaces()), normal)
    assert flags[:, 0].tolist() == [False, False, False, True]
    # The same original rear/edge rules still reject a clamping face, and a
    # second nonseparating audit row cannot be hidden by the first rear row.
    blocked = audit_separating_rear_contacts(state,
        {3: [contact(0), contact(0, (0., 0., 1.))]}, torch.tensor([3]),
        (0, 1), (_surfaces(), _surfaces()), normal)
    assert not blocked.any()
    episode = SimpleNamespace(raw_audit={'release_separating_handle_contacts':
        [[True, False], flags[3].tolist(), [False, False], [True, False]]},
        raw_contacts=[contact(0), contact(1), contact(3)])
    summary = _contact_acceptance_summary(episode,
        ['RELEASE_HANDLE']+['STOW_ARM_AND_CLOSE_GRIPPER']*3)
    assert [x['frame'] for x in summary['handle_release_separating_contacts']] == [1]
    assert [x['frame'] for x in summary['abnormal']] == [3]


def test_only_separating_rear_surface_is_allowed():
    points = torch.tensor(
        [
            [1.0, 0, 0],
            [0.0, 0, 1],
            [0.0, 0, -1],
            [-1.0, 0, 0],
            [1.0, 0, 1],
            [float("nan"), 0, 0],
        ]
    )
    pose = torch.tensor([[0.0, 0, 0, 1, 0, 0, 0]]).expand(len(points), -1)
    shaft = torch.tensor([[1.0, 0, 0]]).expand(len(points), -1)
    retreat = -shaft
    allowed = separating_rear_contact(points, pose, _surfaces(), shaft, retreat)
    assert allowed.tolist() == [True, False, False, False, False, False]
    assert not separating_rear_contact(
        points[:1], pose[:1], _surfaces(), shaft[:1], shaft[:1]
    ).item()


def test_world_rotation_does_not_change_surface_classification():
    # Rotate local +X to world +Y and translate the complete configuration.
    points = torch.tensor([[0.1, 1.2, 0.3], [0.1, 0.2, 1.3]])
    root_half = 2**-0.5
    poses = torch.tensor([[0.1, 0.2, 0.3, root_half, 0, 0, root_half]]).expand(2, -1)
    shaft = torch.tensor([[0.0, 1, 0]]).expand(2, -1)
    assert separating_rear_contact(points, poses, _surfaces(), shaft, -shaft).tolist() == [
        True,
        False,
    ]


def test_unknown_collision_surface_is_not_allowed():
    point = torch.zeros(1, 3)
    pose = torch.tensor([[0.0, 0, 0, 1, 0, 0, 0]])
    axis = torch.tensor([[1.0, 0, 0]])
    assert not separating_rear_contact(point, pose, torch.empty(0, 3, 3), axis, -axis).item()


def test_interval_blocker_survives_empty_or_rear_only_last_sensor():
    pose=torch.tensor([0.,0.,0.,1.,0.,0.,0.])
    state=dict(ee_orn=pose[3:][None].expand(3,-1),
               robot_body_state_w=pose[None,None].expand(3,2,-1))
    def contact(point):
        return dict(body_a_path='/World/Robot/link06',body_b_path='/World/door/door_handle',
                    max_contact_force=4.,contact_point_world=point)
    rear,blocking=audit_separating_rear_contacts(state,
        {0:[contact((1.,0.,0.)),contact((0.,0.,1.))],1:[contact((1.,0.,0.))]},
        torch.tensor([0,1,2]),(0,1),(_surfaces(),_surfaces()),
        torch.tensor([[-1.,0.,0.]]).expand(3,-1),return_blocking=True)
    assert rear.tolist()==[[False,False],[True,False],[False,False]]
    assert blocking.tolist()==[[True,False],[False,False],[False,False]]
    empty=audit_separating_rear_contacts(state,{},torch.tensor([0]),(0,1),
        (_surfaces(),_surfaces()),torch.tensor([[-1.,0.,0.]]).expand(3,-1),
        return_blocking=True)
    assert not empty[0].any() and not empty[1].any()
