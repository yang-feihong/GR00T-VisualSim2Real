"""Physical conditions belong to stage completion and affect actual completion."""
from types import SimpleNamespace

import numpy as np
import torch

from gr00t.rl.auto_open.tensor_fsm import TensorDoorFSM
from gr00t.rl.vlnverse_doors.scene_queries import RoomClearance


def test_door_terminal_checks_gate_actual_completion_and_use_physical_joint_ids():
    fsm = TensorDoorFSM.__new__(TensorDoorFSM)
    fsm.device = 'cpu'
    fsm.Stage = SimpleNamespace(APPROACH_HANDLE=1)
    fsm.stage_steps = torch.zeros(3, dtype=torch.long)
    fsm.mask = lambda stage: torch.ones(3, dtype=torch.bool)
    fsm.base_arrival_confirmed = fsm.base_stability_confirmed = torch.ones(3, dtype=torch.bool)
    fsm.base_arrival_settle_steps = fsm.base_stability_steps = torch.ones(3, dtype=torch.long)
    fsm.base_arrival_required_frames = torch.ones(3, dtype=torch.long)
    ids = torch.tensor([1, 3, 4, 6, 7, 8])
    fsm.env = SimpleNamespace(
        arm_joint_ids=ids, hard_dof_pos_limits=torch.tensor([[-1., 1.]]*9),
        vlnverse_clearance=SimpleNamespace(terminal_bodies_clear=lambda *a: torch.tensor([True, True, False])))
    state = {'dof_pos': torch.zeros(3, 9)}
    state['dof_pos'][0, ids[3]] = 1.000023
    state['dof_pos'][1, ids[3]] = 1.001
    observed = {}
    fsm.record_acceptance = lambda stage, rows, conditions: observed.update(conditions)
    assert fsm.advance_approach_handle(state).tolist() == [0]
    assert observed['physical_arm_joint_margin_rad'][0].tolist() == [True, False, True]
    assert observed['physical_room_body_clear'][0].tolist() == [True, True, False]


def test_room_route_inherits_padding_but_actual_new_intersection_still_fails():
    from gr00t.rl.vlnverse_doors.room_geometry import RoomGeometry
    triangles = np.array([[[0., -2., .1], [0., 2., .1], [0., 2., 1.2]],
                          [[0., -2., .1], [0., 2., 1.2], [0., -2., 1.2]]], np.float32)
    room = RoomClearance.__new__(RoomClearance)
    room.origins = torch.zeros(1, 3)
    room._geometry_groups = [(RoomGeometry(triangles, 'cpu'), [0])]
    corners = torch.tensor([[x, y, z] for x in (-.05, .05) for y in (-.05, .05) for z in (-.05, .05)])
    fsm = SimpleNamespace(num_envs=1, device='cpu', pull_motion_points=corners[None],
        pull_motion_body_indices=torch.tensor([0]), pull_base_entry_pose=torch.tensor([[.06, 0., 0.]]),
        pull_base_path=torch.tensor([[[.06, 0., 0.], [.20, 0., 0.]]]))
    state = {'root_states': torch.tensor([[.06, 0., .5, 1., 0., 0., 0., 0., 0., 0., 0., 0., 0.]]),
             'robot_body_state_w': torch.tensor([[[.06, 0., .8, 1., 0., 0., 0., 0., 0., 0., 0., 0., 0.]]])}
    rows = torch.tensor([0])
    assert room.terminal_bodies_clear(fsm, state, rows).all()
    safe = room.station_routes_clear(fsm, state, rows, torch.tensor([[[.2, 0.], [-.2, 0.]]]),
                                    torch.zeros(1, 2))
    assert safe.tolist() == [[True, False]]
    state['robot_body_state_w'][0, 0, 0] = .01
    assert not room.terminal_bodies_clear(fsm, state, rows).any()
