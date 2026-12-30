"""Stage-specific completion contracts and shared physical joint checks."""
from types import SimpleNamespace

import torch

from gr00t.rl.auto_open.tensor_fsm import TensorDoorFSM


def test_door_terminal_checks_joint_stops_using_physical_joint_ids():
    fsm = TensorDoorFSM.__new__(TensorDoorFSM)
    fsm.device = 'cpu'
    ids = torch.tensor([1, 3, 4, 6, 7, 8])
    fsm.env = SimpleNamespace(
        arm_joint_ids=ids, hard_dof_pos_limits=torch.tensor([[-1., 1.]]*9))
    state = {'dof_pos': torch.zeros(3, 9)}
    state['dof_pos'][0, ids[3]] = 1.000023
    state['dof_pos'][1, ids[3]] = 1.001
    physical, observed = fsm._terminal_physical_conditions(state, torch.arange(3))
    assert physical.tolist() == [True, False, True]
    assert observed['physical_arm_joint_margin_rad'][0].tolist() == [True, False, True]


def test_approach_holds_arrived_stable_bases_before_handle_motion():
    fsm = TensorDoorFSM.__new__(TensorDoorFSM)
    fsm.device = 'cpu'
    fsm.num_envs = 5
    fsm.Stage = SimpleNamespace(APPROACH_HANDLE=1)
    fsm.stage_steps = torch.zeros(5, dtype=torch.long)
    fsm.dt = .02
    fsm.approach_post_arrival_steps = torch.zeros_like(fsm.stage_steps)
    fsm.mask = lambda stage: torch.tensor([True, True, True, True, False])
    fsm.base_arrival_confirmed = torch.tensor([True, True, False, False, True])
    fsm.base_stability_confirmed = torch.tensor([True, False, True, False, True])
    fsm.base_arrival_settle_steps = fsm.base_arrival_confirmed.long() * 25
    fsm.base_stability_steps = fsm.base_stability_confirmed.long() * 25
    fsm.base_arrival_required_frames = torch.full((5,), 25)
    # Large EE errors and joint-limit violations cannot gate approach completion.
    fsm.env = SimpleNamespace(arm_joint_ids=torch.arange(6),
                             hard_dof_pos_limits=torch.tensor([[-1., 1.]] * 6))
    fsm.coupled_approach_ee = SimpleNamespace(positions=torch.zeros(5, 1, 3),
        orientations=torch.tensor([[[1., 0., 0., 0.]]] * 5),
        length=torch.ones(5, dtype=torch.long))
    roots = torch.zeros(5, 13); roots[:, 3] = 1.
    state = dict(root_states=roots, ee_pos=torch.full((5, 3), 10.),
                 ee_orn=torch.tensor([[0., 1., 0., 0.]] * 5),
                 dof_pos=torch.full((5, 6), 2.))
    observed = {}
    fsm.record_acceptance = lambda stage, rows, conditions: observed.update(conditions)
    for _ in range(15):
        assert not len(fsm.advance_approach_handle(state))
    assert fsm.advance_approach_handle(state).tolist() == [0]
    assert fsm.handle_station_approved.tolist() == [True, False, False, False, False]
    torch.testing.assert_close(fsm.handle_station_anchor[0], torch.zeros(3))
    assert set(observed) == {'base_arrival_confirmed', 'base_stability_confirmed',
                             'post_arrival_hold'}
    assert fsm.stage_steps.tolist() == [16, 16, 16, 16, 0]

    # Loss of stability discards the accumulated hold independently per row.
    fsm.base_stability_confirmed[0] = False
    assert not len(fsm.advance_approach_handle(state))
    assert fsm.approach_post_arrival_steps[0] == 0
    fsm.base_stability_confirmed[:2] = True
    for _ in range(15):
        assert not len(fsm.advance_approach_handle(state))
    assert fsm.advance_approach_handle(state).tolist() == [0, 1]

    # Re-entering approach cannot inherit a previous visit's completed hold.
    fsm.stage_steps[:2] = 0
    assert not len(fsm.advance_approach_handle(state))
    assert fsm.approach_post_arrival_steps[:2].tolist() == [1, 1]


def test_passage_completes_with_moving_door_after_robot_settles():
    from gr00t.rl.auto_open.tensor_fsm import TERMINAL_STABILITY_FRAMES
    fsm = TensorDoorFSM.__new__(TensorDoorFSM)
    fsm.device = 'cpu'
    fsm.Stage = SimpleNamespace(PASS_THROUGH_DOORWAY=1, SUCCESS=2)
    fsm.stage = torch.ones(1, dtype=torch.long)
    fsm.stage_steps = torch.zeros(1, dtype=torch.long)
    fsm.mask = lambda stage: fsm.stage == stage
    fsm.hinge_idx = 0
    fsm.env = SimpleNamespace(arm_joint_ids=torch.arange(6), gripper_joint_ids=torch.tensor([6]))
    for name in ('through_entry_stable_steps', 'through_no_progress_steps',
                 'through_path_previous_index', 'through_middle_ready_steps', 'through_settle_steps'):
        setattr(fsm, name, torch.zeros(1, dtype=torch.long))
    fsm.through_min_base_height = torch.tensor([.3])
    fsm.through_motion_ready = torch.ones(1, dtype=torch.bool)
    fsm.pending_station_distance = torch.zeros(1)
    fsm.through_best_station_error = torch.zeros(1)
    fsm.through_trajectory = SimpleNamespace(index=torch.zeros(1, dtype=torch.long),
                                            length=torch.ones(1, dtype=torch.long))
    fsm.through_arm_only = torch.zeros(1, dtype=torch.bool)
    fsm.base_arrival_confirmed = torch.ones(1, dtype=torch.bool)
    fsm.middle_arm_joint_target = torch.zeros(1, 6)
    fsm.control_joint_speed = lambda state, rows, ids: torch.zeros(1, 6) if isinstance(ids, torch.Tensor) else torch.zeros(1)
    fsm._tail_clearance = lambda state, rows: torch.ones(1)
    observed = {}
    fsm.record_acceptance = lambda stage, rows, conditions, **kwargs: observed.update(conditions)
    fsm.fail = lambda rows, code: None
    root = torch.zeros(1, 13)
    root[:, 2] = .5
    root[:, 3] = 1.
    state = dict(root_states=root, door_joint_position=torch.tensor([[1.5]]),
                 door_joint_velocity=torch.tensor([[10.]]), dof_pos=torch.zeros(1, 7))
    for _ in range(100):
        if len(fsm.advance_pass_through_doorway(state)):
            break
    assert fsm.stage.item() == fsm.Stage.SUCCESS
    assert fsm.through_settle_steps.item() >= TERMINAL_STABILITY_FRAMES + 1
    assert 'door_speed_rad_s' not in observed
