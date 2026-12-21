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
