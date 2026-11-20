"""Physical conditions belong to stage completion and affect actual completion."""
from types import SimpleNamespace

import torch

from gr00t.rl.auto_open.tensor_fsm import TensorDoorFSM


def test_door_terminal_checks_joint_stops_using_physical_joint_ids():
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
        arm_joint_ids=ids, hard_dof_pos_limits=torch.tensor([[-1., 1.]]*9))
    position=torch.zeros(3,3)
    orientation=torch.tensor([[1.,0.,0.,0.]]).expand(3,-1)
    fsm.coupled_approach_ee=SimpleNamespace(positions=position[:,None],
        orientations=orientation[:,None],length=torch.ones(3,dtype=torch.long))
    state = {'dof_pos': torch.zeros(3, 9),'ee_pos':position,'ee_orn':orientation}
    state['dof_pos'][0, ids[3]] = 1.000023
    state['dof_pos'][1, ids[3]] = 1.001
    observed = {}
    fsm.record_acceptance = lambda stage, rows, conditions: observed.update(conditions)
    assert fsm.advance_approach_handle(state).tolist() == [0, 2]
    assert observed['physical_arm_joint_margin_rad'][0].tolist() == [True, False, True]
