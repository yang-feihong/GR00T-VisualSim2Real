"""Release opens the jaws while holding the inherited full EE command."""
from types import SimpleNamespace
import pytest
import torch
from gr00t.rl.auto_open.tensor_fsm import TensorDoorFSM


def test_release_command_keeps_position_and_orientation_and_only_opens_jaws():
    fsm = TensorDoorFSM.__new__(TensorDoorFSM)
    fsm.Stage = SimpleNamespace(RELEASE_HANDLE=1)
    fsm.mask = lambda stage: torch.tensor([True, False, True])
    fsm.release_hold_position_world = torch.tensor([[1.,2.,.7],[4.,5.,.9],[7.,8.,1.1]])
    fsm.release_hold_orientation_world = torch.tensor([[1.,0.,0.,0.],[0.,1.,0.,0.],[0.,0.,1.,0.]])
    fsm.q_open = torch.tensor([-1.,-.9,-.8])
    fsm._base_hold_command = lambda state,rows,buffers: None
    commands=[]
    fsm.arm_pose_target = lambda rows,p,q,buffers: commands.append(('arm',rows.clone(),p.clone(),q.clone()))
    fsm.gripper_target = lambda rows,q,buffers: commands.append(('jaw',rows.clone(),q.clone()))
    state={'ee_pos':torch.full((3,3),99.)}
    fsm.command_release_handle(state, object())
    assert [c[0] for c in commands]==['arm','jaw']
    assert commands[0][1].tolist()==[0,2]
    torch.testing.assert_close(commands[0][2],fsm.release_hold_position_world[[0,2]])
    torch.testing.assert_close(commands[0][3],fsm.release_hold_orientation_world[[0,2]])
    torch.testing.assert_close(commands[1][2],fsm.q_open[[0,2]])
