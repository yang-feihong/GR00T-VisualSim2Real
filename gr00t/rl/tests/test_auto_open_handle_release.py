"""Release opens the jaws while holding the inherited full EE command."""
from types import SimpleNamespace
import torch
from gr00t.rl.auto_open.tensor_fsm import TensorDoorFSM
from gr00t.rl.robot_control.motion_targets import PaddedPathBank


def test_release_command_keeps_position_and_orientation_and_only_opens_jaws():
    fsm = TensorDoorFSM.__new__(TensorDoorFSM)
    fsm.Stage = SimpleNamespace(RELEASE_HANDLE=1)
    fsm.mask = lambda stage: torch.tensor([True, False, True])
    p=torch.tensor([[1.,2.,.7],[4.,5.,.9],[7.,8.,1.1]])
    q=torch.tensor([[1.,0.,0.,0.],[0.,1.,0.,0.],[0.,0.,1.,0.]])
    fsm.release_restore_path=PaddedPathBank(3,5,'cpu')
    fsm.release_restore_path.install_tensor(torch.arange(3),p[:,None].expand(-1,5,-1),q[:,None].expand(-1,5,-1),torch.full((3,),5))
    fsm.release_restore_aperture_path=torch.tensor([[0.,-.1,-.2,-.3,-.4]]).expand(3,-1).clone()
    fsm.release_handoff=torch.full((3,),2,dtype=torch.long)
    fsm.release_restore_path.index[:]=2
    fsm.q_open = torch.tensor([-1.,-.9,-.8])
    fsm._base_hold_command = lambda state,rows,buffers: None
    commands=[]
    fsm.arm_pose_target = lambda rows,p,q,buffers: commands.append(('arm',rows.clone(),p.clone(),q.clone()))
    fsm.gripper_target = lambda rows,q,buffers: commands.append(('jaw',rows.clone(),q.clone()))
    state={'ee_pos':torch.full((3,3),99.)}
    fsm.command_release_handle(state, object())
    assert [c[0] for c in commands]==['arm','jaw']
    assert commands[0][1].tolist()==[0,2]
    torch.testing.assert_close(commands[0][2],p[[0,2]])
    torch.testing.assert_close(commands[0][3],q[[0,2]])
    torch.testing.assert_close(commands[1][2],torch.tensor([-.2,-.2]))

    assert fsm.release_restore_path.index.tolist()==[2,2,2]
