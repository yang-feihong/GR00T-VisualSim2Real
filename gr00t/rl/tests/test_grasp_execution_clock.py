"""A retimed admitted grasp publishes by tick, independent of tracking error."""
from types import SimpleNamespace
import pytest
import torch


@pytest.mark.parametrize('errors', [(0.,0.,0.),(.02265,0.,0.),(.2,1.,.6)])
def test_execution_clock_does_not_wait_for_measured_pose_or_aperture(errors):
    from gr00t.rl.auto_open.joint_grasp_execution import command
    from gr00t.rl.robot_control.motion_targets import PaddedPathBank
    position_error,angle_error,aperture_error=errors
    bank=PaddedPathBank(1,4,'cpu');rows=torch.tensor([0])
    p=torch.tensor([[[0.,0.,0.],[.001,0.,0.],[.002,0.,0.],[.003,0.,0.]]])
    q=torch.tensor([1.,0.,0.,0.]).expand(1,4,4).clone()
    bank.install_tensor(rows,p,q,torch.tensor([4]))
    aperture=torch.tensor([[-.5,-.49,-.48,-.47]])
    feedback=SimpleNamespace(apply=lambda rows,state,p,q,present,points,model:p)
    measured_q=torch.tensor([[torch.cos(torch.tensor(angle_error/2)),0.,0.,torch.sin(torch.tensor(angle_error/2))]])
    state=dict(ee_pos=torch.tensor([[0.,0.,position_error]]),ee_orn=measured_q,
               gripper_position=torch.tensor([[aperture_error]]),dt=.02)
    sent=[]
    fsm=SimpleNamespace(Stage=SimpleNamespace(GRASP_HANDLE=5),mask=lambda stage:torch.ones(1,dtype=torch.bool),
        _base_hold_command=lambda *args:None,grasp_path=bank,grasp_aperture_path=aperture,
        grasp_feedback=feedback,q_closed=torch.zeros(1),
        q_open=torch.full((1,),-1.),joint_grasp_model=None,
        _handle_contacts=lambda *args:(torch.zeros(1,2,dtype=torch.bool),torch.zeros(1,2),torch.zeros(1,2,3)),
        arm_pose_target=lambda rows,pp,qq,b:sent.append(pp.clone()),gripper_target=lambda *args:None)
    for expected in range(4):
        command(fsm,state,None)
        torch.testing.assert_close(sent[-1],p[:,expected])
        assert bank.index.item()==min(expected+1,3)
    # Once published through the end, continue holding the last command.
    command(fsm,state,None)
    torch.testing.assert_close(sent[-1],p[:,-1])
    assert bank.index.item()==3
