"""One live rate contract across task commands, timing and acceptance."""
from types import SimpleNamespace as NS
import pytest
import torch


@pytest.mark.parametrize('device',['cpu','cuda'])
@pytest.mark.parametrize('speed',[.8,.6])
def test_gripper_limit_is_shared_by_every_motion_boundary(monkeypatch,device,speed):
    if device=='cuda' and not torch.cuda.is_available():pytest.skip('CUDA unavailable')
    from gr00t.rl.robot_control import motion_limits
    from gr00t.rl.robot_control.execution import TensorCommandBuffers
    from gr00t.rl.auto_open.grasp_routes import retime_grasp_knots
    from gr00t.rl.auto_open.joint_route_guidance import smooth_execution_seconds
    from gr00t.rl.auto_open.grasp_connection_search import published_rates_valid
    monkeypatch.setattr(motion_limits,'GRIPPER_COMMAND_MAX_SPEED_RAD_S',speed)
    p=torch.zeros(2,2,3,dtype=torch.float64,device=device)
    q=p.new_tensor([1.,0.,0.,0.]).expand(2,2,4).clone()
    a=p.new_tensor([[0.,-.8],[-.8,0.]])
    torch.testing.assert_close(smooth_execution_seconds(p,q,a,.02),p.new_full((2,),.8/speed))
    pp,qq,aa,length=retime_grasp_knots(p,q,a[:,0],p.new_full((2,),-1.),a[:,-1],dt=.02,capacity=128,aperture_knots=a,continuous_clock=True)
    assert (((length-1)*.02-.8/speed).abs()<=.021).all()
    assert published_rates_valid(pp,qq,aa,length,dt=.02).all()
    at_limit=p.new_tensor([[0.,-speed*.02],[speed*.02,0.]])
    too_fast=at_limit*1.05
    assert published_rates_valid(p,q,at_limit,torch.full((2,),2,device=device),dt=.02).all()
    assert not published_rates_valid(p,q,too_fast,torch.full((2,),2,device=device),dt=.02).any()
    env=NS(dt=.02,teleop_arm_joint_control_mask=torch.zeros(2,dtype=torch.bool,device=device),
        teleop_raw_commands=p.new_zeros(2,3),teleop_raw_ee_goal_cart=p.new_zeros(2,3),
        teleop_raw_ee_goal_orn_delta_rpy=p.new_zeros(2,3),gripper_pos_targets=p.new_zeros(2,1),
        teleop_world_ee_goal_orn_quat=q[:,0].clone(),teleop_world_ee_goal_orn_quat_enabled=torch.zeros(2,dtype=torch.bool,device=device),
        teleop_arm_joint_pos_targets=p.new_zeros(2,6))
    buffers=TensorCommandBuffers.from_env(env)
    buffers.gripper[:,0]=p.new_tensor([-1.,1.]);buffers.flush(env)
    torch.testing.assert_close(env.gripper_pos_targets[:,0],p.new_tensor([-speed*.02,speed*.02]))
