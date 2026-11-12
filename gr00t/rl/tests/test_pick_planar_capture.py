"""Planar capture is opt-in for grasp preparation, with two feasible face pairs."""
import pytest
import torch
from gr00t.rl.pick.grasp_rules import placement_profile,grasp_orientation
from gr00t.rl.robot_control.motion_math import _euler_xyz_quat
from gr00t.rl.robot_control.planning_geometry import _quat_rotate
from gr00t.rl.tests.test_pick_grasp_rules import boxes
DEVICES=['cpu']+(['cuda'] if torch.cuda.is_available() else [])

@pytest.mark.parametrize('device',DEVICES)
def test_square_face_capture_and_default_placement_scope(device):
    p=boxes([[.06,.06,.06]]*12,device);m=torch.ones(p.shape[:2],device=device,dtype=torch.bool);yaw=torch.linspace(-2.,2.,12,device=device);obj=_euler_xyz_quat(torch.stack((yaw*0,yaw*0,yaw),-1));position=p.new_zeros(12,3);ground=p.new_zeros(12)
    default=placement_profile(p,m,position,obj,ground)
    capture=placement_profile(p,m,position,obj,ground,prefer_planar_capture=True)
    assert not default['direction_sensitive'].any()
    assert capture['direction_sensitive_two_axis'].all()
    root=p.new_zeros(12,13);root[:,3]=1
    state={'root_states':root,'ee_orn':_euler_xyz_quat(torch.stack((yaw*0-.8,yaw*0+.7,yaw+.6),-1))}
    q,_=grasp_orientation(state,capture,torch.ones(12,device=device,dtype=torch.bool))
    closing=_quat_rotate(q,p.new_tensor([0,0,1]))
    face1=torch.stack((yaw.cos(),yaw.sin(),yaw*0),-1);face2=torch.stack((-yaw.sin(),yaw.cos(),yaw*0),-1)
    aligned=torch.maximum((closing*face1).sum(-1).abs(),(closing*face2).sum(-1).abs())
    assert aligned.min()>.9999

@pytest.mark.parametrize('device',DEVICES)
@pytest.mark.parametrize('shape',['circle','ellipse','hexagon','triangle'])
def test_rounded_or_nonrectangular_footprints_do_not_get_two_axes(device,shape):
    count={'circle':128,'ellipse':128,'hexagon':6,'triangle':3}[shape];a=torch.arange(count,device=device)*2*torch.pi/count;p=torch.stack((.03*a.cos(),.03*a.sin(),a*0),-1)[None]
    if shape=='ellipse':p[:,:,0]*=1.5
    q=p.new_tensor([[1,0,0,0]]);profile=placement_profile(p,torch.ones(p.shape[:2],device=device,dtype=torch.bool),p.new_zeros(1,3),q,p.new_zeros(1),prefer_planar_capture=True)
    assert not profile['direction_sensitive_two_axis'].any()

@pytest.mark.parametrize('device',DEVICES)
def test_two_axis_capture_keeps_gripper_width_feasibility(device):
    p=boxes([[.09,.06,.03]],device);q=p.new_tensor([[1,0,0,0]]);profile=placement_profile(p,torch.ones(p.shape[:2],device=device,dtype=torch.bool),p.new_zeros(1,3),q,p.new_zeros(1),prefer_planar_capture=True)
    root=p.new_zeros(1,13);root[:,3]=1
    result,_=grasp_orientation({'root_states':root,'ee_orn':_euler_xyz_quat(p.new_tensor([[-1.,.8,.1]]))},profile,torch.ones(1,device=device,dtype=torch.bool))
    closing=_quat_rotate(result,p.new_tensor([0,0,1]));assert closing[0,1].abs()>.9999
