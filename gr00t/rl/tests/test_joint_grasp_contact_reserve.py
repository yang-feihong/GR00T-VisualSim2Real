"""Forward endpoint priority and diagnostic contact-depth reserves."""
from types import SimpleNamespace
import math
import torch
from gr00t.rl.auto_open.joint_grasp import contact_depth_margin,rank_grasp_endpoints
from gr00t.rl.robot_control.motion_math import _axis_angle_quat


def model():
    vertices=torch.tensor([[[x,y,z] for x,y,z in ((.045,0.,-.02),(.100,.02,-.02),(.100,0.,.02))]],dtype=torch.float64)
    return SimpleNamespace(fixed_triangles=vertices,moving_triangles=vertices,pivot=torch.zeros(3,dtype=torch.float64),
        moving_pose=lambda a:_axis_angle_quat(torch.tensor([0.,1.,0.],dtype=a.dtype).expand(*a.shape,3),a))


def test_farther_insertion_outranks_shorter_travel():
    position=torch.tensor([[.09,.07]],dtype=torch.float64)
    travel=torch.tensor([[.10,.12]],dtype=torch.float64)
    order=rank_grasp_endpoints(position,travel,torch.tensor([[True,True]]))
    assert order.tolist()==[[1,0]]


def test_depth_reserve_uses_both_real_points_not_handle_center():
    points=torch.tensor([[[.073,0.,-.01],[.099,0.,.01]],[[.073,0.,-.01],[.102,0.,.01]]],dtype=torch.float64)
    margin=contact_depth_margin(model(),points,torch.zeros(2,dtype=torch.float64))
    assert torch.allclose(margin,torch.tensor([.001,-.002],dtype=torch.float64))


def test_moving_jaw_depth_limits_follow_its_aperture():
    points=torch.tensor([[[.073,0.,-.01],[0.,0.,.01]]],dtype=torch.float64)
    margin=contact_depth_margin(model(),points,torch.tensor([math.pi/2],dtype=torch.float64))
    assert torch.allclose(margin,torch.tensor([.020],dtype=torch.float64))


def test_travel_breaks_equal_insertion_ties_and_invalid_contacts_rank_last():
    position=torch.tensor([[.07,.07,.01,.09]])
    travel=torch.tensor([[.15,.10,.01,.01]])
    order=rank_grasp_endpoints(position,travel,torch.tensor([[True,True,False,True]]))
    assert order.tolist()==[[1,0,3,2]]
