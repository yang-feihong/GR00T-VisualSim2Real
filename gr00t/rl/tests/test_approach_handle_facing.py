"""Both heading preferences imply a stance in front of the handle, softly."""
import math
import torch
from gr00t.rl.auto_open.approach_handle_facing import handle_facing_cost
from gr00t.rl.auto_open.approach_goal_selection import goal_order


def test_equal_door_heading_prefers_handle_frontal_position():
    goals=torch.tensor([[[-1.,2.,0.],[-1.,1.,0.],[-1.,0.,0.],[-1.,-.5,0.]]],dtype=torch.float64)
    handle=torch.zeros(1,3,dtype=torch.float64);mask=torch.ones(1,4,dtype=torch.bool)
    order=goal_order(goals,mask,handle_position=handle,facing_yaw=torch.zeros(1))
    assert order[0,1]==2
    assert mask.gather(1,order).all()


def test_handle_heading_complements_door_heading_and_is_mirror_equivariant():
    # The oblique position can face the handle or face the door; the frontal
    # stance satisfies both. Mirror all XY+yaw: the result must mirror too.
    goal=torch.tensor([[[-1.,1.,0.],[-1.,1.,-math.pi/4],[-1.,0.,0.],[-1.,-1.,math.pi/4]]],dtype=torch.float64)
    handle=torch.zeros(1,3,dtype=torch.float64);mask=torch.ones(1,4,dtype=torch.bool)
    a=goal_order(goal,mask,handle_position=handle,facing_yaw=torch.zeros(1))
    reflected=goal.clone();reflected[...,1:]*=-1
    b=goal_order(reflected,mask,handle_position=handle,facing_yaw=torch.zeros(1))
    assert torch.equal(a,b) and a[0,1]==2
    c=handle_facing_cost(goal,handle[:,None]);torch.testing.assert_close(c,handle_facing_cost(reflected,handle[:,None]))


def test_handle_preference_wrap_translation_degeneracy_and_unavailable():
    p=torch.tensor([[-1.,0.,0.],[-1.,0.,2*math.pi],[0.,0.,1.]],dtype=torch.float64);target=torch.zeros_like(p)
    cost=handle_facing_cost(p,target);torch.testing.assert_close(cost,torch.zeros_like(cost))
    delta=torch.tensor([1200.,-900.,0.],dtype=torch.float64)
    torch.testing.assert_close(cost,handle_facing_cost(p+delta,target+delta))
    goals=torch.tensor([[[-1.,1.,0.],[-1.,.5,0.],[-1.,0.,0.],[-1.,-.4,0.]]])
    mask=torch.tensor([[True,True,False,True]])
    order=goal_order(goals,mask,handle_position=torch.zeros(1,3),facing_yaw=torch.zeros(1))
    assert 2 not in order[0,:3] and mask.gather(1,order)[0,:3].all()
