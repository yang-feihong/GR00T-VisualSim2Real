"""Behavioral contracts for the bounded approach goal allocation."""
import math
import pytest
import torch
from gr00t.rl.auto_open.approach_goal_selection import goal_order


@pytest.mark.parametrize('device',['cpu','cuda'])
def test_front_facing_goal_enters_solve_and_unavailable_goal_cannot_enter(device):
    if device=='cuda' and not torch.cuda.is_available():pytest.skip('CUDA unavailable')
    goals=torch.tensor([[[0.,0.,.5],[.1,0.,.5],[.2,0.,0.],[.3,0.,.1],[0.,1.,-.5]]],device=device)
    mask=torch.tensor([[True,True,False,True,True]],device=device)
    original=goals.clone();allowed=mask.clone()
    order=goal_order(goals,mask,facing_yaw=torch.zeros(1,device=device),clearance_cost=torch.zeros(1,5,device=device))
    assert order[0,0]==0 and order[0,1]==3
    assert mask.gather(1,order)[0,:3].all()
    torch.testing.assert_close(goals,original);assert torch.equal(mask,allowed)
    assert sorted(order[0].tolist())==list(range(5))


def test_facing_and_clearance_trade_off_without_hard_angle_cutoff():
    goals=torch.tensor([[[0.,0.,.6],[.1,0.,0.],[.2,0.,math.radians(10)],[0.,1.,.5]]])
    mask=torch.ones(1,4,dtype=torch.bool)
    # A 10-degree target with 10cm clearance beats a frontal 5cm target.
    order=goal_order(goals,mask,facing_yaw=torch.zeros(1),clearance_cost=torch.tensor([[0.,1.,0.,0.]]))
    assert order[0,1]==2
    # At equal clearance, the frontal target wins without changing feasibility.
    order=goal_order(goals,mask,facing_yaw=torch.zeros(1),clearance_cost=torch.zeros(1,4))
    assert order[0,1]==1
    goals[:,:,2]=1.2
    order=goal_order(goals,mask,facing_yaw=torch.zeros(1))
    assert mask.gather(1,order)[0,:3].all()


def test_mixed_batch_padding_ties_and_heading_wrap():
    goals=torch.zeros(4,5,3,dtype=torch.float64)
    goals[0,:,0]=torch.tensor([0.,.01,-1.,1.,.4]);goals[0,:,2]=torch.tensor([.5,.5,.5,0.,.2])
    mask=torch.tensor([[True]*5,[True,False,False,False,False],[False]*5,[True,True,False,False,False]])
    heading=torch.zeros(4,dtype=torch.float64)
    result=goal_order(goals,mask,facing_yaw=heading)
    assert result[0,1]==3
    assert mask.gather(1,result).sum(1).tolist()==[5,1,0,2]
    for row in result:assert sorted(row.tolist())==list(range(5))
    for i in range(4):
        single=goal_order(goals[i:i+1],mask[i:i+1],facing_yaw=heading[i:i+1])
        assert torch.equal(single,result[i:i+1])
    shifted=goals.clone();shifted[:,:,2]+=2*math.pi
    assert torch.equal(result,goal_order(shifted,mask,facing_yaw=heading))


def test_task_anchor_uses_shorter_of_first_two_original_routes():
    goals=torch.tensor([[[1.,0.,.5],[.5,0.,.7],[.3,.5,0.],[-1.,0.,-.5]]])
    available=torch.ones(1,4,dtype=torch.bool)
    order=goal_order(goals,available,start=torch.zeros(1,3),facing_yaw=torch.zeros(1))
    assert order[0,0]==1 and order[0,1]==2
    assert sorted(order[0].tolist())==list(range(4))
    # Turning time can outweigh the shorter translation, with wrapped angles.
    goals[0,1,2]=2.
    order=goal_order(goals,available,start=torch.zeros(1,3),facing_yaw=torch.zeros(1))
    assert order[0,0]==0
