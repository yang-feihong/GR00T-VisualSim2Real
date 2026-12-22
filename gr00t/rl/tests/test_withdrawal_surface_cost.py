"""Both jaw components owe the same strong intrusion and 2cm clearance loss."""
import torch
from gr00t.rl.auto_open.gripper_soft_objective import distance_penalty


def test_opening_the_moving_jaw_cannot_make_a_fixed_jaw_contact_free():
    gaps=torch.tensor([0.,.020],requires_grad=True)
    cost=distance_penalty(gaps)
    assert cost[0]>0 and cost[1]==0
    cost.sum().backward()
    assert gaps.grad[0]<0 and gaps.grad[1]==0


def test_more_initial_overlap_costs_more_and_still_has_escape_gradient():
    gaps=torch.tensor([[-.001,-.002],[-.004,-.006]],requires_grad=True)
    cost=distance_penalty(gaps.amin(-1))
    assert cost[1]>cost[0]>0
    cost.sum().backward()
    assert (gaps.grad[:,1]<0).all() and (gaps.grad[:,0]==0).all()


def test_clearance_on_either_side_must_not_be_sacrificed_for_the_other():
    gaps=torch.tensor([[.0,.012],[.012,.0],[.020,.020],[.03,.03]],requires_grad=True)
    cost=distance_penalty(gaps.amin(-1))
    torch.testing.assert_close(cost[0],cost[1])
    assert (cost[:2]>0).all() and (cost[2:]==0).all()
