"""Red exposure is a soft preference that cannot be hidden by other samples."""
import torch
from gr00t.rl.auto_open.gripper_soft_region import region_distance,select_red_routes
from gr00t.rl.auto_open.gripper_soft_objective import distance_penalty


def test_union_is_not_sum_of_subregion_costs():
    gap=torch.tensor([[-.01,.01],[-.01,-.002]],dtype=torch.float64,requires_grad=True)
    cost=distance_penalty(region_distance(gap,torch.ones_like(gap)))
    torch.testing.assert_close(cost[0],cost[1])
    cost[1].backward()
    assert gap.grad[1,0]<0 and gap.grad[1,1]==0


def test_duplicate_cover_is_not_charged_twice():
    gap=torch.tensor([[-.004,.01]],dtype=torch.float64)
    one=distance_penalty(region_distance(gap,torch.ones_like(gap)))
    split=distance_penalty(region_distance(gap.new_tensor([[-.004,-.004,.01]]),gap.new_ones(1,3)))
    torch.testing.assert_close(one,split)


def test_inactive_atlas_slots_never_affect_the_distance():
    gap=torch.tensor([[-.004,-1.]])
    result=region_distance(gap,torch.tensor([[1.,0.]]))
    torch.testing.assert_close(result,gap[:,0])


def test_less_red_wins_over_shorter_duration_and_candidate_order():
    selected=select_red_routes(torch.tensor([0,0,0]),torch.tensor([.002,.001,.003]),torch.tensor([10,1000,1]),1)
    assert selected.tolist()==[1]


def test_all_routes_with_positive_red_cost_remain_selectable():
    selected=select_red_routes(torch.tensor([0,0]),torch.tensor([100.,200.]),torch.tensor([9,1]),1)
    assert selected.tolist()==[0]


def test_duration_breaks_only_equal_red_cost_ties_with_nonconsecutive_owners():
    selected=select_red_routes(torch.tensor([2,0,2,0]),torch.tensor([.1,.2,.1,.2]),torch.tensor([9,8,3,5]),4)
    assert selected.tolist()==[3,4,2,4]
