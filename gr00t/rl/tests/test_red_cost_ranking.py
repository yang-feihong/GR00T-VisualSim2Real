"""Red exposure is a soft preference that cannot be hidden by other samples."""
import torch
from gr00t.rl.auto_open.gripper_soft_region import red_region_penalty,trajectory_red_cost,select_red_routes


def test_another_overlapping_region_always_increases_the_cost_and_has_gradient():
    gap=torch.tensor([[-.01,.01],[-.01,-.002]],dtype=torch.float64,requires_grad=True)
    cost=red_region_penalty(gap,torch.ones_like(gap),torch.ones_like(gap))
    assert cost[1]>cost[0]>0
    cost[1].backward()
    assert (gap.grad[1]<0).all()


def test_volume_not_cuboid_count_defines_exposure():
    gap=torch.tensor([[-.004,.01]],dtype=torch.float64)
    one=red_region_penalty(gap,torch.ones_like(gap),gap.new_tensor([[2.,2.]]))
    split=red_region_penalty(gap.new_tensor([[-.004,-.004,.01]]),gap.new_ones(1,3),gap.new_tensor([[1.,1.,2.]]))
    torch.testing.assert_close(one,split)


def test_inactive_atlas_slots_never_affect_the_cost():
    gap=torch.tensor([[-.004,-1.]])
    result=red_region_penalty(gap,torch.tensor([[1.,0.]]),torch.tensor([[1.,1000.]]))
    torch.testing.assert_close(result,red_region_penalty(gap[:,:1],torch.ones(1,1)))


def test_short_local_intrusion_cannot_be_hidden_in_route_average():
    cost=torch.zeros(1,65);cost[0,32]=.001
    assert trajectory_red_cost(cost).item()>.0005


def test_less_red_wins_over_shorter_duration_and_candidate_order():
    selected=select_red_routes(torch.tensor([0,0,0]),torch.tensor([.002,.001,.003]),torch.tensor([10,1000,1]),1)
    assert selected.tolist()==[1]


def test_all_routes_with_positive_red_cost_remain_selectable():
    selected=select_red_routes(torch.tensor([0,0]),torch.tensor([100.,200.]),torch.tensor([9,1]),1)
    assert selected.tolist()==[0]


def test_duration_breaks_only_equal_red_cost_ties_with_nonconsecutive_owners():
    selected=select_red_routes(torch.tensor([2,0,2,0]),torch.tensor([.1,.2,.1,.2]),torch.tensor([9,8,3,5]),4)
    assert selected.tolist()==[3,4,2,4]


def test_padding_cannot_hide_a_real_published_red_peak():
    cost=torch.tensor([[1.,3.,1000.,1000.]])
    torch.testing.assert_close(trajectory_red_cost(cost,torch.tensor([2])),torch.tensor([2.5]))


def test_release_keeps_legacy_peak_cost():
    from types import SimpleNamespace as NS
    from gr00t.rl.auto_open.gripper_soft_region import _PreparedSoftRegion
    gap=torch.tensor([[[-.01,-.002]]])
    def overlap(p,q,*args):
        return gap,torch.zeros(1,1,2,3),torch.zeros(1,1,2,3)
    region=_PreparedSoftRegion(NS(overlap=overlap),torch.zeros(1,1,2,3),torch.ones(1,1,2),
        torch.ones(1,1,2,3),[1.,0.,0.,0.],torch.tensor(16.),False)
    actual=region.penalty(torch.zeros(1,1,3),torch.tensor([[[1.,0.,0.,0.]]]))
    expected=(.001-gap).square().amax(-1)
    torch.testing.assert_close(actual,expected)
