import torch
from gr00t.rl.auto_open.gripper_soft_objective import distance_penalty,trajectory_soft_cost


def test_contact_scores_ignore_depth_but_keep_separation_gradient():
    gap=torch.tensor([[-.2,-.002,0.,.01,.02,.03]],requires_grad=True)
    cost=distance_penalty(gap)
    assert cost[0,0]==cost[0,1] and cost[0,1]==cost[0,2]
    assert cost[0,2]>1000*cost[0,3]
    assert cost[0,4]==0 and cost[0,5]==0
    cost.sum().backward()
    assert (gap.grad[0,:4]<0).all()
    assert (gap.grad[0,4:]==0).all()


def test_shorter_contact_exposure_wins_even_with_deeper_overlap():
    gap=torch.tensor([[-.2,.03,.03,.03],[-.001,-.001,.03,.03]])
    cost=trajectory_soft_cost(distance_penalty(gap),torch.tensor([4,4]),.02)
    assert cost[0]<cost[1]


def test_panel_contact_does_not_hide_ending_handle_contact():
    from gr00t.rl.auto_open.ee_route_initialization import object_penalty
    # Identical panel contact, while the second curve releases the handle.
    gap=torch.tensor([[[-.01,-.01],[-.01,-.01]],
                      [[-.01,-.01],[-.01,.03]]])
    cost=trajectory_soft_cost(object_penalty(gap,torch.zeros(2,2)),torch.tensor([2,2]))
    assert cost[1]<cost[0]
