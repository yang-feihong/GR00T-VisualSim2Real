"""Forward endpoint priority and travel tie breaking."""
import torch
from gr00t.rl.auto_open.joint_grasp import rank_grasp_endpoints


def test_farther_insertion_outranks_shorter_travel():
    position=torch.tensor([[.09,.07]],dtype=torch.float64)
    travel=torch.tensor([[.10,.12]],dtype=torch.float64)
    order=rank_grasp_endpoints(position,travel,torch.tensor([[True,True]]))
    assert order.tolist()==[[1,0]]


def test_travel_breaks_equal_insertion_ties_and_invalid_contacts_rank_last():
    position=torch.tensor([[.07,.07,.01,.09]])
    travel=torch.tensor([[.15,.10,.01,.01]])
    order=rank_grasp_endpoints(position,travel,torch.tensor([[True,True,False,True]]))
    assert order.tolist()==[[1,0,3,2]]
