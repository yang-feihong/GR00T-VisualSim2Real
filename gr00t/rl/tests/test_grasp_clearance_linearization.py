import torch
from gr00t.rl.auto_open.grasp_clearance_planning import linearized_wall_after_fixed_step


def test_wall_update_accounts_for_height_motion_and_preserves_near_contact():
    q=torch.tensor([[1.,0.,0.,0.]])
    n=torch.tensor([[0.,0.,1.]])
    gap,gradient=linearized_wall_after_fixed_step(q,n,torch.tensor([-.001]),
        torch.tensor([.005]),torch.tensor([[1.,0.,1.]]),torch.tensor([[0.,0.,-.002]]))
    torch.testing.assert_close(gap,torch.tensor([.003]))
    torch.testing.assert_close(gradient,torch.tensor([[1.,0.,0.]]))
    assert float((gradient*(-n)).sum())>=0.


def test_clearance_increasing_and_sufficiently_distant_steps_are_retained():
    q=torch.tensor([[1.,0.,0.,0.],[1.,0.,0.,0.]])
    n=torch.tensor([[0.,0.,1.],[0.,0.,1.]])
    original=torch.tensor([[1.,0.,-1.],[1.,0.,1.]])
    gap,gradient=linearized_wall_after_fixed_step(q,n,torch.tensor([.001,.02]),
        torch.tensor([.005,.005]),original,torch.zeros((2,3)))
    torch.testing.assert_close(gradient,original)
    torch.testing.assert_close(gap,torch.tensor([.005,.005]))
