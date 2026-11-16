"""Actual contact pairs do not depend on an approximate cylinder center."""
import torch
from gr00t.rl.auto_open.joint_grasp import contact_pair_geometry


def test_axial_offset_contacts_still_form_opposed_clamping_pair():
    points=torch.tensor([[[-.015,0.,-.013],[.015,0.,.013]]])
    fixed=torch.tensor([[0.,0.,1.]])
    moving=-fixed
    opposed,clamping=contact_pair_geometry(points,fixed,moving)
    assert opposed.item() and clamping.item()
    shifted=points+torch.tensor([[[.08,.04,.03]]])
    assert contact_pair_geometry(shifted,fixed,moving)[0].item()


def test_backside_nonopposing_and_missing_contacts_are_rejected():
    points=torch.tensor([[[0.,0.,.005],[0.,0.,-.005]],
                         [[0.,0.,-.005],[0.,0.,.005]],
                         [[float('nan'),0.,-.005],[0.,0.,.005]]])
    fixed=torch.tensor([[0.,0.,1.]]).expand(3,3)
    moving=torch.tensor([[0.,0.,-1.],[0.,0.,1.],[0.,0.,-1.]])
    opposed,clamping=contact_pair_geometry(points,fixed,moving)
    assert (opposed & clamping).tolist()==[False,False,False]


def test_cad_pair_from_seed90_is_valid_without_cylinder_radius():
    points=torch.tensor([[[.08901299,-.03109605,-.00856680],[.08196439,.01962411,.01505781]]],dtype=torch.float64)
    fixed=torch.tensor([[0.,0.,1.]],dtype=torch.float64)
    moving=torch.tensor([[.28814504,0.,-.95758677]],dtype=torch.float64)
    opposed,clamping=contact_pair_geometry(points,fixed,moving)
    assert opposed.item() and clamping.item()
