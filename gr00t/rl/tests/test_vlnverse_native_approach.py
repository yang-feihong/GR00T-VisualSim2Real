"""Folded-approach checks must include nonadjacent arm links and the trunk."""
from types import SimpleNamespace
import torch
from gr00t.rl.vlnverse_doors.native_approach import arm_body_clear


def geometry(centers):
    centers=torch.tensor([centers],dtype=torch.float32)
    axes=torch.eye(3).expand(1,3,3,3)
    return SimpleNamespace(names=['base_link','link00','link01','link02','link03'],
        joints=[(0,-1,0,None,None),(1,0,0,None,None),(2,1,0,None,None),(3,2,0,None,None)],
        body_indices=torch.tensor([0,2,4]),half=torch.full((3,3),.1),
        local_boxes=lambda q:(centers,axes))


def test_fixed_mount_and_adjacent_link_contact_are_exempt():
    assert arm_body_clear(geometry([[0,0,0],[0,0,0],[2,0,0]]),torch.zeros(1,3)).item()


def test_nonadjacent_forearm_cannot_overlap_trunk():
    assert not arm_body_clear(geometry([[0,0,0],[1,0,0],[0,0,0]]),torch.zeros(1,3)).item()


def test_nonadjacent_arm_links_are_checked_against_each_other():
    assert not arm_body_clear(geometry([[0,0,0],[2,0,0],[2,0,0]]),torch.zeros(1,3)).item()


def test_contact_diagnostics_identify_the_rejecting_pair_without_changing_result():
    model=geometry([[0,0,0],[2,0,0],[2,0,0]])
    joints=torch.zeros(1,3)
    clear,hits,pairs=arm_body_clear(model,joints,return_contacts=True)
    assert torch.equal(clear,arm_body_clear(model,joints))
    assert pairs[:,hits[0]].T.tolist()==[[1,2]]
