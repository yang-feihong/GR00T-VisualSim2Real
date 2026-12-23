"""Traversal evidence rejects complete crossings, not ordinary release contact."""
import pytest
import torch
from gr00t.rl.auto_open.jaw_transit_acceptance import JawTransitGeometry


def box(device, center=(0, 0, 0), scale=1.):
    return torch.tensor([[x,y,z] for x in (-1.,1.) for y in (-1.,1.) for z in (-1.,1.)],
                        device=device,dtype=torch.float64)*scale+torch.tensor(center,device=device)


def count_paths(geometry, curves, device, *, scale=1., length=None, moving_q=None):
    local=torch.tensor(curves,device=device,dtype=torch.float64)*scale
    p=-local;q=torch.zeros((*p.shape[:2],4),device=device,dtype=torch.float64);q[...,0]=1
    moving=q if moving_q is None else moving_q
    length=torch.full((len(p),),p.shape[1],device=device,dtype=torch.long) if length is None else torch.tensor(length,device=device)
    return geometry.counts(torch.zeros((len(p),1,3),device=device,dtype=torch.float64),
        torch.ones((len(p),1),device=device,dtype=torch.bool),p,q,moving,length,(0.,0.,0.))


@pytest.mark.parametrize('device',['cpu','cuda:0'])
def test_batched_crossing_and_contact_episodes(device):
    if device.startswith('cuda') and not torch.cuda.is_available():pytest.skip('CUDA unavailable')
    geometry=JawTransitGeometry([box(device)],[box(device,(100,0,0))])
    curves=[
        [[-2,0,0],[-.5,0,0],[.5,0,0],[2,0,0]],  # Opposite sides.
        [[-2,0,0],[-.5,0,0],[-.2,0,0],[-2,0,0]],  # Same-side contact/release.
        [[0,0,0],[.5,0,0],[2,0,0],[3,0,0]],  # Initial inherited overlap.
        [[-2,1,0],[-.5,1,0],[.5,1,0],[2,1,0]],  # Surface tangent.
        [[-2,.8,0],[-.8,.8,0],[-.8,2,0],[-.8,3,0]],  # Adjacent-face escape.
        [[-2,2,0],[-.5,2,0],[.5,2,0],[2,2,0]],  # Slab crossing away from solid.
        [[-2,0,0],[-2,0,0],[-.5,0,0],[2,0,0]],  # Padding must not count.
    ]
    result=count_paths(geometry,curves,device,length=[4,4,4,4,4,4,2])
    assert result.tolist()==[[1,0],[0,0],[0,0],[0,0],[0,0],[0,0],[0,0]]


@pytest.mark.parametrize('scale',[1e-4,1.,1e3])
def test_no_physical_depth_threshold(scale):
    device='cpu';geometry=JawTransitGeometry([box(device,scale=scale)],[box(device,(10000,0,0),scale)])
    result=count_paths(geometry,[[[-2,0,0],[-.5,0,0],[.5,0,0],[2,0,0]]],device,scale=scale)
    assert result.tolist()==[[1,0]]


def test_convex_internal_boundaries_do_not_become_union_episodes():
    device='cpu'
    # The point begins inside the union. It traverses an entire overlapping
    # component, but that component's internal surfaces are not jaw entry/exit.
    geometry=JawTransitGeometry([box(device),box(device,(1.,0,0))],[box(device,(100,0,0))])
    result=count_paths(geometry,[[[-.5,0,0],[.5,0,0],[1.5,0,0],[3,0,0]]],device)
    assert result.tolist()==[[0,0]]


def test_moving_jaw_local_frame_and_initial_exit_then_new_entry():
    device='cpu';geometry=JawTransitGeometry([box(device,(100,0,0))],[box(device)])
    # Rotating jaw frame by 90deg maps this Y traversal onto its local X axis.
    mq=torch.tensor([2**-.5,0.,0.,2**-.5],dtype=torch.float64).expand(1,6,4).contiguous()
    result=count_paths(geometry,[[[0,0,0],[0,-2,0],[0,-.5,0],[0,.5,0],[0,2,0],[0,3,0]]],
                       device,moving_q=mq)
    assert result.tolist()==[[0,1]]


def test_partial_slab_span_without_chord_inside_is_not_evidence():
    device='cpu';geometry=JawTransitGeometry([box(device)],[box(device,(100,0,0))])
    # Same corner: the long exterior endpoints span Y but their connecting
    # chord stays outside. Intermediate grazing contact must not create a flag.
    result=count_paths(geometry,[[[-10,-2,0],[-.99,-.99,0],[-.99,.99,0],[-10,2,0]]],device)
    assert result.tolist()==[[0,0]]


def test_abutting_seam_and_boundary_only_motion_are_not_new_entry():
    device='cpu';geometry=JawTransitGeometry([box(device),box(device,(2.,0,0))],[box(device,(100,0,0))])
    curves=[
        [[0,0,0],[1,0,0],[2,0,0],[4,0,0]],  # Exact internal seam at X=1.
        [[0,1,0],[1,1,0],[2,1,0],[4,1,0]],  # Exterior surface sliding.
        [[-1,0,0],[0,0,0],[2,0,0],[4,0,0]],  # Boundary at initial sample.
        [[-2,0,0],[0,0,0],[2,0,0],[4,0,0]],  # External traversal remains rejected.
    ]
    assert count_paths(geometry,curves,device).tolist()==[[0,0],[0,0],[0,0],[1,0]]
