"""Red/target exemptions depend on actual endpoints, never a stage name."""
from types import SimpleNamespace as NS
import pytest
import torch


@pytest.mark.parametrize('start,end,expected',[
    (False,False,[True]*13),
    (True,False,[False]*4+[True]*9),
    (False,True,[True]*9+[False]*4),
    (True,True,[False]*4+[True]*5+[False]*4),
])
def test_endpoint_windows_are_conditional_and_exact(start,end,expected):
    from gr00t.rl.auto_open.red_handle_acceptance import protected_samples
    actual=protected_samples(torch.tensor([13]),15,.25,torch.tensor([start]),torch.tensor([end]))
    assert actual.tolist()==[expected+[False,False]]
    # Samples exactly one second from either end remain strict.
    assert actual[0,4] and actual[0,8]


def test_overlapping_windows_and_ragged_padding():
    from gr00t.rl.auto_open.red_handle_acceptance import protected_samples
    mask=protected_samples(torch.tensor([7,13]),15,.25,torch.tensor([True,False]),torch.tensor([True,False]))
    assert not mask[0].any()
    assert mask[1,:13].all() and not mask[1,13:].any()


@pytest.mark.skipif(not torch.cuda.is_available(),reason='CUDA red cuboid queries')
def test_actual_target_triangle_counts_conditional_exemptions_and_ignores_other_objects(monkeypatch):
    from gr00t.rl.auto_open import ee_red_box_cover
    from gr00t.rl.auto_open.red_handle_acceptance import target_region,region_rejection_counts
    from gr00t.rl.robot_control.triangle_collision import TriangleCollision
    device='cuda:0'
    # A large thin triangle crosses the red box without any vertex inside it.
    triangle=torch.tensor([[-.1,-.1,0.],[.1,-.1,0.],[0.,.1,0.]],device=device)
    target=TriangleCollision(triangle,device)
    poses=torch.zeros(4,7,device=device,dtype=torch.float64);poses[:,3]=1
    lever=NS(_ee_soft_target_geometries=[target],root_target_indices=torch.zeros(4,device=device,dtype=torch.long),pose=poses)
    # These deliberately unqueryable external objects must never enter the rule.
    scene=NS(room=object(),mesh_groups=[(1,object()),(2,object()),(9,object())],box_groups=[(1,object())])
    cover=ee_red_box_cover.BoxCover(torch.zeros(1,1,3,device=device),
        torch.full((1,1,3),.01,device=device),torch.ones(1,1,device=device),[1.,0.,0.,0.],-1.,2.,{})
    monkeypatch.setattr(ee_red_box_cover,'build_box_cover',lambda model:cover)
    rows=torch.tensor([3,0,2,1],device=device)
    region=target_region(None,scene,lever,rows)
    assert region.scene.room is None and not region.scene.box_groups
    assert [i for i,_ in region.scene.mesh_groups]==[-2]
    assert scene.room is not None and len(scene.mesh_groups)==3
    p=torch.zeros(4,15,3,device=device,dtype=torch.float64);p[:,:,2]=.05
    q=p.new_tensor([1.,0.,0.,0.]).expand(4,15,-1)
    a=p.new_zeros(4,15);length=torch.full((4,),13,device=device,dtype=torch.long)
    p[:,[2,4,8,10],2]=0.
    p[[1,3],0,2]=0.;p[[2,3],12,2]=0.
    p[:,13:]=float('nan')
    counts=region_rejection_counts(region,p,q,a,length,.25)
    # Clear samples at 1 and 11 disconnect all interior contacts from the
    # colliding boundaries, even inside their one-second windows.
    assert counts.tolist()==[4,4,4,4]
    # Sparse owners retain their scene identities and exemption states.
    selected=torch.tensor([3,0],device=device)
    assert region_rejection_counts(region.select(selected),p[selected],q[selected],a[selected],length[selected],.25).tolist()==[4,4]


@pytest.mark.parametrize('device',['cpu','cuda:0'])
def test_continuous_prefix_suffix_and_recontacts(device):
    if device.startswith('cuda') and not torch.cuda.is_available():
        pytest.skip('CUDA unavailable')
    from gr00t.rl.auto_open.red_handle_acceptance import protected_samples
    contacts=torch.tensor([[1,1,0,1,0,0,1,0,1,1,1,0]],device=device,dtype=torch.bool)
    lengths=torch.tensor([11],device=device)
    mask=protected_samples(lengths,12,.2,contacts[:,0],contacts[:,10],conflicts=contacts)
    assert (contacts&mask).nonzero()[:,1].tolist()==[3,6]
    # Both contacts on the opposite side of the first separation are rejected;
    # terminal continuity runs backward from the actual ragged endpoint.
    contacts[0,2]=True
    mask=protected_samples(lengths,12,.2,contacts[:,0],contacts[:,10],conflicts=contacts)
    assert (contacts&mask).nonzero()[:,1].tolist()==[6]
