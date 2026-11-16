"""Contact-footprint freedom, centering preference and support construction."""
import torch
from gr00t.rl.pick import grip_region


def interval(monkeypatch, length, translation=0.):
    cloud=torch.tensor([[0.,-.04,0.],[0.,.04,0.]],dtype=torch.float64)
    monkeypatch.setattr(grip_region,'contact_vertices',lambda *args:(cloud,cloud))
    points=torch.tensor([[[0.,-length/2,0.],[0.,length/2,0.]]],dtype=torch.float64)
    obj=torch.zeros(1,13,dtype=torch.float64);obj[:,3]=1;obj[:,:3]+=translation
    p=obj[:,None,:3].clone();q=obj[:,None,3:7].clone()
    width=torch.tensor([[[0.,1.,0.]]],dtype=torch.float64)
    return grip_region.grip_width_interval(points,torch.ones(1,2,dtype=torch.bool),obj,p,q,width)


def test_small_object_center_can_use_the_jaw_edge(monkeypatch):
    lo,hi,weight=interval(monkeypatch,.02)
    torch.testing.assert_close(lo,torch.tensor([[-.04]],dtype=lo.dtype))
    torch.testing.assert_close(hi,torch.tensor([[.04]],dtype=hi.dtype))
    assert hi.item()>.02*.2*5
    assert weight.item()==1


def test_large_object_gets_stronger_centering_preference(monkeypatch):
    _,_,small_weight=interval(monkeypatch,.02)
    lo,hi,large_weight=interval(monkeypatch,.20)
    assert large_weight.item()>small_weight.item()
    assert lo.item()<0<hi.item()
    # The geometric center remains within the actual two-jaw footprint.
    assert -lo.item()<=.04+1e-9 and hi.item()<=.04+1e-9


def test_grip_window_is_independent_of_world_translation(monkeypatch):
    first=interval(monkeypatch,.02)
    shifted=interval(monkeypatch,.02,translation=1800.)
    for a,b in zip(first,shifted):torch.testing.assert_close(a,b)


def test_height_constraint_adjusts_the_interval_before_sampling():
    lo=torch.tensor([[-.04]]);hi=-lo
    p=torch.tensor([[[0.,0.,.80]]]);width=torch.tensor([[[0.,0.,1.]]])
    lo,hi=grip_region.intersect_height(lo,hi,p,width,torch.tensor([[.826]]),torch.tensor([[True]]))
    chosen=torch.maximum(torch.minimum(torch.zeros_like(lo),hi),lo)
    torch.testing.assert_close(p[...,2]+chosen,torch.tensor([[.826]]))
    assert chosen.item()>.02*.2


def test_a_horizontal_width_cannot_fake_vertical_clearance():
    lo=torch.tensor([[-.04]]);hi=-lo
    p=torch.tensor([[[0.,0.,.80]]]);width=torch.tensor([[[0.,1.,0.]]])
    lo,hi=grip_region.intersect_height(lo,hi,p,width,torch.tensor([[.826]]),torch.tensor([[True]]))
    assert (lo>hi).all()


def test_constructed_side_candidates_satisfy_the_full_hand_plane(monkeypatch):
    from gr00t.rl.pick import pregrasp_search as search, side_support
    from gr00t.rl.pick.insertion import nominal_insertion_direction
    roots=torch.zeros(1,13);roots[:,3]=1
    obj=roots.clone();obj[:,:3]=torch.tensor([[.7,0.,.835]])
    state=dict(root_states=roots,object_state=obj,ee_pos=obj[:,:3],ee_orn=roots[:,3:7],support_z=torch.tensor([.8]))
    q=torch.tensor([[2**-.5,2**-.5,0.,0.]])
    def start(s,cloud,mask,q,*args,**kwargs):return s['object_state'][:,:3]-.08*nominal_insertion_direction(q),{}
    monkeypatch.setattr(search,'insertion_start',start)
    monkeypatch.setattr(side_support,'lowest_gripper_offset',lambda q:q.new_full(q.shape[:-1],-.05))
    cloud=torch.cartesian_prod(torch.tensor([-.01,.01]),torch.tensor([-.01,.01]),torch.tensor([-.01,.01]))[None]
    profile=dict(top_allowed=torch.tensor([False]),direction_sensitive=torch.tensor([False]),top_long_axis_graspable_size=torch.tensor([True]),top_short_axis_graspable_size=torch.tensor([True]))
    p,_,allowed=search.pose_candidates(state,cloud,torch.ones(1,8,dtype=torch.bool),torch.zeros(1),q,profile,object(),None,.08)
    assert allowed.any()
    assert (p[...,2][allowed]-.05 >= .806-1e-6).all()


def test_nominal_failed_side_preview_does_not_discard_constructed_lines(monkeypatch):
    from types import SimpleNamespace
    from gr00t.rl.pick import pregrasp_search as search, straight_insertion as line, side_support
    from gr00t.rl.pick.insertion import nominal_insertion_direction
    roots=torch.zeros(1,13);roots[:,3]=1
    obj=roots.clone();obj[:,:3]=torch.tensor([[.7,0.,.8]])
    state=dict(root_states=roots,object_state=obj,ee_pos=obj[:,:3],ee_orn=roots[:,3:7],support_z=torch.zeros(1))
    def start(s,cloud,mask,q,*args,**kwargs):return s['object_state'][:,:3]-.08*nominal_insertion_direction(q),{'endpoint_preview_found':torch.zeros(len(q),dtype=torch.bool)}
    monkeypatch.setattr(search,'insertion_start',start)
    monkeypatch.setattr(side_support,'lowest_gripper_offset',lambda q:q.new_zeros(q.shape[:-1]))
    monkeypatch.setattr(line,'insertion_endpoint',lambda s,**kw:(s['ee_pos'],{'endpoint_found':torch.ones(len(s['ee_pos']),dtype=torch.bool)}))
    target=SimpleNamespace();target.select=lambda rows:target
    cloud=torch.cartesian_prod(torch.tensor([-.01,.01]),torch.tensor([-.01,.01]),torch.tensor([-.01,.01]))[None]
    profile=dict(top_allowed=torch.tensor([False]),direction_sensitive=torch.tensor([False]),top_long_axis_graspable_size=torch.tensor([True]),top_short_axis_graspable_size=torch.tensor([True]))
    _,_,allowed=search.pose_candidates(state,cloud,torch.ones(1,8,dtype=torch.bool),torch.zeros(1),roots[:,3:7],profile,object(),None,.08,target_geometry=target)
    assert allowed.any()
