"""Direction equivalence is part of the command/collision contract."""
import torch
from gr00t.rl.auto_open.contact_route_direction import reverse_active,ArrivalGuide
from gr00t.rl.auto_open.release_constraints import release_departure_sample
from gr00t.rl.auto_open.red_handle_acceptance import protected_samples
from gr00t.rl.auto_open.gripper_soft_objective import trajectory_soft_cost


def test_mixed_lengths_reversal_preserves_commands_padding_and_witness():
    length=torch.tensor([5,3,1]);x=torch.arange(3*7*6,dtype=torch.float64).reshape(3,7,6)
    reversed_x=reverse_active(x,length)
    assert torch.equal(reversed_x[:,0],x[torch.arange(3),length-1])
    for row,size in enumerate(length.tolist()):
        assert torch.equal(reversed_x[row,:size],x[row,:size].flip(0))
        assert torch.equal(reversed_x[row,size:],x[row,:1].expand(7-size,-1))
        assert torch.equal(reverse_active(reversed_x,length)[row,:size],x[row,:size])


def test_contact_exposure_and_continuous_endpoint_exemptions_are_time_symmetric():
    length=torch.tensor([120,104,98]);tick=torch.arange(128)[None]
    conflict=((tick<20)|(tick>=length[:,None]-35))&(tick<length[:,None])
    # A disconnected middle contact is never exempt, in either direction.
    conflict[:,55:58]=True
    reverse=reverse_active(conflict,length)
    batch=torch.arange(3)
    original=protected_samples(length,128,.02,conflict[:,0],conflict[batch,length-1],conflicts=conflict)
    mirrored=protected_samples(length,128,.02,reverse[:,0],reverse[batch,length-1],conflicts=reverse)
    assert torch.equal(reverse_active(original,length)&(tick<length[:,None]),mirrored)
    penalty=100*conflict.double()+torch.linspace(0,.0004,128)[None]
    assert torch.allclose(trajectory_soft_cost(penalty,length),trajectory_soft_cost(reverse_active(penalty,length),length),rtol=0,atol=1e-12)
    assert original[:,55:58].all()


def test_capture_holds_actual_endpoint_xy_and_attitude_after_mirrored_handoff():
    length=torch.tensor([9,6]);p=torch.zeros(2,12,3,dtype=torch.float64)
    q=torch.tensor([1.0000001,0.,0.,0.],dtype=torch.float64).expand(2,12,4).clone()
    # Two different outward phase boundaries in one batch.
    p[0,4:9,0]=torch.arange(1,6,dtype=torch.float64)*.01
    p[1,2:6,1]=torch.arange(1,5,dtype=torch.float64)*.01
    p[...,2]=torch.arange(12,dtype=torch.float64)*.002
    handoff=release_departure_sample(p,q,length)
    inward=reverse_active(p,length);iq=reverse_active(q,length)
    capture=length-1-handoff
    assert torch.equal(handoff,torch.tensor([3,1]))
    for row,size in enumerate(length.tolist()):
        assert torch.equal(inward[row,capture[row]:size,:2],p[row,:1,:2].expand(size-capture[row],-1))
        assert torch.equal(iq[row,capture[row]:size],q[row,:1].expand(size-capture[row],-1))
    # No normalization of slightly non-unit source command quaternions.
    assert torch.equal(iq[:,-1],q[:,0])


def test_arrival_adapter_presents_inverse_witness_in_real_command_order():
    class Departure:
        rows=torch.arange(2)
        release_phase_samples=torch.tensor([2,1])
        inverse_witness=torch.arange(2*8*6,dtype=torch.float64).reshape(2,8,6)
    length=torch.tensor([8,5]);g=ArrivalGuide(Departure(),length)
    assert torch.equal(g.capture_phase_samples,torch.tensor([5,3]))
    assert torch.equal(g.inverse_witness[:,0],Departure.inverse_witness[torch.arange(2),length-1])


def test_certificate_recomputes_handoff_for_selected_commands_and_subset_owners(monkeypatch):
    from types import SimpleNamespace
    from gr00t.rl.auto_open import joint_route_guidance as guidance
    from gr00t.rl.auto_open import release_constraints,route_collision_acceptance,jaw_transit_acceptance,grasp_connection_search,grasp_capture
    guide=guidance.ReleaseGuide.__new__(guidance.ReleaseGuide)
    guide.rows=torch.tensor([3,5]);guide.dt=.02;guide.in_place_release=True;guide.release_panel_index=1
    guide.release_phase_samples=torch.tensor([99,99]);guide.certificate_attempts=torch.zeros(2,dtype=torch.long)
    guide.mesh_valid=torch.zeros(2,dtype=torch.bool);guide.inverse_valid=guide.mesh_valid.clone();guide.inverse_checked=guide.mesh_valid.clone()
    guide.roots=torch.zeros(2,13);guide.joints=torch.zeros(2,6);guide.limits=torch.tensor([[-3.,3.]]*6)
    guide.model=None;guide.scene=None;guide.lever=None
    guide.inverse_seeds=lambda *args,**kwargs:None;guide.remember_inverse=lambda *args:None
    monkeypatch.setattr(grasp_connection_search,'published_rates_valid',lambda p,q,a,n,**kw:torch.ones_like(n,dtype=torch.bool))
    monkeypatch.setattr(grasp_capture,'closure_is_monotone',lambda a,n:torch.ones_like(n,dtype=torch.bool))
    observed=[]
    def phase_check(g,p,q,a,length,*,owners):
        observed.append(g.release_phase_samples[owners].clone());return torch.zeros_like(length)
    monkeypatch.setattr(release_constraints,'release_constraint_counts',phase_check)
    monkeypatch.setattr(route_collision_acceptance,'collision_counts',lambda model,scene,lever,rows,p,q,a,n,*args,**kw:torch.zeros_like(n))
    monkeypatch.setattr(jaw_transit_acceptance,'jaw_transit_counts',lambda model,lever,rows,p,q,a,n:torch.zeros(len(n),2,dtype=torch.long))
    monkeypatch.setattr(guidance,'certify_continuous_ik',lambda p,q,n,*args,**kw:(torch.ones_like(n,dtype=torch.bool),SimpleNamespace(),{}))
    p=torch.zeros(1,9,3);p[:,4:,0]=torch.arange(1,6)*.001
    q=torch.tensor([1.,0.,0.,0.]).expand(1,9,4);a=torch.zeros(1,9);length=torch.tensor([9]);owners=torch.tensor([1])
    assert guide.certify(p,q,a,length,owners=owners).all()
    other=p.clone();other[:,:6,0]=0
    assert guide.certify(other,q,a,length,owners=owners).all()
    assert guide.certify(p,q,a,length,owners=owners).all()
    assert [int(x)for x in observed]==[3,5,3]
    assert torch.equal(guide.release_phase_samples,torch.tensor([99,3]))


def test_contact_free_transit_checks_physical_and_red_without_endpoint_exemption(monkeypatch):
    from types import SimpleNamespace
    from gr00t.rl.auto_open import release_constraints,gripper_soft_region,gripper_transit_geometry
    scene=SimpleNamespace(room=None,mesh_groups=[(0,'frame'),(1,'panel'),(2,'handle body'),(-2,'selected handle')],box_groups=[])
    guide=SimpleNamespace(rows=torch.tensor([0]),model=None,scene=scene,lever=SimpleNamespace(handle_body_index=2),release_phase_samples=torch.tensor([2]))
    p=torch.zeros(1,8,3);p[:,3:,0]=torch.arange(1,6)*.001
    q=torch.tensor([1.,0.,0.,0.]).expand(1,8,4);a=torch.zeros(1,8);length=torch.tensor([8])
    monkeypatch.setattr(gripper_soft_region,'soft_scene',lambda *args:scene)
    clear=torch.ones(1,8,dtype=torch.bool);clear[0,5]=False
    gap=torch.ones(1,8);gap[0,6:]=-1
    class Geometry:
        def __init__(self,target,*args):
            assert [i for i,_ in target.mesh_groups]==[2,-2]
        def clear_at_margin(self,*args,query_mask,**kwargs):
            assert torch.equal(query_mask,torch.tensor([[False,False,True,True,True,True,True,True]]))
            return clear
    class Red:
        def __init__(self,target_model,target,*args):
            assert [i for i,_ in target.mesh_groups]==[2,-2]
        def distance_active(self,*args):return gap
    monkeypatch.setattr(gripper_transit_geometry,'GripperTransitGeometry',Geometry)
    monkeypatch.setattr(gripper_soft_region,'GripperSoftRegion',Red)
    assert release_constraints.release_constraint_counts(guide,p,q,a,length,owners=torch.tensor([0])).item()==3
    clear[:]=True;gap[:]=1
    assert release_constraints.release_constraint_counts(guide,p,q,a,length,owners=torch.tensor([0])).item()==0
