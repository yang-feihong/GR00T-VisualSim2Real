"""Interval certificates retain clearance and contain continuous material paths."""
import math
import pytest
import torch
from gr00t.rl.robot_control.coupled_arm_sweep import interval_boxes, curvature_padding
from gr00t.rl.robot_control.scene_collision import BoxSceneCollision


def box(center, angle, half):
    signs=center.new_tensor([[x,y,z]for x in(-1,1)for y in(-1,1)for z in(-1,1)])
    p=signs[None]*half
    c,s=angle.cos()[:,None],angle.sin()[:,None]
    p=torch.stack((c*p[...,0]-s*p[...,1],s*p[...,0]+c*p[...,1],p[...,2].expand(len(angle),-1)),-1)
    return (center[:,None]+p)[:,None]


@pytest.mark.parametrize('device',['cpu','cuda'])
def test_parallel_motion_keeps_five_cm_and_crossing_is_still_rejected(device):
    if device=='cuda' and not torch.cuda.is_available():pytest.skip('CUDA unavailable')
    center=torch.zeros(1,3,dtype=torch.float64,device=device);angle=center[:,0]
    first=box(center,angle,.01);last=first.clone();last[...,0]+=.004
    wall=BoxSceneCollision(center.new_tensor([[[0.,.0615,0.]]]),
        torch.eye(3,device=device,dtype=center.dtype)[None,None],center.new_tensor([[[1.,.001,1.]]]))
    rows=torch.zeros(1,dtype=torch.long,device=device);margin=center.new_tensor([.05,.05,.025])
    old=first.clone();old*=1.2  # half a4mm translation isotropically added to a1cm cube
    assert not wall.clear_distance_margin(rows,old,margin).all()
    swept=interval_boxes(first,last,center.new_zeros(1))
    assert wall.clear_distance_margin(rows,swept,margin).all()
    obstacle=BoxSceneCollision(center[:,None],torch.eye(3,device=device,dtype=center.dtype)[None,None],center.new_tensor([[[.001,.001,.001]]]))
    first=first.clone();first[...,0]-=.10;last=first.clone();last[...,0]+=.20
    assert obstacle.clear_distance_margin(rows,first,margin).all()
    assert obstacle.clear_distance_margin(rows,last,margin).all()
    assert not obstacle.clear_distance_margin(rows,interval_boxes(first,last,center.new_zeros(1)),margin).all()


@pytest.mark.parametrize('device',['cpu','cuda'])
def test_chord_tube_contains_two_joint_material_motion_and_wrapped_body_yaw(device):
    if device=='cuda' and not torch.cuda.is_available():pytest.skip('CUDA unavailable')
    gen=torch.Generator().manual_seed(71)
    q0=(torch.rand(40,2,generator=gen,dtype=torch.float64)-.5)*4
    dq=(torch.rand(40,2,generator=gen,dtype=torch.float64)-.5)*.5
    yaw0=torch.full((40,),math.pi-.001,dtype=torch.float64)
    dyaw=torch.full((40,),.002,dtype=torch.float64)
    q0,dq,yaw0,dyaw=[x.to(device)for x in(q0,dq,yaw0,dyaw)]
    translation=q0.new_zeros(40,3);translation[:,0]=.005
    def material(t):
        q=q0+dq*t;yaw=yaw0+dyaw*t
        a=yaw+q[:,0];b=a+q[:,1]
        center=torch.stack((.7*a.cos()+.5*b.cos(),.7*a.sin()+.5*b.sin(),a*0),-1)+translation*t
        return box(center,b,.01)
    first,last=material(0.),material(1.)
    padded=curvature_padding(dq,dyaw-2*math.pi,q0.new_tensor([1.23,.53]),q0.new_full((40,),1.23))
    swept=interval_boxes(first,last,padded);center=swept.mean(-2)
    vectors=torch.stack((swept[:,:,4]-swept[:,:,0],swept[:,:,2]-swept[:,:,0],swept[:,:,1]-swept[:,:,0]),-1)
    widths=vectors.norm(dim=-2);axes=vectors/widths[...,None,:]
    for t in torch.linspace(0,1,101).tolist():
        local=torch.einsum('nbvi,nbij->nbvj',material(t)-center[:,:,None],axes)
        assert (local.abs() <= widths[:,:,None]/2+1e-10).all()


@pytest.mark.parametrize('device',['cpu','cuda'])
def test_refined_departure_cannot_renew_contact_or_extend_its_deadline(device):
    if device=='cuda' and not torch.cuda.is_available():pytest.skip('CUDA unavailable')
    from gr00t.rl.auto_open.coupled_traversal import ArmDistanceScene
    from gr00t.rl.robot_control.path_acceptance import SceneContactDeparture
    from gr00t.rl.robot_control.coupled_arm_sweep import CoupledArmSweep
    from types import SimpleNamespace
    dtype=torch.float64
    root=torch.zeros(1,13,device=device,dtype=dtype);root[:,0]=.065;root[:,2]=.5;root[:,3]=1
    joints=root.new_zeros(1,6);ids=torch.arange(6,device=device);mask=torch.ones(1,device=device,dtype=torch.bool)
    model=SimpleNamespace(half=root.new_full((1,3),.01),joint_motion_radii=root.new_ones(6),
        local_boxes=lambda full:(full.new_zeros(len(full),1,3),torch.eye(3,device=device,dtype=dtype)[None,None].expand(len(full),1,-1,-1)))
    first=box(root[:,:3],root[:,1],.01)
    scene=ArmDistanceScene(BoxSceneCollision(root.new_tensor([[[0.,0.,.5]]]),
        torch.eye(3,device=device,dtype=dtype)[None,None],root.new_full((1,1,3),.01)))
    margin=root.new_tensor([.05,.05,.025]);rows=torch.zeros(1,device=device,dtype=torch.long)
    departure=SceneContactDeparture(scene,rows,first,margin,100)
    assert not departure.initial_clear.item()
    sweep=CoupledArmSweep(model,root,joints,ids,mask,departure,margin,.02)
    vertices=root.new_tensor([[.065,0.,0.],[.075,0.,0.],[.080,0.,0.],[.065,0.,0.]])
    owners=rows.expand(3);p0,p1=vertices[:-1],vertices[1:]
    q=joints.expand(3,-1)
    a,b=sweep.world(owners,q,p0),sweep.world(owners,q,p1)
    valid=sweep.check(owners,q,q,p0,p1,a,b,root.new_tensor([0.,.02,.04]),
        samples=torch.arange(3,device=device),block_start=0)
    assert valid.tolist()==[True,True,False]
    # A still-overlapping real start gets no exemption at the1s deadline.
    departure=SceneContactDeparture(scene,rows,first,margin,100)
    sweep=CoupledArmSweep(model,root,joints,ids,mask,departure,margin,.02)
    held=vertices[:1];corners=sweep.world(rows,joints,held)
    assert not sweep.check(rows,joints,joints,held,held,corners,corners,root.new_tensor([1.]),
        samples=torch.tensor([50],device=device),block_start=50).item()


@pytest.mark.parametrize('factor',[1,4,8])
@pytest.mark.parametrize('pairs_count',[0,1,257])
def test_boolean_recontact_matches_original_prefix(factor,pairs_count):
    from gr00t.rl.robot_control.coupled_arm_sweep import interval_recontact
    generator=torch.Generator().manual_seed(173)
    pairs=torch.rand(23,factor,pairs_count,generator=generator)>.5
    expected=(pairs.cummax(1).values & ~pairs).any(1)
    assert torch.equal(interval_recontact(pairs),expected)


def test_search_chunks_before_inherited_contact_expansion(monkeypatch):
    from types import SimpleNamespace
    from gr00t.rl.robot_control import coupled_arm_sweep as module
    sweep=module.CoupledArmSweep.__new__(module.CoupledArmSweep)
    initial=torch.rand(5,37)>.5
    sweep.departure=SimpleNamespace(initial_pairs=initial)
    calls=[]
    def certify(owners,*values,retain_history=True):
        inherited=values[-1]
        assert not retain_history
        assert torch.equal(inherited,~initial[owners])
        calls.append(len(owners))
        return (owners%2==0,None,None,None,None)
    sweep._certify=certify
    monkeypatch.setattr(module,'_PAIR_ELEMENT_BUDGET',3*37)
    owners=torch.arange(29)%5
    values=[torch.zeros(29,1) for _ in range(7)]
    result=sweep.check(owners,*values)
    assert torch.equal(result,owners%2==0)
    assert max(calls)==3 and sum(calls)==29
