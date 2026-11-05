"""Original and tilted axes compete by object entry depth from the first search."""
from types import SimpleNamespace
import pytest
import torch
from gr00t.rl.auto_open.motion_math import _quat_multiply
from gr00t.rl.pick import insertion


def inputs(device, top=False, count=1):
    q=torch.tensor([1.,0,0,0],device=device)
    if top:q=torch.tensor([2**-.5,0,2**-.5,0],device=device)
    state=dict(ee_pos=torch.zeros(count,3,device=device),ee_orn=q.expand(count,-1).clone(),
               object_state=torch.zeros(count,13,device=device),open_angle=torch.full((count,),.6,device=device))
    return state,torch.zeros(count,8,3,device=device),torch.ones(count,8,device=device,dtype=torch.bool),q


def report(s,entry,extent,found):
    n=len(entry);goal=s['ee_pos']+s['ee_orn'][:,1:]*.01
    return goal,goal-.01,dict(
        depth_search_found=found,depth_selected_index=torch.where(found,49,-1),
        depth_environment_clearance_m=entry.new_full((n,50),.02),
        object_entry_depth_m=entry,object_axis_extent_m=extent,
        insertion_path_clearance_m=entry.new_full((n,),.02),
        insertion_distance_m=.20-entry,
        grasp_goal_world_m=goal,grasp_orientation_world_wxyz=s['ee_orn'].clone())


@pytest.mark.parametrize('device',['cpu','cuda'])
@pytest.mark.parametrize('top',[False,True])
def test_tilt_competes_with_feasible_original_axis_and_maximizes_entry(monkeypatch,device,top):
    state,p,m,q=inputs(device,top,count=2);calls=[]
    def search(s,p,m,**kw):
        calls.append(len(p));assert len(p)==130
        inverse=q.expand(len(p),-1).clone();inverse[:,1:]*=-1
        delta=_quat_multiply(inverse,s['ee_orn'])
        angle=2*delta[:,0].clamp(-1,1).acos()*180/torch.pi
        assert angle.max()<=20.001
        torch.testing.assert_close(s['path_start_orn'],q.expand(len(p),-1))
        torch.testing.assert_close(s['open_angle'],torch.full_like(s['open_angle'],.6))
        return report(s,.01+angle*.002,p.new_full((len(p),),.1),torch.ones(len(p),device=device,dtype=torch.bool))
    monkeypatch.setattr(insertion,'search_insertion_depth',search)
    g=SimpleNamespace(select=lambda rows:rows)
    _,_,d=insertion.search_insertion_with_tilt(state,p,m,collision=object(),geometry=g)
    assert calls==[130]
    assert d['depth_search_found'].all()
    assert (d['axis_tilt_angle_deg']==20).all()
    assert (d['axis_tilt_candidate_count']==65).all()
    torch.testing.assert_close(d['object_entry_depth_m'],p.new_full((2,),.05),atol=1e-6,rtol=0)


@pytest.mark.parametrize('entry,extent,accepted',[(.02,.1,False),(.02,.06,True),(.031,.2,True),(.03,.2,True),(.025,.1,True),(.029,.16,False)])
def test_shallow_entry_requires_both_limits_simultaneously(monkeypatch,entry,extent,accepted):
    s,p,m,_=inputs('cpu')
    def search(s,p,m,**kw):
        n=len(p)
        return report(s,p.new_full((n,),entry),p.new_full((n,),extent),torch.ones(n,dtype=torch.bool))
    monkeypatch.setattr(insertion,'search_insertion_depth',search)
    _,_,d=insertion.search_insertion_with_tilt(s,p,m)
    assert bool(d['depth_search_found'][0])==accepted
    assert bool(d['entry_depth_too_shallow'][0])== (not accepted)
    assert d['axis_tilt_angle_deg'][0]==0  # Exact-depth ties prefer the original axis.


def test_no_solution_is_distinct_from_shallow_entry(monkeypatch):
    s,p,m,_=inputs('cpu')
    monkeypatch.setattr(insertion,'search_insertion_depth',lambda s,p,m,**kw: report(s,p.new_zeros(len(p)),p.new_ones(len(p)),torch.zeros(len(p),dtype=torch.bool)))
    _,_,d=insertion.search_insertion_with_tilt(s,p,m)
    assert not d['depth_search_found'].any()
    assert not d['entry_depth_too_shallow'].any()


@pytest.mark.parametrize('device',['cpu','cuda'])
def test_blocked_deepest_path_keeps_shallower_feasible_depths(monkeypatch,device):
    state,p,m,_=inputs(device,count=2)
    state['path_start_orn']=state['ee_orn'].clone()
    valid=torch.zeros(2,50,device=device,dtype=torch.bool);valid[:,-2:]=True
    depths=torch.arange(50,device=device,dtype=torch.float32)[None].expand(2,-1)*.001
    goals=torch.zeros(2,50,3,device=device);goals[...,0]=depths
    axis=torch.tensor([[1.,0,0]],device=device).expand(2,-1)
    batches=[]
    def clearance(state,rows,end,start,aperture,collision,geometry):
        batches.append(len(rows))
        return torch.where((rows==0)&(end[:,0]<.0485),.02,0.)
    monkeypatch.setattr(insertion,'insertion_path_clearance',clearance)
    filtered,clear=insertion.filter_depth_paths(state,valid,goals,depths,axis,p.new_full((2,),.6),object(),object())
    assert batches==[2,2]
    assert not filtered[:,49].any()
    assert filtered[0,48] and not filtered[1].any()
    assert clear[0]>=.006


def test_select_maximum_entry_before_applying_shallow_rejection(monkeypatch):
    s,p,m,_=inputs('cpu')
    def search(s,p,m,**kw):
        n=len(p)
        entry=p.new_full((n,),.025);entry[1]=.029
        extent=p.new_full((n,),.08);extent[1]=.20
        return report(s,entry,extent,torch.ones(n,dtype=torch.bool))
    monkeypatch.setattr(insertion,'search_insertion_depth',search)
    _,_,d=insertion.search_insertion_with_tilt(s,p,m)
    assert d['axis_tilt_angle_deg'][0]==5
    assert d['entry_depth_too_shallow'][0]
    assert not d['depth_search_found'][0]
