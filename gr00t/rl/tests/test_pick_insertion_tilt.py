"""Choose the smallest tilt that provides sufficient, collision-free entry."""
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
def test_smallest_sufficient_tilt_competes_in_first_search(monkeypatch,device,top):
    state,p,m,q=inputs(device,top,count=2);calls=[]
    def search(s,p,m,**kw):
        calls.append(len(p));assert len(p)==130
        inverse=q.expand(len(p),-1).clone();inverse[:,1:]*=-1
        delta=_quat_multiply(inverse,s['ee_orn'])
        angle=2*delta[:,0].clamp(-1,1).acos()*180/torch.pi
        assert angle.max()<=20.001
        torch.testing.assert_close(s['path_start_orn'],q.expand(len(p),-1))
        expected_axis=insertion.nominal_insertion_direction(q[None]).expand(len(p),-1)
        torch.testing.assert_close(s['insertion_axis_world'],expected_axis)
        torch.testing.assert_close(s['open_angle'],torch.full_like(s['open_angle'],.6))
        return report(s,.01+angle*.002,p.new_full((len(p),),.1),torch.ones(len(p),device=device,dtype=torch.bool))
    monkeypatch.setattr(insertion,'search_insertion_depth',search)
    g=SimpleNamespace(select=lambda rows:rows)
    _,_,d=insertion.search_insertion_with_tilt(state,p,m,collision=object(),geometry=g)
    assert calls==[130]
    assert d['depth_search_found'].all()
    assert (d['axis_tilt_angle_deg']==10).all()
    assert (d['axis_tilt_candidate_count']==65).all()
    torch.testing.assert_close(d['object_entry_depth_m'],p.new_full((2,),.03),atol=1e-6,rtol=0)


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


def test_sufficient_vertical_pose_wins_over_deeper_but_shallow_tilt(monkeypatch):
    s,p,m,_=inputs('cpu')
    def search(s,p,m,**kw):
        n=len(p)
        entry=p.new_full((n,),.025);entry[1]=.029
        extent=p.new_full((n,),.08);extent[1]=.20
        return report(s,entry,extent,torch.ones(n,dtype=torch.bool))
    monkeypatch.setattr(insertion,'search_insertion_depth',search)
    _,_,d=insertion.search_insertion_with_tilt(s,p,m)
    assert d['axis_tilt_angle_deg'][0]==0
    assert not d['entry_depth_too_shallow'][0]
    assert d['depth_search_found'][0]


@pytest.mark.parametrize('device', ['cpu', 'cuda'])
def test_anchor_prefilter_uses_exact_full_path_samples_and_skips_rejected_depths(monkeypatch, device):
    s,p,_,_=inputs(device,count=2)
    s['path_start_orn']=s['ee_orn'].clone()
    s['arm_joint_limits']=torch.tensor([[[-3.,3.]]*6],device=device).expand(2,-1,-1)
    depths=torch.arange(50,device=device,dtype=torch.float32)[None].expand(2,-1)*.001
    goals=torch.zeros(2,50,3,device=device);goals[...,0]=depths
    axis=p.new_tensor([[1.,0,0]]).expand(2,-1)
    valid=torch.zeros(2,50,device=device,dtype=torch.bool);valid[:,-3:]=True
    owner,depth=torch.where(valid)
    end=goals[owner,depth];start=end-depths[owner,depth,None]*axis[owner]
    full=insertion.insertion_path_samples(s,owner,end,start)
    anchors=insertion.insertion_path_samples(s,owner,end,start,samples=2)
    for a,b in zip(anchors,full):
        torch.testing.assert_close(a,b[:,[0,64,65,129]],rtol=0,atol=0)
    subset=list(range(0,65,8))+list(range(65,130,8))
    coarse=insertion.insertion_path_samples(s,owner,end,start,sample_indices=subset)
    for a,b in zip(coarse,full):
        torch.testing.assert_close(a,b[:,subset],rtol=0,atol=0)
    checked=[]
    def reachable(state,rows,positions,orientations):
        checked.append((rows.clone(),positions.shape[1]))
        return (rows==0)&(positions[:,-1,0]<.0485)
    monkeypatch.setattr(insertion,'insertion_path_reachable',reachable)
    queried=[]
    def clearance(geometry,positions,orientations,aperture,**kwargs):
        queried.append((positions.clone(),kwargs))
        return positions.new_full(positions.shape[:-1],.0061)
    geometry=SimpleNamespace(select=lambda rows:None)
    filtered,clear=insertion.filter_depth_paths(s,valid,goals,depths,axis,p.new_full((2,),.6),
        SimpleNamespace(gripper_pose_clearance=clearance),geometry)
    assert [width for _,width in checked]==[4,18,130]
    assert checked[2][0].tolist()==[0]
    assert len(queried)==1 and queried[0][0].shape[0]==1
    assert queried[0][1]['maximum_distance_m']==pytest.approx(.0061)
    assert filtered[0,48] and not filtered[:,49].any() and not filtered[1].any()
    assert clear[0]>=.006 and torch.isneginf(clear[1])


def test_capped_candidate_distances_preserve_full_distance_tie_break(monkeypatch):
    s,p,m,_=inputs('cpu')
    def search(s,p,m,**kwargs):
        n=len(p);entry=p.new_full((n,),.01);entry[49:]=.05
        result=report(s,entry,p.new_full((n,),.1),torch.ones(n,dtype=torch.bool))
        goal,alignment,d=result
        goal[:,0]=torch.arange(n)
        d['grasp_goal_world_m']=goal
        d['depth_environment_clearance_m'].fill_(.0061)
        d['depth_environment_clearance_cap_m']=.0061
        d['fixed_contact_ee_position_world_m']=goal.clone()
        d['opening_angle_rad']=p.new_full((n,),.6)
        d['predicted_contact_aperture_rad']=p.new_full((n,),.5)
        return goal,alignment,d
    monkeypatch.setattr(insertion,'search_insertion_depth',search)
    calls=[]
    def clearance(g,p,q,a,**kwargs):
        calls.append((p.shape[0],kwargs['maximum_distance_m']))
        return torch.where(p[...,0]==64,.03,.02)
    g=SimpleNamespace();g.select=lambda rows:g
    end,_,d=insertion.search_insertion_with_tilt(s,p,m,
        collision=SimpleNamespace(gripper_pose_clearance=clearance),geometry=g)
    assert end[0,0]==64 and d['axis_tilt_angle_deg'][0]==20
    assert calls==[(16,2.0)]*5


def test_point_buckets_preserve_every_valid_point_and_restore_original_rows(monkeypatch):
    s,p,m,_=inputs('cpu',count=3)
    p=torch.zeros(3,10000,3);p[...,0]=torch.arange(10000)
    m=torch.zeros(3,10000,dtype=torch.bool)
    m[0]=True;m[1,:5]=True;m[1,-5:]=True;m[2,:1000]=True
    s['object_state'][:,0]=torch.arange(3)
    original=[p[i,m[i]].clone() for i in range(3)];seen=[]
    def search(state,points,mask,**kwargs):
        ids=state['object_state'][:,0].long()
        seen.append(points.shape[1])
        for i,index in enumerate(ids):
            torch.testing.assert_close(points[i,mask[i]],original[int(index)],rtol=0,atol=0)
        goal=state['object_state'][:,:3].clone()
        return goal,goal+1,dict(depth_search_found=torch.ones(len(ids),dtype=torch.bool),
            point_count=mask.sum(-1),selection_policy='same_all_points')
    monkeypatch.setattr(insertion,'_search_insertion_with_tilt',search)
    end,start,d=insertion.search_insertion_with_tilt(s,p,m)
    assert seen==[10,1000,10000]
    assert d['point_count'].tolist()==[10000,10,1000]
    assert d['selection_policy']=='same_all_points'
    torch.testing.assert_close(end,s['object_state'][:,:3]);torch.testing.assert_close(start,end+1)


def test_sufficient_vertical_pose_wins_over_deeper_valid_tilt(monkeypatch):
    s,p,m,_=inputs('cpu')
    def search(s,p,m,**kw):
        n=len(p);entry=p.new_full((n,),.01659);entry[0]=.01345
        return report(s,entry,p.new_full((n,),.0368),torch.ones(n,dtype=torch.bool))
    monkeypatch.setattr(insertion,'search_insertion_depth',search)
    _,_,d=insertion.search_insertion_with_tilt(s,p,m)
    assert d['depth_search_found'][0]
    assert d['axis_tilt_angle_deg'][0]==0
    assert d['object_entry_depth_m'][0]==pytest.approx(.01345)
