"""Generic proposal topology, reflection and bounded work; never certify via a map."""
import math
import numpy as np
import pytest
import torch
from gr00t.rl.auto_open import approach_route_seeds as routing
from gr00t.rl.auto_open.joint_trajectory import _cover_approach_candidates


def test_body_can_translate_before_turning_in_a_narrow_corridor():
    free=np.zeros((routing.HEADINGS,61,61),dtype=bool)
    free[0,29:32,:]=True
    free[:,20:41,45:]=True
    start=np.array([0.,0.,0.]);goal=np.array([1.,0.,math.pi/2])
    route,expanded=routing._route(free,np.array([-1.2,-1.2]),.04,0.,start,goal,13)
    assert route is not None and expanded<=routing.MAX_EXPANSIONS
    np.testing.assert_allclose(route[[0,-1]],np.stack((start,goal)))
    turning=abs(np.diff(route[:,2]))>1e-7
    assert np.all(route[:-1,0][turning]>=.6-1e-6)


@pytest.mark.parametrize('side',[-1,1])
def test_mirrored_departure_is_not_hardcoded_to_left(side):
    free=np.ones((routing.HEADINGS,61,61),dtype=bool)
    # One wall blocks the direct route; only one side around it is available.
    free[:,:,28:33]=False
    free[:,(45 if side>0 else 0):(61 if side>0 else 16),28:33]=True
    start=np.array([-.8,0.,0.]);goal=np.array([.8,0.,0.])
    route,_=routing._route(free,np.array([-1.2,-1.2]),.04,0.,start,goal,13)
    assert route is not None
    assert (route[:,1]*side).max()>=.55
    assert (route[:,1]*side).min()>-.05


def test_a_contacting_start_is_only_a_proposal_and_still_needs_free_endpoint():
    free=np.ones((routing.HEADINGS,61,61),dtype=bool)
    free[:,28:33,28:33]=False
    start=np.array([0.,0.,0.]);goal=np.array([.8,0.,0.])
    args=(free,np.array([-1.2,-1.2]),.04,0.,start,goal,13)
    assert routing._route(*args)[0] is None
    route,_=routing._route(*args,initial_contact=True)
    assert route is not None
    args=(free,np.array([-1.2,-1.2]),.04,0.,start,start.copy(),13)
    assert routing._route(*args,initial_contact=True)[0] is None


def test_expansion_limit_returns_no_seed_instead_of_unbounded_search(monkeypatch):
    monkeypatch.setattr(routing,'MAX_EXPANSIONS',1)
    free=np.ones((routing.HEADINGS,61,61),dtype=bool)
    result,count=routing._route(free,np.array([-1.2,-1.2]),.04,0.,np.zeros(3),np.array([1.,1.,1.]),13)
    assert result is None and count==1


def test_padding_never_duplicates_or_consumes_real_candidate_coverage():
    score=torch.arange(45,dtype=torch.float32)[None].repeat(2,1)
    valid=torch.ones_like(score,dtype=torch.bool);valid[1,15:]=False
    order=score.argsort(1,descending=True)
    covered=_cover_approach_candidates(order,score,score,valid,3,seed_stride=3)
    for row in range(2):
        assert sorted(covered[row].tolist())==list(range(45))
    assert valid[1,covered[1,:7]].all()
    # Every real goal gets one raw and one optimized witness within the budget.
    prefix=covered[0,:6]
    assert sorted((prefix//15).tolist())==[0,0,1,1,2,2]


def test_soft_ranking_certifies_in_order_and_falls_back_after_full_rejection(monkeypatch):
    from types import SimpleNamespace as NS
    from gr00t.rl.auto_open import joint_trajectory as joint,joint_trajectory_acceptance as acceptance,approach_gaze as gaze
    request=joint.JointRequest(NS(dt=.02),{},None,NS(departure_start=torch.zeros(1,3)),
        torch.zeros(1,1,3),torch.ones(1,1,dtype=torch.bool),'approach',torch.zeros(1),
        torch.zeros(1,6),torch.zeros(1,6),task={'gaze_target_world':torch.zeros(1,3)},capacity=16)
    monkeypatch.setattr(joint,'prepare',lambda f:setattr(f,'bank_mask',f.goal_mask))
    def optimize(*args,**kwargs):
        p=torch.zeros(1,3,3,3);q=torch.zeros(1,3,3,6)
        q[0,:,:,0]=torch.tensor([3.,1.,2.])[:,None]
        return p,q,torch.full((1,3),3),torch.ones(1,3,dtype=torch.bool),torch.zeros(1,3),{}
    monkeypatch.setattr(joint,'optimize_joint',optimize)
    monkeypatch.setattr(gaze,'candidate_scores',lambda f,owners,output,**kw:output['commands'][:,0,0])
    checked=[]
    def certify(f,p,q,length,owners):
        checked.extend(q[:,0,0].tolist());valid=q[:,0,0]!=1.
        stages=[dict(stage='body',valid=valid,first_failed_sample=torch.where(valid,-1,1))]
        return valid,dict(stages=stages),dict(poses=p,commands=q,raw_commands=q,length=length)
    monkeypatch.setattr(acceptance,'certify',certify)
    result=joint.plan_joint_routes(request)
    assert result.valid.all() and checked==[1.,2.,3.]
    assert result.commands[0,0,0]==2.


def test_exact_endpoints_within_one_configuration_cell():
    free=np.ones((routing.HEADINGS,61,61),dtype=bool)
    start=np.zeros(3);goal=np.array([.01,.01,.02])
    route,expanded=routing._route(free,np.array([-1.2,-1.2]),.04,0.,start,goal,13)
    assert route.shape==(13,3) and expanded==1
    np.testing.assert_allclose(route[[0,-1]],np.stack((start,goal)))


def test_heterogeneous_goal_padding_is_never_searched(monkeypatch):
    from types import SimpleNamespace as NS
    free=np.ones((routing.HEADINGS,61,61),dtype=bool)
    monkeypatch.setattr(routing,'_configuration_map',lambda *a:(free,np.array([-1.2,-1.2]),.04,0.))
    req=NS(planning_maps=[None,None],initial_body_contact=torch.zeros(2,dtype=torch.bool))
    shaped=torch.zeros(2,3,5,13,3);start=torch.zeros(2,3)
    goals=torch.tensor([[[.8,0.,0.]]*3]*2)
    available=torch.tensor([[True,True,True],[True,False,False]])
    routing.route_seeds(req,torch.arange(2),shaped,start,goals,available=available)
    assert req.route_seed_report['found']==[True,True,True,True,False,False]
    assert not shaped[1,1:].any()
