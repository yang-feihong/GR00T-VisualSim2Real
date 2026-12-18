"""Extra clearance ranks goals without relaxing or adding a hard gate."""
from types import SimpleNamespace as NS
import math
import pytest
import torch
from gr00t.rl.auto_open import approach_clearance as clearance, approach_gaze as gaze


def test_clearance_scoring_is_bounded_nested_and_uses_all_body_parts():
    calls=[]
    class Plane:
        def clear_distance_margin(self,rows,boxes,margin,**kwargs):
            calls.append((len(rows),float(margin[0])))
            assert float(margin[2])==pytest.approx(.025)
            return boxes[...,0].amin(-1)>=margin[0]
    # The second part is the limiting front leg, not the root/body center.
    corners=torch.zeros(1,2,8,3,dtype=torch.float64);corners[:,0,:,0]=.2
    goals=torch.tensor([[[.051,0.,0.],[.074,0.,0.],[.081,0.,0.],[.105,0.,0.],[float('nan'),0.,0.]]],dtype=torch.float64)
    req=NS(goals=goals,fullscene=Plane(),checker=NS(corners=corners,height=torch.tensor([.5])))
    clearance.score_goal_clearance(req,torch.tensor([[True,True,True,True,False]]))
    torch.testing.assert_close(req.goal_clearance_lower_m[0,:4],torch.tensor([.05,.0625,.075,.10],dtype=torch.float64))
    torch.testing.assert_close(req.goal_clearance_cost[0,:4],torch.tensor([1.,.5625,.25,0.],dtype=torch.float64))
    assert calls==[(4,.0625),(3,.075),(2,.0875),(1,.1)]
    assert req.clearance_scoring_work['poses']==10


def test_clearance_lookup_preserves_owner_and_wraps_endpoint_yaw():
    req=NS(goals=torch.tensor([[[0.,0.,math.pi],[1.,0.,0.]],[[2.,0.,0.],[3.,0.,0.]]]),
           goal_mask=torch.ones(2,2,dtype=torch.bool),goal_clearance_cost=torch.tensor([[1.,.5],[.25,0.]]),
           goal_clearance_lower_m=torch.tensor([[.05,.065],[.075,.1]]))
    owners=torch.tensor([1,0,1]);endpoints=torch.tensor([[3.,0.,0.],[0.,0.,-math.pi],[2.,0.,0.]])
    cost,lower=clearance.terminal_goal_clearance(req,owners,endpoints)
    torch.testing.assert_close(cost,torch.tensor([0.,1.,.25]));torch.testing.assert_close(lower,torch.tensor([.1,.05,.075]))


@pytest.mark.parametrize('accepted,aim,expected', [([True,True],[0.,0.],[False,True]),([True,False],[0.,0.],[True,False]),([True,True],[0.,.2],[True,False])])
def test_clearance_selection_is_soft_and_never_admits_unsafe(monkeypatch,accepted,aim,expected):
    req=NS(start=torch.zeros(1,3),env=NS(dt=.02),task={},
           goals=torch.tensor([[[.1,0.,0.],[.2,0.,0.]]]),goal_mask=torch.ones(1,2,dtype=torch.bool),
           goal_clearance_cost=torch.tensor([[1.,0.]]),goal_clearance_lower_m=torch.tensor([[.05,.1]]))
    output=dict(length=torch.tensor([2,2]),poses=torch.zeros(2,2,3),commands=torch.zeros(2,2,6));output['poses'][0,:,0]=.1;output['poses'][1,:,0]=.2
    monkeypatch.setattr(gaze,'gaze_cost',lambda *args:torch.tensor(aim));monkeypatch.setattr(gaze,'posture_cost',lambda *args,**kwargs:torch.zeros(2))
    assert gaze.select_certified_gaze(req,torch.zeros(2,dtype=torch.long),torch.tensor(accepted),output).tolist()==expected


def test_goal_allocation_keeps_primary_and_prefers_clearance_before_solve(monkeypatch):
    from gr00t.rl.auto_open import joint_trajectory as joint
    goals=torch.tensor([[[0.,0.,0.],[.01,0.,0.],[-1.,0.,0.],[1.,0.,0.]]],dtype=torch.float64)
    req=NS(start=torch.zeros(1,3),goal_mask=torch.ones(1,4,dtype=torch.bool),goals=goals,
        checker=NS(clear=lambda rows,p,**kwargs:torch.ones(len(rows),dtype=torch.bool)),phase='approach',
        ground_z=torch.zeros(1),capacity=256,env=NS(),state={},fullscene=None,task={'gaze_target_world':torch.zeros(1,3)})
    def score(r,mask):r.goal_clearance_cost=torch.tensor([[1.,1.,1.,0.]],dtype=torch.float64)
    monkeypatch.setattr(clearance,'score_goal_clearance',score)
    monkeypatch.setattr(joint.RobotPoseCollision,'from_env',lambda *a,**kw:NS())
    monkeypatch.setattr(joint,'LayeredProxy',lambda *a,**kw:NS());monkeypatch.setattr(joint,'ProxyBatch',lambda maps:NS())
    from gr00t.rl.auto_open import approach_escape,approach_handle_facing
    monkeypatch.setattr(approach_escape,'initial_body_contact',lambda r:torch.zeros(len(r.start),dtype=torch.bool))
    monkeypatch.setattr(approach_handle_facing,'handle_facing_cost',lambda poses,handle:poses.new_zeros(poses.shape[:-1]))
    joint.prepare(req)
    torch.testing.assert_close(req.bank[0,0],goals[0,0]);assert req.bank[0,1,0]==1.
    assert req.bank[0,2,0]==-1.
    assert req.admitted_mask.all() and req.bank_mask.all()
