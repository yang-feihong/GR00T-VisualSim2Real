"""Door-facing preference only ranks already certified alternatives."""
from types import SimpleNamespace as NS
import math
import pytest
import torch
from gr00t.rl.auto_open import approach_gaze as gaze


@pytest.mark.parametrize('heading', [0., math.pi-.02, -math.pi+.02])
def test_facing_uses_door_heading_and_wrapped_terminal_yaw(monkeypatch, heading):
    req=NS(start=torch.zeros(2,3),env=NS(dt=.02),
           task={'base_facing_yaw_world':torch.tensor([heading,heading+1.])})
    owners=torch.tensor([0,0,1,1]);lengths=torch.tensor([2,3,2,4])
    output=dict(length=lengths,poses=torch.full((4,5,3),99.),commands=torch.zeros(4,5,6))
    target=req.task['base_facing_yaw_world'][owners]
    for i,L in enumerate(lengths):output['poses'][i,:L,2]=target[i]+torch.tensor([.5,.05,.4,.1])[i]+2*math.pi
    monkeypatch.setattr(gaze,'gaze_cost',lambda *args:torch.zeros(4))
    monkeypatch.setattr(gaze,'posture_cost',lambda *args,**kwargs:torch.zeros(4))
    diagnostics={};chosen=gaze.select_certified_gaze(req,owners,torch.ones(4,dtype=torch.bool),output,diagnostics=diagnostics)
    assert chosen.tolist()==[False,True,False,True]
    torch.testing.assert_close(torch.tensor(diagnostics['base_facing_error_deg']),torch.rad2deg(torch.tensor([.5,.05,.4,.1])),atol=1e-4,rtol=1e-4)


@pytest.mark.parametrize('accepted,expected', [([False,True],[False,True]),([False,False],[False,False])])
def test_frontal_unsafe_candidate_cannot_displace_safe_sideways_route(monkeypatch,accepted,expected):
    req=NS(start=torch.zeros(1,3),env=NS(dt=.02),task={'base_facing_yaw_world':torch.zeros(1)})
    output=dict(length=torch.tensor([2,2]),poses=torch.zeros(2,2,3),commands=torch.zeros(2,2,6));output['poses'][1,:,2]=1.2
    monkeypatch.setattr(gaze,'gaze_cost',lambda *args:torch.zeros(2));monkeypatch.setattr(gaze,'posture_cost',lambda *args,**kwargs:torch.zeros(2))
    assert gaze.select_certified_gaze(req,torch.zeros(2,dtype=torch.long),torch.tensor(accepted),output).tolist()==expected


def test_facing_is_soft_and_can_yield_to_arm_quality(monkeypatch):
    req=NS(start=torch.zeros(1,3),env=NS(dt=.02),task={'base_facing_yaw_world':torch.zeros(1)})
    output=dict(length=torch.tensor([2,2]),poses=torch.zeros(2,2,3),commands=torch.zeros(2,2,6));output['poses'][1,:,2]=.5
    monkeypatch.setattr(gaze,'gaze_cost',lambda *args:torch.tensor([.1,0.]));monkeypatch.setattr(gaze,'posture_cost',lambda *args,**kwargs:torch.zeros(2))
    assert gaze.select_certified_gaze(req,torch.zeros(2,dtype=torch.long),torch.ones(2,dtype=torch.bool),output).tolist()==[False,True]
