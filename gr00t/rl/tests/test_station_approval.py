"""Accepted poses survive bounded drift without following the drifting base."""
import math
from types import SimpleNamespace as NS

import pytest
import torch

from gr00t.rl.auto_open.station_approval import approve, retained
from gr00t.rl.auto_open.dagger_takeover import PushTakeover


def fixture(n=3):
    fsm=NS(num_envs=n,device='cpu')
    root=torch.zeros(n,13);root[:,3]=1.
    return fsm,dict(root_states=root)


@pytest.mark.parametrize('device',['cpu','cuda'])
def test_approval_is_per_row_and_anchor_does_not_creep(device):
    if device=='cuda' and not torch.cuda.is_available():pytest.skip('CUDA unavailable')
    fsm,state=fixture();fsm.device=device;state['root_states']=state['root_states'].to(device)
    rows=torch.tensor([2,0],device=device);approve(fsm,state,rows)
    state['root_states'][2,0]=.0354
    assert retained(fsm,state,rows).tolist()==[True,True]
    state['root_states'][2,0]=.075
    assert retained(fsm,state,rows).tolist()==[True,True]
    state['root_states'][2,0]=.101
    assert retained(fsm,state,rows).tolist()==[False,True]
    # Re-entering the outer region alone cannot recover a revoked approval.
    state['root_states'][2,0]=.02
    assert retained(fsm,state,torch.arange(3,device=device)).tolist()==[True,False,False]


def test_yaw_wrap_and_nonfinite_measurements():
    fsm,state=fixture(2);rows=torch.arange(2)
    angle=math.pi-.02
    state['root_states'][:,3]=math.cos(angle/2)
    state['root_states'][:,6]=math.sin(angle/2)
    approve(fsm,state,rows)
    angle=-math.pi+.02
    state['root_states'][:,3]=math.cos(angle/2)
    state['root_states'][:,6]=math.sin(angle/2)
    assert retained(fsm,state,rows).all()
    state['root_states'][0,0]=torch.nan
    angle=-math.pi+.2
    state['root_states'][1,3]=math.cos(angle/2)
    state['root_states'][1,6]=math.sin(angle/2)
    assert not retained(fsm,state,rows).any()


def test_takeover_and_language_share_margin_and_retention(monkeypatch):
    import numpy as np
    from gr00t.rl.auto_open import stance_sampling
    rates=np.ones((2,2,3,3,3));rates[:,:,0]=0.
    monkeypatch.setattr(stance_sampling,'_distribution_data',lambda:dict(
        heights=np.array([.9,1.1]),motions=np.array(['push','pull']),
        x=np.array([.3,.6,.9]),y=np.array([-.3,0.,.3]),yaw=np.array([-20.,0.,20.]),rates=rates))
    fsm,state=fixture(1);rows=torch.tensor([0])
    fsm.handle_body_idx=0;fsm.hinge_idx=0
    fsm.handle_center_local=torch.zeros(1,3);fsm.hinge_axis_sign=torch.ones(1)
    fsm.door_normal=torch.tensor([[1.,0.,0.]]);fsm.hinge_world=torch.tensor([[0.,1.,0.]])
    fsm.env=NS(scene=NS(env_origins=torch.zeros(1,3)))
    fsm.handle_unlocked=lambda s,r:torch.zeros(len(r),dtype=torch.bool)
    state['door_body_state_w']=torch.tensor([[[0.,0.,1.,1.,0.,0.,0.]]])
    state['door_joint_position']=torch.zeros(1,1)
    state['root_states'][:,3]=0.;state['root_states'][:,6]=1.
    task=PushTakeover([1],.1,.2,lambda event:None)
    # Nominal point passes 95%, but the neighbouring region does not.
    state['root_states'][:,0]=.605
    assert task.instructions(fsm,state,rows)==['Approach the door handle']
    state['root_states'][:,0]=.7
    assert task.instructions(fsm,state,rows)==['Open the door']
    state['root_states'][:,0]=.605
    assert task.handle_station(fsm,state,rows).item()
    assert task.instructions(fsm,state,rows)==['Open the door']
    state['root_states'][:,0]=.59
    assert not task.handle_station(fsm,state,rows).item()
    state['root_states'][:,0]=.605
    assert task.instructions(fsm,state,rows)==['Approach the door handle']
