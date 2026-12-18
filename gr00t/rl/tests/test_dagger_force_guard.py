"""Recovery from model-created contact loads, without weakening expert rows."""
import pytest
import torch

from gr00t.rl.auto_open.dagger_force_guard import TakeoverForceGuard
from gr00t.rl.auto_open.dagger_contacts import FingerContactKeys


def state(values, keys, device='cpu'):
    force=torch.zeros(len(values),2,3,device=device)
    force[:,:,0]=torch.tensor(values,device=device)
    return dict(finger_contact_forces_w=force,
                dagger_finger_contact_keys=torch.tensor(keys,device=device,dtype=torch.long))


@pytest.mark.parametrize('device',['cpu','cuda'])
@pytest.mark.parametrize('n',[1,8,50])
def test_inherited_peak_survives_a_brief_dip_but_not_new_load_after_settling(n,device):
    if device=='cuda' and not torch.cuda.is_available():pytest.skip('CUDA unavailable')
    guard=TakeoverForceGuard(n,device,.02,lambda event:None)
    rows=torch.arange(n,device=device)[::2]
    key=((rows<<32)|1).tolist()
    mask=torch.zeros(n,device=device,dtype=torch.bool);mask[rows]=True
    model=state([[0.,866.9]]*n,key,device)
    guard.start_model(rows,model);guard.observe_model(model,mask)
    entry=state([[228.7,622.5]]*n,key,device);guard.begin(rows,entry,1456)
    for offset,force in enumerate([622.5,533.9,474.5,667.5]):
        sample=state([[228.,force]]*n,key,device);guard.step=1456+offset
        assert not guard.violations(sample,mask).any()
        guard.observe_expert(sample,mask)
    guard.step=1506
    assert not guard.violations(state([[0.,800.]]*n,key,device),mask).any()
    assert guard.violations(state([[0.,900.]]*n,key,device),mask)[rows].all()
    # Ten normal physical frames, not one dip, restore the 600 N standard.
    for _ in range(10):guard.observe_expert(state([[0.,500.]]*n,key,device),mask)
    assert guard.violations(state([[0.,667.5]]*n,key,device),mask)[rows].all()


def test_force_settling_has_a_deadline_and_does_not_inflate_the_ceiling():
    events=[];guard=TakeoverForceGuard(1,'cpu',.02,events.append)
    s=state([[500.,300.]],[0,1]);rows=torch.tensor([0])
    guard.observe_model(s,torch.tensor([True]));guard.begin(rows,s,100)
    spike=state([[718.,637.]],[0,1]);guard.step=101
    assert not guard.violations(spike,torch.tensor([True])).item()
    guard.observe_expert(spike,torch.tensor([True]))
    torch.testing.assert_close(guard.ceiling,torch.tensor([[600.,600.]]))
    guard.step=150
    assert guard.violations(spike,torch.tensor([True])).item()
    assert any(x['event']=='inherited_force_recovery' for x in events)


def test_new_object_other_finger_and_recontact_cannot_borrow_inherited_force():
    guard=TakeoverForceGuard(3,'cpu',.02,lambda event:None)
    keys=[1,(1<<32)|1,(2<<32)|1]
    entry=state([[0.,800.]]*3,keys)
    guard.begin(torch.arange(3),entry,0);guard.step=1
    # Owner 0: a new object. Owner 1: new fixed-finger contact. Owner 2: separated.
    changed=state([[0.,750.],[750.,0.],[0.,0.]],[3,(1<<32)|2])
    assert guard.violations(changed,torch.ones(3,dtype=torch.bool)).tolist()==[True,True,False]
    guard.observe_expert(changed,torch.ones(3,dtype=torch.bool))
    recontact=state([[0.,750.]]*3,keys)
    assert guard.violations(recontact,torch.ones(3,dtype=torch.bool)).all()


def test_untouched_expert_missing_audit_nonfinite_and_inactive_rows_stay_strict():
    guard=TakeoverForceGuard(3,'cpu',.02,lambda event:None)
    sample=state([[0.,650.],[0.,700.],[0.,float('nan')]],[])
    guard.begin(torch.tensor([1]),sample,0)
    assert guard.violations(sample,torch.tensor([True,True,False])).tolist()==[True,True,False]
    assert guard.violations(sample,torch.ones(3,dtype=torch.bool)).all()


def test_later_model_episode_cannot_inherit_an_old_recovery_peak():
    guard=TakeoverForceGuard(1,'cpu',.02,lambda event:None)
    rows=torch.tensor([0]);high=state([[0.,900.]],[1])
    guard.begin(rows,high,0)
    guard.start_model(rows,high)
    low=state([[0.,20.]],[1]);guard.observe_model(low,torch.tensor([True]));guard.begin(rows,low,100)
    assert guard.ceiling.tolist()==[[600.,600.]]


def test_runtime_guard_preserves_pure_expert_and_release_mask():
    from types import SimpleNamespace as NS
    from gr00t.rl.auto_open.dagger_force_guard import finger_force_failures
    fsm=NS(Stage=NS(RELEASE_HANDLE=9),mask=lambda stage:torch.tensor([False,False,True]))
    s=state([[0.,800.]]*3,[1,(1<<32)|1,(2<<32)|1]);active=torch.ones(3,dtype=torch.bool)
    assert finger_force_failures(fsm,s,active).tolist()==[True,True,False]
    guard=TakeoverForceGuard(3,'cpu',.02,lambda event:None);fsm.dagger_force_guard=guard
    guard.begin(torch.tensor([1]),s,0)
    assert finger_force_failures(fsm,s,active).tolist()==[True,False,False]


def test_pair_encoding_keeps_object_finger_and_environment_identity_and_ignores_other_bodies():
    codec=FingerContactKeys()
    def contact(body,other):return dict(body_a_path=f'/World/envs/env_0/Robot/{body}',body_b_path=other)
    p=contact('link06','/door/panel');h=contact('link06','/door/handle')
    result,forces=codec.encode({0:[p,p,h,contact('gripperMover','/door/handle'),contact('FL_foot','/floor')]},'cpu')
    assert len(result)==3 and (result&1).sum()==1
    assert torch.equal(result,codec.encode({0:[h,p,contact('gripperMover','/door/handle')]},'cpu')[0])
    assert (codec.encode({7:[p]},'cpu')[0]>>32).item()==7


@pytest.mark.parametrize('mode',['SYNC','RTC'])
def test_session_installs_recovery_before_expert_reentry_with_independent_rows(monkeypatch,tmp_path,mode):
    from gr00t.rl.tests.test_dagger_tensor_parallel import setup_tensor_session
    session,runner,s,buffers,fsm,phase,resumes=setup_tensor_session(
        monkeypatch,tmp_path,mode=mode,n=8,model_seconds=1.,model_min_seconds=1.)
    try:
        s.update(state([[0.,800.]]*8,[(row<<32)|1 for row in range(8)]))
        assert session.use_model(0,s,fsm,None,buffers).all()
        session.after_step(1,s)
        s['dagger_unexpected_contact_mask']=torch.tensor([False,False,True,False,False,False,False,False])
        active=session.use_model(1,s,fsm,None,buffers)
        assert not active[2] and active.sum()==7
        assert fsm.dagger_recovery_rows.nonzero().flatten().tolist()==[2]
        assert fsm.dagger_force_guard.recovering.nonzero()[:,0].unique().tolist()==[2]
        assert fsm.dagger_force_guard.ceiling[2].tolist()==[600.,800.]
        s['finger_contact_forces_w'][:,1,0]=750.
        expert=~active
        assert not fsm.dagger_force_guard.violations(s,expert).any()
        assert resumes[-1][1].tolist()==[2]
    finally:session.close()


def test_seed7_new_zero_force_pair_does_not_revoke_old_load_recovery():
    guard=TakeoverForceGuard(1,'cpu',.02,lambda event:None)
    rows=torch.tensor([0]);active=torch.tensor([True])
    entry=state([[0.,709.]],[1]);guard.begin(rows,entry,820);guard.step=823
    sample=state([[0.,765.]],[1,3])
    sample['dagger_finger_contact_force_n']=torch.tensor([779.,0.])
    assert not guard.violations(sample,active).item()
    guard.observe_expert(sample,active)
    assert guard.recovering[0,1]
    sample['dagger_finger_contact_force_n'][1]=601.
    assert guard.violations(sample,active).item()
    guard.observe_expert(sample,active)
    assert guard.recovering[0,1]  # New load fails independently; old pair survives.
    sample['dagger_finger_contact_force_n'][1]=0.
    assert not guard.violations(sample,active).item()
    separated=state([[0.,0.]],[]);guard.observe_expert(separated,active)
    assert guard.violations(sample,active).item()  # No recontact borrowing.
