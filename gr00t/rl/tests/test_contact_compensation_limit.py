"""Contact limits apply to residuals and final mapped commands, not references."""
from types import SimpleNamespace
import pytest
import torch
from gr00t.rl.robot_control.cartesian_motion import CartesianMotionFeedback
from gr00t.rl.robot_control.cartesian_contact_limit import ContactCompensationLimit
from gr00t.rl.tests.test_cartesian_conditioning import setup


@pytest.mark.parametrize('direction', [[1.,0,0],[-1.,0,0],[0,1.,0],[0,-1.,0],[0,0,1.],[0,0,-1.]])
def test_blocked_error_does_not_accumulate_and_withdrawal_remains(direction):
    n=torch.tensor([direction]); rows=torch.tensor([0]); f=CartesianMotionFeedback(1,'cpu')
    forces=20*n[:,None]; env=SimpleNamespace(dt=.02)
    e=SimpleNamespace(feedback=f,state={},transverse_speed=torch.tensor([.02]))
    limit=ContactCompensationLimit(lambda *args: forces)
    reference=-.01*n
    for tick in range(100):
        previous=f.offset.clone();u=f.command(rows,reference,torch.zeros_like(reference),.02)
        limit.apply(e,rows,previous,reference,u,env)
        assert (f.offset*n).sum()>=-1e-10
        assert (f.integral*n).sum()>=-1e-10
    # Reverse the desired correction; departing the contact stays available.
    reference=.01*n
    for tick in range(10):
        previous=f.offset.clone();u=f.command(rows,reference,torch.zeros_like(reference),.02)
        limit.apply(e,rows,previous,reference,u,env)
    assert (f.offset*n).sum()>0


def test_inverse_mapping_cannot_bypass_contact_and_reference_keeps_its_clock():
    f,e,rows,q=setup();forces=torch.tensor([[[-20.,0,0]],[[0.,0,0]]])
    f.residual_conditioner=ContactCompensationLimit(lambda *args: forces)
    previous=torch.zeros(2,3,dtype=torch.float64)
    for tick in range(30):
        # Rotated input model generates a forward raw offset even if residual
        # feedback were disabled. Upper reference continues moving in time.
        r=torch.tensor([[.2+.001*tick,.01,-.1],[.2+.001*tick,.01,-.1]])
        e.global_steps=tick;f.prepare({'ee_pos':e.origin+r.double()-torch.tensor([[.006,0,0]]),'ee_orn':q},torch.full((2,),tick//7))
        u=f.publish(rows,r,q,e)
        raw=f.input_conditioner.raw_correction.clone()
        assert raw[0,0]<=previous[0,0]+1e-12
        torch.testing.assert_close(f.origin+f.reference,e.origin+r.double(),rtol=0,atol=1e-12)
        torch.testing.assert_close(f.orientation_reference,q.double(),rtol=0,atol=0)
        assert torch.isfinite(u).all()
        previous=raw
    assert raw[1,0]>raw[0,0]+.001


def test_no_contact_output_and_states_are_bitexact():
    a,ea,rows,q=setup();b,eb,_,_=setup()
    b.residual_conditioner=ContactCompensationLimit(lambda *args:torch.zeros(2,2,3))
    for tick in range(12):
        r=torch.tensor([[.2+.001*tick,.01,-.1],[.15,.02,-.05]])
        state={'ee_pos':ea.origin+r.double()-.003,'ee_orn':q}
        for f,e in [(a,ea),(b,eb)]:
            e.global_steps=tick;f.prepare(state,torch.zeros(2,dtype=torch.long))
        torch.testing.assert_close(a.publish(rows,r,q,ea),b.publish(rows,r,q,eb),rtol=0,atol=0)
        for field in ['integral','offset','filtered_error']:
            assert torch.equal(getattr(a.feedback,field),getattr(b.feedback,field))


def test_opposing_gripper_forces_do_not_cancel_and_tangent_is_preserved():
    f,e,rows,q=setup()
    forces=torch.tensor([[[20.,0,0],[-20.,0,0]],[[0.,0,0],[0.,0,0]]])
    limit=ContactCompensationLimit(lambda *args:forces)
    previous=torch.zeros(2,3,dtype=torch.float64)
    proposal=torch.tensor([[.003,.002,0],[.003,.002,0]],dtype=torch.float64)
    out=limit.constrain_raw_proposal(f,rows,e,proposal,previous,.25)
    assert out[0,0].abs()<1e-12
    assert out[0,1]==proposal[0,1]
    assert torch.equal(out[1],proposal[1])


def test_threshold_and_invalid_force_samples():
    f,e,rows,q=setup();forces=torch.tensor([[[-4.9,0,0]],[[float('nan'),0,0]]])
    limit=ContactCompensationLimit(lambda *args:forces)
    proposal=torch.full((2,3),.002,dtype=torch.float64)
    assert torch.equal(limit.constrain_raw_proposal(f,rows,e,proposal,torch.zeros_like(proposal),.25),proposal)


def test_oblique_reaction_cannot_redirect_compensation_toward_blocked_target():
    f,e,rows,q=setup()
    forces=torch.tensor([[[-6.,0,20.]],[[0.,0,0]]])
    limiter=ContactCompensationLimit(lambda *args:forces)
    f.residual_conditioner=limiter
    r=torch.tensor([[.2,.01,-.1],[.15,.02,-.05]])
    f.prepare({'ee_pos':e.origin+r.double()-torch.tensor([[.006,0,0]]),'ee_orn':q},torch.zeros(2,dtype=torch.long))
    f.publish(rows,r,q,e)
    assert f.feedback.offset[0,0]<=1e-10
    assert f.input_conditioner.raw_correction[0,0]<=1e-10
    # A pure Y correction is still tangent to both constraints.
    tangent=torch.tensor([[0.,.002,0.],[0.,.002,0.]],dtype=torch.float64)
    out=limiter.constrain_raw_proposal(f,rows,e,tangent,torch.zeros_like(tangent),.25)
    torch.testing.assert_close(out,tangent,rtol=0,atol=1e-12)


def test_numerical_fallback_keeps_the_contact_constraint():
    f,e,rows,q=setup();forces=torch.tensor([[[-20.,0,0]],[[0.,0,0]]])
    f.residual_conditioner=ContactCompensationLimit(lambda *args:forces)
    from gr00t.rl.tests.test_cartesian_conditioning import Model
    class Irregular(Model):
        def solve(self,rows,local,quaternion):
            t,s,g=super().solve(rows,local,quaternion)
            return t,torch.ones_like(s),g
    f.input_conditioner.model_factory=Irregular
    r=torch.tensor([[.2,.01,-.1],[.15,.02,-.05]])
    f.prepare({'ee_pos':e.origin+r.double()-.003,'ee_orn':q},torch.zeros(2,dtype=torch.long))
    f.publish(rows,r,q,e)
    assert f.input_conditioner.raw_correction[0,0]<=1e-12


@pytest.mark.parametrize('fallback',['retain','withdraw'])
def test_irregular_ik_fallback_cannot_withdraw_into_another_loaded_contact(fallback):
    f,e,rows,q=setup(numerical_fallback=fallback)
    forces=torch.tensor([[[20.,0,0]],[[0.,0,0]]])
    f.residual_conditioner=ContactCompensationLimit(lambda *args:forces)
    from gr00t.rl.tests.test_cartesian_conditioning import Model
    class Irregular(Model):
        def solve(self,rows,local,quaternion):
            t,s,g=super().solve(rows,local,quaternion)
            return t,torch.ones_like(s),g
    f.input_conditioner.model_factory=Irregular
    r=torch.tensor([[.2,.01,-.1],[.15,.02,-.05]])
    state={'ee_pos':e.origin+r.double()-.003,'ee_orn':q}
    f.prepare(state,torch.zeros(2,dtype=torch.long));f.publish(rows,r,q,e)
    f.input_conditioner.raw_correction[0,0]=.01
    e.global_steps+=1;f.prepare(state,torch.zeros(2,dtype=torch.long));f.publish(rows,r,q,e)
    assert f.input_conditioner.raw_correction[0,0]>=.01-1e-12


def test_gripper_provider_uses_fixed_link06_and_excludes_base_and_foot_forces():
    from gr00t.rl.robot_control.vwb_contact import VWBGripperContactForces
    provider=VWBGripperContactForces()
    env=SimpleNamespace(body_names=['base','link06','gripper_link','grippermover','foot'])
    forces=torch.arange(15.).reshape(1,5,3)
    out=provider(env,{'contact_forces_w':forces},torch.tensor([0]),torch.float64)
    torch.testing.assert_close(out,forces[:,[1,3]].double(),rtol=0,atol=0)


def test_gripper_provider_prefers_the_robot_boundary_finger_pair():
    from gr00t.rl.robot_control.vwb_contact import VWBGripperContactForces
    pair=torch.tensor([[[1.,2.,3.],[4.,5.,6.]],[[7.,8.,9.],[10.,11.,12.]]])
    state=dict(finger_contact_forces_w=pair,contact_forces_w=torch.zeros(2,5,3))
    out=VWBGripperContactForces()(SimpleNamespace(),state,torch.tensor([1]),torch.float64)
    torch.testing.assert_close(out,pair[1:].double(),rtol=0,atol=0)


@pytest.mark.parametrize('state,names',[
    ({},[]),
    ({'contact_forces_w':torch.zeros(1,1,3)},['gripperMover']),
    ({'contact_forces_w':torch.zeros(1,1,3)},['link06']),
    ({'finger_contact_forces_w':torch.zeros(1,1,3)},[]),
])
def test_missing_finger_measurement_is_not_treated_as_no_contact(state,names):
    from gr00t.rl.robot_control.vwb_contact import VWBGripperContactForces
    with pytest.raises(ValueError):
        VWBGripperContactForces()(SimpleNamespace(body_names=names),state,torch.tensor([0]),torch.float64)


@pytest.mark.parametrize('canonical',[False,True])
def test_seed14_press_reaction_reaches_limiter_from_the_actual_rigid_body_pair(canonical):
    # 20261216T233152430833, seed 14, PRESS_HANDLE frame 1040. The fixed
    # jaw's upward reaction was lost when link06 was classified as arm-only.
    from gr00t.rl.robot_control.vwb_contact import VWBGripperContactForces
    execution,env,rows,q=setup()
    pair=torch.tensor([[[-.328,-1.529,16.105],[12.402,6.597,-56.946]]],dtype=torch.float64)
    forces=torch.zeros(2,5,3,dtype=torch.float64)
    forces[0,1]=pair[0,0];forces[0,3]=pair[0,1]
    env.body_names=['base','link06','gripper_link','gripperMover','foot']
    execution.state={'contact_forces_w':forces}
    if canonical:
        execution.state['finger_contact_forces_w']=forces[:,[1,3]]
    proposal=torch.tensor([[-.61035156,-.36621094,-.61166286],[0,0,0]],dtype=torch.float64)/1000
    old=ContactCompensationLimit(lambda *args:forces[:,3:4])
    current=ContactCompensationLimit(VWBGripperContactForces())
    previous=torch.zeros_like(proposal)
    old_result=old.constrain_raw_proposal(execution,rows,env,proposal,previous,.25)
    result=current.constrain_raw_proposal(execution,rows,env,proposal,previous,.25)
    assert (old_result[0]*pair[0,0]).sum() < -1e-3
    assert torch.all((result[0]*pair[0]).sum(-1)>=-1e-10)
    torch.testing.assert_close(result[1],proposal[1],rtol=0,atol=0)
