"""Planned HI references, shared across tasks, are independent of live base errors."""
from types import SimpleNamespace
import math
import pytest
import torch

from gr00t.rl.robot_control.coupled_reference import CoupledPosePathBank, compile_hi_reference
from gr00t.rl.robot_control.cartesian_execution import CartesianFeedbackExecution
from gr00t.rl.robot_control.cartesian_conditioning import CartesianInputConditioner
from gr00t.rl.robot_control.execution import StageExecutionMixin
from gr00t.rl.robot_control.motion_math import _quat_multiply, _quat_conjugate, _yaw_quat
from gr00t.rl.robot_control.planning_geometry import _quat_rotate


@pytest.mark.parametrize('device', ['cpu', 'cuda'])
def test_compilation_uses_entire_planned_base_timeline_and_preserves_world_geometry(device):
    if device == 'cuda' and not torch.cuda.is_available():
        pytest.skip('CUDA unavailable')
    base=torch.tensor([[[2000.,-1000.,0.],[2000.1,-999.8,.4],[2000.2,-999.7,.8]],
                       [[0.,0.,-.5],[.1,.2,-.2],[.2,.3,.1]]],device=device,dtype=torch.float64)
    center=base.new_tensor([[.22,0,.7],[.22,0,.7]])
    ground=base.new_tensor([.3,0.])
    native=base.new_tensor([[[.3,.1,-.1],[.31,.09,-.11],[.32,.08,-.12]]]).expand(2,-1,-1)
    nq=_yaw_quat(base[...,2]*0+.15)
    rotation=_yaw_quat(base[...,2])
    origin=torch.cat((base[...,:2],ground[:,None,None].expand(-1,3,1)),-1)
    world=origin+_quat_rotate(rotation,native+center[:,None])
    world_q=_quat_multiply(rotation,nq)
    raw,q=compile_hi_reference(base,ground,center,world,world_q)
    torch.testing.assert_close(raw.double(),native,atol=2e-8,rtol=0)
    torch.testing.assert_close(q.double(),nq,atol=3e-8,rtol=0)
    reconstructed=origin+_quat_rotate(rotation,raw.double()+center[:,None])
    torch.testing.assert_close(reconstructed,world,atol=3e-8,rtol=0)
    bank=CoupledPosePathBank(3,3,device)
    rows=torch.tensor([2,0],device=device)
    bank.install_plan(rows,base,ground,center,world,world_q,torch.tensor([3,2],device=device))
    torch.testing.assert_close(bank.at(rows,torch.tensor([2,2],device=device))[0],raw[torch.arange(2,device=device),torch.tensor([2,1],device=device)])
    assert bank.length[1]==0
    bank.clear(rows[:1]);assert bank.length[2]==0 and bank.length[0]==2


class ForwardModel:
    """A passive rigid public transform followed by the lower trunk transform."""
    def __init__(self,env):
        self.env=env;self.J=torch.eye(6).expand(2,-1,-1)
    def goals(self,rows,local,quaternion,*,clip_input=True):
        if clip_input:local=local.clamp(-1.,1.)
        public=self.env.origin[rows,None]+_quat_rotate(self.env.rotation[rows,None],local+self.env.center[rows,None])
        # Keep a nonidentity forward transform to check it is never inverted.
        effective=public+public.new_tensor([0.,0.,.004])
        return effective,quaternion,public,torch.zeros(local.shape[:2],dtype=torch.bool)
    def solve(self,rows,local,quaternion):
        return torch.zeros(*local.shape[:2],6),torch.zeros(local.shape[:2]),self.goals(rows,local,quaternion)


def fixture(conditioned):
    env=SimpleNamespace(dt=.02,global_steps=0,origin=torch.zeros(2,3,dtype=torch.float64),
        rotation=torch.tensor([[1.,0,0,0.]],dtype=torch.float64).expand(2,-1).clone(),
        center=torch.tensor([[.22,0,.7]],dtype=torch.float64).expand(2,-1).clone(),
        teleop_arm_joint_control_mask=torch.zeros(2,dtype=torch.bool),
        teleop_world_ee_goal_orn_quat=torch.tensor([[1.,0,0,0.]]).expand(2,-1))
    env.get_goal_reference_origin=lambda:env.origin
    env.get_goal_reference_quat=lambda:env.rotation
    env.get_goal_center_offset_local=lambda:env.center
    control=StageExecutionMixin();control.env=env;control.arm_induced_pitch=torch.zeros(2)
    control.cartesian_execution=CartesianFeedbackExecution(2,'cpu',
        input_conditioner=CartesianInputConditioner(2,'cpu',ForwardModel) if conditioned else None)
    buffers=SimpleNamespace(ee_cart=torch.zeros(2,3),ee_quat=torch.zeros(2,4),
        ee_rpy=torch.zeros(2,3),ee_quat_enabled=torch.zeros(2,dtype=torch.bool),
        arm_joint_mode=torch.zeros(2,dtype=torch.bool),cartesian_execution=None)
    return env,control,buffers


@pytest.mark.parametrize('conditioned',[False,True])
def test_same_hi_measurement_and_reference_produce_same_commands_despite_base_tracking_error(conditioned):
    setups=[fixture(conditioned),fixture(conditioned)]
    rows=torch.arange(2)
    base=torch.zeros(2,40,3)
    base[:,:,0]=torch.linspace(0,.2,40)
    base[:,:,2]=torch.linspace(0,.3,40)
    native=torch.tensor([[[.2,.03,-.1]]]).expand(2,40,3)
    nq=_yaw_quat(base[...,2]*0+.15)
    center=setups[0][0].center
    world=torch.cat((base[...,:2].double(),torch.zeros(2,40,1)),-1)+_quat_rotate(_yaw_quat(base[...,2]).double(),native.double()+center[:,None])
    bank=CoupledPosePathBank(2,40,'cpu')
    bank.install_plan(rows,base,torch.zeros(2),center,world,_quat_multiply(_yaw_quat(base[...,2]),nq),torch.full((2,),40))
    immutable=bank.positions.clone()
    for tick in range(40):
        outputs=[];relative_q=[]
        for variant,(env,control,buffers) in enumerate(setups):
            env.global_steps=tick
            yaw=base[:,tick,2].double()+variant*.08*math.sin(1.7*tick)
            env.rotation[:]=_yaw_quat(yaw)
            env.origin[:,:2]=base[:,tick,:2].double()+variant*.04*math.sin(2.1*tick)
            measured=bank.positions[:,tick].double()-torch.tensor([[.004,-.002,.001]])
            state=dict(ee_pos=env.origin+_quat_rotate(env.rotation,measured+env.center),
                ee_orn=_quat_multiply(env.rotation,nq[:,tick].double()))
            control.cartesian_execution.prepare(state,torch.full((2,),tick//7))
            bank.index[:]=tick
            control.arm_trajectory(rows,bank,buffers,advance=False)
            outputs.append(buffers.ee_cart.clone())
            relative_q.append(_quat_multiply(_quat_conjugate(env.rotation),buffers.ee_quat.double()))
            execution=control.cartesian_execution
            torch.testing.assert_close(execution.reference,bank.positions[:,tick].double(),atol=0,rtol=0)
            assert execution.height_invariant.all()
        torch.testing.assert_close(outputs[0],outputs[1],atol=1e-7,rtol=0)
        torch.testing.assert_close(relative_q[0],relative_q[1],atol=1e-7,rtol=0)
        for field in ('offset','integral','filtered_error','previous_reference'):
            torch.testing.assert_close(getattr(setups[0][1].cartesian_execution.feedback,field),
                getattr(setups[1][1].cartesian_execution.feedback,field),atol=1e-7,rtol=0)
    torch.testing.assert_close(bank.positions,immutable,atol=0,rtol=0)
    assert setups[0][1].cartesian_execution.feedback.offset.abs().max()>.001


@pytest.mark.parametrize('automatic',[False,True])
def test_hi_mode_prevents_automatic_trunk_follow_in_forward_model(monkeypatch,automatic):
    from gr00t.rl.tests.test_vwb_input_model import environment
    from gr00t.rl.robot_control.vwb_input_model import VWBInputModel
    env=environment(monkeypatch)
    env.uses_goal_height_reference_mask=True
    env.cfg.env.teleop_auto_height_reference=automatic
    env.arm_mount_yaw_offset=0.
    import sys
    sdk=sys.modules['legged_gym.envs.manip_loco.manip_loco']
    sdk.cart2sphere=lambda p:torch.stack((p.norm(dim=-1),p[:,2]*0,torch.atan2(p[:,1],p[:,0])),-1)
    env.goal_height_follow_mask=torch.ones(2,dtype=torch.bool)
    env.teleop_ee_height_invariant_mask=torch.tensor([False,True])
    env.cfg.goal_ee.sphere_center=SimpleNamespace(trunk_follow_anchor='arm_base')
    env.arm_base_offset=env.arm_waist_offset=env.arm_shoulder_offset=env.ee_goal_center_offset
    model=VWBInputModel(env)
    local=torch.zeros(2,1,3);local[:,:,0]=-.4
    goals=model.goals(torch.arange(2),local,torch.tensor([1.,0,0,0.]).expand(2,1,4))
    assert goals[3].tolist()==[[True],[False]]


def test_native_handoff_keeps_hi_position_and_orientation_history_while_base_moves():
    env,control,buffers=fixture(False)
    execution=control.cartesian_execution;rows=torch.arange(2)
    execution.bypass(rows)
    reference=torch.tensor([[.2,.03,-.1]]).expand(2,-1)
    target_q=_yaw_quat(torch.full((2,),.4))
    previous=reference-.015
    previous_q=_yaw_quat(torch.zeros(2))
    for tick in range(30):
        env.rotation[:]=_yaw_quat(torch.full((2,),.1*math.sin(tick),dtype=torch.float64))
        env.origin[:,0]=.05*math.sin(tick)
        state=dict(ee_pos=env.origin+_quat_rotate(env.rotation,reference.double()+env.center),
            ee_orn=_quat_multiply(env.rotation,target_q.double()),
            ee_goal_cart_world=env.origin+_quat_rotate(env.rotation,previous.double()+env.center),
            ee_goal_orn_quat_world=previous_q)
        execution.prepare(state,torch.zeros(2,dtype=torch.long))
        control.arm_pose_target(rows,reference,target_q,buffers,frame='height_invariant')
        relative=_quat_multiply(_quat_conjugate(env.rotation),buffers.ee_quat.double())
        if tick==0:
            # First takeover sample retains the previous public input exactly.
            torch.testing.assert_close(buffers.ee_cart,previous,atol=1e-7,rtol=0)
            last_relative=relative.clone()
        else:
            angle=torch.atan2(relative[:,3],relative[:,0])*2
            previous_angle=torch.atan2(last_relative[:,3],last_relative[:,0])*2
            assert (angle-previous_angle).abs().max()<=.025+2e-7
            assert (angle-previous_angle).min()>=-2e-7
            assert (buffers.ee_cart-previous).abs().max()<=.0004+1e-7
            last_relative=relative.clone()
        previous=buffers.ee_cart.clone();previous_q=buffers.ee_quat.clone()
        torch.testing.assert_close(execution.reference,reference.double(),atol=0,rtol=0)


def test_implicit_hold_keeps_native_orientation_and_does_not_lock_old_world_pose():
    env,control,buffers=fixture(False)
    execution=control.cartesian_execution;rows=torch.arange(2)
    control.Stage=SimpleNamespace(SUCCESS=8,FAILURE=9);control.stage=torch.zeros(2,dtype=torch.int32)
    reference=torch.tensor([[.2,.03,-.1]]).expand(2,-1)
    q=_yaw_quat(torch.full((2,),.2))
    state=dict(ee_pos=env.origin+reference.double()+env.center,ee_orn=q)
    execution.prepare(state,torch.zeros(2,dtype=torch.long))
    control.arm_pose_target(rows,reference,q,buffers,frame='height_invariant')
    env.origin[:,0]+=.05;env.rotation[:]=_yaw_quat(torch.full((2,),.3,dtype=torch.float64))
    state=dict(ee_pos=env.origin+_quat_rotate(env.rotation,reference.double()+env.center),
        ee_orn=_quat_multiply(env.rotation,q.double()))
    execution.prepare(state,torch.zeros(2,dtype=torch.long))
    control.complete_cartesian_feedback(buffers)
    torch.testing.assert_close(buffers.ee_cart,reference,atol=1e-7,rtol=0)
    torch.testing.assert_close(_quat_multiply(_quat_conjugate(env.rotation),buffers.ee_quat.double()),q.double(),atol=1e-7,rtol=0)
    execution.annotate_reference(state,rows)
    assert state['ee_reference_height_invariant'].all()
    torch.testing.assert_close(state['ee_reference_cart_hi'],reference.double(),atol=0,rtol=0)
    torch.testing.assert_close(state['ee_reference_orn_quat_world'],state['ee_orn'],atol=1e-7,rtol=0)


def test_effective_observation_follows_hi_frame_after_a_base_step():
    env,control,buffers=fixture(True)
    execution=control.cartesian_execution;rows=torch.arange(2)
    reference=torch.tensor([[.2,.03,-.1]]).expand(2,-1)
    q=_yaw_quat(torch.full((2,),.2))
    state=dict(ee_pos=env.origin+reference.double()+env.center,ee_orn=q)
    execution.prepare(state,torch.zeros(2,dtype=torch.long))
    control.arm_pose_target(rows,reference,q,buffers,frame='height_invariant')
    conditioner=execution.input_conditioner
    forecast=conditioner.diagnostics['model_conditioned_position'].clone()
    domain=conditioner.diagnostics['model_conditioned_position_domain'].clone()
    env.origin[:,0]+=.1;env.rotation[:]=_yaw_quat(torch.full((2,),.3,dtype=torch.float64))
    expected=execution.domain_to_world(rows,domain)
    actual=conditioner.effective_position_world(execution,rows)
    torch.testing.assert_close(actual,expected,atol=0,rtol=0)
    assert (actual-forecast).norm(dim=-1).min()>.05
    torch.testing.assert_close(conditioner.diagnostics['model_conditioned_position'],forecast,atol=0,rtol=0)
    torch.testing.assert_close(execution.reference,reference.double(),atol=0,rtol=0)
