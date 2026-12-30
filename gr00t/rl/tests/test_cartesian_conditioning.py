"""Public conditioning interface: phase continuity, physical ACK and joint bypass."""
import math
from types import SimpleNamespace
import torch,pytest
from gr00t.rl.robot_control.cartesian_execution import CartesianFeedbackExecution
from gr00t.rl.robot_control.planning_geometry import _quat_rotate

from gr00t.rl.robot_control import cartesian_conditioning
from gr00t.rl.robot_control.cartesian_conditioning import CartesianInputConditioner
core=vars(cartesian_conditioning)


def test_antiwindup_uses_physical_frame_with_rotation():
    q=torch.tensor([[math.cos(.2),0,0,math.sin(.2)]],dtype=torch.float64)
    lost=torch.tensor([[.01,0.,0.]],dtype=torch.float64)
    result=core['backcalculate'](torch.zeros(1,3),_quat_rotate(q,lost),dt=.02,tau=.2,limit=.12)
    torch.testing.assert_close(result,.1*_quat_rotate(q,lost).float())
    assert result[0,1]>0


class Model:
    def __init__(self,env):
        self.env=env;self.root=env.origin.clone();self.filtered_position=self.root.clone();self.filtered_position[:,2]-=.004
        self.correction=env.correction.clone();self.J=torch.eye(6).expand(2,-1,-1)
    def goals(self,rows,local,quaternion,*,clip_input=True):
        n,k=local.shape[:2]
        if clip_input:local=local.clamp(-self.env.clip,self.env.clip)
        world=self.env.origin[rows,None]+local.double()
        cq=self.correction[rows,None].expand(n,k,4)
        p=self.root[rows,None]+_quat_rotate(cq.reshape(-1,4),(world-self.filtered_position[rows,None]).reshape(-1,3)).reshape(n,k,3)
        return p,quaternion,world,torch.zeros(n,k,dtype=torch.bool)
    def solve(self,rows,local,quaternion):
        n,k=local.shape[:2]
        return torch.zeros(n,k,6),torch.zeros(n,k),self.goals(rows,local,quaternion)


def setup(shift=0., *, numerical_fallback="retain"):
    origin=torch.tensor([[shift,0.,.5],[shift+1.,0.,.5]],dtype=torch.float64)
    q=torch.tensor([[1.,0,0,0.]]).expand(2,-1).clone()
    angle=.025;cq=torch.tensor([[math.cos(angle/2),0.,math.sin(angle/2),0.]],dtype=torch.float64).expand(2,-1).clone()
    env=SimpleNamespace(origin=origin,correction=cq,dt=.02,global_steps=0,teleop_world_ee_goal_orn_quat=q,clip=10.,
        get_goal_reference_origin=lambda:origin,get_goal_reference_quat=lambda:q.double(),get_goal_center_offset_local=lambda:torch.zeros(2,3,dtype=torch.float64))
    shapes={'model_conditioned_position':(3,),'model_conditioned_quaternion':(4,),'model_public_position':(3,),'model_joint_target':(6,),'model_jacobian':(6,6)}
    env._diagnosis_model_forecast={k:torch.zeros(2,*v) for k,v in shapes.items()}
    for k in ['model_forecast_valid','ik_guard_no_safe_candidate','ik_guard_applied']:env._diagnosis_model_forecast[k]=torch.zeros(2,dtype=torch.bool)
    for k in ['ik_guard_fraction','ik_guard_proposed_kkt','ik_guard_selected_kkt']:env._diagnosis_model_forecast[k]=torch.zeros(2)
    env._diagnosis_model_forecast['ik_guard_candidate_kind']=torch.zeros(2,dtype=torch.int32)
    conditioner=CartesianInputConditioner(
        2, 'cpu', Model, numerical_fallback=numerical_fallback)
    f=CartesianFeedbackExecution(2,'cpu',input_conditioner=conditioner);rows=torch.arange(2)
    return f,env,rows,q


@pytest.mark.parametrize('shift',[0.,2000.])
def test_phase_labels_cannot_change_dual_frame_command_and_reference(shift):
    a,ea,rows,q=setup(shift);b,eb,_,_=setup(shift)
    prev=None
    for tick in range(100):
        r=torch.tensor([[.2+.0001*tick,.01,-.1],[.15+.0001*tick,.02,-.05]])
        state={'ee_pos':ea.origin+r.double()-torch.tensor([[.003,0.,0.]]),'ee_orn':q}
        for f,e,token in [(a,ea,0),(b,eb,tick//7)]:
            e.global_steps=tick;f.prepare(state,torch.full((2,),token,dtype=torch.int64))
        if tick%7==0:b.restart(rows)
        ua=a.publish(rows,r,q,ea);ub=b.publish(rows,r,q,eb)
        torch.testing.assert_close(ua,ub,rtol=0,atol=0)
        torch.testing.assert_close(a.origin+a.reference,ea.origin+r.double(),rtol=0,atol=1e-12)
        torch.testing.assert_close(a.orientation_reference,q.double(),rtol=0,atol=0)
        assert a.publish_count.tolist()==[1,1]
        if prev is not None:assert (a.input_conditioner.raw_correction-prev).abs().max()<=.005+1e-12
        prev=a.input_conditioner.raw_correction.clone()
        if tick>3:
            p=a.input_conditioner.model.goals(rows,ua[:,None],q[:,None])[0][:,0]
            torch.testing.assert_close(ea.origin+ua.double(),ea.origin+r.double()+a.feedback.offset.double(),rtol=0,atol=1e-7)
            assert (p-ea.origin-ua.double()).abs().max()>.001
    torch.testing.assert_close(a.input_conditioner.raw_correction,a.feedback.offset.double(),rtol=0,atol=1e-7)


def test_actual_clip_backcalculation_rotates_into_conditioned_frame():
    f,e,rows,q=setup();ref=torch.tensor([[.2,.01,-.1],[.15,.02,-.05]])
    state={'ee_pos':e.origin+ref.double(),'ee_orn':q};f.prepare(state,torch.zeros(2,dtype=torch.int64))
    u=f.publish(rows,ref,q,e);before=f.feedback.integral.clone();history=f.input_conditioner.raw_correction.clone()
    actual=u[:1].clone();actual[:,0]-=.01
    # Extra downstream loss, deliberately outside the model's input limits.
    difference=(actual-u[:1]).double()
    expected=core['backcalculate'](before[:1],_quat_rotate(e.correction[:1],difference),dt=e.dt,tau=f.feedback.config.anti_windup_s,limit=f.feedback.config.correction_limit_m)
    f.accept_dispatched_local(rows[:1],actual,e.dt)
    torch.testing.assert_close(f.feedback.integral[:1],expected,atol=1e-8,rtol=0)
    torch.testing.assert_close(f.feedback.integral[1:],before[1:],rtol=0,atol=0)
    torch.testing.assert_close(f.input_conditioner.raw_correction[:1],history[:1]+difference,rtol=0,atol=0)
    assert (f.feedback.integral[0,2]-before[0,2]).abs()>1e-6


def test_input_clip_already_predicted_is_not_counted_twice():
    f,e,rows,q=setup();e.clip=.1;ref=torch.tensor([[.2,.01,-.1],[.15,.02,-.05]])
    state={'ee_pos':e.origin+ref.double(),'ee_orn':q};f.prepare(state,torch.zeros(2,dtype=torch.int64))
    u=f.publish(rows,ref,q,e);before=f.feedback.integral.clone()
    model=f.input_conditioner.model
    clipped=model.goals(rows,ref[:,None],q[:,None])[0][:,0]
    unclipped=model.goals(rows,ref[:,None],q[:,None],clip_input=False)[0][:,0]
    expected=core['backcalculate'](torch.zeros_like(before),clipped-unclipped,
        dt=e.dt,tau=f.feedback.config.anti_windup_s,limit=f.feedback.config.correction_limit_m)
    torch.testing.assert_close(before,expected,rtol=0,atol=1e-8)
    assert before[:,0].lt(0).all()
    f.accept_dispatched_local(rows,u.clamp(-e.clip,e.clip),e.dt)
    torch.testing.assert_close(f.feedback.integral,before,rtol=0,atol=0)


def test_joint_mode_invalidates_raw_history_without_resetting_other_rows():
    f,e,rows,q=setup();ref=torch.tensor([[.2,.01,-.1],[.15,.02,-.05]])
    e.correction[:]=torch.tensor([math.cos(.1),0.,math.sin(.1),0.],dtype=torch.float64)
    state={'ee_pos':e.origin+ref.double()-.04,'ee_orn':q}
    for tick in range(30):
        e.global_steps=tick;f.prepare(state,torch.zeros(2,dtype=torch.int64));f.publish(rows,ref,q,e)
    old=f.input_conditioner.raw_correction.clone();assert old[0].abs().max()>.005
    f.disable(rows[:1]);e.global_steps+=1;f.prepare(state,torch.ones(2,dtype=torch.int64));f.publish(rows,ref,q,e)
    assert f.input_conditioner.raw_correction[0].abs().max()<=.005+1e-12
    assert (f.input_conditioner.raw_correction[1]-old[1]).abs().max()<=.005+1e-12


def test_no_numerically_safe_candidate_reports_failure_without_retiming(monkeypatch):
    original=Model.solve
    def bad(self,rows,local,quaternion):
        targets,scores,goals=original(self,rows,local,quaternion)
        return targets,torch.ones_like(scores),goals
    monkeypatch.setattr(Model,'solve',bad)
    f,e,rows,q=setup();ref=torch.tensor([[.2,.01,-.1],[.15,.02,-.05]])
    state={'ee_pos':e.origin+ref.double(),'ee_orn':q};f.prepare(state,torch.zeros(2,dtype=torch.int64))
    output=f.publish(rows,ref,q,e)
    assert f.input_conditioner.diagnostics['ik_guard_no_safe_candidate'].all()
    torch.testing.assert_close(output,ref,rtol=0,atol=0)
    torch.testing.assert_close(f.origin+f.reference,e.origin+ref.double(),rtol=0,atol=1e-12)
    assert f.publish_count.tolist()==[1,1]


def test_withdrawal_is_bounded_row_local_and_independent_of_phase_labels(monkeypatch):
    original = Model.solve

    def irregular_first_row(self, rows, local, quaternion):
        targets, scores, goals = original(self, rows, local, quaternion)
        if getattr(self.env, 'irregular', False):
            scores = torch.where((rows == 0)[:, None], torch.ones_like(scores), scores)
        return targets, scores, goals

    monkeypatch.setattr(Model, 'solve', irregular_first_row)
    setups = [setup(numerical_fallback=policy)
              for policy in ['retain', 'withdraw', 'withdraw']]
    initial = torch.tensor([[.03, -.04, .02], [.01, .02, -.01]], dtype=torch.float64)
    previous = initial.clone()
    for tick in range(12):
        reference = torch.tensor([[.2 + tick*.0001, .01, -.1], [.15, .02, -.05]])
        outputs = []
        for index, (execution, env, rows, quaternion) in enumerate(setups):
            env.global_steps = tick
            env.irregular = tick > 0
            state = {'ee_pos': env.origin + reference.double(), 'ee_orn': quaternion}
            token = tick//2 if index == 2 else 0
            execution.prepare(state, torch.full((2,), token, dtype=torch.int64))
            execution.transverse_speed[0] = .005
            outputs.append(execution.publish(rows, reference, quaternion, env))
            torch.testing.assert_close(execution.origin + execution.reference,
                                       env.origin + reference.double(), atol=1e-12, rtol=0)
            torch.testing.assert_close(execution.orientation_reference,
                                       quaternion.double(), atol=0, rtol=0)
            assert execution.publish_count.tolist() == [1, 1]
            if tick == 0:
                execution.input_conditioner.raw_correction.copy_(initial)
        if tick == 0:
            continue
        retained, withdrawn, partitioned = [s[0] for s in setups]
        torch.testing.assert_close(outputs[0][1], outputs[1][1], atol=0, rtol=0)
        torch.testing.assert_close(outputs[1], outputs[2], atol=0, rtol=0)
        torch.testing.assert_close(retained.input_conditioner.raw_correction[0],
                                   initial[0], atol=0, rtol=0)
        current = withdrawn.input_conditioner.raw_correction
        assert current[0].norm() < previous[0].norm()
        assert (current[0] - previous[0]).abs().max() <= .005 + 1e-12
        assert (current[0] - previous[0])[:2].norm() <= .0001 + 1e-10
        assert current.abs().max() <= .12
        assert withdrawn.input_conditioner.diagnostics['ik_guard_no_safe_candidate'].tolist() == [True, False]
        for name in ['offset', 'integral', 'filtered_error']:
            torch.testing.assert_close(getattr(withdrawn.feedback, name),
                                       getattr(partitioned.feedback, name), atol=0, rtol=0)
        previous = current.clone()


def test_invalid_numerical_fallback_is_rejected():
    with pytest.raises(ValueError, match='Unknown numerical fallback'):
        CartesianInputConditioner(2, 'cpu', Model, numerical_fallback='wait')


def test_effective_observation_goal_includes_actual_clip_and_expires_next_tick():
    f,e,rows,q=setup(shift=2000.)
    ref=torch.tensor([[.2,.01,-.1],[.15,.02,-.05]])
    state={'ee_pos':e.origin+ref.double(),'ee_orn':q}
    f.prepare(state,torch.zeros(2,dtype=torch.int64))
    requested=f.publish(rows,ref,q,e)
    conditioner=f.input_conditioner
    forecast=conditioner.diagnostics['model_conditioned_position'].clone()
    torch.testing.assert_close(conditioner.effective_position_world(f,rows),forecast,rtol=0,atol=0)
    actual=requested[:1].clone();actual[:,0]-=.01
    expected=conditioner.model.goals(rows[:1],actual[:,None],q[:1,None])[0][:,0]
    f.accept_dispatched_local(rows[:1],actual,e.dt)
    observed=conditioner.effective_position_world(f,rows)
    torch.testing.assert_close(observed[:1],expected,rtol=0,atol=0)
    torch.testing.assert_close(observed[1:],forecast[1:],rtol=0,atol=0)
    # Keep the request forecast separate from the actual dispatch observation.
    torch.testing.assert_close(conditioner.diagnostics['model_conditioned_position'],forecast,rtol=0,atol=0)
    e.global_steps+=1
    f.prepare(state,torch.zeros(2,dtype=torch.int64));f.publish(rows,ref,q,e)
    torch.testing.assert_close(conditioner.effective_position_world(f,rows),
        conditioner.diagnostics['model_conditioned_position'],rtol=0,atol=0)


@pytest.mark.parametrize('shift', [0., 2000.])
def test_changing_trunk_transform_does_not_create_input_bias(shift):
    execution, env, rows, q = setup(shift)
    reference = torch.tensor([[.2, .01, -.1], [.15, .02, -.05]])
    for tick in range(40):
        env.global_steps = tick
        angle = .15 * math.sin(tick)
        env.correction[:] = torch.tensor(
            [math.cos(angle/2), 0., math.sin(angle/2), 0.], dtype=torch.float64)
        state = dict(ee_pos=env.origin+reference.double(), ee_orn=q)
        execution.prepare(state, torch.full((2,), tick//4, dtype=torch.int64))
        actual = execution.publish(rows, reference, q, env)
        torch.testing.assert_close(actual, reference, atol=0, rtol=0)
        assert execution.input_conditioner.raw_correction.eq(0).all()
        assert execution.feedback.integral.eq(0).all()
        effective = execution.input_conditioner.effective_position_world(execution, rows)
        expected = execution.input_conditioner.model.goals(rows, actual[:, None], q[:, None])[0][:, 0]
        torch.testing.assert_close(effective, expected, atol=0, rtol=0)
        assert (effective-env.origin-reference.double()).abs().max() > .001


@pytest.mark.parametrize('height_invariant', [False, True])
def test_actual_clip_accepts_float32_world_forecast_in_float64_domain(monkeypatch, height_invariant):
    original = Model.goals
    def float32_goals(self, *args, **kwargs):
        position, quaternion, world, clipped = original(self, *args, **kwargs)
        return position.float(), quaternion, world, clipped
    monkeypatch.setattr(Model, 'goals', float32_goals)
    f, env, rows, q = setup(shift=2000.)
    reference = torch.tensor([[.2, .01, -.1], [.15, .02, -.05]])
    state = dict(ee_pos=env.origin+reference.double(), ee_orn=q)
    f.prepare(state, torch.zeros(2, dtype=torch.int64))
    f.height_invariant[:] = height_invariant
    requested = f.publish(rows, reference, q, env)
    conditioner = f.input_conditioner
    forecast = conditioner.effective_position_world(f, rows).clone()
    assert conditioner.diagnostics['model_conditioned_position'].dtype == torch.float32
    assert conditioner.diagnostics['model_conditioned_position_domain'].dtype == torch.float64
    actual = requested[:1].clone(); actual[:, 0] -= .01
    expected_world = conditioner.model.goals(rows[:1], actual[:, None], q[:1, None])[0][:, 0]
    expected_domain = f.domain_from_world(rows[:1], expected_world)
    integral = f.feedback.integral.clone()
    f.accept_dispatched_local(rows[:1], actual, env.dt)
    assert conditioner._effective_clip_position.dtype == torch.float64
    torch.testing.assert_close(conditioner._effective_clip_position[:1], expected_domain, rtol=0, atol=0)
    observed = conditioner.effective_position_world(f, rows)
    torch.testing.assert_close(observed[:1], f.domain_to_world(rows[:1], expected_domain), rtol=0, atol=0)
    torch.testing.assert_close(observed[1:], forecast[1:], rtol=0, atol=0)
    torch.testing.assert_close(f.feedback.integral[1:], integral[1:], rtol=0, atol=0)
