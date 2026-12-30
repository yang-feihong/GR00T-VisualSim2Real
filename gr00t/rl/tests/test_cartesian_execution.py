"""Task-independent publication, frame precision, handoff and timing contracts."""
from types import SimpleNamespace

import torch
import pytest

from gr00t.rl.robot_control.cartesian_execution import CartesianFeedbackExecution
from gr00t.rl.robot_control.execution import StageExecutionMixin


def setup(count=2, shift=0.):
    rows = torch.arange(count)
    origin = torch.tensor([[shift, -shift, .5]]).expand(count, -1).clone()
    q = torch.tensor([[1., 0, 0, 0]]).expand(count, -1).clone()
    center = torch.tensor([[.25, 0, .125]]).expand(count, -1).clone()
    env = SimpleNamespace(dt=.02, get_goal_reference_origin=lambda: origin,
        get_goal_reference_quat=lambda: q, get_goal_center_offset_local=lambda: center)
    state = dict(ee_pos=origin + center, ee_orn=q)
    control = CartesianFeedbackExecution(count, 'cpu')
    control.prepare(state, torch.zeros(count, dtype=torch.int64))
    return control, env, state, rows


def test_ideal_ee_is_identity_and_orientation_is_unmodified():
    f, env, state, rows = setup()
    ref = torch.zeros(2, 3)
    q = state['ee_orn'].clone()
    out = f.publish(rows, ref, q, env)
    torch.testing.assert_close(out, ref, rtol=0, atol=0)
    torch.testing.assert_close(q, state['ee_orn'], rtol=0, atol=0)
    assert f.publish_count.tolist() == [1, 1]


def test_large_world_translation_does_not_quantize_local_correction():
    a, env_a, state_a, rows = setup(shift=0.)
    b, env_b, state_b, _ = setup(shift=2048.)
    ref = torch.tensor([[.015625, 0, 0]]).expand(2, -1)
    for _ in range(30):
        x = a.publish(rows, ref, state_a['ee_orn'], env_a)
        y = b.publish(rows, ref, state_b['ee_orn'], env_b)
        torch.testing.assert_close(x, y, rtol=0, atol=0)
    assert (x-ref).abs().max() > .001


def test_legacy_inherited_correction_is_not_applied_twice():
    f, env, state, rows = setup()
    physical = torch.full((2, 3), .008)
    inherited = torch.full_like(physical, .020)
    raw = physical + inherited
    out = f.publish(rows, raw, state['ee_orn'], env, physical=physical)
    torch.testing.assert_close(f.feedback.filtered_error, torch.full_like(raw, .00375))
    torch.testing.assert_close(out, physical + f.feedback.offset)
    torch.testing.assert_close(f.command-f.reference, f.feedback.offset.double())


def test_motion_reset_is_sparse_and_does_not_advance_any_caller_reference():
    f, env, state, rows = setup()
    ref = torch.ones(2, 3)*.01
    for _ in range(30):f.publish(rows, ref, state['ee_orn'], env)
    keep = f.feedback.offset[1].clone()
    f.prepare(state, torch.tensor([1, 0]))
    assert f.publish_count.eq(0).all()
    original = ref.clone()
    f.publish(rows, ref, state['ee_orn'], env)
    assert f.feedback.offset[0].abs().max() >= keep.abs().max()
    assert f.feedback.offset[1].abs().max() >= keep.abs().max()
    torch.testing.assert_close(ref, original, rtol=0, atol=0)


def test_joint_output_bypasses_cartesian_compensation_and_invalidates_only_its_rows():
    f, env, state, rows = setup()
    f.publish(rows, torch.ones(2,3)*.01, state['ee_orn'], env)
    execution = StageExecutionMixin()
    execution.cartesian_execution = f
    buffers = SimpleNamespace(arm_joint_mode=torch.zeros(2,dtype=torch.bool),arm_joint=torch.zeros(2,6))
    target = torch.ones(1, 6)*.7
    execution.arm_joint_target(rows[:1], target, buffers)
    torch.testing.assert_close(buffers.arm_joint[:1], target, rtol=0, atol=0)
    assert buffers.arm_joint_mode.tolist()==[True, False]
    assert f.ready.tolist()==[False, True]


def test_rotated_input_frame_returns_correction_in_that_frame():
    f, env, state, rows = setup()
    q = torch.tensor([[2**-.5,0,0,2**-.5]]).expand(2,-1)
    env.get_goal_reference_quat=lambda:q
    env.get_goal_center_offset_local=lambda:torch.zeros(2,3)
    state['ee_pos']=env.get_goal_reference_origin().clone()
    f.prepare(state, torch.ones(2,dtype=torch.int64))
    ref=torch.tensor([[.008,0,0]]).expand(2,-1)
    out=f.publish(rows,ref,q,env)
    assert f.feedback.offset[:,1].min()>0
    assert f.feedback.offset[:,0].abs().max()<1e-8
    assert (out-ref)[:,0].min()>0
    assert (out-ref)[:,1:].abs().max()<1e-8


def test_implicit_hold_keeps_physical_reference_and_does_not_ratchet_commands():
    f, env, state, rows = setup()
    ref = torch.full((2,3), .008)
    q=state['ee_orn']
    incoming=f.publish(rows,ref,q,env)
    for _ in range(30):
        f.prepare(state,torch.zeros(2,dtype=torch.int64))
        raw,physical=f.held_targets(rows,incoming)
        incoming=f.publish(rows,raw.float(),q,env,physical=physical)
        torch.testing.assert_close(physical,ref.double(),rtol=0,atol=0)
        torch.testing.assert_close(raw,ref.double(),rtol=0,atol=0)
        torch.testing.assert_close(incoming,ref+f.feedback.offset)
    # A new caller-owned hold retains physical intent and controller state.
    last=incoming.clone()
    f.prepare(state,torch.ones(2,dtype=torch.int64))
    raw,physical=f.held_targets(rows,last)
    torch.testing.assert_close(raw,ref.double(),rtol=0,atol=0)
    incoming=f.publish(rows,raw.float(),q,env,physical=physical)
    f.prepare(state,torch.ones(2,dtype=torch.int64))
    raw2,physical2=f.held_targets(rows,incoming)
    torch.testing.assert_close(raw2,ref.double(),rtol=0,atol=0)
    torch.testing.assert_close(physical2,ref.double(),rtol=0,atol=0)


def test_stage_handoff_preserves_reference_and_command_independently():
    from gr00t.rl.robot_control.ee_commands import ee_command_start
    f, env, state, rows = setup()
    env.cartesian_execution = f
    ref = torch.full((2, 3), .008)
    for _ in range(50):
        old = f.publish(rows, ref, state['ee_orn'], env)
    physical = (f.origin + f.reference).clone()
    state['ee_goal_cart_world'] = f.origin + f.command
    state['ee_goal_orn_quat_world'] = state['ee_orn']
    state['arm_joint_control_mask'] = torch.zeros(2, dtype=torch.bool)
    start, _ = ee_command_start(state, rows, env)
    torch.testing.assert_close(start, physical)
    assert not torch.allclose(start, state['ee_goal_cart_world'])
    # The same stationary physical reference at a new phase is a normal
    # tracking tick: it cannot drop or double the accumulated feedback correction.
    prior = f.feedback.offset.clone()
    f.restart(rows)
    f.prepare(state, torch.ones(2, dtype=torch.int64))
    new = f.publish(rows, ref, state['ee_orn'], env)
    torch.testing.assert_close(f.origin + f.reference, physical)
    assert (new-old).abs().max() <= .02*env.dt+1e-7
    assert f.feedback.offset.abs().min() >= prior.abs().min()


def test_joint_handoff_discards_ee_bias_and_uses_measurement():
    from gr00t.rl.robot_control.ee_commands import ee_command_start
    f, env, state, rows = setup()
    env.cartesian_execution = f
    for _ in range(30):
        f.publish(rows, torch.full((2,3), .02), state['ee_orn'], env)
    state['ee_goal_cart_world'] = f.origin + f.command
    state['ee_goal_orn_quat_world'] = state['ee_orn']
    state['arm_joint_control_mask'] = torch.ones(2, dtype=torch.bool)
    f.disable(rows)
    start, _ = ee_command_start(state, rows, env)
    torch.testing.assert_close(start, state['ee_pos'].to(start))
    f.prepare(state, torch.ones(2, dtype=torch.int64))
    command = f.publish(rows, torch.zeros(2,3), state['ee_orn'], env)
    torch.testing.assert_close(command, torch.zeros_like(command),rtol=0,atol=0)


def test_ee_phase_handoff_reexpresses_reference_and_command_in_new_input_frame():
    """Changing input coordinates cannot change either physical EE signal."""
    import math
    from gr00t.rl.robot_control.motion_math import _quat_rotate_inverse
    from gr00t.rl.robot_control.planning_geometry import _quat_rotate

    a, ea, _, rows = setup(shift=2048.)
    b, eb, _, _ = setup(shift=2048.)
    world_q = torch.tensor([[1., 0., 0., 0.]], dtype=torch.float64).expand(2, -1)
    anchor = torch.tensor([[2048.25, -2048., .625]], dtype=torch.float64).expand(2, -1)
    previous = last_reference = None
    for tick in range(80):
        world_ref = anchor + torch.tensor([[.0001*tick, .00005*tick, 0.]], dtype=torch.float64)
        state = dict(ee_pos=world_ref-torch.tensor([[.004, -.002, .001]]), ee_orn=world_q)
        if tick == 40:
            # Rebase only the representation at an EE-to-EE phase boundary.
            origin = torch.tensor([[2047.9, -2048.15, .45]], dtype=torch.float64).expand(2, -1)
            frame = torch.tensor([[math.cos(.35), 0., 0., math.sin(.35)]], dtype=torch.float64).expand(2, -1)
            center = torch.tensor([[.12, -.03, .08]], dtype=torch.float64).expand(2, -1)
            eb.get_goal_reference_origin = lambda: origin
            eb.get_goal_reference_quat = lambda: frame
            eb.get_goal_center_offset_local = lambda: center
        published = []
        for execution, env, token in [(a, ea, 0), (b, eb, int(tick >= 40))]:
            execution.prepare(state, torch.full((2,), token, dtype=torch.int64))
            q = env.get_goal_reference_quat().double()
            o = env.get_goal_reference_origin().double()
            c = env.get_goal_center_offset_local().double()
            local = _quat_rotate_inverse(q, world_ref-o)-c
            command = execution.publish(rows, local, world_q, env)
            published.append(o+_quat_rotate(q, command+c))
            torch.testing.assert_close(execution.origin+execution.reference, world_ref, rtol=0, atol=1e-10)
            torch.testing.assert_close(execution.orientation_reference, world_q, rtol=0, atol=0)
        torch.testing.assert_close(published[0], published[1], rtol=0, atol=1e-9)
        torch.testing.assert_close(a.feedback.offset, b.feedback.offset, rtol=0, atol=1e-9)
        torch.testing.assert_close(a.feedback.integral, b.feedback.integral, rtol=0, atol=1e-9)
        if previous is not None:
            increment = published[1]-previous
            reference_increment = world_ref-last_reference
            # The input rebase cannot add a new command step to normal tracking.
            assert (increment-reference_increment).abs().max() <= .02*eb.dt+1e-9
        previous, last_reference = published[1].clone(), world_ref.clone()


def test_phase_labels_cannot_change_a_fixed_timed_trajectory_or_its_commands():
    """Same r(t), y(t) and history must produce the same u(t) across phases."""
    a, env_a, state_a, rows = setup()
    b, env_b, state_b, _ = setup()
    bias = torch.tensor([[.005, -.008, .012]]).expand(2, -1)
    for tick in range(200):
        t = tick*.02
        reference = torch.tensor([[.01*t, .01*torch.sin(torch.tensor(t)), -.005*t]]).expand(2,-1)
        measured = env_a.get_goal_reference_origin() + env_a.get_goal_center_offset_local() + reference - bias
        state_a['ee_pos'] = measured
        state_b['ee_pos'] = measured
        a.prepare(state_a, torch.zeros(2, dtype=torch.int64))
        b.prepare(state_b, torch.full((2,), tick//25, dtype=torch.int64))
        if tick % 25 == 0:
            b.restart(rows)
        expected = a.publish(rows, reference, state_a['ee_orn'], env_a)
        actual = b.publish(rows, reference, state_b['ee_orn'], env_b)
        torch.testing.assert_close(a.reference, b.reference, rtol=0, atol=0)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def test_unclipped_dispatch_does_not_mistake_body_motion_for_saturation():
    f, env, state, rows = setup()
    out = f.publish(rows, torch.full((2,3), .01), state['ee_orn'], env)
    integral = f.feedback.integral.clone()
    env.get_goal_reference_origin()[:,0] += .1
    f.accept_dispatched_local(rows, out, env.dt)
    torch.testing.assert_close(f.feedback.integral, integral, rtol=0, atol=0)


def test_downstream_clip_backcalculation_uses_the_publication_frame_and_sparse_rows():
    f, env, state, rows = setup()
    q = torch.tensor([[2**-.5,0,0,2**-.5]]).expand(2,-1)
    env.get_goal_reference_quat = lambda:q
    out = f.publish(rows, torch.full((2,3), .02), q, env)
    integral, offset, reference = (x.clone() for x in
        (f.feedback.integral, f.feedback.offset, f.reference))
    sent = out[:1].clone()
    sent[:,0] -= .01
    f.accept_dispatched_local(rows[:1], sent, env.dt)
    delta = torch.tensor([[0.,-.001,0.]])
    torch.testing.assert_close(f.feedback.integral[:1], integral[:1]+delta,atol=1e-8,rtol=0)
    torch.testing.assert_close(f.feedback.integral[1:], integral[1:],rtol=0,atol=0)
    torch.testing.assert_close(f.feedback.offset, offset,rtol=0,atol=0)
    torch.testing.assert_close(f.reference, reference,rtol=0,atol=0)


def test_clip_does_not_truncate_another_axes_existing_internal_slew_backlog():
    f, env, state, rows = setup()
    out=f.publish(rows,torch.full((2,3),.02),state['ee_orn'],env)
    f.feedback.integral[:,1]=.14
    sent=out.clone()
    sent[:,0]-=.01
    f.accept_dispatched_local(rows,sent,env.dt)
    torch.testing.assert_close(f.feedback.integral[:,1],torch.full((2,),.14),rtol=0,atol=0)


def test_motion_observation_uses_the_actual_processed_command():
    f, env, state, rows = setup()
    f.publish(rows,torch.full((2,3),.02),state['ee_orn'],env)
    sent=state['ee_pos']+.01
    f.record_dispatched_world(rows,sent)
    captured=[]
    f.feedback.observe=lambda *a,**kw:captured.append(kw['command_position'].clone())
    f.observe(rows,state['ee_pos'],f.origin+f.reference,env.dt)
    torch.testing.assert_close(captured[0],sent.double()-f.origin,rtol=0,atol=0)


def test_command_limit_is_not_a_physical_position_limit_and_leaves_no_windup():
    f, env, state, rows = setup()
    reference = torch.tensor([[.05,0,0]]).expand(2,-1).clone()
    bias = torch.tensor([[.02,0,0]]).expand(2,-1)
    for tick in range(300):
        if tick == 200:
            reference[:,0] = .02
        out = f.publish(rows, reference, state['ee_orn'], env)
        sent = out.clone()
        sent[:,0].clamp_(-.03,.03)
        f.accept_dispatched_local(rows, sent, env.dt)
        actual = sent+bias
        state['ee_pos'] = env.get_goal_reference_origin()+env.get_goal_center_offset_local()+actual
        if tick in (199,200,299):
            torch.testing.assert_close(actual,reference,atol=.0006,rtol=0)
    torch.testing.assert_close(f.feedback.offset[:,0],torch.full((2,),-.02),atol=.0006,rtol=0)


def test_actual_dispatch_is_acknowledged_once_and_model_commands_do_not_reuse_expert_state():
    from gr00t.rl.task_runtime import BatchedTaskLoop
    f, env, state, rows = setup()
    out = f.publish(rows, torch.full((2,3), .02), state['ee_orn'], env)
    env.num_envs, env.num_actions, env.device = 2, 3, torch.device('cpu')
    env.teleop_arm_joint_control_mask = torch.zeros(2,dtype=torch.bool)
    env.curr_ee_goal_cart = out.clone()
    env._clip_teleop_targets = lambda:env.curr_ee_goal_cart.clamp_(max=.01)
    env._update_effective_teleop_inputs = lambda **kwargs:None
    goal = lambda:env.get_goal_reference_origin()+env.get_goal_center_offset_local()+env.curr_ee_goal_cart
    runner = SimpleNamespace(env=env,step_once=lambda:dict(
        state=dict(state,ee_goal_cart_world=goal(),ee_goal_orn_quat_world=state['ee_orn'],
                   arm_joint_control_mask=env.teleop_arm_joint_control_mask.clone()),
        low_level_action=torch.zeros(2,3)))
    loop=BatchedTaskLoop(runner,[0,1],max_steps=3,success_stage=99,failure_stage=98)
    buffers=SimpleNamespace(flush=lambda env:None,cartesian_execution=f)
    loop.publish(buffers)
    assert buffers.cartesian_execution is None
    loop._tick_open=True
    result=loop.step()
    assert f.dispatched_ready.all()
    torch.testing.assert_close(f.origin+f.dispatched_command,goal().double())
    assert result['state']['ee_reference_valid'].all()
    torch.testing.assert_close(result['state']['ee_reference_cart_world'],f.origin+f.reference)
    integral=f.feedback.integral.clone()
    sent=f.dispatched_command.clone()
    # A subsequent model-controlled tick has no expert publication marker.
    env.curr_ee_goal_cart.fill_(.5)
    loop.publish(buffers)
    loop._tick_open=True
    result=loop.step()
    torch.testing.assert_close(f.feedback.integral,integral,rtol=0,atol=0)
    torch.testing.assert_close(f.dispatched_command,sent,rtol=0,atol=0)
    assert not result['state']['ee_reference_valid'].any()
    from gr00t.rl.robot_control.ee_commands import ee_command_start
    env.cartesian_execution=f
    position,_=ee_command_start(result['state'],rows,env)
    torch.testing.assert_close(position,result['state']['ee_goal_cart_world'])


def test_environment_free_planners_continue_physical_intent_and_preserve_actual_action():
    from gr00t.rl.robot_control.ee_commands import ee_command_start,ee_command_route_state
    f,env,state,rows=setup()
    for _ in range(50):
        f.publish(rows,torch.full((2,3),.02),state['ee_orn'],env)
    state['root_states']=torch.zeros(2,13)
    state['ee_goal_cart_world']=f.origin+f.command
    state['ee_goal_orn_quat_world']=state['ee_orn'].clone()
    state['arm_joint_control_mask']=torch.tensor([False,True])
    actual_action=state['ee_goal_cart_world'].clone()
    f.annotate_reference(state,rows[:1])
    # Pure joint-grasp/pull-insertion planners do not receive an env object.
    position,orientation=ee_command_start(state,rows)
    torch.testing.assert_close(position[:1],(f.origin+f.reference)[:1])
    torch.testing.assert_close(position[1:],state['ee_pos'][1:].to(position))
    assert not torch.equal(position[:1],actual_action[:1])
    torch.testing.assert_close(state['ee_goal_cart_world'],actual_action,rtol=0,atol=0)
    route=ee_command_route_state(state,rows)
    torch.testing.assert_close(route['ee_pos'],position)
    host={k:v.numpy().copy() for k,v in state.items()}
    host_position,_=ee_command_start(host,rows)
    torch.testing.assert_close(host_position,position)


def test_reference_state_requires_an_explicit_validity_contract():
    from gr00t.rl.robot_control.ee_commands import ee_command_start
    f,env,state,rows=setup()
    state['ee_goal_cart_world']=state['ee_pos'].clone()
    state['ee_goal_orn_quat_world']=state['ee_orn'].clone()
    state['ee_reference_cart_world']=state['ee_pos'].clone()
    with pytest.raises(ValueError,match='ee_reference_valid'):
        ee_command_start(state,rows)
    del state['ee_reference_cart_world']
    state['ee_reference_valid']=torch.ones(2,dtype=torch.bool)
    with pytest.raises(ValueError,match='ee_reference_cart_world'):
        ee_command_start(state,rows)


def test_stall_projection_uses_physical_goal_with_original_window_and_thresholds():
    from types import SimpleNamespace
    from gr00t.rl.robot_control.cartesian_motion import CartesianMotionFeedback
    rows=torch.tensor([0]);q=torch.tensor([[1.,0,0,0]])
    physical=torch.zeros(1,3,dtype=torch.float64)
    execution=CartesianFeedbackExecution(1,'cpu',input_conditioner=SimpleNamespace(
        effective_position_world=lambda execution,rows:physical[rows]))
    raw=CartesianMotionFeedback(1,'cpu')
    axis=torch.tensor([[1.,0,0]])
    for feedback in [execution.feedback,raw]:
        feedback.begin(rows,torch.zeros(1,3),q,axis=axis)
    execution.dispatched_ready[:]=True
    execution.dispatched_command[:,0]=.08
    reference=torch.tensor([[.02,0,0]],dtype=torch.float64)
    for tick in range(90):
        # Lateral movement resets the independent no-motion gate. Raw u is
        # virtual overdrive here; the actual actuator goal makes no axial push.
        actual=torch.tensor([[0.,.002 if tick%2 else -.002,0.]])
        corrected=execution.observe(rows,actual,reference,.02,q,q)
        original=raw.observe(rows,actual,reference,.02,q,q,
            command_position=execution.dispatched_command)
        if tick<74:
            assert not original.any()
        assert not corrected.any()
    assert raw.axial_blocked.item() and not execution.feedback.axial_blocked.item()
    assert raw.still_steps.item()==execution.feedback.still_steps.item()==0
    # The real published command is retained for recording and provenance.
    assert execution.dispatched_command[0,0]==.08
