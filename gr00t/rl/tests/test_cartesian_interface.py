"""Algorithm-independent publication/observation interface acceptance."""
from types import SimpleNamespace
import torch
import pytest

from gr00t.rl.robot_control.cartesian_motion import CartesianMotionFeedback, CartesianFeedbackConfig
from gr00t.rl.task_runtime import BatchedTaskLoop
from gr00t.rl.tests.test_cartesian_execution import setup


class FeedbackProbe(CartesianMotionFeedback):
    """Observe interface events without changing the verified position law."""
    def __init__(self, count):
        super().__init__(count, 'cpu', config=CartesianFeedbackConfig(derivative_gain_s=.04))
        self.samples = torch.zeros(count, dtype=torch.int64)
        self.sent = torch.zeros(count, 3, dtype=torch.float64)
        self.measured = torch.zeros_like(self.sent)

    def observe_response(self, rows, sent, actual, valid, dt):
        selected = rows[valid]
        self.samples[selected] += 1
        self.sent[selected] = sent[valid]
        self.measured[selected] = actual[valid]


def test_motion_gates_never_advance_step_observation_and_missing_dispatch_is_invalid():
    execution, env, state, rows = setup()
    probe = FeedbackProbe(2)
    execution.feedback = probe
    execution.publish(rows, torch.zeros(2, 3), state['ee_orn'], env)
    execution.observe_dispatched_response(rows, state, env.dt)
    assert not probe.samples.any()
    for _ in range(3):
        execution.observe(rows, state['ee_pos'], state['ee_pos'], env.dt,
                          state['ee_orn'], state['ee_orn'])
    assert not probe.samples.any()
    sent = state['ee_pos'].double()+.007
    execution.record_dispatched_world(rows, sent)
    execution.observe_dispatched_response(rows, state, env.dt)
    assert probe.samples.tolist() == [1, 1]
    torch.testing.assert_close(probe.sent, sent-execution.origin)
    torch.testing.assert_close(probe.measured, state['ee_pos'].double()-execution.origin)


def test_runtime_uses_post_physics_state_and_dispatched_command_once():
    events = []
    env = SimpleNamespace(num_envs=2, device='cpu', num_actions=18, dt=.02)
    rows = torch.arange(2)
    actual = torch.tensor([[.1, .2, .3], [.2, .1, .4]])
    raw = actual+.007
    execution = SimpleNamespace(
        record_dispatched_world=lambda rr, u: events.append(('input', u.clone())),
        observe_dispatched_response=lambda rr, state, dt: events.append(('observe', state['ee_pos'].clone())),
        annotate_reference=lambda state, rr: events.append(('annotate', None)))
    def step():
        events.append(('physics', None))
        return dict(state=dict(ee_pos=actual, ee_goal_cart_world=raw), low_level_action=torch.zeros(2, 18))
    loop = BatchedTaskLoop(SimpleNamespace(env=env, step_once=step), [1, 2],
                           max_steps=1, success_stage=9, failure_stage=10)
    loop._tick_open = True
    loop._cartesian_pending = execution, rows
    loop.step()
    assert [x[0] for x in events] == ['physics', 'input', 'observe', 'annotate']
    torch.testing.assert_close(events[1][1], raw)
    torch.testing.assert_close(events[2][1], actual)
    with pytest.raises(RuntimeError):
        loop.step()


def test_ee_handoff_retains_estimate_and_frame_joint_reentry_resets_only_selected_row():
    execution, env, state, rows = setup()
    probe = FeedbackProbe(2)
    execution.feedback = probe
    target = torch.full((2, 3), .01)
    execution.publish(rows, target, state['ee_orn'], env)
    for _ in range(30):execution.publish(rows, target, state['ee_orn'], env)
    estimate = probe.integral.clone()
    frame = execution.origin.clone()
    execution.prepare(state, torch.ones(2, dtype=torch.int64))
    execution.publish(rows, target, state['ee_orn'], env)
    assert (probe.integral-estimate).abs().max() < .001
    torch.testing.assert_close(execution.origin, frame, atol=0, rtol=0)
    keep = probe.integral[1].clone()
    execution.disable(rows[:1])
    assert not execution.ready[0] and execution.ready[1]
    execution.prepare(state, torch.full((2,), 2, dtype=torch.int64))
    execution.publish(rows[:1], torch.zeros(1, 3), state['ee_orn'][:1], env)
    assert probe.integral[0].eq(0).all()
    torch.testing.assert_close(probe.integral[1], keep, atol=0, rtol=0)


def test_partial_runtime_publication_excludes_joint_and_unpublished_rows():
    execution, env, state, rows = setup(count=3)
    probe = FeedbackProbe(3)
    execution.feedback = probe
    execution.publish(rows[:2], torch.zeros(2, 3), state['ee_orn'][:2], env)
    execution.disable(rows[1:2])
    env.num_envs, env.device, env.num_actions = 3, 'cpu', 18
    env.teleop_arm_joint_control_mask = torch.tensor([False, True, False])
    env.curr_ee_goal_cart = torch.zeros(3, 3)
    env._clip_teleop_targets = lambda: None
    env._update_effective_teleop_inputs = lambda **kwargs: None
    observed = state['ee_pos'].double()+.001
    sent = state['ee_pos'].double()+.004
    def step():
        assert not probe.samples.any()
        return dict(state=dict(ee_pos=observed, ee_goal_cart_world=sent),
                    low_level_action=torch.zeros(3, 18))
    loop = BatchedTaskLoop(SimpleNamespace(env=env, step_once=step), [1, 2, 3],
                           max_steps=1, success_stage=9, failure_stage=10)
    loop._tick_open = True
    loop.publish(SimpleNamespace(cartesian_execution=execution, flush=lambda current: None))
    loop.step()
    assert probe.samples.tolist() == [1, 0, 0]
    torch.testing.assert_close(probe.sent[0], sent[0]-execution.origin[0])
    torch.testing.assert_close(probe.measured[0], observed[0]-execution.origin[0])


def test_shared_factory_preserves_explicit_algorithm_configuration(monkeypatch):
    from gr00t.rl.robot_control import vwb_input_model
    from gr00t.rl.robot_control.vwb_execution import make_vwb_cartesian_execution
    config = CartesianFeedbackConfig(derivative_gain_s=0., integral_gain=.8)
    monkeypatch.setattr(vwb_input_model, 'VWBInputModelFactory', lambda *a, **kw: lambda env: None)
    e = make_vwb_cartesian_execution(SimpleNamespace(device='cpu'), 2, config=config, inverse_filter_s=0.)
    assert e.feedback.config is config
    assert e.input_conditioner.command_mapper is None
