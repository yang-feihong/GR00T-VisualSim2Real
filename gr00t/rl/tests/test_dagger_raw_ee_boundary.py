"""Model raw actions must bypass the actual expert feedback/conditioning boundary."""
from types import SimpleNamespace
import pytest
import torch

from gr00t.rl.data_collection.dagger import apply_target
from gr00t.rl.data_collection.dagger_actions import TensorActionBank
from gr00t.rl.robot_control.execution import StageExecutionMixin
from gr00t.rl.tests.test_cartesian_conditioning import setup
from gr00t.rl.tests.test_dagger_collection import POSE


def boundary():
    execution, env, rows, q = setup()
    env.device = 'cpu'
    fsm = StageExecutionMixin()
    fsm.env, fsm.cartesian_execution = env, execution
    fsm.arm_induced_pitch = torch.zeros(2)
    fsm.Stage = SimpleNamespace(SUCCESS=9, FAILURE=10)
    fsm.stage = torch.ones(2, dtype=torch.long)
    root = torch.zeros(2, 13)
    root[:, :3] = env.origin.float()
    root[:, 3] = 1.
    state = dict(ee_pos=env.origin+torch.tensor([[.2, .01, -.1]]),
                 ee_orn=q, root_states=root)
    state['ee_goal_cart_world'] = state['ee_pos'].float().clone()
    state['ee_goal_orn_quat_world'] = q.clone()
    execution.prepare(state, torch.zeros(2, dtype=torch.long))
    execution.feedback.integral.fill_(.02)
    execution.feedback.offset.fill_(.02)
    buffers = SimpleNamespace(base=torch.zeros(2, 3), gripper=torch.zeros(2, 1),
        ee_cart=torch.zeros(2, 3), ee_quat=q.clone(), ee_quat_enabled=torch.zeros(2, dtype=torch.bool),
        ee_rpy=torch.zeros(2, 3), arm_joint_mode=torch.zeros(2, dtype=torch.bool),
        arm_joint=torch.zeros(2, 6), cartesian_execution=None)
    return execution, env, fsm, state, buffers


@pytest.mark.parametrize('tensor', [False, True])
def test_model_ee_target_bypasses_feedback_and_inverse_in_a_mixed_batch(tensor):
    execution, env, fsm, state, buffers = boundary()
    expert = torch.tensor([1])
    fsm.arm_pose_target(expert, state['ee_pos'][expert].float()+.01,
                        state['ee_orn'][expert], buffers)
    expert_command = buffers.ee_cart[1].clone()
    # Any attempted feedback publication by the model must fail this test.
    publish = execution.publish
    def only_expert(rows, *args, **kwargs):
        assert not (rows == 0).any(), 'Model entered the expert middleware'
        return publish(rows, *args, **kwargs)
    execution.publish = only_expert
    if tensor:
        bank = TensorActionBank(2, 'cpu', capacity=2)
        bank.length[0] = 1
        bank.fields['kind'][0, 0] = 1
        bank.fields['pose'][0, 0] = torch.tensor(POSE)
        bank.apply(0, state, fsm, buffers, torch.tensor([True, False]))
    else:
        apply_target(env, fsm, state, buffers, 0, dict(base_velocity=[0, 0, 0],
            base_enabled=False, gripper_position=0., arm_mode='target', ee_pose=POSE))
    world = state['root_states'][0, :3].clone()
    world[2] = 0.
    world += torch.tensor(POSE[6:])+torch.tensor([.22, 0., .7])
    expected = world-env.origin[0].float()  # identity goal quaternion and zero center
    torch.testing.assert_close(buffers.ee_cart[0], expected, rtol=0, atol=1e-7)
    raw = buffers.ee_cart[0].clone()
    fsm.complete_cartesian_feedback(buffers)
    torch.testing.assert_close(buffers.ee_cart[0], raw, rtol=0, atol=0)
    torch.testing.assert_close(buffers.ee_cart[1], expert_command, rtol=0, atol=0)
    assert execution.publish_count.tolist() == [0, 1]
    assert execution.available.tolist() == [False, True]


@pytest.mark.parametrize('hold', ['tensor_wait', 'tensor_hold', 'scalar_hold'])
def test_model_hold_and_exhausted_chunks_are_not_recompensated(hold):
    execution, env, fsm, state, buffers = boundary()
    fsm.stage[1] = 9
    rows = torch.tensor([0])
    # Seed a previous expert command and nonzero inverse history.
    fsm.arm_pose_target(rows, state['ee_pos'][rows].float()+.01, state['ee_orn'][rows], buffers)
    raw = buffers.ee_cart.clone()
    execution.prepare(state, torch.ones(2, dtype=torch.long))
    integral = execution.feedback.integral.clone()
    inverse = execution.input_conditioner.raw_correction.clone()
    if hold == 'scalar_hold':
        apply_target(env, fsm, state, buffers, 0, dict(base_velocity=[0, 0, 0],
            base_enabled=False, gripper_position=0., arm_mode='hold'))
    else:
        bank = TensorActionBank(2, 'cpu', capacity=2)
        if hold == 'tensor_hold':
            bank.length[0] = 1  # default kind=0 is an explicit model hold
        bank.apply(0, state, fsm, buffers, torch.tensor([True, False]))
    fsm.complete_cartesian_feedback(buffers)
    torch.testing.assert_close(buffers.ee_cart, raw, rtol=0, atol=0)
    torch.testing.assert_close(execution.feedback.integral, integral, rtol=0, atol=0)
    torch.testing.assert_close(execution.input_conditioner.raw_correction, inverse, rtol=0, atol=0)
    assert execution.publish_count[0] == 0
    assert not execution.available[0]


def test_expert_resumes_feedback_without_reusing_pre_model_bias():
    execution, env, fsm, state, buffers = boundary()
    rows = torch.tensor([0])
    execution.bypass(rows)
    old_other = execution.feedback.integral[1].clone()
    execution.prepare(state, torch.ones(2, dtype=torch.long))
    fsm.arm_pose_target(rows, state['ee_pos'][rows].float(), state['ee_orn'][rows], buffers)
    assert execution.available[0] and execution.publish_count[0] == 1
    assert execution.feedback.integral[0].abs().max() < .001
    torch.testing.assert_close(execution.feedback.integral[1], old_other, rtol=0, atol=0)


@pytest.mark.parametrize('jump_m', [0., .05, .5])
@pytest.mark.parametrize('conditioning', ['regular', 'irregular', 'none'])
def test_model_to_expert_first_output_anchors_actual_dispatch_even_if_upper_jumps(jump_m, conditioning):
    execution, env, fsm, state, buffers = boundary()
    if conditioning == 'none':
        execution.input_conditioner = None
    elif conditioning == 'irregular':
        from gr00t.rl.tests.test_cartesian_conditioning import Model
        class Irregular(Model):
            def solve(self, rows, local, quaternion):
                targets, scores, goals = super().solve(rows, local, quaternion)
                return targets, torch.ones_like(scores), goals
        execution.input_conditioner.model_factory = Irregular
    rows = torch.tensor([0])
    # Last dispatched model command differs from measurement and old expert bias.
    anchor = state['ee_pos'][rows].float()+torch.tensor([[.013, -.004, .006]])
    state['ee_goal_cart_world'][rows] = anchor
    execution.bypass(rows)
    env.global_steps = 1
    execution.prepare(state, torch.ones(2, dtype=torch.long))
    target = anchor+torch.tensor([[jump_m, -.5*jump_m, .3*jump_m]])
    target_q = torch.tensor([[.9238795, 0., 0., .3826834]])
    fsm.arm_pose_target(rows, target, target_q, buffers)
    output = env.origin[rows]+buffers.ee_cart[rows].double()
    torch.testing.assert_close(output, anchor.double(), rtol=0, atol=1e-7)
    torch.testing.assert_close(buffers.ee_quat[rows], state['ee_goal_orn_quat_world'][rows], rtol=0, atol=1e-7)
    # Upper pose remains authoritative, including deliberate discontinuity.
    torch.testing.assert_close(execution.origin[rows]+execution.reference[rows], target.double(), rtol=0, atol=1e-7)
    torch.testing.assert_close(execution.orientation_reference[rows], target_q.double(), rtol=0, atol=0)


def test_handoff_output_converges_continuously_without_modifying_timed_references():
    execution, env, fsm, state, buffers = boundary()
    rows = torch.tensor([0])
    execution.bypass(rows)
    previous = state['ee_goal_cart_world'][rows].double().clone()
    previous_q = state['ee_goal_orn_quat_world'][rows].double().clone()
    for tick in range(130):
        env.global_steps = tick
        execution.prepare(state, torch.ones(2, dtype=torch.long))
        target = (state['ee_pos'][rows]+torch.tensor([[.35+.0001*tick, .02, -.01]])).float()
        target_q = torch.tensor([[.9238795, 0., 0., .3826834]])
        fsm.arm_pose_target(rows, target, target_q, buffers)
        output = env.origin[rows]+buffers.ee_cart[rows].double()
        sent_q = buffers.ee_quat[rows].double()
        assert (output-previous).abs().max() <= .25*env.dt+1e-6
        chord = torch.minimum((sent_q-previous_q).norm(dim=-1), (sent_q+previous_q).norm(dim=-1))
        assert float(4*torch.asin((chord/2).clamp(0,1))) <= 1.25*env.dt+1e-6
        torch.testing.assert_close(execution.origin[rows]+execution.reference[rows], target.double(), rtol=0, atol=1e-7)
        state['ee_goal_cart_world'][rows] = output.float()
        state['ee_goal_orn_quat_world'][rows] = sent_q.float()
        previous, previous_q = output, sent_q
    assert not execution.handoff_active[0]
