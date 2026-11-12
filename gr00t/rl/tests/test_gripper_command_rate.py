"""Task commands and low-level jaw execution have independent speed limits."""

from types import SimpleNamespace

import pytest
import torch

from gr00t.rl.robot_control.execution import StageExecutionMixin, TensorCommandBuffers
from gr00t.rl.third_party.visual_wholebody_lowlevel.legged_gym.envs.manip_loco.gripper_control import (
    advance_gripper_actuator_targets,
)


def environment(device, dt):
    env = SimpleNamespace(
        dt=dt,
        teleop_raw_commands=torch.zeros(3, 3, device=device),
        teleop_raw_ee_goal_cart=torch.zeros(3, 3, device=device),
        teleop_raw_ee_goal_orn_delta_rpy=torch.zeros(3, 3, device=device),
        gripper_pos_targets=torch.tensor([[-.2], [-.8], [-.5]], device=device),
        teleop_world_ee_goal_orn_quat=torch.zeros(3, 4, device=device),
        teleop_world_ee_goal_orn_quat_enabled=torch.zeros(3, dtype=torch.bool, device=device),
        teleop_arm_joint_pos_targets=torch.zeros(3, 6, device=device),
        teleop_arm_joint_control_mask=torch.zeros(3, dtype=torch.bool, device=device),
    )
    return env


@pytest.mark.parametrize("device", ["cpu", pytest.param(
    "cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
)])
@pytest.mark.parametrize("dt", [.005, .02, .04])
def test_publisher_limits_open_close_and_reverse_without_losing_final_goal(device, dt):
    env = environment(device, dt)
    buffers = TensorCommandBuffers.from_env(env)
    desired = env.gripper_pos_targets.new_tensor([[-1.0], [0.0], [-.5]])
    StageExecutionMixin().gripper_target(torch.arange(3, device=device), desired[:, 0], buffers)
    for _ in range(210):
        before = env.gripper_pos_targets.clone()
        buffers.flush(env)
        expected = before + (desired - before).clamp(-0.8 * dt, 0.8 * dt)
        torch.testing.assert_close(env.gripper_pos_targets, expected)
        torch.testing.assert_close(buffers.gripper, desired, atol=0, rtol=0)
        assert env.gripper_pos_targets.device.type == device
    torch.testing.assert_close(env.gripper_pos_targets, desired)
    before = env.gripper_pos_targets.clone()
    buffers.gripper.copy_(desired.flip(0))
    buffers.flush(env)
    torch.testing.assert_close(
        env.gripper_pos_targets, before + (desired.flip(0)-before).clamp(-0.8 * dt, 0.8 * dt)
    )


def test_repeated_stage_writes_do_not_advance_reference_more_than_once_per_tick():
    env = environment("cpu", .02)
    buffers = TensorCommandBuffers.from_env(env)
    rows = torch.arange(3)
    execution = StageExecutionMixin()
    for _ in range(4):
        execution.gripper_target(rows, -1.0, buffers)
    before = env.gripper_pos_targets.clone()
    buffers.flush(env)
    torch.testing.assert_close(env.gripper_pos_targets, before - .016)


def test_lowlevel_still_limits_even_if_its_actuator_is_far_behind_task_reference():
    env = environment("cpu", .02)
    buffers = TensorCommandBuffers.from_env(env)
    buffers.gripper.fill_(-1)
    buffers.flush(env)
    published = env.gripper_pos_targets.clone()
    old_actuator = torch.zeros_like(published)
    actuator, _ = advance_gripper_actuator_targets(
        published, old_actuator, old_actuator, torch.zeros(3, dtype=torch.bool),
        torch.zeros(3, 2), dt=env.dt,
    )
    torch.testing.assert_close(actuator, old_actuator - .02)
    torch.testing.assert_close(env.gripper_pos_targets, published)
    torch.testing.assert_close(buffers.gripper, torch.full_like(published, -1))


def test_optional_preload_advances_weak_bilateral_touch_but_stops_at_force_and_lead_limits():
    actual = torch.full((3, 1), -.4)
    target = actual.clone()
    force = torch.tensor([[2., 2.], [9., 9.], [2., 2.]])
    semantic = torch.tensor([[0.], [0.], [-1.]])
    active = torch.zeros(3, dtype=torch.bool)
    for _ in range(100):
        target, active = advance_gripper_actuator_targets(
            semantic, actual, target, active, force, dt=.02,
            bilateral_preload_rad=.012, bilateral_close_speed_rad_s=.03,
        )
    torch.testing.assert_close(target[:, 0], torch.tensor([-.388, -.4, -1.]))
    assert active.tolist() == [True, True, False]
    torch.testing.assert_close(semantic[:, 0], torch.tensor([0., 0., -1.]))
