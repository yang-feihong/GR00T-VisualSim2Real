import math
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from gr00t.rl.robot_control.motion_targets import PaddedPathBank
from gr00t.rl.robot_control.execution import TensorCommandBuffers
from gr00t.rl.auto_open.tensor_fsm import TensorDoorFSM
from gr00t.rl.robot_control.motion_math import (
    _axis_angle_quat,
    _quat_distance,
    _quat_multiply,
    _slew_quaternion,
    track_base_pose,
)
from gr00t.rl.robot_control.acceptance import update_robot_stability


def test_hold_diagnostics_follow_selected_stance_instead_of_initial_provisional_goal():
    fsm=TensorDoorFSM.__new__(TensorDoorFSM)
    fsm.station_xy=torch.zeros(1,2);fsm.station_yaw=torch.zeros(1)
    fsm.base_hold_nominal_xy=torch.zeros(1,2);fsm.base_hold_nominal_yaw=torch.zeros(1)
    fsm.base_command_previous=torch.zeros(1,3)
    fsm.pending_station_distance=torch.zeros(1);fsm.pending_yaw_error=torch.zeros(1)
    observed=[]
    fsm._update_base_arrival=lambda state,rows,distance,yaw:observed.append((distance,yaw))
    fsm.stop_base=lambda rows,buffers:None
    fsm.install_approach_station(torch.tensor([[.1,-.2]]),torch.tensor([.4]))
    root=torch.tensor([[.1,-.2,.5,math.cos(.2),0.,0.,math.sin(.2)]])
    command,distance,yaw=fsm._base_hold_command({'root_states':root},torch.tensor([0]))
    torch.testing.assert_close(distance,torch.zeros(1))
    torch.testing.assert_close(yaw,torch.zeros(1),atol=1e-7,rtol=0)
    assert observed and not command.any()


def test_stage_timeout_is_hard_at_budget_even_with_long_approach_path():
    fsm = TensorDoorFSM.__new__(TensorDoorFSM)
    fsm.Stage = SimpleNamespace(APPROACH_HANDLE=1, SUCCESS=3, FAILURE=4,
        STOW_ARM_AND_CLOSE_GRIPPER=5, STOW_ARM_AFTER_PULL=6, STOW_ARM_AFTER_PUSH=7)
    fsm.stage = torch.tensor([1, 1, 2, 3, 4])
    fsm.stage_limits = torch.tensor([0, 1000, 500, 0, 0])
    fsm.stage_steps = torch.tensor([999, 1000, 500, 9999, 9999])
    fsm.release_restore_path = SimpleNamespace(length=torch.zeros(5,dtype=torch.int32))
    fsm.approach_trajectory = SimpleNamespace(length=torch.full((5,), 2000))
    failed = []

    def fail(rows, code):
        failed.append((rows.tolist(), code))
        fsm.stage[rows] = fsm.Stage.FAILURE

    fsm.fail = fail
    assert fsm.apply_timeouts().tolist() == [1, 2]
    assert failed == [([1], 101), ([2], 102)]
    assert fsm.stage.tolist() == [1, 4, 4, 3, 4]


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_press_handle_waits_for_random_latch_threshold(device):
    from gr00t.rl.auto_open.pregrasp_reachability import PRESS_HANDLE_LATCH_RELEASE_M

    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    fsm = TensorDoorFSM.__new__(TensorDoorFSM)
    fsm.device = torch.device(device)
    fsm.Stage = SimpleNamespace(PRESS_HANDLE=1)
    fsm.mask = lambda stage: torch.ones(2, dtype=torch.bool, device=device)
    fsm.latch_joint_idx = 0
    fsm.stage_steps = torch.zeros(2, dtype=torch.int64, device=device)
    assert PRESS_HANDLE_LATCH_RELEASE_M == 0.021
    fsm.press_handle_latch_threshold_m = (
        PRESS_HANDLE_LATCH_RELEASE_M + torch.tensor([0., .006], device=device)
    )
    recorded = {}
    fsm.record_acceptance = lambda stage, rows, conditions: recorded.update(conditions)
    state = {"door_joint_position": torch.tensor([[.026], [.026]], device=device)}

    # Same ongoing press: the old threshold passes, the raised threshold waits.
    assert fsm.advance_press_handle(state).tolist() == [0]
    assert recorded["door_unlocked"][0].tolist() == [True, False]
    state["door_joint_position"][1, 0] = .0271
    assert fsm.advance_press_handle(state).tolist() == [0, 1]



@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_initial_gap_switches_immediately_at_sampled_threshold(device):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    fsm = TensorDoorFSM.__new__(TensorDoorFSM)
    fsm.device = torch.device(device)
    fsm.Stage = SimpleNamespace(OPEN_DOOR_WITH_HANDLE=1)
    fsm.mask = lambda stage: torch.ones(4, dtype=torch.bool, device=device)
    fsm.hinge_idx = 0
    fsm.stage_steps = torch.zeros(4, dtype=torch.int64, device=device)
    # Different episode thresholds, both hinge directions, equality included.
    fsm.turn_gap_acceptance_angle = torch.tensor([.12, .16, .15, .12], device=device)
    recorded = {}
    fsm.record_acceptance = lambda stage, rows, conditions: recorded.update(conditions)
    state = {
        "door_joint_position": torch.tensor([[.15], [.15], [-.15], [.12]], device=device),
        # Fast motion must not delay completion. No capture/contact state needed.
        "door_joint_velocity": torch.full((4,1), 1., device=device),
    }
    assert fsm.advance_open_door_with_handle(state).tolist() == [0, 2, 3]
    assert set(recorded) == {"door_gap_angle_rad"}
    assert torch.equal(recorded["door_gap_angle_rad"][3], fsm.turn_gap_acceptance_angle)
    assert fsm.stage_steps.tolist() == [1, 1, 1, 1]


def test_shared_station_tracking_preserves_approach_commands():
    fsm = TensorDoorFSM.__new__(TensorDoorFSM)
    fsm.base_command_previous = torch.zeros((2, 3))
    fsm._update_base_arrival = lambda state, rows, distance, yaw: torch.tensor([False, True])
    rows = torch.arange(2)
    roots = torch.zeros((2, 13))
    roots[:, 3] = 1.0
    target_xy = torch.tensor([[0.1, 0.3], [0.0, 0.0]])
    target_yaw = torch.tensor([0.01, 0.0])
    previous = torch.zeros((2, 3))
    for velocity in (0.0, 0.2, -0.2, 0.3, -0.1):
        roots[:, 8] = velocity
        roots[:, 12] = velocity
        expected, distance, yaw = track_base_pose(
            roots,
            target_xy,
            target_yaw,
            target_xy,
            target_yaw,
            minimum_speed_toward_target_only=True,
        )
        expected[1] = 0.0
        crossing = (previous * expected < 0.0) & ((expected - previous).abs() >= 0.15)
        expected = torch.where(crossing, torch.zeros_like(expected), expected)
        actual, actual_distance, actual_yaw = fsm._track_station(
            {"root_states": roots},
            rows,
            target_xy,
            target_yaw,
            target_xy,
            target_yaw,
        )
        assert torch.equal(actual, expected)
        assert torch.equal(actual_distance, distance)
        assert torch.equal(actual_yaw, yaw)
        previous = expected.clone()


def test_station_stability_gate_does_not_block_motion_or_shortcut_window():
    from gr00t.rl.auto_open.control import APPROACH_ARRIVAL

    fsm = TensorDoorFSM.__new__(TensorDoorFSM)
    fsm.device = torch.device("cpu")
    fsm.base_command_previous = torch.zeros(1, 3)
    fsm.base_arrival_confirmed = torch.zeros(1, dtype=torch.bool)
    fsm.base_stability_confirmed = torch.zeros(1, dtype=torch.bool)
    for name in (
        "base_arrival_settle_steps",
        "base_arrival_max_settle_steps",
        "base_stability_steps",
    ):
        setattr(fsm, name, torch.zeros(1, dtype=torch.int32))
    fsm.through_min_base_height = torch.tensor([0.4])
    rows = torch.tensor([0])
    # configure_base_arrival writes these per-environment tensors in place.
    for name in (
        "inner_distance",
        "outer_distance",
        "inner_yaw",
        "outer_yaw",
        "max_linear_speed",
        "max_angular_speed",
    ):
        setattr(fsm, "base_arrival_" + name, torch.zeros(1))
    fsm.base_arrival_required_frames = torch.zeros(1, dtype=torch.int32)
    fsm.reset_base_arrival(rows, APPROACH_ARRIVAL)
    root = torch.zeros(1, 13)
    root[:, 2], root[:, 3] = 0.5, 1.0
    root[:, 0] = 0.5
    target, yaw = torch.zeros(1, 2), torch.zeros(1)

    def command(slow):
        return fsm._track_station(
            {"root_states": root},
            rows,
            target,
            yaw,
            target,
            yaw,
            stability_condition=torch.tensor([slow]),
        )[0]

    assert command(False).abs().max() >= 0.15
    root[:, 0] = 0.0
    for _ in range(30):
        assert torch.count_nonzero(command(False)) == 0
    assert not fsm.base_stability_confirmed.item()
    for _ in range(24):
        command(True)
    assert not fsm.base_stability_confirmed.item()
    command(True)
    assert fsm.base_stability_confirmed.item()
    command(False)
    assert not fsm.base_stability_confirmed.item()


def test_acceptance_diagnostics_preserves_unobserved_rows_without_nan_conversion():
    fsm = TensorDoorFSM.__new__(TensorDoorFSM)
    fsm.device = torch.device("cpu")
    fsm.num_envs = 2
    fsm.stage_steps = torch.ones(2, dtype=torch.int32)
    fsm.stage_visit = torch.ones((2, 3), dtype=torch.int32)
    fsm._acceptance = {}
    fsm.record_acceptance(
        1,
        torch.tensor([0]),
        {"position": (torch.tensor([True]), torch.tensor([0.0]), "<", 0.01)},
        required_streak=10,
    )
    observed = fsm.acceptance_diagnostics(0, 1)
    unobserved = fsm.acceptance_diagnostics(1, 1)
    assert observed["all_conditions"]["observed"]
    assert not observed["all_conditions"]["window_satisfied"]
    assert unobserved["all_conditions"]["observed"] is False
    assert unobserved["all_conditions"]["threshold"] is None
    assert unobserved["position"]["value"] is None
    # Earlier visits must never be mistaken for observations of this visit.
    fsm.stage_visit[0, 1] += 1
    assert fsm.acceptance_diagnostics(0, 1)["position"]["observed"] is False


@pytest.mark.parametrize("blocking", [False, True])
def test_open_gripper_release_ignores_contact_and_height(blocking):
    from enum import IntEnum
    fsm = TensorDoorFSM.__new__(TensorDoorFSM)
    fsm.device = torch.device("cpu")
    fsm.Stage = IntEnum("Stage", {"RELEASE_HANDLE": 1})
    fsm.mask = lambda stage: torch.tensor([True])
    fsm.q_open = torch.tensor([-1.0])
    fsm.release_restore_aperture_path = torch.tensor([[-1.]])
    fsm.release_handoff = torch.zeros(1,dtype=torch.long)
    fsm.release_restore_path = SimpleNamespace(index=torch.zeros(1,dtype=torch.long))
    fsm.stage_steps = torch.ones(1, dtype=torch.int32)
    fsm._release_blocking_handle_contacts = lambda *_: pytest.fail('release must not inspect contacts')
    recorded = []
    fsm.record_acceptance = lambda stage, rows, conditions, **kwargs: recorded.append((conditions,kwargs))
    state = {"gripper_position": torch.tensor([[-1.0]]), "ee_pos": torch.tensor([[0.,0.,50.]]),
             'release_interval_blocking_handle_contacts':torch.tensor([[blocking,blocking]])}
    assert fsm.advance_release_handle(state).tolist() == [0]
    assert set(recorded[-1][0]) == {'gripper_open_error_rad'}
    assert recorded[-1][1]['required_streak']==1
    state["gripper_position"][:] = -0.5
    assert fsm.advance_release_handle(state).numel() == 0


def _numpy_reference(
    roots,
    command_xy,
    command_yaw,
    acceptance_xy,
    acceptance_yaw,
):
    roots = np.asarray(roots, dtype=np.float32)
    error = np.asarray(command_xy, dtype=np.float32) - roots[:, :2]
    w, x, y, z = (roots[:, index] for index in range(3, 7))
    yaw = np.arctan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))
    cosine, sine = np.cos(yaw), np.sin(yaw)
    local_x = cosine * error[:, 0] + sine * error[:, 1]
    local_y = -sine * error[:, 0] + cosine * error[:, 1]
    local_vx = cosine * roots[:, 7] + sine * roots[:, 8]
    local_vy = -sine * roots[:, 7] + cosine * roots[:, 8]
    yaw_error = (command_yaw - yaw + math.pi) % (2.0 * math.pi) - math.pi
    command = np.stack(
        (
            1.2 * local_x - local_vx,
            1.2 * local_y - local_vy,
            1.5 * yaw_error - 0.35 * roots[:, 12],
        ),
        axis=-1,
    ).astype(np.float32)
    planar_norm = np.linalg.norm(command[:, :2], axis=-1, keepdims=True)
    command[:, :2] *= np.minimum(1.0, 0.4 / np.maximum(planar_norm, 1.0e-8))
    command[:, 2] = np.clip(command[:, 2], -0.6, 0.6)
    planar_norm = np.linalg.norm(command[:, :2], axis=-1)
    deadzone = (
        (planar_norm > 1.0e-6)
        & (planar_norm < 0.15)
        & ((command[:, 0] * local_x + command[:, 1] * local_y) > 0.0)
    )
    command[deadzone, :2] *= (0.15 / planar_norm[deadzone])[:, None]
    yaw_deadzone = (
        (np.abs(command[:, 2]) > 1.0e-6)
        & (np.abs(command[:, 2]) < 0.2)
        & ((command[:, 2] * yaw_error) > 0.0)
    )
    command[yaw_deadzone, 2] = np.copysign(0.2, command[yaw_deadzone, 2])
    distance = np.linalg.norm(acceptance_xy - roots[:, :2], axis=-1)
    acceptance_error = np.abs((acceptance_yaw - yaw + math.pi) % (2.0 * math.pi) - math.pi)
    return command, distance, acceptance_error


def test_gpu_base_tracking_matches_reference_batch():
    generator = torch.Generator().manual_seed(731)
    roots = torch.randn((257, 13), generator=generator, dtype=torch.float32)
    yaw = torch.empty(257).uniform_(-math.pi, math.pi, generator=generator)
    roots[:, 3:7] = 0.0
    roots[:, 3] = torch.cos(yaw / 2.0)
    roots[:, 6] = torch.sin(yaw / 2.0)
    command_xy = torch.randn((257, 2), generator=generator)
    command_yaw = torch.empty(257).uniform_(-math.pi, math.pi, generator=generator)
    acceptance_xy = torch.randn((257, 2), generator=generator)
    acceptance_yaw = torch.empty(257).uniform_(-math.pi, math.pi, generator=generator)

    actual = track_base_pose(
        roots,
        command_xy,
        command_yaw,
        acceptance_xy,
        acceptance_yaw,
        minimum_speed_toward_target_only=True,
    )
    expected = _numpy_reference(
        roots.numpy(),
        command_xy.numpy(),
        command_yaw.numpy(),
        acceptance_xy.numpy(),
        acceptance_yaw.numpy(),
    )
    for actual_value, expected_value in zip(actual, expected, strict=True):
        np.testing.assert_allclose(actual_value.numpy(), expected_value, rtol=2.0e-5, atol=2.0e-6)


def test_robot_stability_requires_every_configured_condition_consecutively():
    base = torch.zeros((2, 13), dtype=torch.float32)
    base[:, 2] = 0.5
    base[:, 3] = 1.0
    base[1, 7] = 0.06

    confirmed, next_steps, stable = update_robot_stability(
        base,
        torch.tensor([2, 2], dtype=torch.int32),
        required_frames=3,
        max_linear_speed_m_s=0.05,
        max_angular_speed_rad_s=0.05,
        position_error_m=torch.tensor([0.04, 0.04]),
        max_position_error_m=0.05,
        yaw_error_rad=torch.tensor([0.02, 0.02]),
        max_yaw_error_rad=0.05,
        min_base_height_m=0.4,
        min_upright_cos=math.cos(math.radians(10.0)),
        additional_condition=(torch.tensor([True, True]) & (torch.tensor([0.01, 0.01]).abs() < 0.02)),
    )

    assert stable.tolist() == [True, False]
    assert next_steps.tolist() == [3, 0]
    assert confirmed.tolist() == [True, False]


def test_turn_gap_path_is_only_a_rigid_rotation_about_the_door_hinge():
    fsm = TensorDoorFSM.__new__(TensorDoorFSM)
    fsm.device = torch.device("cpu")
    fsm.stage_steps = torch.zeros(1, dtype=torch.int32)
    fsm.hinge_idx = 0
    fsm.turn_start_handle_angle = torch.zeros(1)
    fsm.turn_start_hinge_angle = torch.zeros(1)
    fsm.turn_target_hinge_angle = torch.tensor([math.pi / 2.0])
    fsm.hinge_axis_sign = torch.ones(1)
    fsm.hinge_world = torch.zeros((1, 3))
    fsm.turn_handle_axis_world = torch.tensor([[0.0, 1.0, 0.0]])
    fsm.turn_grasp_orientation = torch.tensor([[1.0, 0.0, 0.0, 0.0]])
    fsm.turn_path = PaddedPathBank(1, 512, "cpu")
    start = torch.tensor([[1.0, 0.0, 0.25]])
    start_q = _axis_angle_quat(torch.tensor([[0.0, 1.0, 0.0]]), torch.tensor([0.61]))
    state = {
        "ee_pos": torch.tensor([[1.0, 0.0, 0.25]]),
        "ee_orn": torch.tensor([[1.0, 0.0, 0.0, 0.0]]),
        "ee_goal_cart_world": start,
        "ee_goal_orn_quat_world": start_q,
        "door_joint_position": torch.tensor([[0.0, 0.83, 0.0]]),
    }

    fsm.handle_body_idx=0
    fsm.handle_axis_local=torch.tensor([[0.,1.,0.]])
    state['door_body_state_w']=torch.tensor([[[0.,0.,0.,1.,0.,0.,0.]]])
    fsm._build_turn_gap_path(state, torch.tensor([0]))

    count = int(fsm.turn_path.length[0])
    positions = fsm.turn_path.positions[0, :count]
    orientations = fsm.turn_path.orientations[0, :count]
    torch.testing.assert_close(positions[0], start[0])
    torch.testing.assert_close(positions[-1], torch.tensor([0.0, 1.0, 0.25]))
    torch.testing.assert_close(
        torch.linalg.vector_norm(positions[:, :2], dim=-1), torch.ones(count)
    )
    torch.testing.assert_close(orientations[0], start_q[0])
    expected_end_q = _axis_angle_quat(
        torch.tensor([[0.0, 0.0, 1.0]]), torch.tensor([math.pi / 2.0])
    )
    expected_end_q = _quat_multiply(expected_end_q, start_q)[0]
    assert _quat_distance(orientations[-1:], expected_end_q[None]).item() < 1e-6


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_turn_gap_accounts_for_reference_lag_without_reanchoring_commands(device):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    # Mixed push/pull directions, references behind, aligned and ahead of
    # feedback, nonzero initial hinges, and a noncontiguous selected batch.
    fsm = TensorDoorFSM.__new__(TensorDoorFSM)
    fsm.device = torch.device(device)
    rows = torch.tensor([0, 2, 3, 5], device=device)
    fsm.stage_steps = torch.zeros(6, dtype=torch.int32, device=device)
    fsm.hinge_idx = 0
    fsm.hinge_axis_sign = torch.tensor([1., 1., -1., 1., 1., -1.], device=device)
    fsm.hinge_world = torch.tensor([[2., -3., 0.]] * 6, device=device)
    fsm.turn_start_handle_angle = torch.zeros(6, device=device)
    fsm.turn_start_hinge_angle = torch.full((6,), .02, device=device)
    fsm.turn_target_hinge_angle = fsm.hinge_axis_sign * .16
    fsm.turn_handle_axis_world = torch.tensor([[0., 1., 0.]] * 6, device=device)
    fsm.turn_grasp_orientation = torch.tensor([[1., 0., 0., 0.]] * 6, device=device)
    fsm.turn_path = PaddedPathBank(6, 512, device)
    hinge = fsm.turn_start_hinge_angle + .05
    actual_yaw = fsm.hinge_axis_sign * .05
    lag = torch.tensor([.05, 0., -.05, 0., 0., .03], device=device)
    reference_yaw = actual_yaw - lag
    start = fsm.hinge_world + torch.stack((
        torch.cos(reference_yaw), torch.sin(reference_yaw),
        torch.full_like(reference_yaw, .25)), dim=-1)
    # A different measured radius/height must not replace commanded geometry.
    measured = fsm.hinge_world + torch.stack((
        1.01 * torch.cos(actual_yaw), 1.01 * torch.sin(actual_yaw),
        torch.full_like(actual_yaw, .28)), dim=-1)
    state = {
        "ee_pos": measured, "ee_orn": fsm.turn_grasp_orientation,
        "ee_goal_cart_world": start + .1,
        "ee_goal_orn_quat_world": fsm.turn_grasp_orientation,
        "ee_reference_cart_world": start,
        "ee_reference_orn_quat_world": fsm.turn_grasp_orientation,
        "ee_reference_valid": torch.ones(6, dtype=torch.bool, device=device),
        "door_joint_position": hinge[:, None],
    }
    fsm.handle_body_idx=0
    fsm.handle_axis_local=torch.tensor([[0.,1.,0.]]*6,device=device)
    state['door_body_state_w']=torch.tensor([[[0.,0.,0.,1.,0.,0.,0.]]]*6,device=device)
    fsm._build_turn_gap_path(state, rows)
    length = fsm.turn_path.length[rows].long()
    end = fsm.turn_path.positions[rows, length - 1]
    target_yaw = fsm.hinge_axis_sign[rows] * .16
    expected = fsm.hinge_world[rows] + torch.stack((
        torch.cos(target_yaw), torch.sin(target_yaw),
        torch.full_like(target_yaw, .25)), dim=-1)
    torch.testing.assert_close(end, expected)
    torch.testing.assert_close(fsm.turn_path.positions[rows, 0], start[rows])
    torch.testing.assert_close(
        fsm.turn_path.orientations[rows, 0], fsm.turn_grasp_orientation[rows])
    # The final orientation uses the same corrected sweep as the positions.
    sweep = target_yaw - reference_yaw[rows]
    expected_q = _axis_angle_quat(
        torch.tensor([[0., 0., 1.]] * len(rows), device=device), sweep)
    torch.testing.assert_close(fsm.turn_path.orientations[rows, length - 1], expected_q)
    assert not fsm.turn_path.length[torch.tensor([1, 4], device=device)].any()


def test_press_handle_keeps_non_nominal_grasp_position_and_orientation():
    fsm = TensorDoorFSM.__new__(TensorDoorFSM)
    fsm.device = torch.device('cpu')
    fsm.Stage = SimpleNamespace(PRESS_HANDLE=1)
    fsm.transition = lambda rows, stage: None
    fsm.hinge_idx, fsm.handle_joint_idx = 0, 1
    fsm.handle_body_idx, fsm.panel_body_idx = 1, 0
    fsm.stage_steps = torch.zeros(1, dtype=torch.int32)
    for name in ('turn_start_handle_angle', 'turn_start_hinge_angle',
                 'turn_target_handle_angle', 'turn_target_hinge_angle'):
        setattr(fsm, name, torch.zeros(1))
    fsm.turn_handle_axis_world = torch.zeros(1, 3)
    fsm.turn_axle_world = torch.zeros(1, 3)
    fsm.turn_grasp_offset_world = torch.zeros(1, 3)
    fsm.turn_grasp_orientation = torch.zeros(1, 4)
    fsm.hinge_axis_sign = torch.ones(1)
    fsm.turn_gap_angle = torch.tensor([.16])
    fsm.handle_joint_axis_panel_local = torch.tensor([[1., 0., 0.]])
    fsm.turn_path = PaddedPathBank(1, 512, 'cpu')
    start = torch.tensor([[.2, -.12, .8]])
    q = _axis_angle_quat(torch.tensor([[0., 0., 1.]]), torch.tensor([.8]))
    body = torch.tensor([[[0., 0., 0., 1., 0., 0., 0.],
                          [.2, 0., .8, 1., 0., 0., 0.]]])
    state = dict(door_joint_position=torch.tensor([[0., .1]]), door_body_state_w=body,
        ee_pos=start + .02, ee_orn=torch.tensor([[1., 0., 0., 0.]]),
        ee_goal_cart_world=start, ee_goal_orn_quat_world=q)
    fsm.handle_axis_local=torch.tensor([[0.,1.,0.]])
    fsm.turn_aligned_orientation=torch.zeros(1,4)
    fsm.begin_press_handle(state, torch.tensor([0]))
    length = int(fsm.turn_path.length[0])
    positions = fsm.turn_path.positions[:, :length]
    torch.testing.assert_close(positions[:, 0], start)
    torch.testing.assert_close(fsm.turn_path.orientations[:, 0], q)
    # Depress around the real handle axle from this grasp, preserving its
    # lever arm, rather than snapping to an expert's nominal grasp pose.
    radius = (positions - body[:, 1, None, :3]).norm(dim=-1)
    torch.testing.assert_close(radius, torch.full_like(radius, .12))
    assert positions[0, -1, 2] < start[0, 2]
    assert _quat_distance(fsm.turn_path.orientations[:, length - 1], q).item() > .1


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is unavailable")
def test_quaternion_and_base_control_are_exactly_independent_of_batch_shape():
    generator = torch.Generator(device="cuda").manual_seed(941)
    current = torch.randn((1, 4), generator=generator, device="cuda")
    target = torch.randn((1, 4), generator=generator, device="cuda")
    extra_current = torch.randn((7, 4), generator=generator, device="cuda")
    extra_target = torch.randn((7, 4), generator=generator, device="cuda")
    batch_current = torch.cat((current, extra_current), dim=0)
    batch_target = torch.cat((target, extra_target), dim=0)

    assert torch.equal(
        _slew_quaternion(current, target)[0],
        _slew_quaternion(batch_current, batch_target)[0],
    )
    assert torch.equal(
        _quat_distance(current, target)[0],
        _quat_distance(batch_current, batch_target)[0],
    )

    root = torch.randn((1, 13), generator=generator, device="cuda")
    root[:, 3:7] = current
    command_xy = torch.randn((1, 2), generator=generator, device="cuda")
    command_yaw = torch.randn((1,), generator=generator, device="cuda")
    acceptance_xy = torch.randn((1, 2), generator=generator, device="cuda")
    acceptance_yaw = torch.randn((1,), generator=generator, device="cuda")
    repeats = 8
    single = track_base_pose(
        root,
        command_xy,
        command_yaw,
        acceptance_xy,
        acceptance_yaw,
        minimum_speed_toward_target_only=False,
    )
    batched = track_base_pose(
        root.repeat(repeats, 1),
        command_xy.repeat(repeats, 1),
        command_yaw.repeat(repeats),
        acceptance_xy.repeat(repeats, 1),
        acceptance_yaw.repeat(repeats),
        minimum_speed_toward_target_only=False,
    )
    for single_value, batched_value in zip(single, batched, strict=True):
        assert torch.equal(single_value[0], batched_value[0])


def test_padded_path_bank_advances_rows_independently():
    bank = PaddedPathBank(3, 8, "cpu")
    positions = torch.ones(2, 3, 3)
    positions[0] = torch.arange(9, dtype=torch.float32).reshape(3, 3)
    orientations = torch.zeros(2, 3, 4)
    orientations[0, :, 0] = 1.0
    orientations[1, :, 1] = 1.0
    bank.install_tensor(torch.tensor([0, 2]), positions, orientations, torch.tensor([3, 2]))
    rows = torch.tensor([0, 2])
    first, _ = bank.current(rows, advance=True)
    second, _ = bank.current(rows, advance=True)
    np.testing.assert_array_equal(first.numpy(), [[0, 1, 2], [1, 1, 1]])
    np.testing.assert_array_equal(second.numpy(), [[3, 4, 5], [1, 1, 1]])
    # Match the legacy controller: completion observes the post-command index.
    assert bank.complete(rows).tolist() == [True, True]


def test_command_buffers_use_arm_mode_transition_api():
    env = SimpleNamespace(
        dt=0.02,
        teleop_raw_commands=torch.zeros((3, 3)),
        teleop_raw_ee_goal_cart=torch.zeros((3, 3)),
        teleop_raw_ee_goal_orn_delta_rpy=torch.zeros((3, 3)),
        gripper_pos_targets=torch.zeros((3, 1)),
        teleop_world_ee_goal_orn_quat=torch.zeros((3, 4)),
        teleop_world_ee_goal_orn_quat_enabled=torch.zeros(3, dtype=torch.bool),
        teleop_arm_joint_pos_targets=torch.zeros((3, 6)),
        teleop_arm_joint_control_mask=torch.tensor([True, False, True]),
        _teleop_inputs_dirty=False,
    )
    transitions = []

    def set_mode(mode, rows):
        rows = torch.as_tensor(rows, dtype=torch.int64)
        transitions.append((mode, rows.tolist()))
        env.teleop_arm_joint_control_mask[rows] = mode == "joint"

    env._set_teleop_arm_control_mode = set_mode
    buffers = TensorCommandBuffers.from_env(env)
    buffers.arm_joint_mode[:] = torch.tensor([False, True, True])
    buffers.arm_joint[:] = 0.25

    buffers.flush(env)

    assert transitions == [("joint", [1]), ("ee", [0])]
    assert env.teleop_arm_joint_control_mask.tolist() == [False, True, True]
    torch.testing.assert_close(env.teleop_arm_joint_pos_targets, torch.full((3, 6), 0.25))


def test_push_arc_latches_physical_contact_not_inverse_command():
    fsm = TensorDoorFSM.__new__(TensorDoorFSM)
    fsm.device = torch.device("cpu")
    fsm.Stage = SimpleNamespace(PUSH_PANEL_OPEN=13)
    fsm.stage = torch.tensor([12], dtype=torch.int64)
    fsm.stage_steps = torch.zeros(1, dtype=torch.int32)
    fsm.hinge_idx = 0
    fsm.panel_contact_target_world = torch.tensor([[1.0, 2.0, 3.0]])
    fsm.panel_push_tip_offset_local = torch.tensor([[0.1, 0.0, 0.0]])
    fsm.panel_push_tip_surface_world = torch.tensor([[1.1, 2.0, 3.0]])
    fsm.panel_push_tip_hinge_angle = torch.tensor([0.25])
    fsm.hinge_world = torch.zeros(1, 3)
    fsm.hinge_axis_sign = torch.ones(1)
    fsm.push_tip_offset_world = torch.zeros(1, 3)
    fsm.panel_contact_command_target_world = torch.tensor([[4.0, 5.0, 6.0]])
    fsm.push_start_hinge_angle = torch.zeros(1)
    fsm.push_last_progress_hinge = torch.zeros(1)
    fsm.push_no_progress_steps = torch.zeros(1, dtype=torch.int32)
    fsm.push_contact_world = torch.zeros((1, 3))
    fsm.push_orientation = torch.zeros((1, 4))
    fsm.push_command_hinge_angle = torch.zeros(1)
    fsm.push_overspeed_steps = torch.zeros(1, dtype=torch.int32)
    fsm.push_max_observed_angular_speed = torch.zeros(1)
    fsm.push_arm_detached = torch.zeros(1, dtype=torch.bool)
    fsm.push_recovery_settle_steps = torch.zeros(1, dtype=torch.int32)
    fsm.push_reengage_reachable = torch.zeros(1, dtype=torch.bool)
    fsm.push_entry_ee_world = torch.zeros((1, 3))
    fsm.push_entry_command_world = torch.zeros((1, 3))
    fsm.ee_command_world = torch.tensor([[7.0, 8.0, 9.0]])
    state = {
        "door_joint_position": torch.tensor([[0.25]]),
        "door_joint_velocity": torch.tensor([[0.1]]),
        "ee_orn": torch.tensor([[1.0, 0.0, 0.0, 0.0]]),
        "root_states": torch.zeros((1, 13)),
        "ee_pos": torch.tensor([[0.5, 0.6, 0.7]]),
    }

    state["ee_goal_cart_world"] = fsm.ee_command_world.clone()
    state["ee_goal_orn_quat_world"] = state["ee_orn"].clone()
    fsm.begin_push_panel_open(state, torch.tensor([0]), torch.tensor([0.03]))

    torch.testing.assert_close(fsm.push_contact_world, fsm.panel_contact_target_world)
    assert not torch.equal(fsm.push_contact_world, fsm.panel_contact_command_target_world)


def test_base_advance_reentry_preserves_contact_seed_and_previous_ee_command():
    fsm = TensorDoorFSM.__new__(TensorDoorFSM)
    fsm.Stage = SimpleNamespace(ADVANCE_TO_NEXT_PUSH_STATION=15, MOVE_TO_PANEL_STANDOFF=12)
    fsm.stage = torch.tensor([15], dtype=torch.int64)
    fsm.stage_steps = torch.tensor([23], dtype=torch.int32)
    fsm.push_recovery_settle_steps = torch.tensor([10], dtype=torch.int32)
    fsm.base_arrival_confirmed = torch.ones(1, dtype=torch.bool)
    fsm.base_arrival_settle_steps = torch.full((1,), 25, dtype=torch.int32)
    fsm.base_arrival_max_settle_steps = torch.full((1,), 25, dtype=torch.int32)
    fsm.base_arrival_inner_distance = torch.zeros(1)
    fsm.base_arrival_outer_distance = torch.zeros(1)
    fsm.base_arrival_inner_yaw = torch.zeros(1)
    fsm.base_arrival_outer_yaw = torch.zeros(1)
    fsm.base_arrival_required_frames = torch.zeros(1, dtype=torch.int32)
    fsm.hinge_idx = 0
    fsm.hinge_axis_sign = torch.ones(1)
    fsm.push_start_hinge_angle = torch.zeros(1)
    fsm.push_orientation = torch.tensor([[1.0, 0.0, 0.0, 0.0]])
    fsm.panel_contact_orientation_seed = torch.zeros((1, 4))
    fsm.panel_contact_orientation_seed_valid = torch.zeros(1, dtype=torch.bool)
    fsm.ee_command_world = torch.tensor([[8.0, 8.0, 8.0]])
    fsm.panel_contact_plan_valid = torch.ones(1, dtype=torch.bool)
    fsm.panel_contact_settle_steps = torch.ones(1, dtype=torch.int32)
    state = {
        "door_joint_position": torch.tensor([[math.pi / 2.0]]),
        "ee_pos": torch.tensor([[0.4, -0.2, 1.1]]),
    }

    fsm.ee_orientation_command = fsm.push_orientation.clone()
    state["ee_orn"] = fsm.push_orientation.clone()
    state["ee_goal_cart_world"] = fsm.ee_command_world.clone()
    state["ee_goal_orn_quat_world"] = fsm.ee_orientation_command.clone()
    completed = fsm.advance_advance_to_next_push_station(state)

    assert completed.tolist() == [0]
    assert fsm.stage.tolist() == [12]
    assert fsm.panel_contact_orientation_seed_valid.tolist() == [True]
    torch.testing.assert_close(fsm.ee_command_world, state["ee_goal_cart_world"])
    torch.testing.assert_close(
        fsm.panel_contact_orientation_seed,
        torch.tensor([[math.sqrt(0.5), 0.0, 0.0, math.sqrt(0.5)]]),
    )


def test_push_retract_executes_installed_obstacle_avoiding_path():
    fsm = TensorDoorFSM.__new__(TensorDoorFSM)
    fsm.Stage = SimpleNamespace(STOW_ARM_AFTER_PUSH=14)
    fsm.device = torch.device("cpu")
    fsm.stage = torch.tensor([14], dtype=torch.int64)
    fsm.stage_steps = torch.tensor([1], dtype=torch.int32)
    fsm.active_arm_retract_pose_local = torch.tensor([[0.3, 0.0, 0.3, 0.0, 0.0, math.pi / 2.0]])
    fsm.ee_orientation_command = torch.tensor([[1.0, 0.0, 0.0, 0.0]])
    fsm.arm_induced_pitch = torch.zeros(1)
    fsm.q_closed = torch.zeros(1)
    fsm.q_open = -torch.ones(1)
    fsm._base_hold_command = lambda state, rows, buffers=None: (
        torch.zeros((len(rows), 3)),
        torch.zeros(len(rows)),
        torch.zeros(len(rows)),
    )
    fsm.env = SimpleNamespace(get_goal_reference_quat=lambda: torch.tensor([[1.0, 0.0, 0.0, 0.0]]))
    buffers = SimpleNamespace(
        base=torch.zeros((1, 3)),
        ee_cart=torch.zeros((1, 3)),
        ee_quat=torch.tensor([[1.0, 0.0, 0.0, 0.0]]),
        ee_quat_enabled=torch.zeros(1, dtype=torch.bool),
        ee_rpy=torch.zeros((1, 3)),
        arm_joint_mode=torch.ones(1, dtype=torch.bool),
        gripper=torch.zeros((1, 1)),
    )

    target = torch.tensor([[.32, .08, .35]])
    turn = torch.tensor([[math.cos(.1), 0., 0., math.sin(.1)]])
    fsm.release_restore_path = SimpleNamespace(current=lambda rows, advance=True: (target, turn), index=torch.zeros(1,dtype=torch.long), length=torch.ones(1,dtype=torch.long))
    fsm.release_restore_aperture_path = torch.zeros(1,1)
    def publish(rows, position, orientation, output):
        output.ee_cart[rows] = position
        output.ee_quat[rows] = orientation
    fsm.arm_pose_target = publish
    fsm.command_stow_arm_after_push({}, buffers)

    torch.testing.assert_close(buffers.ee_cart, target)
    torch.testing.assert_close(buffers.ee_quat, turn)


def test_terminal_hold_dispatches_exact_zero_after_reversal_filter(monkeypatch):
    from gr00t.rl.robot_control.base_trajectory import BasePoseTrajectory

    fsm = TensorDoorFSM.__new__(TensorDoorFSM)
    fsm.through_preset_start=torch.tensor([2])
    fsm.through_reset_started=torch.tensor([False])
    fsm.through_arm_only=torch.zeros(1,dtype=torch.bool)
    fsm._middle_reset_front_clear=lambda state,rows:torch.ones(len(rows),dtype=torch.bool)
    fsm.pull_door = False
    fsm.through_trajectory = BasePoseTrajectory(1, "cpu")
    fsm.through_trajectory.length[:] = 1
    fsm.through_ee_positions=torch.zeros(1,fsm.through_trajectory.capacity,3)
    fsm.through_ee_orientations=torch.tensor([1.,0.,0.,0.]).expand(1,fsm.through_trajectory.capacity,4)
    sent_ee=[]
    fsm.arm_pose_target=lambda rows,p,q,buffers:sent_ee.append((p,q))
    fsm.device = torch.device("cpu")
    fsm.Stage = SimpleNamespace(PASS_THROUGH_DOORWAY=16, SUCCESS=17)
    fsm.stage = torch.tensor([16], dtype=torch.int64)
    fsm.stage_steps = torch.zeros(1, dtype=torch.int32)
    fsm.through_command_xy = torch.zeros((1, 2))
    fsm.through_command_yaw = torch.zeros(1)
    fsm.through_stop_latched = torch.zeros(1, dtype=torch.bool)
    fsm.base_arrival_confirmed = torch.ones(1, dtype=torch.bool)
    fsm.base_arrival_settle_steps = torch.full((1,), 25, dtype=torch.int32)
    fsm.base_arrival_max_settle_steps = torch.zeros(1, dtype=torch.int32)
    fsm.base_arrival_required_frames = torch.full((1,), 25, dtype=torch.int32)
    fsm.base_arrival_inner_distance = torch.full((1,), 0.08)
    fsm.base_arrival_outer_distance = torch.full((1,), 0.30)
    fsm.base_arrival_inner_yaw = torch.full((1,), 0.08)
    fsm.base_arrival_outer_yaw = torch.full((1,), 0.20)
    fsm.initial_door_root = torch.tensor([[-1.284, 0.0, 0.0]])
    fsm.door_forward = torch.tensor([[1.0, 0.0, 0.0]])
    fsm.through_motion_ready = torch.ones(1, dtype=torch.bool)
    fsm.base_command_previous = torch.tensor([[0.2, -0.2, 0.2]])
    fsm.base_reversal_pending_sign = torch.zeros((1, 3), dtype=torch.int8)
    fsm.base_reversal_pending_steps = torch.zeros((1, 3), dtype=torch.int32)
    fsm.base_reversal_lock_steps = torch.full((1, 3), 5, dtype=torch.int32)
    fsm.pending_station_distance = torch.zeros(1)
    fsm.pending_yaw_error = torch.zeros(1)
    fsm.middle_arm_joint_target = torch.zeros((1, 6))
    fsm.through_retracted_joint_target = torch.zeros((1, 6))
    fsm._tail_clearance = lambda state, rows: torch.full((len(rows),), .01)
    fsm.q_closed = torch.zeros(1)
    fsm.env = SimpleNamespace(arm_joint_ids=torch.arange(6))
    state = {"root_states": torch.tensor([[0.0, 0.0, 0.5, 1.0] + [0.0] * 9]),
             "dof_pos": torch.zeros(1, 6)}
    buffers = SimpleNamespace(
        base=torch.ones((1, 3)),
        arm_joint_mode=torch.zeros(1, dtype=torch.bool),
        arm_joint=torch.ones((1, 6)),
        gripper=torch.ones((1, 1)),
    )

    original_base_target=fsm.base_target
    tracking_options={}
    def capture_tracking(*args,**kwargs):
        tracking_options.update(kwargs)
        return original_base_target(*args,**kwargs)
    fsm.base_target=capture_tracking
    # Reaching middle physically must not skip the remaining EE prefix
    # before the scheduled front-clear reset.
    fsm.through_trajectory.length[:] = 3
    fsm.command_pass_through_doorway(state, buffers)
    assert not fsm.through_stop_latched.item()
    assert sent_ee and not buffers.arm_joint_mode.any()
    assert fsm.through_trajectory.index.item() == 1
    fsm.through_trajectory.index[:] = 2
    # A lagging actual base must not trigger reset just because its plan clock
    # reached the switch. Keep the clock and last EE reference until front-clear.
    fsm._middle_reset_front_clear=lambda state,rows:torch.zeros(len(rows),dtype=torch.bool)
    fsm.command_pass_through_doorway(state,buffers)
    assert not fsm.through_reset_started.any()
    assert fsm.through_trajectory.index.item()==2
    assert not fsm.through_stop_latched.any()
    fsm._middle_reset_front_clear=lambda state,rows:torch.ones(len(rows),dtype=torch.bool)
    fsm.command_pass_through_doorway(state, buffers)

    torch.testing.assert_close(buffers.base, torch.zeros((1, 3)))
    assert fsm.through_stop_latched.tolist() == [True]
    torch.testing.assert_close(fsm.pending_station_distance, torch.zeros(1))
    torch.testing.assert_close(fsm.pending_yaw_error, torch.zeros(1))
    assert tracking_options.get('toward_target_only') is True
    fsm.through_trajectory.length[:] = 1
    fsm.through_trajectory.index[:] = 0
    fsm.through_preset_start[:]=0

    # Recorded push seed7: after a valid stop, middle error oscillated across
    # .05rad while the entire robot remained >.15m beyond the plane. That must
    # delay final acceptance, not restart the base for one-frame corrections.
    fsm.through_trajectory.poses[0,0] = torch.tensor([.1,0.,.25])
    state['dof_pos'][0,0] = .061
    buffers.base.fill_(1.)
    fsm.command_pass_through_doorway(state,buffers)
    assert fsm.through_stop_latched.item()
    assert not buffers.base.any()
    # The latch does not hide a real crossing-clearance loss, and cannot be
    # reacquired before middle has actually been reached again.
    fsm._tail_clearance = lambda state,rows: torch.full((len(rows),),-.01)
    fsm.command_pass_through_doorway(state,buffers)
    assert not fsm.through_stop_latched.item() and buffers.base.any()
    fsm._tail_clearance = lambda state,rows: torch.full((len(rows),),.16)
    fsm.command_pass_through_doorway(state,buffers)
    assert not fsm.through_stop_latched.item()

    # Seed187 reversed a small lateral correction into a large command just
    # before the mandatory terminal stop. Match approach's zero-crossing
    # dispatch instead of holding the old sign and releasing a late pulse.
    from gr00t.rl.robot_control import execution
    desired = torch.tensor([[.1, -.01, -.2]])
    monkeypatch.setattr(execution, 'track_base_pose', lambda roots, *a, **kw:
        (desired.clone(), torch.ones(1), torch.zeros(1)))
    fsm._tail_clearance = lambda state, rows: torch.full((len(rows),), -.1)
    fsm.stop_base(torch.tensor([0]), None)
    fsm.command_pass_through_doorway(state, buffers)
    assert buffers.base[0, 1] == -.01
    desired[0, 1] = .24
    fsm.command_pass_through_doorway(state, buffers)
    assert buffers.base[0, 1] == 0.
    fsm.command_pass_through_doorway(state, buffers)
    assert buffers.base[0, 1] == .24
    state['dof_pos'].zero_()
    fsm._tail_clearance = lambda state, rows: torch.full((len(rows),), .16)
    fsm.command_pass_through_doorway(state, buffers)
    assert not buffers.base.any()
    assert not fsm.base_command_previous.any()
    # Before planning installs a bank, keep the previous actuator command.
    fsm.through_trajectory.length.zero_()
    fsm.through_stop_latched.zero_()
    fsm.command_pass_through_doorway(state, buffers)
    assert not fsm.through_stop_latched.item()
    torch.testing.assert_close(buffers.arm_joint, fsm.through_retracted_joint_target)
    # Already crossed with a large arm error: no trajectory, no base pulse,
    # dispatch the existing middle joint preset immediately.
    fsm.through_arm_only[:]=True
    fsm.through_reset_started[:]=True
    state['dof_pos'][:]=.4
    buffers.base.fill_(1.)
    fsm.middle_arm_joint_target[:]=.02
    fsm.command_pass_through_doorway(state,buffers)
    assert not buffers.base.any()
    assert not fsm.base_command_previous.any()
    assert fsm.through_stop_latched.item()
    assert buffers.arm_joint_mode.all()
    torch.testing.assert_close(buffers.arm_joint,fsm.middle_arm_joint_target)




def test_approach_checks_random_station_instead_of_nominal_station():
    fsm = TensorDoorFSM.__new__(TensorDoorFSM)
    fsm.Stage = SimpleNamespace(APPROACH_HANDLE=0)
    fsm.mask = lambda stage: torch.tensor([True])
    fsm.approach_trajectory = SimpleNamespace(index=torch.zeros(1,dtype=torch.int64),
        sample=lambda rows:(torch.tensor([[.85,.04,.08]]),torch.zeros(1,3),torch.ones(1,dtype=torch.bool)))
    fsm.coupled_approach_ee = SimpleNamespace(index=torch.zeros(1,dtype=torch.int32))
    fsm.device = torch.device('cpu')
    fsm.station_xy = torch.tensor([[.85, .04]])
    fsm.station_yaw = torch.tensor([.08])
    fsm.nominal_station_xy = torch.tensor([[.85, 0.]])
    fsm.nominal_station_yaw = torch.zeros(1)
    fsm.pending_station_distance = torch.zeros(1)
    fsm.pending_yaw_error = torch.zeros(1)
    fsm.q_closed = torch.zeros(1)
    fsm.arm_trajectory = fsm.gripper_target = lambda *args, **kwargs: None

    def track(state, rows, xy, yaw, acceptance_xy, acceptance_yaw, **kwargs):
        torch.testing.assert_close(acceptance_xy, fsm.station_xy)
        torch.testing.assert_close(acceptance_yaw, fsm.station_yaw)
        return None, torch.zeros(1), torch.zeros(1)

    fsm._track_station = track
    fsm.command_approach_handle({}, SimpleNamespace())


def test_control_joint_speed_uses_control_frame_displacement_not_physx_spike():
    fsm = TensorDoorFSM.__new__(TensorDoorFSM)
    fsm.dt = 0.02
    fsm.previous_dof_position = torch.zeros((1, 2))
    fsm.control_joint_velocity = torch.zeros((1, 2))
    state = {
        "dof_pos": torch.tensor([[0.001, -0.0004]]),
        "dof_vel": torch.tensor([[12.0, -8.0]]),
    }

    fsm.update_control_joint_velocity(state)
    speed = fsm.control_joint_speed(state, torch.tensor([0]), 0)

    torch.testing.assert_close(speed, torch.tensor([0.05]))


@pytest.mark.parametrize("pull_door", [False, True])
def test_release_completion_dispatches_directly_to_restore_planner(pull_door):
    from gr00t.rl.scripts.doorman_auto_open import Stage
    from gr00t.rl.auto_open.tensor_planning import TensorPlanningCoordinator

    fsm = TensorDoorFSM.__new__(TensorDoorFSM)
    fsm.Stage = Stage
    fsm.pull_door = pull_door
    fsm.terminal_stage = None
    fsm.stage = torch.tensor([int(Stage.RELEASE_HANDLE)] * 3)
    fsm.stage_steps = torch.zeros(3, dtype=torch.int64)
    fsm.through_motion_ready = torch.zeros(3, dtype=torch.bool)
    fsm.through_trajectory = SimpleNamespace(length=torch.zeros(3, dtype=torch.int64))
    fsm.mask = lambda stage: fsm.stage == int(stage)
    fsm.update_control_joint_velocity = lambda state: None
    empty = torch.empty(0, dtype=torch.int64)
    # Exercise real dispatch; unrelated stages are idle in this release snapshot.
    for name in (
        "advance_pass_through_doorway", "advance_push_panel_open",
        "advance_advance_to_next_push_station", "advance_stow_arm_after_push",
        "advance_move_to_panel_standoff", "advance_move_to_panel_station",
        "advance_pry_door_open", "advance_insert_into_door_gap",
        "advance_follow_wall_to_panel", "advance_move_to_gap_station",
        "advance_stow_arm_and_close_gripper", "advance_reset_handle",
        "advance_open_door_with_handle", "advance_press_handle", "advance_joint_grasp",
        "advance_approach_handle", "apply_timeouts",
    ):
        setattr(fsm, name, lambda *args: empty)
    ready = torch.tensor([2, 0])
    fsm.advance_release_handle = lambda state: ready
    state = {"measured_release_snapshot": object()}
    events = fsm.advance(state, finger_clearance=torch.ones(3))
    assert "retreat_plan" not in events
    torch.testing.assert_close(events["restore_plan"], ready)
    planner = TensorPlanningCoordinator.__new__(TensorPlanningCoordinator)
    calls = []
    planner.execute_plan = lambda method, actual_fsm, actual_state, rows, **kw: calls.append(
        (method, actual_fsm, actual_state, rows))
    planner.plan_events(fsm, state, events)
    assert len(calls) == 1
    method, actual_fsm, actual_state, rows = calls[0]
    assert method == "plan_restore" and actual_fsm is fsm and actual_state is state
    torch.testing.assert_close(rows, ready)


def test_release_interval_contact_cannot_block_open_gripper_before_stow():
    from enum import IntEnum
    fsm=TensorDoorFSM.__new__(TensorDoorFSM)
    fsm.device=torch.device('cpu')
    fsm.Stage=IntEnum('Stage',{'RELEASE_HANDLE':1})
    fsm.mask=lambda stage:torch.tensor([True])
    fsm.q_open=torch.tensor([-1.])
    fsm.release_restore_aperture_path=torch.tensor([[-1.]])
    fsm.release_handoff=torch.zeros(1,dtype=torch.long)
    fsm.release_restore_path=SimpleNamespace(index=torch.zeros(1,dtype=torch.long))
    fsm.stage_steps=torch.ones(1,dtype=torch.int32)
    fsm.record_acceptance=lambda *a,**k:None
    state=dict(gripper_position=torch.tensor([[-1.]]),
               release_interval_blocking_handle_contacts=torch.tensor([[True,True]]))
    assert fsm.advance_release_handle(state).tolist()==[0]


@pytest.mark.parametrize('device',['cpu','cuda'])
def test_reset_handle_finishes_when_final_command_is_emitted_without_angle_or_settle_gate(device):
    if device=='cuda' and not torch.cuda.is_available():pytest.skip('CUDA unavailable')
    fsm=TensorDoorFSM.__new__(TensorDoorFSM)
    fsm.device=device;fsm.Stage=SimpleNamespace(RESET_HANDLE=8)
    fsm.stage=torch.tensor([8,8,9],device=device)
    fsm.stage_steps=torch.zeros(3,device=device,dtype=torch.long)
    fsm.q_closed=torch.zeros(3,device=device)
    fsm.reset_handle_command_complete=torch.zeros(3,device=device,dtype=torch.bool)
    fsm.turn_path=PaddedPathBank(3,3,device)
    rows=torch.tensor([0,1],device=device)
    positions=torch.zeros(2,3,3,device=device);positions[:,:,0]=torch.arange(3,device=device)
    orientations=torch.zeros(2,3,4,device=device);orientations[:,:,0]=1
    fsm.turn_path.install_tensor(rows,positions,orientations,torch.tensor([1,3],device=device))
    sent=[];acceptance=[]
    def emit(rows,path,buffers):
        p,_=path.current(rows,advance=True);sent.append(p.clone())
    fsm.arm_trajectory=emit
    fsm._base_hold_command=fsm.gripper_target=lambda *args:None
    fsm.record_acceptance=lambda *args,**kwargs:acceptance.append((args,kwargs))
    state={'door_joint_position':torch.tensor([[.4],[-.5],[0.]],device=device)}
    assert fsm.advance_reset_handle(state).tolist()==[]
    fsm.command_reset_handle(state,None)
    assert fsm.advance_reset_handle(state).tolist()==[0]
    fsm.stage[0]=9
    fsm.command_reset_handle(state,None)
    assert fsm.turn_path.complete(torch.tensor([1],device=device)).item()
    assert fsm.advance_reset_handle(state).tolist()==[]  # Last sample not emitted yet.
    fsm.command_reset_handle(state,None)
    assert sent[-1][0,0]==2
    assert fsm.advance_reset_handle(state).tolist()==[1]  # No extra ten-frame wait.
    assert set(acceptance[-1][0][2])=={'command_complete'}
    assert acceptance[-1][1]['required_streak']==1
