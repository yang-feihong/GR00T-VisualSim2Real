"""Pick orchestration must preserve low world targets and shared execution contracts."""

import ast
import math
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from gr00t.rl.robot_control.acceptance import TensorContactWindow, TensorJointStabilityWindow
from gr00t.rl.robot_control.execution import StageExecutionMixin, TensorCommandBuffers
from gr00t.rl.robot_control.motion_math import _euler_xyz_quat
from gr00t.rl.pick import asset_grasp_sampling, controller, planning
from gr00t.rl.pick.controller import PickController, PickStage


def test_pick_uses_shared_directional_contact_speed_limits():
    from gr00t.rl.third_party.visual_wholebody_lowlevel.legged_gym.envs.manip_loco import (
        gripper_control,
    )

    source = Path(__file__).resolve().parents[1] / "pick" / "environment.py"
    settings = next(
        node.value
        for node in ast.walk(ast.parse(source.read_text()))
        if isinstance(node, ast.Assign)
        and any(
            isinstance(target, ast.Attribute) and target.attr == "gripper_control_options"
            for target in node.targets
        )
    )
    options = {
        key.value: ast.literal_eval(value)
        for key, value in zip(settings.keys, settings.values)
        if isinstance(value, ast.Constant)
    }
    assert "free_close_step" not in options
    assert "contact_close_step" not in options
    assert "free_command_lead" not in options
    assert options == {}
    previous = torch.tensor([[-0.8], [-0.8], [-0.8]])
    target, held = gripper_control.advance_gripper_actuator_targets(
        torch.zeros_like(previous),
        previous,
        previous,
        torch.tensor([False, False, True]),
        torch.tensor([[0.0, 0.0], [2.0, 0.0], [2.0, 2.0]]),
        **options,
    )
    torch.testing.assert_close(target - previous, torch.tensor([[0.020], [0.010], [0.000]]))
    assert held.tolist() == [False, False, True]


def test_natural_gaze_optical_centers_follow_q2_q3_fk_not_vertical_translation():
    from gr00t.rl.robot_control.kinematics import b2z1_gripper_pose_and_jacobian, quaternion_xyzw_to_matrix
    from gr00t.rl.pick.gaze import camera_pose, natural_gaze_candidates

    roots = torch.zeros(1, 101, 13)
    roots[..., 2], roots[..., 3] = 0.53, 1
    initial = torch.tensor([[-1.57, 2.6, -1.5, 0.4, 0.0, 0.0]])
    target = torch.tensor([[1.3, 0.0, 0.82]])
    limits = initial.new_tensor([[-3.14, 3.14], [0, 2.96], [-2.87, 0], [-2, 2], [-2, 2], [-3, 3]])
    p, q, joints, expanded, shoulder, _ = natural_gaze_candidates(
        roots, initial, target, limits, 0.02, torch.zeros(1, 3)
    )
    fk_p, fk_r, _ = b2z1_gripper_pose_and_jacobian(
        expanded[..., :3], expanded[..., [4, 5, 6, 3]], joints
    )
    expected_eye, _ = camera_pose(fk_p, fk_r)
    eye, axis = camera_pose(p, quaternion_xyzw_to_matrix(q[..., [1, 2, 3, 0]]))
    torch.testing.assert_close(eye, expected_eye)
    assert (eye[..., :2] - eye[:1, ..., :2]).norm(dim=-1).amax() > 0.05
    expected_q2 = (initial[0, 1] + shoulder).clamp(*limits[1])
    torch.testing.assert_close(joints[..., 1], expected_q2[:, None].expand_as(joints[..., 1]))
    torch.testing.assert_close(
        joints[..., [0, 3, 4, 5]], initial[:, None, [0, 3, 4, 5]].expand(len(shoulder), 101, 4)
    )
    direction = target[:, None] - eye
    torch.testing.assert_close(
        axis, direction / direction.norm(dim=-1, keepdim=True), atol=1e-5, rtol=0
    )


def test_live_gaze_uses_measured_camera_center_without_moving_planned_center():
    from gr00t.rl.robot_control.kinematics import quaternion_xyzw_to_matrix
    from gr00t.rl.pick.gaze import camera_pose, gaze_from_actual_camera

    roots = torch.zeros(1, 2, 13)
    roots[..., 3] = 1
    target = torch.tensor([[1.0, 0.1, 0.8]])
    p = torch.tensor([[[0.5, 0.0, 0.9], [0.5, 0.0, 0.9]]])
    q = torch.tensor([[[1.0, 0.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0]]])
    planned_p, planned_q = p[:, -1], q[:, -1]
    actual_p = planned_p + torch.tensor([[0.0, 0.0, 0.1]])
    actual_q = planned_q.clone()
    planned_eye, _ = camera_pose(planned_p, quaternion_xyzw_to_matrix(planned_q[:, [1, 2, 3, 0]]))
    actual_eye, _ = camera_pose(actual_p, quaternion_xyzw_to_matrix(actual_q[:, [1, 2, 3, 0]]))
    command_p, command_q = gaze_from_actual_camera(
        planned_p, planned_q, actual_p, actual_q, target, torch.zeros(1, 3), torch.ones(1)
    )
    eye, axis = camera_pose(command_p, quaternion_xyzw_to_matrix(command_q[:, [1, 2, 3, 0]]))
    desired = target - actual_eye
    torch.testing.assert_close(
        axis, desired / desired.norm(dim=-1, keepdim=True), atol=1e-5, rtol=0
    )
    torch.testing.assert_close(eye, planned_eye)
    assert (command_p[:, 2] >= target[:, 2]).all()


def test_approach_offsets_are_seeded_bounded_and_do_not_consume_global_rng():
    from gr00t.rl.pick.gaze import sample_approach_offsets

    state = torch.random.get_rng_state()
    sample = sample_approach_offsets(1700, "cpu")
    torch.testing.assert_close(sample, sample_approach_offsets(1700, "cpu"))
    assert not torch.equal(sample, sample_approach_offsets(1701, "cpu"))
    assert torch.all(sample.abs() <= torch.deg2rad(torch.tensor([5.0, 3.0, 3.0, 10.0])))
    assert torch.equal(state, torch.random.get_rng_state())


@pytest.mark.parametrize("roll", [-math.pi, -math.pi / 2, 0.15, math.pi / 2, math.pi])
def test_camera_roll_is_about_actual_optical_axis_and_preserves_camera_center(roll):
    from gr00t.rl.robot_control.kinematics import quaternion_xyzw_to_matrix
    from gr00t.rl.pick.gaze import camera_pose, perturb_camera_aim

    positions = torch.tensor([[[0.5, 0.1, 0.8], [0.5, 0.1, 0.8]]])
    orientations = torch.tensor([[[1.0, 0, 0, 0], [1.0, 0, 0, 0]]])
    offsets = torch.tensor([[0.0, 0.0, roll]])
    p, q = perturb_camera_aim(positions, orientations, offsets, 2.0)
    before_eye, before_axis = camera_pose(
        positions, quaternion_xyzw_to_matrix(orientations[..., [1, 2, 3, 0]])
    )
    after_eye, after_axis = camera_pose(p, quaternion_xyzw_to_matrix(q[..., [1, 2, 3, 0]]))
    torch.testing.assert_close(after_eye, before_eye)
    torch.testing.assert_close(after_axis, before_axis)
    torch.testing.assert_close(p[:, 0], positions[:, 0])
    torch.testing.assert_close(q[:, 0], orientations[:, 0])
    assert not torch.allclose(q[:, -1], orientations[:, -1])
    p, q = perturb_camera_aim(positions, orientations, torch.tensor([[0.04, -0.03, 0.15]]), 2.0)
    eye, axis = camera_pose(p, quaternion_xyzw_to_matrix(q[..., [1, 2, 3, 0]]))
    torch.testing.assert_close(eye, before_eye)
    assert not torch.allclose(axis[:, -1], before_axis[:, -1])
    p_roll, q_roll = perturb_camera_aim(
        positions, orientations, torch.tensor([[0.04, -0.03, roll]]), 2.0
    )
    eye_roll, axis_roll = camera_pose(p_roll, quaternion_xyzw_to_matrix(q_roll[..., [1, 2, 3, 0]]))
    torch.testing.assert_close(eye_roll, eye)
    torch.testing.assert_close(axis_roll, axis)


@pytest.mark.parametrize("device", ["cpu", "cuda:0"])
def test_approach_gaze_is_q3_rotation_fk_with_real_camera_mount(device):
    from gr00t.rl.robot_control.kinematics import b2z1_gripper_pose_and_jacobian
    from gr00t.rl.pick.gaze import camera_pose, q3_gaze_path

    if device.startswith("cuda") and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    initial = torch.tensor(
        [[-1.57, 2.6, -1.5, 0.4, 0.0, 0.0], [-1.55, 2.62, -1.48, 0.38, 0.02, -0.01]],
        device=device,
    )
    roots = torch.zeros(2, 101, 13, device=device)
    roots[..., 2], roots[..., 3] = 0.53, 1
    desired = initial.clone()
    desired[:, 2] = torch.tensor([-1.9, -1.1], device=device)
    p, r, _ = b2z1_gripper_pose_and_jacobian(roots[:, 0, :3], roots[:, 0, [4, 5, 6, 3]], desired)
    camera, optical = camera_pose(p, r)
    target = camera + 2 * optical
    limits = initial.new_tensor([[-3.14, 3.14], [0, 2.96], [-2.87, 0], [-2, 2], [-2, 2], [-3, 3]])
    positions, orientations, joints = q3_gaze_path(roots, initial, target, limits, 0.02)
    torch.testing.assert_close(joints[:, 0], initial)
    torch.testing.assert_close(joints[:, -1], desired, atol=2e-5, rtol=0)
    torch.testing.assert_close(
        joints[..., [0, 1, 3, 4, 5]], initial[:, None, [0, 1, 3, 4, 5]].expand(2, 101, 5)
    )
    expected_p, expected_r, _ = b2z1_gripper_pose_and_jacobian(
        roots[..., :3], roots[..., [4, 5, 6, 3]], joints
    )
    torch.testing.assert_close(positions, expected_p)
    assert orientations.shape == (2, 101, 4)
    camera, optical = camera_pose(positions[:, -1], expected_r[:, -1])
    direction = target - camera
    torch.testing.assert_close(
        optical, direction / direction.norm(dim=-1, keepdim=True), atol=2e-5, rtol=0
    )


def test_auxiliary_ground_hiding_preserves_physics_and_scene_floor():
    from pxr import Usd, UsdGeom, UsdPhysics

    from gr00t.rl.simulator.isaacsim.scene_rendering import hide_auxiliary_ground_mesh

    stage = Usd.Stage.CreateInMemory()
    visual = UsdGeom.Mesh.Define(stage, "/World/ground/terrain/Environment/Geometry")
    collider = UsdGeom.Plane.Define(stage, "/World/ground/terrain/GroundPlane/CollisionPlane")
    UsdPhysics.CollisionAPI.Apply(collider.GetPrim()).CreateCollisionEnabledAttr(True)
    scene_floor = UsdGeom.Mesh.Define(stage, "/World/VlnverseScene/floor")
    before = collider.GetPrim().GetPrimStack()[0].GetAsText()
    hide_auxiliary_ground_mesh(stage, "/World/ground")
    assert visual.ComputeVisibility() == "invisible"
    assert scene_floor.ComputeVisibility() == "inherited"
    assert collider.GetPrim().IsActive()
    assert collider.GetPrim().GetPrimStack()[0].GetAsText() == before


@pytest.mark.parametrize("task_kind", ["pick_external", "pick_basket"])
@pytest.mark.parametrize("yaw", [0.0, 1.5707963267948966])
def test_pick_diagnostic_views_look_at_their_subjects(task_kind, yaw):
    from gr00t.rl.robot_control.planning_geometry import _quat_rotate
    from gr00t.rl.pick.cameras import DIAGNOSTIC_VIEWS, diagnostic_pose, diagnostic_view_label

    root = torch.tensor(
        [
            1.0,
            2.0,
            0.5,
            torch.cos(torch.tensor(yaw / 2)),
            0.0,
            0.0,
            torch.sin(torch.tensor(yaw / 2)),
        ]
    )
    item = torch.tensor([2.0, 2.0, 0.1])
    arm = (0.22, 0.0, 0.17)
    basket = (-0.15, 0.0, 0.18)
    center = root[:3] + _quat_rotate(
        root[3:7], root.new_tensor(basket if task_kind == "pick_basket" else arm)
    )
    body_forward = torch.tensor([torch.cos(torch.tensor(yaw)), torch.sin(torch.tensor(yaw)), 0.0])
    for name in DIAGNOSTIC_VIEWS:
        eye, q = diagnostic_pose(
            name, root, item, task_kind=task_kind, arm_mount_local=arm, basket_center_local=basket
        )
        w, x, y, z = q
        forward = torch.stack((1 - 2 * (y * y + z * z), 2 * (x * y + w * z), 2 * (x * z - w * y)))
        target = item if name.startswith("object") and task_kind == "pick_external" else center
        if name == "robot_rear_diagnostic":
            assert abs(float(eye[2] - center[2])) < 1e-6
            torch.testing.assert_close((eye - center).norm(), torch.tensor(1.0))
        if name == "robot_top_diagnostic":
            torch.testing.assert_close(eye - center, torch.tensor([0.0, 0.0, 1.2]))
        if name == "object_top_diagnostic" and task_kind == "pick_external":
            torch.testing.assert_close(eye - target, torch.tensor([0.0, 0.0, 0.75]))
        if name == "object_side_diagnostic" and task_kind == "pick_external":
            assert (eye - target).norm() < 0.55
        if task_kind == "pick_basket" and name.startswith("object"):
            other_eye, _ = diagnostic_pose(
                name, root, item + 1, task_kind=task_kind, basket_center_local=basket
            )
            torch.testing.assert_close(other_eye, eye)
            assert not diagnostic_view_label(name, task_kind).startswith("object")
            torch.testing.assert_close(eye[2] - center[2], torch.tensor(0.60))
            if name == "object_top_diagnostic":
                torch.testing.assert_close(
                    torch.dot(eye - center, body_forward), torch.tensor(-0.52)
                )
        direction = target - eye
        torch.testing.assert_close(forward, direction / direction.norm(), atol=1e-6, rtol=0)
        torch.testing.assert_close(q.norm(), torch.tensor(1.0))


def test_basket_camera_center_comes_from_the_actual_basket():
    from gr00t.rl.pick.cameras import basket_camera_center_local
    from gr00t.rl.utils.b2z1_asset import ROBOT_USD

    center = torch.tensor(basket_camera_center_local(str(ROBOT_USD)))
    assert torch.isfinite(center).all() and center[2] > 0
    assert abs(float(center[1])) < 0.02


@dataclass
class InverseResult:
    command_position_world: torch.Tensor
    command_orientation_world_wxyz: torch.Tensor
    arm_joint_positions: torch.Tensor
    exact: torch.Tensor
    position_error: torch.Tensor
    orientation_error: torch.Tensor


def inverse_result(position, quaternion, *, projection=0.0, exact=None):
    count = len(position)
    return InverseResult(
        command_position_world=position + projection,
        command_orientation_world_wxyz=quaternion.clone(),
        arm_joint_positions=torch.zeros(count, 6),
        exact=torch.ones(count, dtype=torch.bool) if exact is None else exact,
        position_error=torch.zeros_like(position),
        orientation_error=torch.zeros(count, 3),
    )


@pytest.fixture
def cpu_contact_profiles(monkeypatch):
    from gr00t.rl.pick import grasp_quality, pocket

    if not torch.cuda.is_available():
        pytest.skip("Asset contact profiles are generated on GPU")
    profile = pocket.ContactProfiles.__new__(pocket.ContactProfiles)
    profile.maps = {
        key: value.cpu() for key, value in pocket.gripper_contact_profiles("cuda:0").maps.items()
    }
    original = pocket.gripper_contact_profiles
    monkeypatch.setattr(
        grasp_quality,
        "gripper_contact_profiles",
        lambda device: profile if str(device) == "cpu" else original(device),
    )
    return profile


def test_held_gripper_collision_uses_only_current_aperture(monkeypatch):
    from gr00t.rl.robot_control.planning_geometry import _quat_rotate
    from gr00t.rl.pick.collision import ArmCollisionSamples

    collision = ArmCollisionSamples.__new__(ArmCollisionSamples)
    fixed = torch.tensor([[0.1, 0, -0.01]])
    opened_moving = torch.tensor([[0.08, 0, 0.06]])
    monkeypatch.setattr(collision, "_gripper_local_surfaces", lambda _: (fixed, opened_moving))
    clouds = []

    def query(p, q, local):
        world = _quat_rotate(q[..., None, :], local) + p[..., None, :]
        clouds.append(world)
        return world[..., 2].amin(-1)

    positions = torch.tensor([[[0.0, 0, 1.0], [0.0, 0, 1.0]]])
    orientations = torch.tensor([[[1.0, 0, 0, 0], [1.0, 0, 0, 0]]])
    aperture = torch.tensor([[math.pi / 3, 0.0]])
    collision.gripper_pose_clearance(
        SimpleNamespace(
            rigid_surface_clearance=query,
            visible=lambda starts, ends, **kw: torch.ones(starts.shape[:-1], dtype=torch.bool),
        ),
        positions,
        orientations,
        aperture,
    )
    assert len(clouds) == 2
    torch.testing.assert_close(clouds[0], fixed + positions[..., None, :])
    torch.testing.assert_close(clouds[1][:, 0], opened_moving + positions[:, 0, None])
    angle = math.pi / 3
    expected_z = 1.0 - math.sin(angle) * 0.08 + math.cos(angle) * 0.06
    assert float(clouds[1][0, 1, 0, 2]) == pytest.approx(expected_z)


def fake_controller(monkeypatch, **options):
    from gr00t.rl.robot_control import pose_planning
    from gr00t.rl.pick import gaze

    monkeypatch.setattr(gaze, "solve_pose_targets", lambda p, q, **kwargs: inverse_result(p, q))

    monkeypatch.setattr(
        pose_planning, "solve_pose_targets", lambda p, q, **kwargs: inverse_result(p, q)
    )
    monkeypatch.setattr(controller, "read_arm_joint_limits", lambda path: np.array([[-3, 3]] * 6))
    collision = SimpleNamespace(
        base_outline_points=torch.tensor([[0.48, -0.06, 0], [0.48, 0.06, 0]]),
        arm_joint_ids=torch.arange(6),
        clearance=lambda geometry, roots, joints, **kwargs: torch.ones(roots.shape[:-1]),
    )
    monkeypatch.setattr(controller, "ArmCollisionSamples", lambda env: collision)
    root = torch.zeros(1, 13)
    root[:, 2], root[:, 3] = 0.536, 1
    object_state = root.clone()
    object_state[:, :3] = torch.tensor([0.65, 0, 0.03])
    state = {
        "root_states": root,
        "object_state": object_state,
        "dof_pos": torch.zeros(1, 6),
        "ee_pos": torch.tensor([[0.4, 0, 0.8]]),
        "ee_orn": torch.tensor([[1.0, 0, 0, 0]]),
        "object_finger_forces": torch.zeros(1, 2, 3),
    }
    env = SimpleNamespace(
        device="cpu",
        num_envs=1,
        arm_induced_pitch=0.0,
        dt=0.02,
        arm_joint_ids=torch.arange(6),
        gripper_joint_ids=torch.tensor([5]),
        get_control_state=lambda: state,
        get_goal_reference_origin=lambda: torch.zeros(1, 3),
        get_goal_reference_quat=lambda: torch.tensor([[1.0, 0, 0, 0]]),
        get_goal_center_offset_local=lambda: torch.tensor([[0.22, 0, 0.7]]),
        teleop_raw_commands=torch.zeros(1, 3),
        teleop_raw_ee_goal_cart=torch.zeros(1, 3),
        teleop_raw_ee_goal_orn_delta_rpy=torch.zeros(1, 3),
        gripper_pos_targets=torch.zeros(1, 1),
        teleop_world_ee_goal_orn_quat=torch.tensor([[1.0, 0, 0, 0]]),
        teleop_world_ee_goal_orn_quat_enabled=torch.zeros(1, dtype=torch.bool),
        teleop_arm_joint_pos_targets=torch.zeros(1, 6),
        teleop_arm_joint_control_mask=torch.ones(1, dtype=torch.bool),
    )
    episode = {
        "seed": 1700,
        "support_z": 0.0,
        "support_type": "floor",
        "object_position": [0.65, 0, 0.03],
        "base_yaw": 0,
        "base_xy": [0.0, 0.0],
        "station_xy": [0.1, 0],
        "station_yaw": 0,
        "asset": {"size_m": [0.06] * 3},
    }
    options.pop("defer_initial_station", None)
    options.pop("defer_approach_gaze", None)
    return PickController(env, episode, None, **options), state


def tensor_task(config, state):
    from gr00t.rl.pick.tensor_fsm import TensorPickFSM

    state.setdefault("contact_forces_w", torch.zeros(1, 0, 3))
    state.setdefault("object_finger_contact_points", torch.full((1, 2, 3), torch.nan))
    state.setdefault("distractor_states", torch.zeros(1, 0, 13))
    return TensorPickFSM(config.env, [config])


def command(task, state):
    buffers = TensorCommandBuffers.from_env(task.env)
    task.command(state, buffers)
    return buffers


def test_pick_approach_uses_real_shared_base_and_arm_execution(monkeypatch):
    config, state = fake_controller(monkeypatch)
    task = tensor_task(config, state)
    assert isinstance(task, StageExecutionMixin)
    buffers = command(task, state)
    assert isinstance(buffers, TensorCommandBuffers)
    assert torch.isfinite(buffers.base).all()
    assert not buffers.arm_joint_mode.any()
    assert task.base_reversal_pending_sign.dtype == torch.int8
    task.advance(state)
    assert int(task.stage[0]) == int(PickStage.APPROACH_OBJECT)


@pytest.mark.parametrize(
    "initial_height,final_height,lift_pass,height_pass",
    [
        (0.10, 0.21, True, False),
        (0.10, 0.305, True, True),
        (0.82, 0.905, False, True),
        (0.82, 0.915, True, True),
    ],
)
def test_retention_requires_both_object_world_height_and_net_lift(
    monkeypatch, initial_height, final_height, lift_pass, height_pass
):
    task, state = fake_controller(monkeypatch)
    task.current_stage = PickStage.VERIFY_RETENTION
    task.stage.fill_(int(PickStage.VERIFY_RETENTION))
    task.initial_object_z.fill_(initial_height)
    state["object_state"][:, 2] = final_height
    task.grasp_object_relative = state["object_state"][:, :3] - state["ee_pos"]
    task = tensor_task(task, state)
    task.advance(state)
    assert (
        bool(task._acceptance[(int(PickStage.VERIFY_RETENTION), "object_lift_m")]["current"])
        == lift_pass
    )
    assert (
        bool(
            task._acceptance[(int(PickStage.VERIFY_RETENTION), "object_height_above_ground_m")][
                "current"
            ]
        )
        == height_pass
    )


def test_invalid_approach_gaze_fails_before_any_motion_command(monkeypatch):
    task, state = fake_controller(monkeypatch)
    task.approach_gaze_valid = False
    assert not task.approach_gaze_valid
    task = tensor_task(task, state)
    assert not command(task, state).base.any()
    task.advance(state)
    assert int(task.stage[0]) == int(PickStage.FAILURE)


def test_grasp_acceptance_allows_crouched_base_and_publishes_original_low_target(monkeypatch):
    task, state = fake_controller(monkeypatch)
    low = torch.tensor([[[0.6, 0, 0.11]]])
    quat = torch.tensor([[[1.0, 0, 0, 0]]])
    task.install_arm_path(low, quat)
    task.current_stage = PickStage.MOVE_TO_GRASP
    task.stage.fill_(int(PickStage.MOVE_TO_GRASP))
    state["root_states"][:, 2] = 0.22
    state["ee_pos"] = low[:, 0].clone()
    task = tensor_task(task, state)
    buffers = command(task, state)
    torch.testing.assert_close(buffers.ee_cart + torch.tensor([[0.22, 0, 0.7]]), low[:, 0])
    task.advance(state)
    assert int(task.stage[0]) != int(PickStage.FAILURE)
    assert task._acceptance[(int(PickStage.MOVE_TO_GRASP), "start_reached_or_persistent_no_motion")]["current"].all()


def test_contact_recency_tolerates_solver_zero_but_expires_real_contact_loss():
    window = TensorContactWindow(1, 2, "cpu", memory_frames=5)
    force = torch.tensor([[[3.0, 0, 0], [-3.0, 0, 0]]])
    points = torch.tensor([[[0.0, 0, -0.02], [0.0, 0, 0.02]]])
    recent, _, _ = window.update(force, points)
    assert recent.all()
    for _ in range(5):
        recent, _, _ = window.update(torch.zeros_like(force), torch.full_like(points, torch.nan))
        assert recent.all()
        torch.testing.assert_close(window.last_points, points)
    recent, _, age = window.update(torch.zeros_like(force), points)
    assert not recent.any()
    assert (age == 6).all()


def test_initial_visibility_requires_both_static_and_robot_clearance():
    from gr00t.rl.pick.initialization import initial_visibility

    root = torch.zeros(1, 13)
    root[:, 2], root[:, 3] = 0.55, 1
    state = {"root_states": root, "object_state": torch.tensor([[2.0, 0, 0.55]])}
    clear = SimpleNamespace(visible=lambda head, target: torch.ones(1, dtype=torch.bool))
    blocked = SimpleNamespace(visible=lambda head, target: torch.zeros(1, dtype=torch.bool))
    distance, heading, fov, self_clear, scene_clear = initial_visibility(state, clear, blocked)
    assert 1 < distance.item() < 3
    assert heading.item() > 0.5
    assert fov.all() and scene_clear.all()
    assert not self_clear.any()
    _, _, _, self_clear, scene_clear = initial_visibility(state, blocked, clear)
    assert self_clear.all() and not scene_clear.any()


def test_shared_gripper_sensor_hook_preserves_door_default_and_supports_pick_override():
    path = (
        Path(__file__).parents[1]
        / "third_party/visual_wholebody_lowlevel/legged_gym/envs/manip_loco/manip_loco.py"
    )
    tree = ast.parse(path.read_text())
    cls = next(
        node
        for node in tree.body
        if isinstance(node, ast.ClassDef) and node.name == "ManipLocoIsaacLab"
    )
    names = {"get_gripper_target_contact_sensors", "_update_gripper_actuator_targets"}
    methods = [
        node for node in cls.body if isinstance(node, ast.FunctionDef) and node.name in names
    ]
    received, options = [], []

    def advance(*args, **kwargs):
        received.append(args[-1].clone())
        options.append(kwargs)
        return args[2], args[3]

    scope = {
        "torch": torch,
        "fixed_norm": lambda value: value.norm(dim=-1),
        "advance_gripper_actuator_targets": advance,
    }
    exec(compile(ast.Module(body=methods, type_ignores=[]), str(path), "exec"), scope)

    def sensor(x):
        return SimpleNamespace(
            data=SimpleNamespace(force_matrix_w=torch.tensor([[[[x, 0.0, 0.0]]]]))
        )

    env = SimpleNamespace(
        num_envs=1,
        device="cpu",
        dof_pos=torch.zeros(1, 1),
        gripper_joint_ids=[0],
        gripper_pos_targets=torch.zeros(1, 1),
        gripper_actuator_targets=torch.zeros(1, 1),
        gripper_contact_hold_active=torch.zeros(1, dtype=torch.bool),
        handle_contact_sensors=[sensor(2.0), sensor(3.0)],
        dt=0.02,
    )
    env.get_gripper_target_contact_sensors = lambda: scope["get_gripper_target_contact_sensors"](
        env
    )
    scope["_update_gripper_actuator_targets"](env)
    torch.testing.assert_close(received[-1], torch.tensor([[2.0, 3.0]]))
    assert options[-1] == {"dt": 0.02}
    env.get_gripper_target_contact_sensors = lambda: [sensor(4.0), sensor(5.0)]
    env.gripper_control_options = {"contact_force_threshold": 8.0}
    scope["_update_gripper_actuator_targets"](env)
    torch.testing.assert_close(received[-1], torch.tensor([[4.0, 5.0]]))
    assert options[-1] == {"dt": 0.02, **env.gripper_control_options}


def test_object_pose_window_measures_motion_not_solver_reported_velocity():
    positions = torch.tensor([[[5.0, -3.0, 0.8]]]).expand(2, 15, 3).clone()
    positions[0, :, 0] += torch.arange(15) * 0.02 * 0.06
    speed = controller.pose_window_speed(positions, 0.02)
    torch.testing.assert_close(speed, torch.tensor([0.06, 0.0]), atol=1e-5, rtol=1e-4)
    assert speed[0] > 0.05 and speed[1] < 0.05


def test_joint_stability_window_requires_settled_actual_positions():
    window = TensorJointStabilityWindow(2, 1, "cpu")
    rows = torch.arange(2)
    for step in range(15):
        stable, span = window.update(torch.tensor([[-0.7], [-0.7 + 0.001 * step]]), rows)
    assert stable.tolist() == [True, False]
    torch.testing.assert_close(span[0], torch.tensor(0.0))
    assert span[1] > 0.01


def test_lifting_preserves_contact_threshold(monkeypatch):
    task, state = fake_controller(monkeypatch)
    options = {
        "contact_force_threshold": 11.0,
    }
    task.env.gripper_control_options = options.copy()
    task = tensor_task(task, state)
    task.stage.fill_(int(PickStage.GRASP_OBJECT))
    task.transition(task.rows, PickStage.LIFT_OBJECT)
    command(task, state)
    assert task.env.gripper_control_options == options


def test_jaw_distal_limits_follow_actual_moving_mesh_at_each_angle():
    from gr00t.rl.pick.pocket import _moving_vertices, gripper_pocket_geometry, jaw_distal_limits

    angle = torch.tensor([0.0, 0.45, math.pi / 3])
    points = _moving_vertices("cpu", angle.dtype)
    result = jaw_distal_limits(angle)
    torch.testing.assert_close(result[:, 0], gripper_pocket_geometry()["front_x"].expand(3))
    expected = (angle.cos()[:, None] * points[:, 0] - angle.sin()[:, None] * points[:, 2]).amax(-1)
    torch.testing.assert_close(result[:, 1], expected)
    assert (result[:, 1].max() - result[:, 1].min()) > 0.03


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_gpu_jaw_distal_reduction_matches_full_mesh_without_pose_vertex_expansion():
    from gr00t.rl.pick.pocket import _moving_vertices, jaw_distal_limits

    angles = torch.linspace(0, math.pi / 3, 129, device="cuda:0").reshape(3, 43)
    points = _moving_vertices("cuda:0", angles.dtype)
    expected = (
        angles.cos()[..., None] * points[:, 0] - angles.sin()[..., None] * points[:, 2]
    ).amax(-1)
    torch.testing.assert_close(jaw_distal_limits(angles)[..., 1], expected, atol=1e-7, rtol=1e-6)


def test_small_object_depth_uses_closed_jaw_edges_not_average_open_projection(cpu_contact_profiles):
    from gr00t.rl.pick.grasp_quality import convex_grasp_quality
    from gr00t.rl.pick.pocket import gripper_pocket_geometry

    points = torch.cartesian_prod(*[torch.tensor([-0.015, 0.015])] * 3)
    orientation = torch.tensor([[[1.0, 0.0, 0.0, 0.0]]])
    result = convex_grasp_quality(
        orientation,
        orientation[:, 0],
        points,
        depth_clearance=lambda center, angle: (center[..., 0] >= 0.085).float() * 0.01,
    )
    assert result["pocket_fit"].all()
    assert (result["environment_clearance_m"] >= 0.002).all()
    assert (result["center_local"][..., 0] > gripper_pocket_geometry()["open_tip_midpoint_x"]).all()
    assert (result["center_depth_margin_m"] >= 0.0015).all()
    assert (result["contact_depth_margin_m"] >= 0.0015).all()


def test_convex_contacts_use_actual_pocket_surfaces_and_are_world_rotation_invariant(
    cpu_contact_profiles,
):
    from gr00t.rl.pick.grasp_quality import convex_grasp_quality
    from gr00t.rl.pick.pocket import gripper_pocket_geometry, jaw_distal_limits

    axis = torch.tensor([-0.025, 0.025])
    points = torch.cartesian_prod(axis, axis, axis)
    orientation = torch.tensor([[[1.0, 0, 0, 0]]])
    object_orientation = orientation[:, 0]
    result = convex_grasp_quality(orientation, object_orientation, points)
    pocket = gripper_pocket_geometry()
    fixed = result["fixed_contact_local"]
    height, _, valid = cpu_contact_profiles.sample("fixed", fixed[..., :2])
    assert valid.all()
    torch.testing.assert_close(fixed[..., 2], height, atol=0.0004, rtol=0)
    extent = points[None, None] + result["center_local"][:, :, None]
    # Contact-only helper: overlap with physical fingers is not root clearance.
    assert extent[..., 0].amax() >= pocket["finger_contact_min_x"]
    assert extent[..., 0].amin() <= pocket["front_x"]
    assert (result["center_depth_margin_m"] >= 0.0015).all()
    distal = jaw_distal_limits(result["aperture_angle_rad"])
    assert (result["center_local"][..., 0] < distal.amin(-1)).all()
    assert result["pocket_fit"].all()
    moving = result["moving_contact_local"]
    angle = result["aperture_angle_rad"]
    moving_x = moving[..., 0] * angle.cos() + moving[..., 2] * angle.sin()
    moving_z = -moving[..., 0] * angle.sin() + moving[..., 2] * angle.cos()
    height, _, valid = cpu_contact_profiles.sample(
        "moving", torch.stack((moving_x, moving[..., 1]), -1)
    )
    assert valid.all()
    torch.testing.assert_close(moving_z, height, atol=0.0004, rtol=0)
    rotation = _euler_xyz_quat(torch.tensor([[0.0, 0, 0.7]]))
    rotated = convex_grasp_quality(rotation[:, None], rotation, points)
    torch.testing.assert_close(
        rotated["antipodal_margin"], result["antipodal_margin"], atol=1e-5, rtol=0
    )


def test_depth_preferences_keep_all_original_grasp_constraints(cpu_contact_profiles):
    from gr00t.rl.pick.grasp_quality import convex_grasp_quality

    points = torch.cartesian_prod(*[torch.tensor([-0.015, 0.015])] * 3)
    orientations = torch.tensor([[[1.0, 0, 0, 0]]]).expand(1, 3, 4)
    result = convex_grasp_quality(
        orientations,
        orientations[:, 0],
        points,
        depth_preference=torch.tensor([[0.0, 0.25, 0.5]]),
        depth_clearance=lambda center, angle: torch.ones_like(angle) * 0.01,
    )
    default = convex_grasp_quality(orientations[:, :1], orientations[:, 0], points)
    torch.testing.assert_close(result["center_local"][:, :1], default["center_local"])
    assert result["pocket_fit"].all()
    assert (result["antipodal_margin"] >= 0).all()
    assert (result["contact_depth_margin_m"] >= 0.0015).all()
    assert (result["center_depth_margin_m"] >= 0.0015).all()
    assert (result["environment_clearance_m"] >= 0.002).all()
    assert result["center_local"][0, 2, 0] > result["center_local"][0, 0, 0]


def test_object_too_large_for_pocket_is_rejected(cpu_contact_profiles):
    from gr00t.rl.pick.grasp_quality import convex_grasp_quality

    axis = torch.tensor([-0.08, 0.08])
    points = torch.cartesian_prod(axis, axis, axis)
    orientation = torch.tensor([[[1.0, 0, 0, 0]]])
    quality = convex_grasp_quality(orientation, orientation[:, 0], points)
    assert not quality["pocket_fit"].any()


def test_long_object_can_overhang_sides_when_contact_patches_fit(cpu_contact_profiles):
    from gr00t.rl.pick.grasp_quality import convex_grasp_quality

    points = torch.cartesian_prod(
        torch.tensor([-0.012, 0.012]),
        torch.linspace(-0.08, 0.08, 17),
        torch.tensor([-0.012, 0.012]),
    )
    orientation = torch.tensor([[[1.0, 0, 0, 0]]])
    quality = convex_grasp_quality(orientation, orientation[:, 0], points)
    assert quality["pocket_fit"].all()
    assert (quality["width_clearance_m"] >= 0.0015).all()
    assert (quality["antipodal_margin"] >= 0).all()


def test_closing_refinement_does_not_skip_an_earlier_finite_jaw_collision():
    from gr00t.rl.pick.grasp_quality import first_closing_contact

    def gap(angle):
        return torch.where((angle > 0.7) & (angle < 0.8), -0.1, angle - 0.2)

    angle = first_closing_contact(torch.tensor([1.0]), gap)
    torch.testing.assert_close(angle, torch.tensor([0.8]), atol=1e-5, rtol=0)


def test_natural_grasp_bank_is_equivariant_under_world_yaw():
    from gr00t.rl.robot_control.motion_math import _quat_multiply
    from gr00t.rl.robot_control.planning_geometry import _quat_rotate

    target = torch.tensor([[0.8, 0.2, 0.03]])
    origin = torch.tensor([[0.22, 0, 0.7]])
    heading = torch.tensor([0.2])
    reference = _euler_xyz_quat(torch.tensor([[0.3, 0.5, 0.1]]))
    rotation = _euler_xyz_quat(torch.tensor([[0.0, 0.0, 0.7]]))
    p, q, axis = asset_grasp_sampling.asset_pose_bank(
        target, heading, [0.06] * 3, origin, reference_orientation=reference
    )
    p2, q2, axis2 = asset_grasp_sampling.asset_pose_bank(
        _quat_rotate(rotation, target),
        heading + 0.7,
        [0.06] * 3,
        _quat_rotate(rotation, origin),
        reference_orientation=_quat_multiply(rotation, reference),
    )
    torch.testing.assert_close(p2, _quat_rotate(rotation[:, None], p), atol=1e-6, rtol=0)
    torch.testing.assert_close(axis2, _quat_rotate(rotation[:, None], axis), atol=1e-6, rtol=0)
    expected = _quat_multiply(rotation[:, None], q)
    torch.testing.assert_close((expected * q2).sum(-1).abs(), torch.ones(1, 672), atol=1e-6, rtol=0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_arm_clearance_matches_point_cloud_and_has_bounded_batch_memory():
    from gr00t.rl.pick.collision import ArmCollisionSamples
    from gr00t.rl.pick.scene_geometry import SceneGeometry

    vertices = np.array([[-2, -2, 0], [2, -2, 0], [2, 2, 0], [-2, 2, 0]], dtype=np.float32)
    geometry = SceneGeometry(vertices, np.array([[0, 1, 2], [0, 2, 3]], dtype=np.int32))
    collision = ArmCollisionSamples.__new__(ArmCollisionSamples)
    generator = torch.Generator(device="cuda:0").manual_seed(2301)
    collision.parts = [
        (index, torch.rand((11, 3), device="cuda:0", generator=generator) * 0.2)
        for index in (0, 2, 6)
    ]
    roots = torch.zeros(12, 13, device="cuda:0")
    roots[:, 2], roots[:, 3] = 0.5, 1
    joints = torch.rand((12, 6), device="cuda:0", generator=generator) - 0.5
    expected = geometry.distances(collision.world_points(roots, joints)).amin(-1)
    torch.testing.assert_close(
        collision.clearance(geometry, roots, joints), expected, atol=3e-6, rtol=1e-5
    )
    torch.testing.assert_close(
        collision.clearance(geometry, roots, joints, maximum_distance_m=0.0021),
        expected.clamp_max(0.0021),
        atol=3e-6,
        rtol=1e-5,
    )
    collision.parts = [(0, torch.rand((8192, 3), device="cuda:0", generator=generator) * 0.05)]
    large_roots = roots[:1].expand(8192, -1).contiguous()
    large_joints = joints[:1].expand(8192, -1).contiguous()
    torch.cuda.reset_peak_memory_stats()
    before = torch.cuda.memory_allocated()
    result = collision.clearance(geometry, large_roots, large_joints, maximum_distance_m=0.0021)
    torch.cuda.synchronize()
    assert result.shape == (8192,)
    assert torch.cuda.max_memory_allocated() - before < 128 * 1024**2


@pytest.mark.skipif(not torch.cuda.is_available(), reason="GPU geometry query")
def test_fused_rigid_clearance_matches_expanded_point_queries():
    from gr00t.rl.robot_control.planning_geometry import _quat_rotate
    from gr00t.rl.pick.scene_geometry import SceneGeometry

    points = np.array([[-2, -2, 0], [2, -2, 0], [2, 2, 0], [-2, 2, 0]], dtype=np.float32)
    geometry = SceneGeometry(points, np.array([[0, 1, 2], [0, 2, 3]], dtype=np.int32))
    positions = torch.tensor([[0.0, 0, 0.2], [0.0, 0, 0.1], [0.1, 0, 0.3]], device="cuda:0")
    orientations = _euler_xyz_quat(
        torch.tensor([[0.0, 0, 0], [0.0, 0, 0], [0.0, 0.7, 0.4]], device="cuda:0")
    )
    local = torch.tensor([[0.0, 0, -0.15], [0.1, 0.05, -0.01], [-0.06, 0, 0.02]], device="cuda:0")
    world = _quat_rotate(orientations[:, None], local) + positions[:, None]
    expanded = geometry.distances(world).amin(-1)
    visible = geometry.visible(positions[:, None].expand_as(world), world, tolerance_m=0.0005).all(
        -1
    )
    expected = torch.where(visible, expanded, -1.0)
    actual = geometry.rigid_surface_clearance(positions, orientations, local)
    torch.testing.assert_close(actual, expected, atol=2e-6, rtol=0)
