"""GPU-resident batched state machine for AutoOpen.

This module is AutoOpen's only state-machine execution path. Per-environment
controller objects provide immutable task configuration and sparse planning
context during initialization and stage-boundary requests only.
"""

from __future__ import annotations
from gr00t.rl.startup_timing import startup_phase

import math
from contextlib import contextmanager

import torch


from gr00t.rl.robot_control.acceptance import (
    MIDDLE_PRESET_POSITION_TOLERANCE_RAD,
    MIDDLE_PRESET_STABLE_FRAMES,
    StageAcceptanceMixin,
    TensorStabilityWindow,
    consecutive_steps,
    update_robot_stability,
)
from gr00t.rl.robot_control.base_trajectory import BasePoseTrajectory, wrapped_angle
from gr00t.rl.auto_open.base_trajectory import panel_station_waypoints
from gr00t.rl.auto_open.doorway_clearance import (
    DoorwayProjection, THROUGH_PROJECTION_CLEARANCE_M, shared_passage_targets,
    DOOR_OPEN_ANGLE_RAD, door_open,
)
from gr00t.rl.auto_open.control import ALIGN_PANEL_ARRIVAL, APPROACH_ARRIVAL, FOLLOW_WALL_ARRIVAL, THROUGH_ARRIVAL, BASE_STATION_TOLERANCE_M, through_forward_targets_gpu
from gr00t.rl.auto_open.control import APPROACH_POST_ARRIVAL_HOLD_S
from gr00t.rl.robot_control.execution import StageExecutionMixin, TensorCommandBuffers
from gr00t.rl.auto_open.geometry import _quat_rotate_points_torch
from gr00t.rl.robot_control.planning_geometry import align_vectors
from gr00t.rl.robot_control.motion_math import _axis_angle_quat, _quat_conjugate, _quat_distance, _quat_multiply, _quat_rotate, _quat_rotate_inverse, _rotate_about_z, _slew_position, _yaw_from_wxyz, _yaw_quat
from gr00t.rl.robot_control.motion_targets import PaddedPathBank
from gr00t.rl.auto_open.panel_motion import (
    PullPanelConfig,
    PUSH_STATION_TIP_CLEARANCE_M,
    panel_fingertip_reference,
    panel_push_speed_target,
    outside_comfort_workspace,
)
from gr00t.rl.auto_open.pregrasp_reachability import (
    PRESS_HANDLE_LATCH_RELEASE_M, PRESS_HANDLE_TARGET_ANGLE_RAD,
)
from gr00t.rl.auto_open.panel_push_forecast import PANEL_PUSH_MIN_HINGE_DISTANCE_M
from gr00t.rl.auto_open.pull_station import PullStationConfig, door_hardware_height_bounds, frame_boundaries, robot_collider_cache, robot_motion_envelope, shoulder_wall_curve
from gr00t.rl.auto_open.stage_interfaces import stage_interfaces
from gr00t.rl.robot_control.stages import TensorStageLifecycle, validate_stage_graph
from gr00t.rl.third_party.visual_wholebody_lowlevel.legged_gym.utils.batch_invariant_math import (
    fixed_dot,
    fixed_norm,
    fixed_normalize,
    fixed_sum,
)

THROUGH_ENTRY_STABILITY_FRAMES = 10
THROUGH_ENTRY_UPRIGHT_COS = math.cos(math.radians(10.0))
TERMINAL_BASE_LINEAR_SPEED_M_S = 0.05
TERMINAL_BASE_ANGULAR_SPEED_RAD_S = 0.05
TERMINAL_ARM_JOINT_SPEED_RAD_S = 0.05
TERMINAL_GRIPPER_SPEED_RAD_S = 0.05
TERMINAL_STABILITY_FRAMES = 50
ROBOT_TRUNK_REAR_X = -0.284


class PullTensorHistory:
    """Append device batches online; materialize one environment only at export."""

    def __init__(self, num_envs, formatter=None):
        self.num_envs = num_envs
        self.formatter = formatter
        self.batches = []

    def append_batch(self, rows, record):
        def snapshot(value):
            if isinstance(value, torch.Tensor):
                if value.shape[0] != len(rows):
                    raise ValueError("history tensor batch length disagrees with rows")
                return value.detach().clone()
            if isinstance(value, dict):
                return {key: snapshot(item) for key, item in value.items()}
            return value

        self.batches.append((rows.detach().clone(), snapshot(record)))

    def __getitem__(self, env_id):
        # This is the final-output boundary, never a planning input.
        def finite(value):
            if isinstance(value, list):
                return [finite(item) for item in value]
            if isinstance(value, float) and not math.isfinite(value):
                return None
            return value

        def materialize(value, index):
            if isinstance(value, torch.Tensor):
                return finite(value[index].detach().cpu().tolist())
            if isinstance(value, dict):
                return {key: materialize(item, index) for key, item in value.items()}
            return value

        result = []
        for rows, record in self.batches:
            for index in (rows == env_id).nonzero().flatten().cpu().tolist():
                item = materialize(record, index)
                result.append(self.formatter(item) if self.formatter else item)
        return result


def _pull_cycle_uniform(seeds, cycles, candidate_count):
    """Keep the existing pull stream bitwise unchanged through the shared GPU RNG."""
    from gr00t.rl.robot_control.tensor_random import episode_uniform

    return episode_uniform(seeds, cycles, candidate_count)


class TensorDoorFSM(TensorStageLifecycle, StageExecutionMixin, StageAcceptanceMixin):
    """Batched AutoOpen controller whose mutable per-env state is on device."""

    def mask(self, stage):
        result = super().mask(stage)
        selected = getattr(self, '_control_rows_mask', None)
        return result if selected is None else result & selected

    @contextmanager
    def control_rows(self, selected):
        previous = getattr(self, '_control_rows_mask', None)
        self._control_rows_mask = selected if previous is None else selected & previous
        try:
            yield
        finally:
            self._control_rows_mask = previous

    initialization_failure_codes = (60, 61)

    @startup_phase('expert.fsm_initialize')
    def __init__(
        self,
        *,
        stage_enum,
        controllers,
        env,
        approach_command_xy=None,
        approach_command_yaw=None,
        terminal_stage=None,
        pull_door=False,
        cartesian_execution=None,
    ):
        self.Stage = stage_enum
        self.terminal_stage = (
            stage_enum.PASS_THROUGH_DOORWAY if terminal_stage is None else terminal_stage
        )
        self.env = env
        from gr00t.rl.robot_control.cartesian_execution import CartesianFeedbackExecution
        self.cartesian_execution = (cartesian_execution if cartesian_execution is not None
                                    else CartesianFeedbackExecution(len(controllers), env.device))
        self.pull_door = bool(pull_door)
        self.pull_follow_panel_geometry = None
        self.interfaces = stage_interfaces(stage_enum, pull=self.pull_door)
        self.stage_specs = getattr(controllers[0], "stage_specs", None)
        if self.stage_specs is not None:
            validate_stage_graph(stage_enum, self.stage_specs, self.interfaces)
        self.device = env.device
        self.num_envs = len(controllers)
        device = self.device
        self.previous_dof_position = env.dof_pos.detach().clone()
        self.control_joint_velocity = torch.zeros_like(self.previous_dof_position)

        def stack(name, *, dtype=torch.float32):
            return torch.as_tensor(
                [getattr(controller, name) for controller in controllers],
                dtype=dtype,
                device=device,
            )

        self.stage = torch.full(
            (self.num_envs,), int(stage_enum.APPROACH_HANDLE), dtype=torch.int64, device=device
        )
        self.stage_steps = torch.zeros(self.num_envs, dtype=torch.int32, device=device)
        self.approach_post_arrival_steps = torch.zeros_like(self.stage_steps)
        self.base_arrival_settle_steps = torch.zeros_like(self.stage_steps)
        self.base_arrival_max_settle_steps = torch.zeros_like(self.stage_steps)
        self.base_arrival_confirmed = torch.zeros(self.num_envs, dtype=torch.bool, device=device)
        self.base_stability_confirmed = torch.zeros(self.num_envs, dtype=torch.bool, device=device)
        self.base_stability_steps = torch.zeros_like(self.stage_steps)
        self.base_arrival_inner_distance = torch.full(
            (self.num_envs,), APPROACH_ARRIVAL.inner_distance_m, device=device
        )
        self.base_arrival_outer_distance = torch.full(
            (self.num_envs,), APPROACH_ARRIVAL.outer_distance_m, device=device
        )
        self.base_arrival_inner_yaw = torch.full(
            (self.num_envs,), APPROACH_ARRIVAL.inner_yaw_rad, device=device
        )
        self.base_arrival_outer_yaw = torch.full(
            (self.num_envs,), APPROACH_ARRIVAL.outer_yaw_rad, device=device
        )
        self.base_arrival_required_frames = torch.full(
            (self.num_envs,),
            APPROACH_ARRIVAL.settle_frames,
            dtype=torch.int32,
            device=device,
        )
        self.base_arrival_max_linear_speed = torch.full(
            (self.num_envs,), APPROACH_ARRIVAL.max_linear_speed_m_s, device=device
        )
        self.base_arrival_max_angular_speed = torch.full(
            (self.num_envs,),
            APPROACH_ARRIVAL.max_angular_speed_rad_s,
            device=device,
        )
        self.base_command_previous = torch.zeros(
            (self.num_envs, 3), dtype=torch.float32, device=device
        )
        self.base_reversal_pending_sign = torch.zeros(
            (self.num_envs, 3), dtype=torch.int8, device=device
        )
        self.base_reversal_pending_steps = torch.zeros(
            (self.num_envs, 3), dtype=torch.int32, device=device
        )
        self.base_reversal_lock_steps = torch.zeros_like(self.base_reversal_pending_steps)
        door_normal = stack("door_normal")
        default_xy = stack("station_xy")
        default_yaw = torch.atan2(-door_normal[:, 1], -door_normal[:, 0])

        def supplied(value, default):
            if value is None:
                return default.clone()
            return torch.as_tensor(value, dtype=torch.float32, device=device).clone()

        self.station_xy = supplied(approach_command_xy, default_xy)
        self.station_yaw = supplied(approach_command_yaw, default_yaw)
        self.approach_trajectory = BasePoseTrajectory(self.num_envs, device)
        self.initial_arm_joint_target = stack("initial_arm_joint_target")
        self.default_ee_goal_local = stack("default_ee_goal_local")
        self.initial_ee_orientation = stack("initial_ee_orientation")
        self.q_closed = stack("q_closed")
        self.q_open = stack("q_open")
        self.arm_induced_pitch = torch.as_tensor(
            [controller.env.arm_induced_pitch for controller in controllers],
            dtype=torch.float32,
            device=device,
        )
        self.pregrasp_position_tolerance = stack("pregrasp_position_tolerance")
        self.grasp_orientation_tolerance = stack("grasp_orientation_tolerance")
        self.grasp_settle_steps = torch.zeros_like(self.stage_steps)
        self.grasp_bilateral_contact_seen = torch.zeros(self.num_envs, dtype=torch.bool, device=device)
        self.grasp_capture_seen = torch.zeros_like(self.grasp_bilateral_contact_seen)
        self.handle_body_idx = int(controllers[0].handle_body_idx)
        self.handle_center_local = stack("handle_collider_center_local")
        self.handle_axis_local = stack("handle_axis_local")
        self.handle_half_length = stack("handle_half_length")
        self.handle_radius = 0.5 * (stack("handle_upper_z") - stack("handle_lower_z"))
        self.door_normal = stack("door_normal")
        self.release_contact_body_indices = (
            int(controllers[0].fixed_finger_body_idx),
            int(controllers[0].moving_finger_body_idx),
        )
        self.release_contact_triangles = tuple(
            torch.as_tensor(
                controllers[0].center_geometry[name].triangles_body,
                dtype=torch.float32,
                device=device,
            )
            for name in ("fixed_contact_surfaces", "moving_contact_surfaces")
        )
        self.depth_axis_local = torch.as_tensor(
            [controller.open_template["depth_axis"] for controller in controllers],
            dtype=torch.float32,
            device=device,
        )
        self.base_hold_nominal_xy = self.station_xy.clone()
        self.base_hold_nominal_yaw = self.station_yaw.clone()
        self.pending_station_distance = torch.full(
            (self.num_envs,), torch.inf, dtype=torch.float32, device=device
        )
        self.pending_yaw_error = self.pending_station_distance.clone()
        self.panel_arrival_path = PaddedPathBank(self.num_envs, 384, device)
        self.panel_ee_recovery_valid = torch.zeros(self.num_envs, dtype=torch.bool, device=device)
        self.panel_ee_recovery_goal = torch.zeros((self.num_envs, 6), device=device)
        self.panel_ee_recovery_settle = torch.zeros(self.num_envs, dtype=torch.int32, device=device)
        self.panel_ee_recovery_budget = torch.zeros(self.num_envs, dtype=torch.int32, device=device)
        self.panel_ee_recovery_visit = torch.full((self.num_envs,), -1, dtype=torch.int32, device=device)
        from gr00t.rl.auto_open.joint_grasp_execution import initialize
        initialize(self)
        self.release_restore_path = PaddedPathBank(self.num_envs, 512, device)
        self.release_restore_aperture_path = torch.zeros((self.num_envs, self.release_restore_path.capacity), device=device)
        self.release_handoff = torch.zeros(self.num_envs, device=device, dtype=torch.long)
        self.turn_path = PaddedPathBank(self.num_envs, 512, device)
        self.arm_stability = TensorStabilityWindow(self.num_envs, device)
        self.hinge_idx = int(controllers[0].hinge_idx)
        self.handle_joint_idx = int(controllers[0].handle_joint_idx)
        self.latch_joint_idx = int(controllers[0].latch_joint_idx)
        self.panel_body_idx = int(controllers[0].panel_body_idx)
        self.handle_joint_axis_panel_local = stack("handle_joint_axis_panel_local")
        self.hinge_world = stack("hinge_world")
        self.hinge_axis_sign = stack("hinge_axis_sign")
        from gr00t.rl.auto_open.gap_clearance_scene import initialize_runtime_clearance
        initialize_runtime_clearance(self, controllers)
        from gr00t.rl.auto_open.gap_clearance_scene import initialize_turn_gap_targets
        initialize_turn_gap_targets(self, controllers)
        from gr00t.rl.robot_control.tensor_random import episode_uniform

        episode_seeds = torch.tensor(
            [c.target_noise._seed & 0x7FFFFFFFFFFFFFFF for c in controllers],
            dtype=torch.int64, device=device,
        )
        self.through_seeds = episode_seeds.clone()
        latch_bounds = torch.tensor(
            [c.target_noise.config.press_handle_latch_extra_m for c in controllers],
            dtype=torch.float32, device=device,
        )
        self.press_handle_latch_extra_m = (
            episode_uniform(episode_seeds, 0x4C415443, 1, lanes=1)[:, 0, 0] * latch_bounds
        )
        self.press_handle_latch_threshold_m = (
            PRESS_HANDLE_LATCH_RELEASE_M + self.press_handle_latch_extra_m
        )
        scalar_shape = (self.num_envs,)
        vector_shape = (self.num_envs, 3)
        quat_shape = (self.num_envs, 4)
        self.turn_start_handle_angle = torch.zeros(scalar_shape, device=device)
        self.turn_start_hinge_angle = torch.zeros(scalar_shape, device=device)
        self.turn_target_handle_angle = torch.zeros(scalar_shape, device=device)
        self.turn_target_hinge_angle = torch.zeros(scalar_shape, device=device)
        self.turn_handle_axis_world = torch.zeros(vector_shape, device=device)
        self.turn_axle_world = torch.zeros(vector_shape, device=device)
        self.turn_grasp_offset_world = torch.zeros(vector_shape, device=device)
        self.turn_grasp_orientation = torch.zeros(quat_shape, device=device)
        self.turn_release_max_hinge_speed = stack("turn_release_max_hinge_speed")
        self.release_return_steps = torch.as_tensor(
            [controller.release_return_steps for controller in controllers],
            dtype=torch.int32,
            device=device,
        )
        self.reset_handle_command_complete = torch.zeros(self.num_envs,device=device,dtype=torch.bool)
        self.release_stable_steps = torch.zeros_like(self.stage_steps)
        self.release_endpoint_world = torch.zeros(vector_shape, device=device)
        self.release_endpoint_quat = torch.zeros(quat_shape, device=device)
        self.align_panel_arm_joint_target = torch.zeros_like(self.initial_arm_joint_target)
        self.panel_station_xy = stack("panel_station_xy")
        self.panel_station_trajectory = BasePoseTrajectory(self.num_envs, device)
        self.panel_station_prefix_steps = torch.zeros_like(self.stage_steps)
        self.panel_station_search_center = stack("panel_push_world")
        tangent = stack("panel_hinge_to_free_direction")
        radius = (stack("panel_contact_edge_margin").clamp_min(PANEL_PUSH_MIN_HINGE_DISTANCE_M)
                  + stack("panel_hinge_to_free_edge") - stack("panel_contact_edge_margin")) * 0.5
        self.panel_station_search_center += (
            radius - stack("panel_push_tangent_offset")
        )[:, None] * tangent
        self.panel_station_search_center[:, 2] += 0.05  # Center of [-0.20, +0.30] m.
        self.panel_station_half_thickness = stack("panel_half_thickness")
        geometry = controllers[0].center_geometry
        self.panel_station_fixed_points = torch.as_tensor(
            geometry["fixed_finger"].points_body, device=device, dtype=torch.float32
        )
        self.panel_station_moving_points = torch.as_tensor(
            geometry["moving_finger"].points_body, device=device, dtype=torch.float32
        )
        self.panel_station_fixed_body = controllers[0].fixed_finger_body_idx
        self.panel_station_moving_body = controllers[0].moving_finger_body_idx
        self.door_forward = stack("door_forward")
        align_targets = [
            controller.target_noise.perturb_base(
                "align_panel",
                controller.panel_station_xy,
                math.atan2(controller.door_forward[1], controller.door_forward[0]),
                controller.door_normal[:2],
                normal_m=0.0,
                tangent_m=0.0,
                yaw_rad=controller.target_noise.config.align_panel_yaw_rad,
            )
            for controller in controllers
        ]
        self.panel_station_command_xy = torch.as_tensor(
            [target[0] for target in align_targets], dtype=torch.float32, device=device
        )
        self.panel_station_command_yaw = torch.as_tensor(
            [target[1] for target in align_targets], dtype=torch.float32, device=device
        )
        points, indices = robot_collider_cache(controllers[0])
        self.base_motion_points = torch.as_tensor(points, device=device)
        self.base_motion_body_indices = torch.as_tensor(indices, device=device)
        through_points, through_bodies = robot_collider_cache(controllers[0], separate_colliders=True)
        self.through_collision_points = torch.as_tensor(through_points, device=device)
        self.through_collision_body_indices = torch.as_tensor(through_bodies, device=device)
        self.through_dog_collider_mask = None
        if self.pull_door and self.terminal_stage not in (stage_enum.APPROACH_HANDLE, stage_enum.GRASP_HANDLE, stage_enum.STOW_ARM_AND_CLOSE_GRIPPER):
            self.pull_station_config = PullStationConfig()
            self.pull_motion_points = self.base_motion_points
            self.pull_motion_body_indices = self.base_motion_body_indices
            boundaries = torch.tensor(
                [frame_boundaries(c) for c in controllers], dtype=torch.float32, device=device
            )
            self.pull_frame_edge, self.pull_wall_front = boundaries[:, 0], boundaries[:, 1]
            self.pull_hardware_z = torch.tensor(
                [door_hardware_height_bounds(c) for c in controllers],
                dtype=torch.float32,
                device=device,
            )
            self.pull_free_direction = stack("panel_hinge_to_free_direction")[:, :2]
            self.pull_free_edge = stack("panel_hinge_to_free_edge")
            self.pull_station_xy = torch.zeros((self.num_envs, 2), device=device)
            self.pull_shoulder_anchor = torch.zeros_like(self.pull_station_xy)
            self.pull_shoulder_local = torch.zeros_like(self.pull_station_xy)
            self.pull_panel_side = torch.ones(self.num_envs, device=device)
            self.pull_follow_holding = torch.zeros(self.num_envs, dtype=torch.bool, device=device)
            self.pull_follow_panel_clear = torch.ones(self.num_envs, dtype=torch.bool, device=device)
            self.pull_other_shoulder_body_index = torch.zeros(
                self.num_envs, dtype=torch.int64, device=device
            )
            self.pull_follow_velocity = torch.zeros((self.num_envs, 3), device=device)
            self.pull_station_yaw = torch.zeros(self.num_envs, device=device)
            self.pull_initial_station_xy = torch.zeros_like(self.pull_station_xy)
            self.pull_initial_station_yaw = torch.zeros_like(self.pull_station_yaw)
            self.pull_base_trajectory = BasePoseTrajectory(self.num_envs, device)
            self.pull_base_entry_pose = torch.zeros((self.num_envs, 3), device=device)
            self.pull_gap_xy = torch.zeros_like(self.pull_station_xy)
            self.pull_planned_frame_clearance = torch.zeros(self.num_envs, device=device)
            self.pull_planned_wall_clearance = torch.zeros(self.num_envs, device=device)
            self.pull_initial_station_history = PullTensorHistory(self.num_envs)
            self.pull_first_station_attempts = torch.zeros(
                self.num_envs, dtype=torch.int64, device=device
            )
            self.pull_frame_clear_steps = torch.zeros_like(self.stage_steps)
            self.pull_panel_config = PullPanelConfig()
            self.pull_insert_path = PaddedPathBank(self.num_envs, 1024, device)
            self.pull_open_path = PaddedPathBank(self.num_envs, 256, device)
            self.pull_insert_goal = torch.zeros((self.num_envs, 3), device=device)
            self.pull_insert_orientation = torch.zeros((self.num_envs, 4), device=device)
            self.pull_face_offset_local = torch.zeros((self.num_envs, 3), device=device)
            self.pull_panel_contact = torch.zeros((self.num_envs, 3), device=device)
            self.pull_insert_stable_steps = torch.zeros_like(self.stage_steps)
            self.pull_finished_for_reposition = torch.zeros(
                self.num_envs, dtype=torch.bool, device=device
            )
            self.pull_cycle = torch.zeros(self.num_envs, dtype=torch.int64, device=device)
            self.prepare_pull_candidates(controllers)
            self.pull_cycle_history = PullTensorHistory(self.num_envs)
        self.panel_contact_target_world = torch.zeros(vector_shape, device=device)
        self.panel_push_tip_offset_local = torch.zeros(vector_shape, device=device)
        self.panel_push_tip_surface_world = torch.zeros(vector_shape, device=device)
        self.panel_push_tip_hinge_angle = torch.zeros(scalar_shape, device=device)
        self.panel_contact_command_target_world = torch.zeros(vector_shape, device=device)
        self.panel_contact_command_orientation_world = torch.zeros(quat_shape, device=device)
        self.panel_contact_orientation_seed = torch.zeros(quat_shape, device=device)
        self.panel_contact_orientation_seed_valid = torch.zeros_like(self.grasp_bilateral_contact_seen)
        self.panel_contact_plan_valid = torch.zeros_like(self.grasp_bilateral_contact_seen)
        self.panel_contact_normal_sign = torch.ones(self.num_envs, device=device)
        self.panel_contact_settle_steps = torch.zeros_like(self.stage_steps)
        self.panel_last_finger_clearance = torch.full(
            scalar_shape, torch.nan, dtype=torch.float32, device=device
        )
        self.panel_last_lateral_error = torch.full_like(self.panel_last_finger_clearance, torch.nan)
        self.panel_last_axis_error = torch.full_like(self.panel_last_finger_clearance, torch.nan)
        self.panel_last_ee_speed = torch.full_like(self.panel_last_finger_clearance, torch.nan)
        self.panel_standoff_acceptance_clearance = stack("panel_standoff_acceptance_clearance")
        self.ee_command_world = torch.zeros(vector_shape, device=device)
        self.ee_orientation_command = torch.zeros(quat_shape, device=device)
        self.ee_command_valid = torch.zeros_like(self.grasp_bilateral_contact_seen)
        self.push_start_hinge_angle = torch.zeros(scalar_shape, device=device)
        self.pull_open_end_hinge_angle = torch.zeros(scalar_shape, device=device)
        self.push_planned_stop_hinge = torch.zeros(scalar_shape, device=device)
        self.push_last_progress_hinge = torch.zeros(scalar_shape, device=device)
        self.push_no_progress_steps = torch.zeros_like(self.stage_steps)
        self.push_coast_waiting = torch.zeros(self.num_envs, dtype=torch.bool, device=device)
        self.push_coast_ticks = torch.zeros_like(self.stage_steps)
        self.push_coast_stationary_steps = torch.zeros_like(self.stage_steps)
        self.push_contact_world = torch.zeros(vector_shape, device=device)
        self.push_tip_offset_world = torch.zeros(vector_shape, device=device)
        self.push_orientation = torch.zeros(quat_shape, device=device)
        self.push_command_hinge_angle = torch.zeros(scalar_shape, device=device)
        self.push_overspeed_steps = torch.zeros_like(self.stage_steps)
        self.push_max_observed_angular_speed = torch.zeros(scalar_shape, device=device)
        self.pry_comfort_reach_radius = torch.full(
            scalar_shape, 0.7, dtype=torch.float32, device=device
        )
        self.push_comfort_reach_radius = torch.full(
            scalar_shape, 0.6, dtype=torch.float32, device=device
        )
        self.push_arm_detached = torch.zeros_like(self.grasp_bilateral_contact_seen)
        self.active_arm_retract_pose_local = stack("active_arm_retract_pose_local")
        self.push_recovery_settle_steps = torch.zeros_like(self.stage_steps)
        self.push_reengage_reachable = torch.zeros_like(self.grasp_bilateral_contact_seen)
        self.base_advance_closest_fallback = torch.zeros_like(self.grasp_bilateral_contact_seen)
        self.push_target_angular_speed = stack("push_target_angular_speed")
        self.pry_command_angular_speed = stack("pry_command_angular_speed")
        self.push_max_angular_speed = stack("push_max_angular_speed")
        self.push_speed_kp = stack("push_speed_kp")
        self.push_tip_max_angular_lead = stack("push_tip_max_angular_lead")
        self.push_goal_hinge_angle = stack("push_goal_hinge_angle")
        self.hinge_upper_limit_rad = stack("hinge_upper_limit_rad")
        self.push_reengage_reach_radius = stack("push_reengage_reach_radius")
        self.push_reengage_release_radius = stack("push_reengage_release_radius")
        self.push_reengage_target_lead = stack("push_reengage_target_lead")
        self.push_entry_ee_world = torch.zeros(vector_shape, device=device)
        self.push_entry_command_world = torch.zeros(vector_shape, device=device)
        self.base_advance_arm_joint_target = torch.zeros_like(self.initial_arm_joint_target)
        self.base_advance_target_longitudinal = torch.full(
            scalar_shape, -torch.inf, dtype=torch.float32, device=device
        )
        self.panel_center_world = stack("panel_center_world")
        self.panel_half_thickness = stack("panel_half_thickness")
        self.front_shoulder_body_indices = torch.as_tensor(
            controllers[0].front_shoulder_body_indices,
            dtype=torch.int64,
            device=device,
        )
        self.push_shoulder_collision_radius = stack("push_shoulder_collision_radius")
        self.push_shoulder_safety_margin = stack("push_shoulder_safety_margin")
        # Freeze the sampled dog posture; rotate/center it hypothetically, excluding the arm.
        dog_ids = [i for i, body in enumerate(indices)
                   if env.body_names[body].lower() == "base_link"
                   or env.body_names[body].lower().startswith(("fl_", "fr_", "rl_", "rr_"))]
        dog = robot_motion_envelope(
            env.robot.data.root_state_w, env.robot.data.body_state_w,
            self.base_motion_points[dog_ids], self.base_motion_body_indices[dog_ids],
        )
        robot_bounds = torch.stack((dog[..., 1].amin((1, 2)), dog[..., 1].amax((1, 2))), -1)
        self.dt = float(env.dt)
        self.push_coast_limit_steps = max(1, round(1.0/self.dt))
        self.middle_arm_joint_target = stack("middle_arm_joint_target")
        self.through_retracted_joint_target = torch.zeros_like(self.initial_arm_joint_target)
        through_forward_bounds = torch.tensor(
            [c.target_noise.config.through_forward_m for c in controllers],
            dtype=torch.float32, device=device,
        )
        self.through_command_xy, self.through_forward_delta = through_forward_targets_gpu(
            stack("through_station_xy"), self.door_forward[:, :2],
            episode_seeds, through_forward_bounds,
        )
        self.through_command_yaw = stack("through_station_yaw")
        self.room_original_traversal_depth = ((self.through_command_xy-stack("initial_door_root")[:, :2])
                                              * self.door_forward[:, :2]).sum(-1)
        self.room_traversal_depth = torch.full_like(self.room_original_traversal_depth, torch.nan)
        self.initial_door_root = stack("initial_door_root")
        lateral = torch.stack((-self.door_forward[:, 1], self.door_forward[:, 0]), -1)
        half_width = fixed_dot(
            self.hinge_world[:, :2] - self.initial_door_root[:, :2], lateral
        ).abs()
        self.door_frame_half_width = half_width
        passage_bounds = torch.tensor(
            [c.target_noise.config.passage_tangent_m for c in controllers],
            dtype=torch.float32, device=device,
        )
        self.passage_requested_offset = (
            2.0 * episode_uniform(episode_seeds, 0x50415353, 1, lanes=1)[:, 0, 0] - 1.0
        ) * passage_bounds
        (self.panel_station_command_xy, self.through_command_xy,
         self.through_lateral_offset) = shared_passage_targets(
            self.panel_station_command_xy, self.through_command_xy,
            self.initial_door_root[:, :2], self.door_forward[:, :2],
            half_width, robot_bounds, self.passage_requested_offset,
        )
        self.panel_station_xy = self.panel_station_command_xy.clone()
        self.passage_sampling_radius = passage_bounds
        self.passage_frame_room = torch.minimum(
            half_width + robot_bounds[:, 0], half_width - robot_bounds[:, 1]
        ).clamp_min(0.)
        self.passage_lateral_direction = fixed_dot(
            lateral, stack("panel_hinge_to_free_direction")[:, :2])
        self.doorway_projection = DoorwayProjection.from_world(
            stack("panel_projection_corners_world"), self.hinge_world,
            stack("panel_hinge_to_free_direction"), self.hinge_axis_sign,
            self.panel_center_world, self.door_forward, robot_bounds,
            lateral_offset=self.through_lateral_offset,
        )
        self.through_goal_hinge = self.doorway_projection.required_angle()
        self.push_planned_stop_hinge.copy_(self.through_goal_hinge)
        # The closed panel's exit face is the fixed crossing plane.
        panel_corners = stack("panel_projection_corners_world")
        far = ((panel_corners[..., :2] - self.initial_door_root[:, None, :2])
               * self.door_forward[:, None, :2]).sum(-1).amax(-1)
        self.through_plane_origin = self.initial_door_root.clone()
        self.through_plane_origin[:, :2] += far[:, None] * self.door_forward[:, :2]
        self.through_best_station_error = torch.full(
            scalar_shape, torch.inf, dtype=torch.float32, device=device
        )
        self.through_no_progress_steps = torch.zeros_like(self.stage_steps)
        self.through_settle_steps = torch.zeros_like(self.stage_steps)
        self.through_middle_ready_steps = torch.zeros_like(self.stage_steps)
        self.through_preset_start = torch.full((self.num_envs,),-1,device=device,dtype=torch.long)
        self.through_reset_started = torch.zeros(self.num_envs,device=device,dtype=torch.bool)
        self.through_arm_only = torch.zeros(self.num_envs,device=device,dtype=torch.bool)
        self.through_motion_ready = torch.zeros_like(self.grasp_bilateral_contact_seen)
        self.through_entry_stable_steps = torch.zeros_like(self.stage_steps)
        self.through_trajectory = BasePoseTrajectory(self.num_envs, device)
        self.through_path_previous_index = torch.zeros_like(self.through_trajectory.index)
        self.through_min_base_height = stack("through_min_base_height")
        self.failure_code = torch.zeros(self.num_envs, dtype=torch.int16, device=device)
        self.failure_from_stage = torch.zeros(self.num_envs, dtype=torch.int16, device=device)
        # Every stage reports acceptance through this one observer.  Entries
        # are GPU tensors so diagnostics do not add per-frame host copies.
        self._acceptance = {}
        stage_slots = max(int(stage) for stage in stage_enum) + 1
        self.stage_visit = torch.zeros(
            (self.num_envs, stage_slots), dtype=torch.int32, device=device
        )
        self.stage_visit[:, int(stage_enum.APPROACH_HANDLE)] = 1
        self.stage_limits = torch.zeros(
            stage_slots,
            dtype=torch.int32,
            device=device,
        )
        for stage, limit in controllers[0].stage_limits.items():
            self.stage_limits[int(stage)] = int(limit)

    def install_approach_station(self,xy,yaw,*,rows=None):
        """Use the accepted joint stance for tracking and later hold diagnostics."""
        rows = slice(None) if rows is None else rows
        self.station_xy[rows] = xy
        self.station_yaw[rows] = yaw
        self.base_hold_nominal_xy[rows] = xy
        self.base_hold_nominal_yaw[rows] = yaw

    def update_control_joint_velocity(self, state: dict[str, torch.Tensor]) -> None:
        """Measure joint velocity from consecutive 50 Hz control states.

        PhysX ``dof_vel`` is sampled at the final physics substep and can expose
        a contact-rebound spike that produced almost no control-frame motion.
        Acceptance uses this control-rate displacement instead.
        """
        position = state["dof_pos"]
        self.control_joint_velocity.copy_((position - self.previous_dof_position) / self.dt)
        self.previous_dof_position.copy_(position)

    def control_joint_speed(
        self, state: dict[str, torch.Tensor], rows: torch.Tensor, joint_ids
    ) -> torch.Tensor:
        """Return absolute control-rate joint speed for acceptance checks."""
        if hasattr(self, "control_joint_velocity"):
            return self.control_joint_velocity[rows][:, joint_ids].abs()
        # Without a control-frame velocity snapshot, report zero joint speed.
        return torch.zeros_like(state["dof_pos"][rows][:, joint_ids])

    def command_approach_handle(
        self, state: dict[str, torch.Tensor], buffers: TensorCommandBuffers
    ) -> None:
        mask = self.mask(self.Stage.APPROACH_HANDLE)
        if not torch.any(mask):
            return
        rows = torch.where(mask)[0]
        self.coupled_approach_ee.index[rows] = self.approach_trajectory.index[rows].to(torch.int32)
        pose, velocity, complete = self.approach_trajectory.sample(rows)
        reference_xy, reference_yaw = pose[:, :2], pose[:, 2]
        _, distance, yaw_error = self._track_station(
            state,
            rows,
            reference_xy,
            reference_yaw,
            self.station_xy[rows],
            self.station_yaw[rows],
            reference_velocity_world=velocity,
            arrival_enabled=complete,
            buffers=buffers,
        )
        self.pending_station_distance[rows] = distance
        self.pending_yaw_error[rows] = yaw_error

        self.arm_trajectory(rows, self.coupled_approach_ee, buffers, advance=False)
        self.gripper_target(rows, self.q_closed[rows], buffers)

    def _terminal_physical_conditions(self, state, rows):
        from gr00t.rl.robot_control.path_acceptance import (
            PHYSICAL_JOINT_TOLERANCE_RAD, physical_arm_margin,
        )

        arms = state["dof_pos"][rows][:, self.env.arm_joint_ids]
        margin = physical_arm_margin(self.env, state, rows)
        physical = torch.isfinite(arms).all(-1) & (margin >= -PHYSICAL_JOINT_TOLERANCE_RAD)
        conditions = {"physical_arm_joint_margin_rad": (
            physical, margin, ">=", -PHYSICAL_JOINT_TOLERANCE_RAD)}
        return physical, conditions

    def advance_approach_handle(self, state: dict[str, torch.Tensor]) -> torch.Tensor:
        """Hold the accepted approach endpoint before starting handle motion."""
        mask = self.mask(self.Stage.APPROACH_HANDLE)
        if not torch.any(mask):
            return torch.empty(0, dtype=torch.int64, device=self.device)
        rows = torch.where(mask)[0]
        arrived = self.base_arrival_confirmed[rows] & self.base_stability_confirmed[rows]
        # Count intervals between samples, including both endpoints. Reset on
        # loss of arrival/stability or a new approach visit; targets stay intact.
        required = math.ceil(APPROACH_POST_ARRIVAL_HOLD_S / self.dt) + 1
        previous = torch.where(self.stage_steps[rows] == 0, 0,
                               self.approach_post_arrival_steps[rows])
        held = consecutive_steps(arrived, previous).clamp_max(required)
        self.approach_post_arrival_steps[rows] = held
        self.record_acceptance(
            self.Stage.APPROACH_HANDLE,
            rows,
            {
                "base_arrival_confirmed": (
                    self.base_arrival_confirmed[rows],
                    self.base_arrival_settle_steps[rows],
                    ">=frames",
                    self.base_arrival_required_frames[rows],
                ),
                "base_stability_confirmed": (
                    self.base_stability_confirmed[rows],
                    self.base_stability_steps[rows],
                    ">=frames",
                    self.base_arrival_required_frames[rows],
                ),
                "post_arrival_hold": (held >= required, held, ">=frames", required),
            },
        )
        self.stage_steps[rows] += 1
        completed = rows[held >= required]
        if len(completed):
            from gr00t.rl.auto_open.station_approval import approve
            approve(self, state, completed)
        if getattr(self, "terminal_stage", None) == self.Stage.APPROACH_HANDLE:
            if not hasattr(self, "approach_completion_roots"):
                self.approach_completion_roots = torch.zeros_like(state["root_states"])
                self.approach_completion_joints = torch.zeros_like(state["dof_pos"])
                self.approach_completion_door_bodies = torch.zeros_like(state["door_body_state_w"])
            self.approach_completion_door_bodies[completed] = state["door_body_state_w"][completed]
            self.approach_completion_roots[completed] = state["root_states"][completed]
            self.approach_completion_joints[completed] = state["dof_pos"][completed]
            self.transition(completed, self.Stage.SUCCESS)
            return completed[:0]
        return completed

    def command_joint_grasp(self, state, buffers):
        from gr00t.rl.auto_open.joint_grasp_execution import command
        command(self, state, buffers)

    def _handle_contacts(
        self, state: dict[str, torch.Tensor], rows: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        forces = state.get("handle_finger_contact_forces_w")
        points = state.get("handle_finger_contact_points_w")
        if forces is None or points is None:
            shape = (len(rows), 2)
            return (
                torch.zeros(shape, dtype=torch.bool, device=self.device),
                torch.zeros(shape, dtype=torch.float32, device=self.device),
                torch.full((*shape, 3), torch.nan, dtype=torch.float32, device=self.device),
            )
        points = points[rows]
        norms = fixed_norm(forces[rows])
        handle_pose = state["door_body_state_w"][rows, self.handle_body_idx, :7]
        center = handle_pose[:, :3] + _quat_rotate(
            handle_pose[:, 3:7], self.handle_center_local[rows]
        )
        axis = _quat_rotate(handle_pose[:, 3:7], self.handle_axis_local[rows])
        delta = points - center[:, None, :]
        axial_raw = fixed_dot(delta, axis[:, None, :])
        present = (
            torch.isfinite(points).all(dim=-1)
            & (axial_raw.abs() <= self.handle_half_length[rows, None] + 0.008)
            & (norms >= 1.0)
        )
        return present, torch.where(present, norms, 0.0), points

    def advance_joint_grasp(self, state):
        from gr00t.rl.auto_open.joint_grasp_execution import advance
        return advance(self, state)

    def _initialize_handle_turn(self, state, rows):
        recovery = getattr(self, 'handle_command_recovery', None)
        if recovery is not None:
            recovery.active[rows] = False
        joints = state["door_joint_position"]
        self.turn_start_hinge_angle[rows] = joints[rows, self.hinge_idx]
        self.turn_target_hinge_angle[rows] = self.hinge_axis_sign[rows] * self.turn_gap_angle[rows]
        from gr00t.rl.robot_control.ee_commands import ee_command_start
        start, start_q = ee_command_start(state, rows, getattr(self, "env", None))
        axle, axis, angle = self._handle_reference_geometry(state, rows, start, start_q)
        self.turn_start_handle_angle[rows] = angle.to(self.turn_start_handle_angle)
        self.turn_target_handle_angle[rows] = angle.clamp_min(PRESS_HANDLE_TARGET_ANGLE_RAD).to(self.turn_target_handle_angle)
        self.turn_handle_axis_world[rows] = axis.to(self.turn_handle_axis_world)
        self.turn_axle_world[rows] = axle.to(self.turn_axle_world)
        self.turn_grasp_offset_world[rows] = (start-axle).to(self.turn_grasp_offset_world)
        self.turn_grasp_orientation[rows] = start_q.to(self.turn_grasp_orientation)

    def _handle_reference_geometry(self, state, rows, position, quaternion):
        """Carry axes and phase to the retained command, not back to feedback.

        An unlocked command can lead BOTH joints. Its handle axle/axis have
        therefore already moved about the hinge. Reset that command's handle
        phase to zero; subtracting the measured angle again double-counts lag.
        """
        from gr00t.rl.auto_open.handle_recovery import handle_geometry, project_handle_pose
        axle, axis, hinge, unlocked = handle_geometry(self, state, rows)
        _, _, lead = project_handle_pose(position, quaternion,
            state['ee_pos'][rows], state['ee_orn'][rows], axle, axis, hinge, unlocked)
        door = _yaw_quat(lead[:, 1])
        axle = hinge + _quat_rotate(door, axle-hinge)
        axis = _quat_rotate(door, axis)
        angle = state['door_joint_position'][rows, self.handle_joint_idx].double() + lead[:, 0]
        return axle.to(position), axis.to(position), angle.to(position)

    def begin_press_handle(self, state: dict[str, torch.Tensor], rows: torch.Tensor) -> None:
        self._initialize_handle_turn(state, rows)
        self.transition(rows, self.Stage.PRESS_HANDLE)
        self.stage_steps[rows] = 1
        self._build_handle_rotation_path(rows)

    def handle_unlocked(self, state, rows):
        """Native lock memory is authoritative; legacy doors retain their gate."""
        if 'door_latch_locked' in state:
            locked = state['door_latch_locked']
            if locked is None:
                raise ValueError('Physical door latch state is unavailable')
            return ~torch.as_tensor(locked, device=self.device, dtype=torch.bool)[rows]
        if self.latch_joint_idx < 0:
            raise ValueError('Native door requires its physical latch state')
        return (state['door_joint_position'][rows, self.latch_joint_idx]
                >= self.press_handle_latch_threshold_m[rows])

    def begin_handle_operation(self, state, rows, *, recover=True):
        """Route a held grasp by the current lock, without a speculative press."""
        unlocked = self.handle_unlocked(state, rows)
        opening, pressing = rows[unlocked], rows[~unlocked]
        if recover:
            if len(opening):
                self._begin_handle_recovery(state, opening, self.Stage.OPEN_DOOR_WITH_HANDLE)
            if len(pressing):
                self._begin_handle_recovery(state, pressing, self.Stage.PRESS_HANDLE)
            return
        if len(opening):
            self._initialize_handle_turn(state, opening)
            self.turn_target_hinge_angle[opening] -= (
                self.hinge_axis_sign[opening] * state['door_joint_position'][opening, self.hinge_idx])
            self.begin_open_door_with_handle(state, opening)
        if not len(pressing):
            return
        self.begin_press_handle(state, pressing)
        self.turn_target_hinge_angle[pressing] -= (
            self.hinge_axis_sign[pressing] * state['door_joint_position'][pressing, self.hinge_idx])

    def _begin_handle_recovery(self, state, rows, stage):
        from gr00t.rl.auto_open.handle_recovery import HandleCommandRecovery
        from gr00t.rl.robot_control.ee_commands import ee_command_start
        if not hasattr(self, 'handle_command_recovery'):
            self.handle_command_recovery = HandleCommandRecovery(self.num_envs, self.device)
        p, q = ee_command_start(state, rows, self.env)
        self.handle_command_recovery.begin(rows, p, q, self.env, int(stage))
        self.turn_path.clear(rows)
        self.transition(rows, stage)
        self.stage_steps[rows] = 1

    def _handle_motion_rows(self, rows):
        recovery = getattr(self, 'handle_command_recovery', None)
        return rows if recovery is None else rows[~recovery.active[rows]]

    def _command_handle_recovery(self, state, rows, buffers):
        recovery = getattr(self, 'handle_command_recovery', None)
        if recovery is not None:
            pending = rows[recovery.active[rows]]
            if len(pending):
                p, q = recovery.command(pending, state, self)
                # Quantize only after subtracting the large tiled origin.
                self.arm_pose_target(pending, p, q, buffers)
                self.gripper_target(pending, self.q_closed[pending], buffers)
        return self._handle_motion_rows(rows)

    def advance_handle_recovery(self, state):
        recovery = getattr(self, 'handle_command_recovery', None)
        if recovery is None:
            return self.stage.new_empty((0,), dtype=torch.long)
        handle_stage = (self.mask(self.Stage.PRESS_HANDLE)
            | self.mask(self.Stage.OPEN_DOOR_WITH_HANDLE) | self.mask(self.Stage.RESET_HANDLE))
        rows = torch.where(handle_stage & recovery.active)[0]
        if not len(rows):
            return rows
        from gr00t.rl.auto_open.joint_grasp_execution import handle_grasp_state, handle_cleanup_state
        engaged = handle_grasp_state(self, state, rows)[0]
        press_recovery = getattr(self, 'dagger_locked_press_recovery', None)
        if press_recovery is not None:
            selected = press_recovery[rows] & (self.stage[rows] == int(self.Stage.PRESS_HANDLE))
            if selected.any():
                from gr00t.rl.auto_open.handle_constraints import fingertip_axis_coverage
                bearing, occupied = handle_cleanup_state(self, state, rows[selected])
                covers_axis, _ = fingertip_axis_coverage(self, state, rows[selected])
                # Use the admitted A grasp throughout the unchanged DOF recovery.
                engaged[selected] = (bearing | occupied) & ~covers_axis
        cleanup = self.stage[rows] == int(self.Stage.RESET_HANDLE)
        if cleanup.any():
            bearing, occupied = handle_cleanup_state(self, state, rows[cleanup])
            engaged[cleanup] |= bearing | occupied
        done, pe, qe = recovery.observe(rows, state, self, engaged)
        for stage in (self.Stage.PRESS_HANDLE, self.Stage.OPEN_DOOR_WITH_HANDLE, self.Stage.RESET_HANDLE):
            selected = self.stage[rows] == int(stage)
            self.record_acceptance(stage, rows[selected], {
                'recovery_handle_engaged': (engaged[selected], engaged[selected].float(), '==', 1.),
                'recovery_constrained_position_error_m': (pe[selected] <= recovery.position_tolerance_m, pe[selected], '<=', recovery.position_tolerance_m),
                'recovery_constrained_orientation_error_rad': (qe[selected] <= recovery.orientation_tolerance_rad, qe[selected], '<=', recovery.orientation_tolerance_rad),
            }, required_streak=recovery.required_frames)
        self.stage_steps[rows] += 1
        if len(done):
            if press_recovery is not None:
                press_recovery[done] = False
            p, q = recovery.reference(done, self.env)
            # Transport the reference carrier with the current goal frame at
            # this boundary as well; measurement never replaces the command.
            state['ee_reference_cart_world'] = state.get('ee_reference_cart_world', state['ee_goal_cart_world']).clone()
            state['ee_reference_orn_quat_world'] = state.get('ee_reference_orn_quat_world', state['ee_goal_orn_quat_world']).clone()
            state['ee_reference_valid'] = state.get('ee_reference_valid', torch.zeros(self.num_envs, device=self.device, dtype=torch.bool)).clone()
            state['ee_reference_cart_world'][done] = p.to(state['ee_reference_cart_world'])
            state['ee_reference_orn_quat_world'][done] = q.to(state['ee_reference_orn_quat_world'])
            state['ee_reference_valid'][done] = True
            resetting = recovery.stage[done] == int(self.Stage.RESET_HANDLE)
            if resetting.any():
                self.begin_reset_handle(state, done[resetting])
            if (~resetting).any():
                self.begin_handle_operation(state, done[~resetting], recover=False)
        return done

    def _build_handle_rotation_path(self, rows: torch.Tensor) -> None:
        rotation_angle = (
            self.turn_target_handle_angle[rows] - self.turn_start_handle_angle[rows]
        ).clamp_min(0.0)
        endpoint_rotation = _axis_angle_quat(self.turn_handle_axis_world[rows], rotation_angle)
        endpoint = self.turn_axle_world[rows] + _quat_rotate(
            endpoint_rotation, self.turn_grasp_offset_world[rows]
        )
        distance = fixed_norm(
            endpoint - (self.turn_axle_world[rows] + self.turn_grasp_offset_world[rows])
        )
        counts = torch.maximum(
            torch.full_like(self.stage_steps[rows], 120),
            torch.maximum(
                torch.ceil(distance / 0.004).to(torch.int32) + 1,
                torch.ceil(rotation_angle / 0.03).to(torch.int32) + 1,
            ),
        )
        max_count = int(counts.max().item())
        if max_count > self.turn_path.capacity:
            raise RuntimeError(f"turn path length {max_count} exceeds {self.turn_path.capacity}")
        sample = torch.arange(max_count, device=self.device, dtype=torch.float32)
        fraction = (sample[None, :] / (counts[:, None] - 1).clamp_min(1)).clamp(max=1.0)
        angle = fraction * rotation_angle[:, None]
        axis = self.turn_handle_axis_world[rows, None, :].expand(-1, max_count, -1)
        rotation = _axis_angle_quat(axis, angle)
        axle = self.turn_axle_world[rows, None, :]
        offset = self.turn_grasp_offset_world[rows, None, :].expand(-1, max_count, -1)
        path = axle + _quat_rotate(rotation.reshape(-1, 4), offset.reshape(-1, 3)).reshape(
            len(rows), max_count, 3
        )
        orientation = _quat_multiply(rotation, self.turn_grasp_orientation[rows, None])
        self.turn_path.positions[rows, :max_count] = path.to(self.turn_path.positions)
        self.turn_path.orientations[rows, :max_count] = orientation.to(self.turn_path.orientations)
        self.turn_path.length[rows] = counts
        self.turn_path.index[rows] = 0

    def _build_turn_gap_path(self, state: dict[str, torch.Tensor], rows: torch.Tensor) -> None:
        from gr00t.rl.robot_control.ee_commands import ee_command_start
        start, start_q = ee_command_start(state, rows, getattr(self, "env", None))
        current_hinge = state["door_joint_position"][rows, self.hinge_idx]
        current_hinge_delta = self.hinge_axis_sign[rows] * (
            current_hinge - self.turn_start_hinge_angle[rows]
        )
        # Separate both joint leads using the complete pose. A handle turn can
        # change the EE's XY azimuth too; interpreting that as hinge lead would
        # mix the two supported DOFs and shorten the wrong sweep.
        from gr00t.rl.auto_open.handle_recovery import handle_geometry, project_handle_pose
        _, _, lead = project_handle_pose(start, start_q,
            state['ee_pos'][rows], state['ee_orn'][rows], *handle_geometry(self, state, rows))
        remaining_hinge = (
            self.turn_target_hinge_angle[rows] - current_hinge_delta - lead[:, 1].to(start)
        )
        endpoint = _rotate_about_z(start, self.hinge_world[rows], remaining_hinge)
        distance = fixed_norm(endpoint - start)
        angle = remaining_hinge.abs()
        counts = torch.maximum(
            torch.full_like(self.stage_steps[rows], 120),
            torch.maximum(
                torch.ceil(distance / 0.004).to(torch.int32) + 1,
                torch.ceil(angle / 0.03).to(torch.int32) + 1,
            ),
        )
        max_count = int(counts.max().item())
        if max_count > self.turn_path.capacity:
            raise RuntimeError(f"turn path length {max_count} exceeds {self.turn_path.capacity}")
        sample = torch.arange(max_count, device=self.device, dtype=torch.float32)
        fraction = sample[None, :] / (counts[:, None] - 1).clamp_min(1)
        fraction = fraction.clamp(max=1.0)
        hinge_rotation = fraction * remaining_hinge[:, None]
        path = _rotate_about_z(
            start[:, None, :].expand(-1, max_count, -1),
            self.hinge_world[rows, None, :],
            hinge_rotation,
        )
        orientation = _quat_multiply(_yaw_quat(hinge_rotation), start_q[:, None])
        self.turn_path.positions[rows, :max_count] = path.to(self.turn_path.positions)
        self.turn_path.orientations[rows, :max_count] = orientation.to(self.turn_path.orientations)
        self.turn_path.length[rows] = counts
        self.turn_path.index[rows] = 0

    def command_press_handle(
        self, state: dict[str, torch.Tensor], buffers: TensorCommandBuffers
    ) -> None:
        rows = torch.where(self.mask(self.Stage.PRESS_HANDLE))[0]
        if not len(rows):
            return
        self._base_hold_command(state, rows, buffers)
        rows = self._command_handle_recovery(state, rows, buffers)
        if not len(rows):
            return
        self.arm_trajectory(rows, self.turn_path, buffers)
        self.gripper_target(rows, self.q_closed[rows], buffers)

    def advance_press_handle(self, state: dict[str, torch.Tensor]) -> torch.Tensor:
        rows = torch.where(self.mask(self.Stage.PRESS_HANDLE))[0]
        rows = self._handle_motion_rows(rows)
        if not len(rows):
            return torch.empty(0, dtype=torch.int64, device=self.device)
        latch_released = self.handle_unlocked(state, rows)
        self.record_acceptance(
            self.Stage.PRESS_HANDLE, rows,
            {"door_unlocked": (latch_released, latch_released.float(), "==", 1.)},
        )
        self.stage_steps[rows] += 1
        return rows[latch_released]

    def begin_open_door_with_handle(
        self, state: dict[str, torch.Tensor], rows: torch.Tensor
    ) -> None:
        self._build_turn_gap_path(state, rows)
        self.transition(rows, self.Stage.OPEN_DOOR_WITH_HANDLE)
        self.stage_steps[rows] = 1

    def command_open_door_with_handle(
        self, state: dict[str, torch.Tensor], buffers: TensorCommandBuffers
    ) -> None:
        rows = torch.where(self.mask(self.Stage.OPEN_DOOR_WITH_HANDLE))[0]
        if not len(rows):
            return
        self._base_hold_command(state, rows, buffers)
        rows = self._command_handle_recovery(state, rows, buffers)
        if not len(rows):
            return
        self.arm_trajectory(rows, self.turn_path, buffers)
        self.gripper_target(rows, self.q_closed[rows], buffers)

    def advance_open_door_with_handle(self, state: dict[str, torch.Tensor]) -> torch.Tensor:
        rows = self._handle_motion_rows(torch.where(self.mask(self.Stage.OPEN_DOOR_WITH_HANDLE))[0])
        if not len(rows):
            return torch.empty(0, dtype=torch.int64, device=self.device)
        joint = state["door_joint_position"]
        hinge = joint[rows, self.hinge_idx]
        gap_open = hinge.abs() >= self.turn_gap_acceptance_angle[rows]
        # The geometric inverse maps the episode's sampled clearance to its
        # first outward angle crossing. Switch immediately on that crossing.
        self.record_acceptance(
            self.Stage.OPEN_DOOR_WITH_HANDLE,
            rows,
            {"door_gap_angle_rad": (
                gap_open, hinge.abs(), ">=", self.turn_gap_acceptance_angle[rows]
            )},
        )
        self.stage_steps[rows] += 1
        return rows[gap_open]

    def begin_reset_handle(self, state: dict[str, torch.Tensor], rows: torch.Tensor, *, recover=False) -> None:
        if recover:
            self.reset_handle_command_complete[rows] = False
            self._begin_handle_recovery(state, rows, self.Stage.RESET_HANDLE)
            return
        from gr00t.rl.robot_control.ee_commands import ee_command_start
        start, start_q = ee_command_start(state, rows, getattr(self, "env", None))
        axle, axis, angle = self._handle_reference_geometry(state, rows, start, start_q)
        offset = start - axle
        self.reset_handle_command_complete[rows] = False
        self.turn_path.clear(rows)
        counts = self.release_return_steps[rows].to(torch.int32) + 1
        max_count = int(counts.max().item())
        sample = torch.arange(max_count, device=self.device, dtype=torch.float32)
        fraction = (sample[None, :] / (counts[:, None] - 1).clamp_min(1)).clamp(max=1.0)
        delta = -fraction * angle[:, None]
        rotation = _axis_angle_quat(
            axis[:, None, :].expand(-1, max_count, -1),
            delta,
        )
        self.turn_path.positions[rows, :max_count] = (axle[:, None, :] + _quat_rotate(
            rotation.reshape(-1, 4),
            offset[:, None, :]
            .expand(-1, max_count, -1)
            .reshape(-1, 3),
        ).reshape(len(rows), max_count, 3)).to(self.turn_path.positions)
        self.turn_path.orientations[rows, :max_count] = _quat_multiply(rotation, start_q[:, None]).to(self.turn_path.orientations)
        self.turn_path.length[rows] = counts
        self.turn_path.index[rows] = 0
        self.transition(rows, self.Stage.RESET_HANDLE)
        self.stage_steps[rows] = 1

    def command_reset_handle(
        self, state: dict[str, torch.Tensor], buffers: TensorCommandBuffers
    ) -> None:
        rows = torch.where(self.mask(self.Stage.RESET_HANDLE))[0]
        if not len(rows):
            return
        self._base_hold_command(state, rows, buffers)
        rows = self._command_handle_recovery(state, rows, buffers)
        if not len(rows):
            return
        # Path.current advances its cursor before the command is dispatched.
        # Capture completion first so the final sample is actually emitted.
        last_command = self.turn_path.complete(rows)
        self.arm_trajectory(rows, self.turn_path, buffers)
        self.reset_handle_command_complete[rows] = last_command
        self.gripper_target(rows, self.q_closed[rows], buffers)

    def advance_reset_handle(self, state: dict[str, torch.Tensor]) -> torch.Tensor:
        rows = self._handle_motion_rows(torch.where(self.mask(self.Stage.RESET_HANDLE))[0])
        if not len(rows):
            return torch.empty(0, dtype=torch.int64, device=self.device)
        complete = self.reset_handle_command_complete[rows]
        self.record_acceptance(
            self.Stage.RESET_HANDLE,
            rows,
            {
                "command_complete": (complete, complete.to(torch.float32), "==", 1.0),
            },
            required_streak=1,
        )
        self.stage_steps[rows] += 1
        return rows[complete]

    def release_opening_mask(self, *, published=False):
        """Opening prefix of the common path, not a separate task stage."""
        index = self.release_restore_path.index.long() - int(published)
        return self.mask(self.Stage.STOW_ARM_AND_CLOSE_GRIPPER) & (self.release_handoff > 0) & (index <= self.release_handoff)

    def command_stow_arm_and_close_gripper(
        self, state: dict[str, torch.Tensor], buffers: TensorCommandBuffers
    ) -> None:
        rows = torch.where(
            self.mask(self.Stage.STOW_ARM_AND_CLOSE_GRIPPER)
            | self.mask(self.Stage.STOW_ARM_AFTER_PULL)
        )[0]
        if not len(rows):
            return
        self._base_hold_command(state, rows, buffers)
        index = torch.minimum(self.release_restore_path.index[rows], self.release_restore_path.length[rows]-1).long()
        self.gripper_target(rows, self.release_restore_aperture_path[rows, index], buffers)
        self.arm_trajectory(rows, self.release_restore_path, buffers)
        # Keep the original measured-opening synchronization inside this visit.
        # A slow jaw repeats the last stationary sample; it never starts a new
        # state, resets the trajectory, or requests another plan.
        handoff = self.release_handoff[rows]
        opening_target = self.release_restore_aperture_path[rows, handoff]
        waiting = (handoff > 0) & (index == handoff) & (
            ~((state["gripper_position"][rows, 0] - opening_target).abs() < .08))
        self.release_restore_path.index[rows[waiting]] = handoff[waiting].to(self.release_restore_path.index)

    def advance_stow_arm_and_close_gripper(self, state: dict[str, torch.Tensor]) -> torch.Tensor:
        rows = torch.where(
            (
                self.mask(self.Stage.STOW_ARM_AND_CLOSE_GRIPPER)
                | self.mask(self.Stage.STOW_ARM_AFTER_PULL)
            )
            & (self.stage_steps > 0)
        )[0]
        if not len(rows):
            return torch.empty(0, dtype=torch.int64, device=self.device)
        stable, _, _ = self.arm_stability.update(state, rows)
        gripper_error = (state["gripper_position"][rows, 0] - self.q_closed[rows]).abs()
        orientation_error = _quat_distance(state["ee_orn"][rows], self.release_endpoint_quat[rows])
        position_error = fixed_norm(state["ee_pos"][rows] - self.release_endpoint_world[rows])
        minimum_steps = torch.maximum(self.release_restore_path.length[rows], torch.full_like(rows, 50))
        path_complete = self.release_restore_path.complete(rows)
        restored = (
            path_complete
            & (self.stage_steps[rows] >= minimum_steps)
            & (gripper_error < 0.03)
            & (orientation_error < 0.05)
            & (position_error <= 0.010)
            & stable
        )
        physical, physical_conditions = self._terminal_physical_conditions(state, rows)
        restored &= physical
        handle_stow = self.stage[rows] == int(self.Stage.STOW_ARM_AND_CLOSE_GRIPPER)
        reapproach = getattr(self, 'dagger_reapproach_pending', torch.zeros_like(self.stage, dtype=torch.bool))
        handle_stow &= ~reapproach[rows]
        door_unlocked = torch.ones(len(rows), dtype=torch.bool, device=self.device)
        door_unlocked[handle_stow] = self.handle_unlocked(state, rows[handle_stow])
        restored &= door_unlocked
        conditions = {
            **physical_conditions,
            "path_complete": (path_complete, path_complete.to(torch.float32), "==", 1.0),
            "minimum_stage_steps": (self.stage_steps[rows] >= minimum_steps, self.stage_steps[rows], ">=", minimum_steps),
            "gripper_closed_error_rad": (gripper_error < 0.03, gripper_error, "<", 0.03),
            "ee_orientation_error_rad": (orientation_error < 0.05, orientation_error, "<", 0.05),
            "ee_position_error_m": (position_error <= 0.010, position_error, "<=", 0.010),
            "arm_stable": (stable, stable.to(torch.float32), "==", 1.0),
        }
        for stage in (self.Stage.STOW_ARM_AND_CLOSE_GRIPPER, self.Stage.STOW_ARM_AFTER_PULL):
            selected = self.stage[rows] == int(stage)
            stage_rows = rows[selected]
            if len(stage_rows):
                stage_conditions = {
                    key: (p[selected], v[selected], op,
                          t[selected] if torch.is_tensor(t) and t.ndim > 0 else t)
                    for key, (p, v, op, t) in conditions.items()
                }
                if stage == self.Stage.STOW_ARM_AND_CLOSE_GRIPPER:
                    unlocked = door_unlocked[selected]
                    stage_conditions['door_unlocked'] = (unlocked, unlocked.float(), '==', 1.)
                self.record_acceptance(stage, stage_rows, stage_conditions, required_streak=10)
        settled = consecutive_steps(restored, self.release_stable_steps[rows])
        self.release_stable_steps[rows] = settled
        completed = rows[settled >= 10]
        pull_completed = completed[self.stage[completed] == int(self.Stage.STOW_ARM_AFTER_PULL)]
        if len(pull_completed):
            self.begin_follow_wall_to_panel(state, pull_completed)
        completed = completed[self.stage[completed] == int(self.Stage.STOW_ARM_AND_CLOSE_GRIPPER)]
        pending = getattr(self, 'dagger_cleanup_pending', torch.zeros_like(self.stage, dtype=torch.bool))
        completed = completed[~pending[completed]]
        if len(completed):
            if self.terminal_stage == self.Stage.STOW_ARM_AND_CLOSE_GRIPPER:
                self.transition(completed, self.Stage.SUCCESS)
            elif getattr(self, "pull_door", False):
                self.begin_move_to_gap_station(state, completed)
            else:
                self.begin_move_to_panel_station(state, completed)
        active = self.mask(self.Stage.STOW_ARM_AND_CLOSE_GRIPPER) | self.mask(
            self.Stage.STOW_ARM_AFTER_PULL
        )
        self.stage_steps[active] += 1
        return completed

    def begin_move_to_gap_station(self, state, rows):
        # The stage-entry planning event selects a path-validated station before
        # the next command; hold the current station until it is installed.
        target = state["root_states"][rows, :2]
        yaw = _yaw_from_wxyz(state["root_states"][rows, 3:7])
        self.pull_base_entry_pose[rows] = torch.cat((target, yaw[:, None]), dim=-1)
        self.pull_base_trajectory.clear(rows)
        self.pull_station_xy[rows], self.pull_station_yaw[rows] = target, yaw
        self.pull_frame_clear_steps[rows] = 0
        arm_ids = self.env.arm_joint_ids.to(device=self.device, dtype=torch.int64)
        self.align_panel_arm_joint_target[rows] = state["dof_pos"][rows[:, None], arm_ids[None, :]]
        self.reset_base_arrival(rows, APPROACH_ARRIVAL)
        self.transition(rows, self.Stage.MOVE_TO_GAP_STATION)
        self.stage_steps[rows] = 1

    def install_initial_pull_station(self, rows, target, yaw, gap, clearance, wall_clearance, *, route):
        self.pull_initial_station_xy[rows], self.pull_initial_station_yaw[rows] = target, yaw
        self.pull_base_trajectory.install(
            rows, self.pull_base_entry_pose[rows], route, self.dt
        )
        self.pull_station_xy[rows], self.pull_station_yaw[rows] = target, yaw
        self.pull_gap_xy[rows], self.pull_planned_frame_clearance[rows] = gap, clearance
        self.pull_planned_wall_clearance[rows] = wall_clearance

    def sample_initial_pull_stations(self, rows):
        visits = self.stage_visit[rows, int(self.Stage.MOVE_TO_GAP_STATION)].to(torch.int64)
        return _pull_cycle_uniform(
            self.pull_station_seeds[rows],
            visits + 0x53544154,
            self.pull_station_config.first_candidate_count,
        )[..., :3]

    def command_gap_or_wall_station(self, state, buffers):
        if not self.pull_door:
            return
        following = torch.where(self.mask(self.Stage.FOLLOW_WALL_TO_PANEL))[0]
        if len(following):
            self.update_pull_panel_station(state, following)
        rows = torch.where(
            self.mask(self.Stage.MOVE_TO_GAP_STATION) | self.mask(self.Stage.FOLLOW_WALL_TO_PANEL)
        )[0]
        if not len(rows):
            return
        xy, yaw = self.pull_station_xy[rows], self.pull_station_yaw[rows]
        reference = torch.cat((xy, yaw[:, None]), dim=-1)
        velocity = torch.zeros_like(reference)
        path_complete = torch.ones(len(rows), dtype=torch.bool, device=self.device)
        initial = self.stage[rows] == int(self.Stage.MOVE_TO_GAP_STATION)
        initial_rows = rows[initial]
        if len(initial_rows):
            pose, feedforward, complete = self.pull_base_trajectory.sample(initial_rows)
            reference[initial], velocity[initial], path_complete[initial] = (
                pose,
                feedforward,
                complete,
            )
        follow_rows = rows[~initial]
        if len(follow_rows):
            velocity[~initial] = self.pull_follow_velocity[follow_rows]
            # Start the same braking window as approach. Actual panel safety
            # remains a completion condition; noisy gait geometry must not
            # cancel braking before the robot has a chance to stand still.
            path_complete[~initial] = self.pull_follow_holding[follow_rows]
        stability_kwargs = {}
        if len(following):
            door_slow = (
                state["door_joint_velocity"][rows, self.hinge_idx].abs()
                < self.turn_release_max_hinge_speed[rows]
            )
            stability_kwargs["stability_condition"] = (
                self.stage[rows] != int(self.Stage.FOLLOW_WALL_TO_PANEL)
            ) | door_slow
        _, distance, yaw_error = self._track_station(
            state,
            rows,
            reference[:, :2],
            reference[:, 2],
            xy,
            yaw,
            reference_velocity_world=velocity,
            arrival_enabled=path_complete,
            **stability_kwargs,
            buffers=buffers,
        )
        self.pending_station_distance[rows] = distance
        self.pending_yaw_error[rows] = yaw_error
        self.base_hold_nominal_xy[rows] = xy
        self.base_hold_nominal_yaw[rows] = yaw
        self.arm_joint_target(rows, self.align_panel_arm_joint_target[rows], buffers)
        self.gripper_target(rows, self.q_closed[rows], buffers)

    def _gap_station_scene_clear(self,state,rows):
        from gr00t.rl.auto_open.first_pull_station import station_scene_clear
        from gr00t.rl.robot_control.motion_math import _yaw_from_wxyz
        roots=state['root_states'][rows]
        return station_scene_clear(self.env,state,self.pull_station_scene,rows,
            roots[:,None,:2],_yaw_from_wxyz(roots[:,3:7])[:,None])[:,0]

    def advance_move_to_gap_station(self, state):
        if not self.pull_door:
            return torch.empty(0, dtype=torch.int64, device=self.device)
        rows = torch.where(self.mask(self.Stage.MOVE_TO_GAP_STATION))[0]
        if not len(rows):
            return torch.empty(0, dtype=torch.int64, device=self.device)
        path_complete = (
            self.pull_base_trajectory.index[rows] >= self.pull_base_trajectory.length[rows] - 1
        )
        root = state["root_states"][rows]
        from gr00t.rl.auto_open.first_pull_station import station_clearances
        wall, _ = station_clearances(
            root,state['robot_body_state_w'][rows],self.pull_motion_points,
            self.pull_motion_body_indices,root[:,None,:2],
            _yaw_from_wxyz(root[:,3:7])[:,None],self.door_normal[rows],
            self.pull_free_direction[rows],self.hinge_world[rows],
            self.pull_frame_edge[rows],self.pull_wall_front[rows],
        )
        wall_clearance = wall[:,0]
        scene_safe = self._gap_station_scene_clear(state,rows)
        wall_margin=max(self.pull_station_config.wall_clearance_m,self.pull_station_config.planning_margin_m)
        wall_safe = wall_clearance >= wall_margin
        physical, physical_conditions = self._terminal_physical_conditions(state, rows)
        safe = scene_safe & wall_safe & path_complete & physical
        self.pull_frame_clear_steps[rows] = torch.where(
            safe & (self.base_arrival_settle_steps[rows] > 0),
            (self.pull_frame_clear_steps[rows] + 1).clamp(max=APPROACH_ARRIVAL.settle_frames),
            0,
        )
        clear_window = self.pull_frame_clear_steps[rows] >= APPROACH_ARRIVAL.settle_frames
        self.record_acceptance(
            self.Stage.MOVE_TO_GAP_STATION,
            rows,
            {
                **physical_conditions,
                "base_path_complete": (
                    path_complete,
                    self.pull_base_trajectory.index[rows],
                    ">=",
                    self.pull_base_trajectory.length[rows] - 1,
                ),
                "base_arrival_confirmed": (
                    self.base_arrival_confirmed[rows],
                    self.base_arrival_settle_steps[rows],
                    ">=frames",
                    self.base_arrival_required_frames[rows],
                ),
                "base_stability_confirmed": (
                    self.base_stability_confirmed[rows],
                    self.base_stability_steps[rows],
                    ">=frames",
                    self.base_arrival_required_frames[rows],
                ),
                "body_scene_margin_clear": (
                    scene_safe,
                    scene_safe.float(),
                    "==",
                    1.,
                ),
                "base_wall_clearance_m": (
                    wall_safe,
                    wall_clearance,
                    ">=",
                    wall_margin,
                ),
                "frame_clear_stable_frames": (
                    clear_window,
                    self.pull_frame_clear_steps[rows],
                    ">=",
                    APPROACH_ARRIVAL.settle_frames,
                ),
            },
        )
        completed = rows[
            clear_window & self.base_arrival_confirmed[rows] & self.base_stability_confirmed[rows]
        ]
        if len(completed):
            if self.terminal_stage == self.Stage.MOVE_TO_GAP_STATION:
                self.transition(completed, self.Stage.SUCCESS)
            else:
                self.transition(completed, self.Stage.INSERT_INTO_DOOR_GAP)
                self.arm_stability.clear(completed)
                self.pull_insert_stable_steps[completed] = 0
        self.stage_steps[rows[self.stage[rows] == int(self.Stage.MOVE_TO_GAP_STATION)]] += 1
        return completed

    def _doorway_gap(self, state, rows):
        return self.doorway_projection.gap(state["door_joint_position"][rows, self.hinge_idx], rows)

    def _doorway_open(self, state, rows):
        gap = self._doorway_gap(state, rows)
        return door_open(gap, state["door_joint_position"][rows, self.hinge_idx])

    def begin_follow_wall_to_panel(self, state, rows):
        opened = self._doorway_open(state, rows)
        if torch.any(opened):
            self.begin_pass_through_doorway(rows[opened], rolling=True)
        rows = rows[~opened]
        if not len(rows):
            return
        self.pending_station_distance[rows] = torch.inf
        self.pending_yaw_error[rows] = torch.inf
        root = state["root_states"][rows]
        shoulders = state["robot_body_state_w"][
            rows[:, None], self.front_shoulder_body_indices[None, :], :3
        ]
        distances = (
            fixed_dot(
                shoulders[:, :, :2] - self.hinge_world[rows, None, :2],
                self.door_normal[rows, None, :2],
            )
            - self.pull_wall_front[rows, None]
        )
        nearest = distances.abs().argmin(-1)
        owner = torch.arange(len(rows), device=self.device)
        shoulder = shoulders[owner, nearest]
        self.pull_other_shoulder_body_index[rows] = self.front_shoulder_body_indices[1 - nearest]
        # Freeze the shoulder's wall-normal coordinate, not the trunk center.
        self.pull_shoulder_anchor[rows] = shoulder[:, :2]
        local = _quat_rotate_inverse(root[:, 3:7], shoulder - root[:, :3])
        self.pull_shoulder_local[rows] = local[:, :2]
        hinge = state["door_joint_position"][rows, self.hinge_idx]
        normal = _quat_rotate(
            _yaw_quat(self.hinge_axis_sign[rows] * hinge), self.door_normal[rows]
        )[:, :2]
        panel_distance = fixed_dot(shoulder[:, :2] - self.hinge_world[rows, :2], normal)
        self.pull_panel_side[rows] = torch.where(panel_distance >= 0.0, 1.0, -1.0)
        yaw = _yaw_from_wxyz(root[:, 3:7])
        shoulder_span = fixed_norm(shoulders[:, 0, :2] - shoulders[:, 1, :2])
        wall_normal = self.door_normal[rows, :2]
        free_direction = self.pull_free_direction[rows]
        hinge_left = (
            wall_normal[:, 0] * free_direction[:, 1] - wall_normal[:, 1] * free_direction[:, 0]
        ) > 0.0
        left_radius, right_radius = self.pull_station_config.shoulder_hinge_radius_m
        shoulder_radius = torch.where(hinge_left, left_radius, right_radius)
        route = shoulder_wall_curve(
            self.pull_shoulder_anchor[rows],
            self.pull_shoulder_local[rows],
            self.hinge_world[rows, :2],
            self.pull_free_direction[rows],
            self.door_normal[rows, :2],
            yaw,
            shoulder_span,
            self.pull_station_config.panel_side_clearance_m,
            shoulder_hinge_radius_m=shoulder_radius,
        )
        start = torch.cat((root[:, :2], yaw[:, None]), dim=-1)
        self.pull_station_xy[rows], self.pull_station_yaw[rows] = root[:, :2], yaw
        self.pull_follow_holding[rows] = False
        self.pull_follow_panel_clear[rows] = False
        self.pull_follow_velocity[rows] = 0.0
        arm_ids = self.env.arm_joint_ids.to(device=self.device, dtype=torch.int64)
        self.align_panel_arm_joint_target[rows] = state["dof_pos"][rows[:, None], arm_ids[None]]
        self.reset_base_arrival(rows, FOLLOW_WALL_ARRIVAL)
        self.transition(rows, self.Stage.FOLLOW_WALL_TO_PANEL)
        self.stage_steps[rows] = 1
        from gr00t.rl.auto_open.follow_wall_clearance import install_follow_wall_trajectory
        install_follow_wall_trajectory(self, state, rows, start, route)
        from gr00t.rl.auto_open.follow_panel import initialize_follow_panel
        initialize_follow_panel(self, state, rows)

    def update_pull_panel_station(self, state, rows):
        finished = self._doorway_open(state, rows)
        if torch.any(finished):
            self.begin_pass_through_doorway(rows[finished], rolling=True)
        rows = rows[~finished]
        if not len(rows):
            return
        from gr00t.rl.auto_open.follow_panel import panel_limited_sample
        reference, velocity, holding, panel_clear = panel_limited_sample(self,state,rows)
        self.pull_station_xy[rows], self.pull_station_yaw[rows] = reference[:, :2], reference[:, 2]
        self.pull_follow_panel_clear[rows] = panel_clear
        self.pull_follow_holding[rows] = holding
        self.pull_follow_velocity[rows] = velocity

    def advance_follow_wall_to_panel(self, state):
        empty = torch.empty(0, device=self.device, dtype=torch.int64)
        if not self.pull_door:
            return empty
        rows = torch.where(self.mask(self.Stage.FOLLOW_WALL_TO_PANEL))[0]
        if not len(rows):
            return empty
        # Opening can finish while tracking the moving panel.
        opened = self._doorway_open(state, rows)
        if torch.any(opened):
            self.begin_pass_through_doorway(rows[opened], rolling=True)
        rows = rows[~opened]
        if not len(rows):
            return empty
        ready = (
            self.base_arrival_confirmed[rows]
            & self.base_stability_confirmed[rows]
            & self.pull_follow_holding[rows]
            & self.pull_follow_panel_clear[rows]
        )
        self.record_acceptance(
            self.Stage.FOLLOW_WALL_TO_PANEL,
            rows,
            {
                "door_speed_rad_s": (
                    state["door_joint_velocity"][rows, self.hinge_idx].abs()
                    < self.turn_release_max_hinge_speed[rows],
                    state["door_joint_velocity"][rows, self.hinge_idx].abs(),
                    "<",
                    self.turn_release_max_hinge_speed[rows],
                ),
                "base_arrival_confirmed": (
                    self.base_arrival_confirmed[rows],
                    self.base_arrival_settle_steps[rows],
                    ">=frames",
                    self.base_arrival_required_frames[rows],
                ),
                "base_stability_confirmed": (
                    self.base_stability_confirmed[rows],
                    self.base_stability_steps[rows],
                    ">=frames",
                    self.base_arrival_required_frames[rows],
                ),
                "full_robot_panel_clear_5cm_2p5cm": (
                    self.pull_follow_panel_clear[rows],
                    self.pull_follow_panel_clear[rows].to(torch.float32), "==", 1.0,
                ),
                "trajectory_gate_holding": (
                    self.pull_follow_holding[rows],
                    self.pull_follow_holding[rows].to(torch.float32),
                    "==",
                    1.0,
                ),
            },
        )
        insert = rows[ready & (self.stage[rows] == int(self.Stage.FOLLOW_WALL_TO_PANEL))]
        if len(insert):
            if self.terminal_stage == self.Stage.FOLLOW_WALL_TO_PANEL:
                self.transition(insert, self.Stage.SUCCESS)
            else:
                self.panel_contact_normal_sign[insert] = self.pull_panel_side[insert]
                from gr00t.rl.robot_control.ee_commands import ee_command_start
                self.ee_command_world[insert], self.ee_orientation_command[insert] = ee_command_start(state, insert, getattr(self, "env", None))
                self.ee_command_valid[insert] = True
                self.panel_contact_plan_valid[insert] = False
                self.panel_contact_settle_steps[insert] = 0
                self.transition(insert, self.Stage.MOVE_TO_PANEL_STANDOFF)
        self.stage_steps[rows[~ready]] += 1
        return insert

    def prepare_pull_candidates(self, controllers):
        """Extract static episode seeds once; no per-visit cache or cycle bound."""
        if len(controllers) != self.num_envs:
            raise ValueError("pull seed batch length disagrees with environments")
        self.pull_station_seeds = torch.tensor(
            [controller.target_noise._seed & 0x7FFFFFFFFFFFFFFF for controller in controllers],
            dtype=torch.int64,
            device=self.device,
        )
        config = self.pull_panel_config
        height_offsets = torch.tensor(
            config.height_offsets_m, dtype=torch.float64, device=self.device
        )
        insertion = torch.tensor(
            config.insertion_lengths_m, dtype=torch.float64, device=self.device
        )
        grid = torch.cartesian_prod(height_offsets, insertion)
        center_insertion = (min(config.insertion_lengths_m) + max(config.insertion_lengths_m)) / 2.0
        distance = grid[:, 0].square() + (grid[:, 1] - center_insertion).square()
        grid = grid[torch.argsort(distance, stable=True)]
        grid[:, 0] += config.height_nominal_m
        self.pull_cycle_pose_grid = grid.to(torch.float32)

    def pull_insert_candidates(self, rows):
        """Return the fixed height/insertion grid; increment requested cycles once."""
        self.pull_cycle[rows] += 1
        return self.pull_cycle_pose_grid[None].expand(len(rows), -1, -1)

    def record_pull_cycle(self, rows, record):
        """Record batch-first diagnostic tensors, including candidate dimensions."""
        self.pull_cycle_history.append_batch(rows, record)

    def install_pull_insert_tensor(
        self,
        rows,
        positions,
        orientations,
        lengths,
        contact_points,
        orientation,
        face_offset_local,
        *,
        endpoint=None,
        tip_radius=None,
        ee_tangent_radius=None,
        **metadata,
    ):
        """Install selected inverse paths and desired geometry entirely on-device.

        ``endpoint`` is the desired endpoint, not the inverse command endpoint.
        Pass it when inverse commands differ from the geometric target. Extra
        metadata is diagnostic only and never changes the controller's gates.
        """
        rows = torch.as_tensor(rows, device=self.device, dtype=torch.int64)
        self.pull_insert_path.install_tensor(rows, positions, orientations, lengths)
        if endpoint is None:
            endpoint = positions[
                torch.arange(len(rows), device=self.device), lengths.to(torch.int64) - 1
            ]
        self.pull_insert_goal[rows] = endpoint.to(self.pull_insert_goal)
        self.pull_insert_orientation[rows] = orientation.to(self.pull_insert_orientation)
        self.pull_face_offset_local[rows] = face_offset_local.to(self.pull_face_offset_local)
        self.pull_panel_contact[rows] = contact_points.to(self.pull_panel_contact)

    def command_insert_into_door_gap(self, state, buffers):
        if not self.pull_door:
            return
        rows = torch.where(self.mask(self.Stage.INSERT_INTO_DOOR_GAP))[0]
        if not len(rows):
            return
        self._base_hold_command(state, rows, buffers)
        position, orientation = self.pull_insert_path.current(rows, advance=True)
        self.ee_command_world[rows] = position
        self.ee_orientation_command[rows] = orientation
        self.arm_pose_target(rows, position, orientation, buffers)
        self.gripper_target(rows, self.q_closed[rows], buffers)

    def advance_insert_into_door_gap(self, state):
        empty = torch.empty(0, device=self.device, dtype=torch.int64)
        if not self.pull_door:
            return empty
        rows = torch.where(self.mask(self.Stage.INSERT_INTO_DOOR_GAP))[0]
        if not len(rows):
            return empty
        position_error = fixed_norm(state["ee_pos"][rows] - self.pull_insert_goal[rows])
        orientation_error = _quat_distance(
            state["ee_orn"][rows], self.pull_insert_orientation[rows]
        )
        stable = self.arm_stability.update(state, rows)[0]
        face = state["ee_pos"][rows] + _quat_rotate(
            state["ee_orn"][rows], self.pull_face_offset_local[rows]
        )
        hinge = state["door_joint_position"][rows, self.hinge_idx]
        normal = _quat_rotate(_yaw_quat(self.hinge_axis_sign[rows] * hinge), self.door_normal[rows])
        gap = fixed_dot(self.pull_panel_contact[rows] - face, normal)
        base_speed = fixed_norm(state["root_states"][rows, 7:10])
        gripper_error = (state["gripper_position"][rows, 0] - self.q_closed[rows]).abs()
        first_entry = self.pull_cycle[rows] == 1
        gap_ok = first_entry | ((gap >= -0.001) & (gap <= 0.010))
        ready = (
            (position_error <= 0.012)
            & (orientation_error < 0.05)
            & stable
            & self.pull_insert_path.complete(rows)
            & gap_ok
            & (base_speed < 0.02)
            & (gripper_error < 0.03)
        )
        physical, physical_conditions = self._terminal_physical_conditions(state, rows)
        ready &= physical
        conditions = {
            **physical_conditions,
            "path_complete": (
                self.pull_insert_path.complete(rows),
                self.pull_insert_path.index[rows],
                ">=",
                self.pull_insert_path.length[rows] - 1,
            ),
            "ee_position_error_m": (position_error <= 0.012, position_error, "<=", 0.012),
            "ee_orientation_error_rad": (orientation_error < 0.05, orientation_error, "<", 0.05),
            "arm_stable": (stable, stable.to(torch.float32), "==", 1.0),
            "base_linear_speed_m_s": (base_speed < 0.02, base_speed, "<", 0.02),
            "gripper_closed_error_rad": (gripper_error < 0.03, gripper_error, "<", 0.03),
        }
        for initial in (True, False):
            selected = torch.where(first_entry == initial)[0]
            if not len(selected):
                continue
            group_conditions = {
                name: (passed[selected], value[selected], relation, threshold)
                for name, (passed, value, relation, threshold) in conditions.items()
            }
            if not initial:
                group_conditions.update(
                    outside_face_gap_min_m=(gap[selected] >= -0.001, gap[selected], ">=", -0.001),
                    outside_face_gap_max_m=(gap[selected] <= 0.010, gap[selected], "<=", 0.010),
                )
            self.record_acceptance(
                self.Stage.INSERT_INTO_DOOR_GAP, rows[selected], group_conditions, required_streak=8
            )
        self.pull_insert_stable_steps[rows] = consecutive_steps(
            ready, self.pull_insert_stable_steps[rows]
        )
        completed = rows[self.pull_insert_stable_steps[rows] >= 8]
        if len(completed):
            if self.terminal_stage == self.Stage.INSERT_INTO_DOOR_GAP:
                self.transition(completed, self.Stage.SUCCESS)
                completed = empty
            else:
                opened = self._doorway_open(state, completed)
                # If the door coasted open during insertion, retract safely;
                # do not start a redundant arc or declare the task complete.
                self.transition(completed[opened], self.Stage.STOW_ARM_AFTER_PULL)
                pry = completed[~opened]
                if len(pry):
                    self.begin_pry_door_open(state, pry)
        active = self.mask(self.Stage.INSERT_INTO_DOOR_GAP)
        self.stage_steps[active] += 1
        return completed

    def begin_pry_door_open(self, state, rows):
        # Follow the exact separated EE bank cached by insertion planning.
        start = state["door_joint_position"][rows, self.hinge_idx]
        self.push_start_hinge_angle[rows] = start
        self.push_last_progress_hinge[rows] = start
        self.push_no_progress_steps[rows] = 0
        self.push_overspeed_steps[rows] = 0
        self.push_command_hinge_angle[rows] = start
        # The stage event installs the contact and arc cached by insertion.
        self.pull_open_path.index[rows] = 0
        self.transition(rows, self.Stage.PRY_DOOR_OPEN)

    def command_pry_door_open(self, state, buffers):
        if not self.pull_door:
            return
        rows = torch.where(self.mask(self.Stage.PRY_DOOR_OPEN))[0]
        if not len(rows):
            return
        self._base_hold_command(state, rows, buffers)
        # Command progress is a clock, independent of measured door motion.
        span = (self.pull_open_end_hinge_angle[rows]
                - self.push_start_hinge_angle[rows]).clamp_min(1e-6)
        last_index = (self.pull_open_path.length[rows] - 1).to(span.dtype)
        endpoint = self.pull_open_end_hinge_angle[rows]
        target = torch.minimum(
            self.push_command_hinge_angle[rows] + self.pry_command_angular_speed[rows] * self.dt,
            endpoint,
        )
        index = ((target - self.push_start_hinge_angle[rows]) / span * last_index).clamp_min(0.0)
        index = torch.minimum(index, last_index)
        position, orientation = self.pull_open_path.sample_at(rows, index)
        self.ee_command_world[rows] = position
        self.ee_orientation_command[rows] = orientation
        self.push_command_hinge_angle[rows] = target
        self.arm_pose_target(
            rows, self.ee_command_world[rows], self.ee_orientation_command[rows], buffers
        )
        self.gripper_target(rows, self.q_closed[rows], buffers)

    def advance_pry_door_open(self, state):
        empty = torch.empty(0, device=self.device, dtype=torch.int64)
        if not self.pull_door:
            return empty
        rows = torch.where(self.mask(self.Stage.PRY_DOOR_OPEN))[0]
        if not len(rows):
            return empty
        hinge = state["door_joint_position"][rows, self.hinge_idx]
        speed = state["door_joint_velocity"][rows, self.hinge_idx]
        self.push_overspeed_steps[rows] = consecutive_steps(
            speed > self.push_max_angular_speed[rows], self.push_overspeed_steps[rows]
        )
        self.fail(rows[self.push_overspeed_steps[rows] >= 3], 52)
        progressed = hinge >= self.push_last_progress_hinge[rows] + math.radians(0.25)
        self.push_last_progress_hinge[rows] = torch.where(
            progressed, hinge, self.push_last_progress_hinge[rows]
        )
        commanded = self.push_command_hinge_angle[rows] > hinge + math.radians(0.5)
        self.push_no_progress_steps[rows] = torch.where(
            progressed | ~commanded, 0, self.push_no_progress_steps[rows] + 1
        )
        self.fail(rows[self.push_no_progress_steps[rows] > 300], 51)
        at_path_end = self.push_command_hinge_angle[rows] >= self.pull_open_end_hinge_angle[rows] - 1.0e-6
        endpoint = self.pull_open_path.positions[
            rows, (self.pull_open_path.length[rows] - 1).to(torch.int64)
        ]
        endpoint_commanded = fixed_norm(self.ee_command_world[rows] - endpoint) <= 1e-4
        needs_reposition = outside_comfort_workspace(
            state["ee_goal_cart_local"][rows], self.pry_comfort_reach_radius[rows]
        ) | (at_path_end & endpoint_commanded)
        opened = self._doorway_open(state, rows)
        complete = opened | needs_reposition
        reach = fixed_norm(state["ee_goal_cart_local"][rows, :2])
        self.record_acceptance(
            self.Stage.PRY_DOOR_OPEN,
            rows,
            {
                "door_open_or_workspace_boundary": (
                    complete,
                    complete.to(torch.float32),
                    "==",
                    1.0,
                ),
                "arm_reach_m": (reach >= 0.0, reach, ">=", 0.0),
            },
        )
        completed_mask = complete & self.mask(self.Stage.PRY_DOOR_OPEN)[rows]
        completed = self._limit_panel_push_attempts(state, rows[completed_mask])
        if len(completed):
            self.pull_finished_for_reposition[completed] = ~self._doorway_open(state, completed)
            if self.terminal_stage == self.Stage.PRY_DOOR_OPEN:
                self.transition(completed, self.Stage.SUCCESS)
                completed = empty
            else:
                self.transition(completed, self.Stage.STOW_ARM_AFTER_PULL)
        self.stage_steps[self.mask(self.Stage.PRY_DOOR_OPEN)] += 1
        return completed

    def begin_move_to_panel_station(self, state, rows):
        arm_ids = self.env.arm_joint_ids.to(device=self.device, dtype=torch.int64)
        self.align_panel_arm_joint_target[rows] = state["dof_pos"][rows[:, None], arm_ids[None, :]]
        self.reset_base_arrival(rows, ALIGN_PANEL_ARRIVAL)
        self.panel_station_trajectory.clear(rows)
        self.push_recovery_settle_steps[rows] = 0
        self.push_reengage_reachable[rows] = False
        self.base_advance_closest_fallback[rows] = False
        self.base_advance_target_longitudinal[rows] = -torch.inf
        self.transition(rows, self.Stage.MOVE_TO_PANEL_STATION)
        self.stage_steps[rows] = 1

    def _initialize_first_push_reference(self, state, rows):
        angle = self.hinge_axis_sign[rows] * state["door_joint_position"][rows, self.hinge_idx]
        normal = _quat_rotate(_yaw_quat(angle), self.door_normal[rows])
        surface = _rotate_about_z(
            self.panel_station_search_center[rows], self.hinge_world[rows], angle
        ) + self.panel_station_half_thickness[rows, None] * normal
        seed = state["ee_orn"][rows]
        orientation = align_vectors(
            _quat_rotate(seed, self.depth_axis_local[rows]), -normal, seed
        )
        bodies = state["robot_body_state_w"]
        fixed = bodies[rows, self.panel_station_fixed_body, :7]
        moving = bodies[rows, self.panel_station_moving_body, :7]
        fixed_points = fixed[:, None, :3] + _quat_rotate_points_torch(
            fixed[:, 3:7], self.panel_station_fixed_points
        )
        moving_points = moving[:, None, :3] + _quat_rotate_points_torch(
            moving[:, 3:7], self.panel_station_moving_points
        )
        local = _quat_rotate_points_torch(
            _quat_conjugate(seed), torch.cat((fixed_points, moving_points), 1) - state["ee_pos"][rows, None]
        )
        offsets = _quat_rotate_points_torch(orientation, local)
        support = fixed_dot(offsets, normal[:, None]).amin(-1)
        target = surface - support[:, None] * normal
        tip, tip_surface = panel_fingertip_reference(
            target, offsets, _quat_rotate(orientation, self.depth_axis_local[rows]),
            normal, torch.zeros_like(angle),
        )
        self.push_contact_world[rows] = tip_surface - tip
        self.push_tip_offset_world[rows] = tip
        self.push_start_hinge_angle[rows] = state["door_joint_position"][rows, self.hinge_idx]
        self.push_orientation[rows] = orientation

    def command_move_to_panel_station(
        self, state: dict[str, torch.Tensor], buffers: TensorCommandBuffers
    ) -> None:
        rows = torch.where(self.mask(self.Stage.MOVE_TO_PANEL_STATION))[0]
        if not len(rows):
            return
        entering = rows[self.panel_station_trajectory.length[rows] == 0]
        if len(entering):
            self._initialize_first_push_reference(state, entering)
        self._command_push_station(
            state, rows, buffers, first=True, stage=self.Stage.MOVE_TO_PANEL_STATION
        )
        from gr00t.rl.robot_control.ee_commands import ee_command_start
        self.ee_command_world[rows], self.ee_orientation_command[rows] = ee_command_start(state, rows, getattr(self, "env", None))
        self.ee_command_valid[rows] = True

    def advance_move_to_panel_station(self, state: dict[str, torch.Tensor]) -> torch.Tensor:
        return self._advance_push_station(state, self.Stage.MOVE_TO_PANEL_STATION)

    def contact_plan_requests(self) -> torch.Tensor:
        return torch.where(
            self.mask(self.Stage.MOVE_TO_PANEL_STANDOFF) & ~self.panel_contact_plan_valid
        )[0]

    def command_move_to_panel_standoff(
        self, state: dict[str, torch.Tensor], buffers: TensorCommandBuffers
    ) -> None:
        rows = torch.where(
            self.mask(self.Stage.MOVE_TO_PANEL_STANDOFF) & self.panel_contact_plan_valid
        )[0]
        if not len(rows):
            return
        self._base_hold_command(state, rows, buffers)
        recovering = getattr(self, 'panel_ee_recovery_valid', torch.zeros_like(self.panel_contact_plan_valid))[rows]
        recovery_rows = rows[recovering]
        if len(recovery_rows):
            index = torch.minimum(self.panel_arrival_path.index[recovery_rows],
                                  self.panel_arrival_path.length[recovery_rows]-1).long()
            self.arm_pose_target(recovery_rows, self.panel_arrival_path.positions[recovery_rows,index],
                                 self.panel_arrival_path.orientations[recovery_rows,index], buffers)
            self.gripper_target(recovery_rows, self.q_closed[recovery_rows], buffers)
            self.panel_arrival_path.current(recovery_rows, advance=True)
        rows = rows[~recovering]
        if not len(rows):
            return
        position, orientation = self.panel_arrival_path.current(rows, advance=True)
        self.ee_command_world[rows] = position
        self.ee_orientation_command[rows] = orientation
        self.arm_pose_target(
            rows,
            self.ee_command_world[rows],
            self.ee_orientation_command[rows],
            buffers,
        )
        self.gripper_target(rows, self.q_closed[rows], buffers)

    def advance_move_to_panel_standoff(
        self,
        state: dict[str, torch.Tensor],
        finger_clearance: torch.Tensor,
    ) -> torch.Tensor:
        rows = torch.where(
            self.mask(self.Stage.MOVE_TO_PANEL_STANDOFF) & self.panel_contact_plan_valid
        )[0]
        if not len(rows):
            return torch.empty(0, dtype=torch.int64, device=self.device)
        recovering = getattr(self, 'panel_ee_recovery_valid', torch.zeros_like(self.panel_contact_plan_valid))[rows]
        recovery_rows = rows[recovering]
        if len(recovery_rows):
            ids = self.env.arm_joint_ids.long()
            error = (state['dof_pos'][recovery_rows][:,ids]-self.panel_ee_recovery_goal[recovery_rows]).abs().amax(-1)
            speed = self.control_joint_speed(state, recovery_rows, ids).abs().amax(-1)
            reached = self.panel_arrival_path.complete(recovery_rows) & (error < .05) & (speed < .05)
            self.panel_ee_recovery_settle[recovery_rows] = consecutive_steps(
                reached, self.panel_ee_recovery_settle[recovery_rows])
            prepared = recovery_rows[self.panel_ee_recovery_settle[recovery_rows] >= 10]
            if len(prepared):
                # Recovery itself uses a continuous EE reference. Replan
                # the normal panel approach from that inherited command;
                # never re-anchor an active Cartesian path to measurement.
                self.panel_ee_recovery_valid[prepared] = False
                self.panel_contact_plan_valid[prepared] = False
                self.panel_arrival_path.clear(prepared)
            self.stage_steps[recovery_rows] += 1
        rows = rows[~recovering]
        if not len(rows):
            return torch.empty(0, dtype=torch.int64, device=self.device)
        from gr00t.rl.auto_open.panel_readiness import panel_standoff_measurement
        measurement = panel_standoff_measurement(self, state, rows, finger_clearance)
        sample = measurement["sample"]
        gripper_closed = measurement["gripper_closed"]
        clearance = measurement["clearance"]
        tangent_error = measurement["tangent_error"]
        orientation_error = measurement["orientation_error"]
        axis_allowed = measurement["axis_allowed"]
        normal_axis_error = measurement["normal_axis_error"]
        ee_speed = measurement["ee_speed"]
        sample &= self.panel_arrival_path.complete(rows)
        self.record_acceptance(
            self.Stage.MOVE_TO_PANEL_STANDOFF,
            rows,
            {
                "finger_clearance_nonnegative_m": (clearance >= 0.0, clearance, ">=", 0.0),
                "finger_clearance_max_m": (
                    clearance <= self.panel_standoff_acceptance_clearance[rows],
                    clearance,
                    "<=",
                    self.panel_standoff_acceptance_clearance[rows],
                ),
                "lateral_error_m": (tangent_error < 0.035, tangent_error, "<", 0.035),
                "insertion_axis_error_rad": (
                    orientation_error <= self.grasp_orientation_tolerance[rows],
                    orientation_error,
                    "<=",
                    self.grasp_orientation_tolerance[rows],
                ),
                "panel_normal_axis_error_rad": (
                    axis_allowed,
                    normal_axis_error,
                    "<=",
                    math.radians(30.0) + self.grasp_orientation_tolerance[rows],
                ),
                "ee_speed_m_s": (ee_speed < 0.06, ee_speed, "<", 0.06),
                "gripper_closed_abs_rad": (
                    gripper_closed,
                    state["gripper_position"][rows, 0].abs(),
                    "<",
                    0.20,
                ),
            },
            required_streak=8,
        )
        settled = consecutive_steps(sample, self.panel_contact_settle_steps[rows])
        self.panel_contact_settle_steps[rows] = settled
        ready = rows[(settled >= 8) & gripper_closed]
        self.stage_steps[rows] += 1
        return ready

    def begin_push_panel_open(
        self,
        state: dict[str, torch.Tensor],
        rows: torch.Tensor,
        finger_clearance: torch.Tensor,
    ) -> None:
        hinge = state["door_joint_position"][rows, self.hinge_idx]
        self.push_start_hinge_angle[rows] = hinge
        self.push_last_progress_hinge[rows] = hinge
        self.push_no_progress_steps[rows] = 0
        if hasattr(self,'push_coast_waiting'):
            self.push_coast_waiting[rows] = False
            self.push_coast_ticks[rows] = 0
            self.push_coast_stationary_steps[rows] = 0
        from gr00t.rl.robot_control.ee_commands import ee_command_start
        _, self.push_orientation[rows] = ee_command_start(state, rows, getattr(self, "env", None))
        self.push_tip_offset_world[rows] = _quat_rotate(
            self.push_orientation[rows], self.panel_push_tip_offset_local[rows]
        )
        surface = _rotate_about_z(
            self.panel_push_tip_surface_world[rows],
            self.hinge_world[rows],
            self.hinge_axis_sign[rows] * (hinge - self.panel_push_tip_hinge_angle[rows]),
        )
        self.push_contact_world[rows] = surface - self.push_tip_offset_world[rows]
        self.push_command_hinge_angle[rows] = hinge
        self.push_overspeed_steps[rows] = 0
        self.push_max_observed_angular_speed[rows] = state["door_joint_velocity"][
            rows, self.hinge_idx
        ].abs()
        self.push_arm_detached[rows] = False
        self.push_recovery_settle_steps[rows] = 0
        self.push_reengage_reachable[rows] = False
        self.push_entry_ee_world[rows] = state["ee_pos"][rows]
        self.push_entry_command_world[rows] = self.ee_command_world[rows]
        self.transition(rows, self.Stage.PUSH_PANEL_OPEN)
        self.stage_steps[rows] = 1

    def _limit_panel_push_attempts(self, state, rows):
        """No fourth action; allow an in-flight last push to finish or settle."""
        attempts = (
            self.stage_visit[rows, int(self.Stage.PRY_DOOR_OPEN)]
            + self.stage_visit[rows, int(self.Stage.PUSH_PANEL_OPEN)]
        )
        exhausted = (attempts >= 3) & ~self._doorway_open(state, rows)
        coasting = torch.zeros_like(exhausted)
        velocity = state.get('door_joint_velocity')
        if hasattr(self,'push_coast_waiting') and velocity is not None:
            speed = velocity[rows,self.hinge_idx]
            moving = speed > math.radians(1.)
            waiting = exhausted & self.mask(self.Stage.PUSH_PANEL_OPEN)[rows] & (
                self.push_coast_waiting[rows] | moving)
            held = rows[waiting]
            if len(held):
                # The last action can still finish by inertia. Keep its exact
                # previous EE command; never admit another panel action.
                self.push_coast_waiting[held] = True
                self.push_coast_ticks[held] += 1
                self.push_coast_stationary_steps[held] = consecutive_steps(
                    ~moving[waiting],self.push_coast_stationary_steps[held])
                bounded = ((self.push_coast_ticks[held] < self.push_coast_limit_steps)
                           & (self.push_coast_stationary_steps[held] < 8))
                coasting[waiting] = bounded
        self.fail(rows[exhausted & ~coasting], 23)
        return rows[~exhausted & ~coasting]

    def push_retract_requests(self, state: dict[str, torch.Tensor]) -> torch.Tensor:
        rows = torch.where(self.mask(self.Stage.PUSH_PANEL_OPEN))[0]
        if not len(rows):
            return torch.empty(0, dtype=torch.int64, device=self.device)
        retract = outside_comfort_workspace(
            state["ee_goal_cart_local"][rows], self.push_comfort_reach_radius[rows]
        )
        planned_stop = self.push_planned_stop_hinge[rows]
        retract |= (
            (planned_stop < self.through_goal_hinge[rows] - 1.0e-5)
            & (self.push_command_hinge_angle[rows] >= planned_stop - 1.0e-4)
            & (
                state["door_joint_position"][rows, self.hinge_idx]
                >= planned_stop - math.radians(2.0)
            )
        )
        if self.pull_door:
            retract |= self._doorway_open(state, rows)
        if hasattr(self,'push_coast_waiting'):
            retract |= self.push_coast_waiting[rows]
        return self._limit_panel_push_attempts(state, rows[retract])


    def command_push_panel_open(
        self,
        state: dict[str, torch.Tensor],
        finger_clearance: torch.Tensor,
        buffers: TensorCommandBuffers,
    ) -> None:
        rows = torch.where(self.mask(self.Stage.PUSH_PANEL_OPEN))[0]
        if not len(rows):
            return
        self._base_hold_command(state, rows, buffers)
        coast = getattr(self,'push_coast_waiting',torch.zeros_like(self.q_closed,dtype=torch.bool))[rows]
        held = rows[coast]
        if len(held):
            self.arm_pose_target(held,self.ee_command_world[held],self.ee_orientation_command[held],buffers)
            self.gripper_target(held,self.q_closed[held],buffers)
        rows = rows[~coast]
        if not len(rows):
            return
        hinge = state["door_joint_position"][rows, self.hinge_idx]
        hinge_velocity = state["door_joint_velocity"][rows, self.hinge_idx]
        target_hinge = panel_push_speed_target(
            hinge,
            hinge_velocity,
            target_speed=self.push_target_angular_speed[rows],
            kp=self.push_speed_kp[rows],
            max_lead=self.push_tip_max_angular_lead[rows],
        )
        self.push_command_hinge_angle[rows] = target_hinge
        target = self._panel_push_target(state, rows, target_hinge)
        self.ee_command_world[rows] = _slew_position(self.ee_command_world[rows], target, 0.003)
        # PUSH_PANEL_OPEN holds the accepted contact orientation in world space.
        self.ee_orientation_command[rows] = self.push_orientation[rows]
        self.arm_pose_target(
            rows,
            self.ee_command_world[rows],
            self.ee_orientation_command[rows],
            buffers,
        )
        self.gripper_target(rows, self.q_closed[rows], buffers)

    def command_stow_arm_after_push(
        self, state: dict[str, torch.Tensor], buffers: TensorCommandBuffers
    ) -> None:
        rows = torch.where(self.mask(self.Stage.STOW_ARM_AFTER_PUSH))[0]
        if not len(rows):
            return
        self._base_hold_command(state, rows, buffers)
        # Consume the same obstacle-checked path as the other retraction stages.
        index = torch.minimum(self.release_restore_path.index[rows], self.release_restore_path.length[rows]-1).long()
        self.gripper_target(rows, self.release_restore_aperture_path[rows, index], buffers)
        self.arm_trajectory(rows, self.release_restore_path, buffers)

    def advance_stow_arm_after_push(self, state: dict[str, torch.Tensor]) -> torch.Tensor:
        rows = torch.where(self.mask(self.Stage.STOW_ARM_AFTER_PUSH))[0]
        if not len(rows):
            return torch.empty(0, dtype=torch.int64, device=self.device)
        # The path endpoint is frozen in world coordinates at planning time.
        # Rebuilding it in the current trunk frame makes acceptance chase base
        # drift even when the arm accurately reaches the published endpoint.
        position_error = fixed_norm(state["ee_pos"][rows] - self.release_endpoint_world[rows])
        orientation_target = self.release_endpoint_quat[rows]
        path_complete = self.release_restore_path.complete(rows)
        retracted = (
            path_complete &
            (position_error <= 0.010)
            & (_quat_distance(state["ee_orn"][rows], orientation_target) < 0.05)
            & (fixed_norm(state["ee_vel"][rows, :3]) < 0.04)
        )
        retract_position_error = position_error
        retract_orientation_error = _quat_distance(state["ee_orn"][rows], orientation_target)
        retract_speed = fixed_norm(state["ee_vel"][rows, :3])
        self.record_acceptance(
            self.Stage.STOW_ARM_AFTER_PUSH,
            rows,
            {
                "path_complete": (path_complete, path_complete.float(), "==", 1.),
                "ee_position_error_m": (
                    retract_position_error <= 0.010,
                    retract_position_error,
                    "<=",
                    0.010,
                ),
                "ee_orientation_error_rad": (
                    retract_orientation_error < 0.05,
                    retract_orientation_error,
                    "<",
                    0.05,
                ),
                "ee_speed_m_s": (retract_speed < 0.04, retract_speed, "<", 0.04),
            },
            required_streak=10,
        )
        settled = consecutive_steps(retracted, self.push_recovery_settle_steps[rows])
        self.push_recovery_settle_steps[rows] = settled
        completed = rows[settled >= 10]
        if len(completed):
            arm_ids = self.env.arm_joint_ids.to(device=self.device, dtype=torch.int64)
            self.base_advance_arm_joint_target[completed] = state["dof_pos"][
                completed[:, None], arm_ids[None, :]
            ]
            self.panel_station_trajectory.clear(completed)
            self.push_reengage_reachable[completed] = False
            self.base_advance_target_longitudinal[completed] = -torch.inf
            self.base_advance_closest_fallback[completed] = False
            self.reset_base_arrival(completed, APPROACH_ARRIVAL)
            self.transition(completed, self.Stage.ADVANCE_TO_NEXT_PUSH_STATION)
        active = self.mask(self.Stage.STOW_ARM_AFTER_PUSH)
        self.stage_steps[active] += 1
        return completed

    def advance_push_panel_open(self, state: dict[str, torch.Tensor]) -> torch.Tensor:
        mask = (
            self.mask(self.Stage.PUSH_PANEL_OPEN)
            | self.mask(self.Stage.STOW_ARM_AFTER_PUSH)
            | self.mask(self.Stage.ADVANCE_TO_NEXT_PUSH_STATION)
        )
        rows = torch.where(mask)[0]
        if not len(rows):
            return torch.empty(0, dtype=torch.int64, device=self.device)
        hinge = state["door_joint_position"][rows, self.hinge_idx]
        speed = state["door_joint_velocity"][rows, self.hinge_idx]
        self.push_max_observed_angular_speed[rows] = torch.maximum(
            self.push_max_observed_angular_speed[rows], speed.clamp_min(0.0)
        )
        overspeed = speed > self.push_max_angular_speed[rows]
        self.push_overspeed_steps[rows] = consecutive_steps(
            overspeed, self.push_overspeed_steps[rows]
        )
        overspeed_failure = self.push_overspeed_steps[rows] >= 3
        hinge_limit_failure = (~overspeed_failure) & (
            hinge > self.hinge_upper_limit_rad[rows] + math.radians(4.0)
        )
        failure = overspeed_failure | hinge_limit_failure
        self.fail(rows[overspeed_failure], 20)
        self.fail(rows[hinge_limit_failure], 22)
        through = rows[(~failure) & self._doorway_open(state, rows)]
        push = (self.stage[rows] == int(self.Stage.PUSH_PANEL_OPEN)) & ~failure
        push_rows = rows[push]
        if len(push_rows):
            push_hinge = state["door_joint_position"][push_rows, self.hinge_idx]
            gap = self._doorway_gap(state, push_rows)
            opening_condition = {
                "doorway_clearance_or_85deg": (
                    door_open(gap, push_hinge),
                    torch.maximum(gap / THROUGH_PROJECTION_CLEARANCE_M, push_hinge / DOOR_OPEN_ANGLE_RAD),
                    ">=", 1.0,
                )
            }
            self.record_acceptance(
                self.Stage.PUSH_PANEL_OPEN,
                push_rows,
                opening_condition,
            )
            progressed = push_hinge >= (
                self.push_last_progress_hinge[push_rows] + math.radians(0.25)
            )
            self.push_last_progress_hinge[push_rows] = torch.where(
                progressed, push_hinge, self.push_last_progress_hinge[push_rows]
            )
            commanded = self.push_command_hinge_angle[push_rows] > (push_hinge + math.radians(0.5))
            self.push_no_progress_steps[push_rows] = torch.where(
                progressed | ~commanded,
                0,
                self.push_no_progress_steps[push_rows] + 1,
            )
            stalled = (self.push_no_progress_steps[push_rows] > 300) & ~self._doorway_open(state, push_rows)
            self.fail(push_rows[stalled], 21)
        return through

    def _tracked_push_contact(
        self, state: dict[str, torch.Tensor], rows: torch.Tensor
    ) -> torch.Tensor:
        hinge = state["door_joint_position"][rows, self.hinge_idx]
        return self._panel_push_target(state, rows, hinge)

    def _panel_push_target(self, state, rows, hinge):
        delta = self.hinge_axis_sign[rows] * (hinge - self.push_start_hinge_angle[rows])
        tip_offset = self.push_tip_offset_world[rows]
        from gr00t.rl.auto_open.panel_motion import panel_two_point_arc_position, panel_second_point_local
        second_offset = _quat_rotate(
            self.push_orientation[rows],
            panel_second_point_local(state, rows, self.panel_station_moving_body),
        )
        normal = _quat_rotate(
            _yaw_quat(self.hinge_axis_sign[rows] * self.push_start_hinge_angle[rows]),
            self.door_normal[rows],
        ) * self.panel_contact_normal_sign[rows, None]
        return panel_two_point_arc_position(
            self.push_contact_world[rows] + tip_offset, tip_offset, second_offset,
            self.hinge_world[rows], delta, normal,
        )

    def _base_advance_targets(
        self, state: dict[str, torch.Tensor], rows: torch.Tensor, *, contact=None, line_origin=None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        base = state["root_states"][rows]
        forward = self.door_forward[rows, :2]
        yaw = torch.atan2(forward[:, 1], forward[:, 0])
        if line_origin is None:
            line_origin = self.panel_station_xy[rows]
        current_longitudinal = fixed_dot(base[:, :2] - line_origin, forward)
        line_position = line_origin + current_longitudinal[:, None] * forward
        if contact is None:
            contact = self._tracked_push_contact(state, rows)
        origin = self.env.get_goal_reference_origin()[rows]
        reference = self.env.get_goal_reference_quat()[rows]
        offset = self.env.get_goal_center_offset_local()[rows]
        contact_local = _quat_rotate_inverse(reference, contact - origin) - offset
        forward_world = torch.cat(
            (forward, torch.zeros((len(rows), 1), device=self.device)), dim=-1
        )
        forward_local = _quat_rotate_inverse(reference, forward_world)[:, :2]
        lateral_world_xy = line_position - base[:, :2]
        lateral_world = torch.cat(
            (lateral_world_xy, torch.zeros((len(rows), 1), device=self.device)), dim=-1
        )
        contact_xy = contact_local[:, :2] - _quat_rotate_inverse(reference, lateral_world)[:, :2]
        radius = self.push_reengage_reach_radius[rows]
        a = fixed_sum(forward_local.square())
        b = fixed_dot(contact_xy, forward_local)
        c = fixed_sum(contact_xy.square()) - radius.square()
        discriminant = b.square() - a * c
        root = torch.sqrt(discriminant.clamp_min(0.0))
        interval_start = (b - root) / a.clamp_min(1e-10)
        interval_end = (b + root) / a.clamp_min(1e-10)
        solvable = (c > 0.0) & (a > 1e-10) & (discriminant >= 0.0) & (interval_end >= 0.0)
        closest_fallback = (c > 0.0) & ~solvable
        self.base_advance_closest_fallback[rows] = closest_fallback
        # Without a circle intersection, minimize distance on the forward ray.
        closest_advance = (b / a.clamp_min(1e-10)).clamp_min(0.0)
        required = torch.where(
            c <= 0.0,
            torch.zeros_like(c),
            torch.where(solvable, interval_start.clamp_min(0.0), closest_advance),
        )
        required += torch.where(
            (c <= 0.0) | solvable,
            self.push_reengage_target_lead[rows],
            torch.zeros_like(required),
        )
        frame_longitudinal = fixed_dot(self.hinge_world[rows, :2] - line_origin, forward)
        # Recheck the current endpoint so a moving tool can shorten the route.
        previous = self.base_advance_target_longitudinal[rows]
        required = torch.maximum(required, (previous - current_longitudinal).clamp_min(0))
        required = torch.minimum(required, (frame_longitudinal - current_longitudinal).clamp_min(0))

        closed_free_end = 2.0 * self.panel_center_world[rows] - self.hinge_world[rows]
        hinge = state["door_joint_position"][rows, self.hinge_idx]
        panel_free_end = _rotate_about_z(
            closed_free_end,
            self.hinge_world[rows],
            self.hinge_axis_sign[rows] * hinge,
        )
        panel_start = self.hinge_world[rows, :2]
        panel_end = panel_free_end[:, :2]
        shoulders = state["robot_body_state_w"][
            rows[:, None], self.front_shoulder_body_indices[None, :], :2
        ]
        normal = _quat_rotate(
            _yaw_quat(self.hinge_axis_sign[rows] * hinge), self.door_normal[rows]
        )
        bodies = state["robot_body_state_w"]
        fixed = bodies[rows, self.panel_station_fixed_body, :7]
        moving = bodies[rows, self.panel_station_moving_body, :7]
        jaw = torch.cat((
            fixed[:, None, :3] + _quat_rotate_points_torch(
                fixed[:, 3:7], self.panel_station_fixed_points
            ),
            moving[:, None, :3] + _quat_rotate_points_torch(
                moving[:, 3:7], self.panel_station_moving_points
            ),
        ), dim=1)
        tip_offset, _ = panel_fingertip_reference(
            state["ee_pos"][rows], jaw - state["ee_pos"][rows, None],
            _quat_rotate(state["ee_orn"][rows], self.depth_axis_local[rows]),
            normal, torch.zeros_like(hinge),
        )
        tip = state["ee_pos"][rows] + tip_offset
        count = torch.maximum(
            torch.full_like(self.stage_steps[rows], 2),
            torch.ceil(required / 0.005).to(torch.int32) + 1,
        )
        capacity = 256
        if torch.any(count > capacity):
            raise RuntimeError("base-advance shoulder search exceeds 256 candidates")
        candidate_id = torch.arange(capacity, device=self.device)
        valid = candidate_id[None, :] < count[:, None]
        fraction = candidate_id[None, :].to(torch.float32) / (count[:, None] - 1).clamp_min(1)
        advances = fraction * required[:, None]
        targets = line_position[:, None, :] + advances[..., None] * forward[:, None, :]
        displacement = targets - base[:, None, :2]
        # The fingertip is one physical point, with no collision radius.
        anchors = torch.cat((shoulders, tip[:, None, :2]), dim=1)
        points = anchors[:, None, :, :] + displacement[:, :, None, :]
        segment = panel_end - panel_start
        segment_norm_sq = fixed_sum(segment.square())
        projection = (
            fixed_dot(
                points - panel_start[:, None, None, :],
                segment[:, None, None, :],
            )
            / segment_norm_sq[:, None, None].clamp_min(1e-10)
        ).clamp(0.0, 1.0)
        closest = panel_start[:, None, None, :] + projection[..., None] * segment[:, None, None, :]
        distances = fixed_norm(points - closest)
        shoulder_clearance = (
            self.push_shoulder_collision_radius[rows]
            + self.panel_half_thickness[rows]
            + self.push_shoulder_safety_margin[rows]
        )
        tip_clearance = self.panel_half_thickness[rows] + PUSH_STATION_TIP_CLEARANCE_M
        safe = (
            (distances[:, :, :2] >= shoulder_clearance[:, None, None]).all(-1)
            & (distances[:, :, 2] >= tip_clearance[:, None])
            & valid
        )
        unsafe = (~safe) & valid
        first_unsafe = torch.argmax(unsafe.to(torch.int32), dim=-1)
        has_unsafe = torch.any(unsafe, dim=-1)
        self.base_advance_closest_fallback[rows] |= has_unsafe
        target_index = torch.where(
            has_unsafe, (first_unsafe - 1).clamp_min(0), count.to(torch.int64) - 1
        )
        target_advance = advances[torch.arange(len(rows), device=self.device), target_index]
        proposed = current_longitudinal + target_advance
        longitudinal = proposed
        longitudinal = torch.where(
            self.push_reengage_reachable[rows], current_longitudinal, longitudinal
        )
        # The doorway plane is a hard trunk-target limit until THROUGH owns motion.
        at_frame_limit = longitudinal >= frame_longitudinal
        longitudinal = torch.minimum(longitudinal, frame_longitudinal)
        self.base_advance_closest_fallback[rows] |= at_frame_limit
        self.base_advance_target_longitudinal[rows] = longitudinal
        return line_origin + longitudinal[:, None] * forward, yaw

    def _recontact_reachable(self, state, rows, contact):
        origin = self.env.get_goal_reference_origin()[rows]
        reference = self.env.get_goal_reference_quat()[rows]
        offset = self.env.get_goal_center_offset_local()[rows]
        contact_local = _quat_rotate_inverse(reference, contact - origin) - offset
        reach = fixed_norm(contact_local[:, :2])
        reachable = self.push_reengage_reachable[rows]
        reachable = torch.where(
            reachable,
            reach <= self.push_reengage_release_radius[rows],
            reach <= self.push_reengage_reach_radius[rows],
        )
        self.push_reengage_reachable[rows] = reachable
        return reach, reachable

    def command_advance_to_next_push_station(
        self, state: dict[str, torch.Tensor], buffers: TensorCommandBuffers
    ) -> None:
        rows = torch.where(self.mask(self.Stage.ADVANCE_TO_NEXT_PUSH_STATION))[0]
        if not len(rows):
            return
        self._command_push_station(
            state, rows, buffers, first=False, stage=self.Stage.ADVANCE_TO_NEXT_PUSH_STATION
        )

    def _command_push_station(self, state, rows, buffers, *, first, stage):
        line_origin = self.panel_station_command_xy[rows] if first else self.panel_station_xy[rows]
        target_xy, target_yaw = self._base_advance_targets(
            state, rows, line_origin=line_origin
        )
        if first:
            target_yaw = self.panel_station_command_yaw[rows]
        contact = self._tracked_push_contact(state, rows)
        reach, reachable = self._recontact_reachable(state, rows, contact)
        entering_mask = self.panel_station_trajectory.length[rows] == 0
        entering = rows[entering_mask]
        if len(entering):
            root = state["root_states"][entering]
            start = torch.cat((root[:, :2], _yaw_from_wxyz(root[:, 3:7])[:, None]), -1)
            forward = self.door_forward[entering, :2]
            origin = line_origin[entering_mask]
            longitudinal = fixed_dot(self.hinge_world[entering, :2] - origin, forward)
            finish = origin + longitudinal[:, None] * forward
            yaw = target_yaw[entering_mask]
            if first:
                route = panel_station_waypoints(start, origin, forward, finish, yaw)
                duration = torch.maximum(
                    fixed_norm(route[:, 0, :2] - start[:, :2])
                    / self.panel_station_trajectory.config.linear_speed_m_s,
                    wrapped_angle(yaw - start[:, 2]).abs()
                    / self.panel_station_trajectory.config.angular_speed_rad_s,
                )
                self.panel_station_prefix_steps[entering] = torch.ceil(duration / self.dt).to(torch.int32)
            else:
                route = torch.cat((finish, yaw[:, None]), -1)[:, None]
                self.panel_station_prefix_steps[entering] = 0
            self.panel_station_trajectory.install(entering, start, route, self.dt)
        reference, velocity, prefix_done, _ = self.panel_station_trajectory.sample_forward_target(
            rows, target_xy, self.door_forward[rows, :2], self.panel_station_prefix_steps[rows]
        )
        remaining = fixed_dot(
            target_xy - state["root_states"][rows, :2], self.door_forward[rows, :2]
        )
        at_endpoint = prefix_done & (remaining <= self.base_arrival_inner_distance[rows])
        # Arrival of the actual base ends translation even while yaw is settling.
        reference[:, :2] = torch.where(at_endpoint[:, None], target_xy, reference[:, :2])
        velocity = torch.where(at_endpoint[:, None], 0.0, velocity)
        _, distance, yaw_error = self.base_target(
            state,
            rows,
            reference[:, :2],
            reference[:, 2],
            buffers,
            acceptance_xy=target_xy,
            acceptance_yaw=target_yaw,
            reference_velocity_world=velocity,
            task_stop=reachable & prefix_done,
            enforce_task_stop=False,
            toward_target_only=True,
            arrival=True,
            arrival_enabled=prefix_done,
            zero_crossing=True,
        )
        self.pending_station_distance[rows] = distance
        self.pending_yaw_error[rows] = yaw_error
        self.base_hold_nominal_xy[rows] = target_xy
        self.base_hold_nominal_yaw[rows] = target_yaw
        arm_target = self.align_panel_arm_joint_target if first else self.base_advance_arm_joint_target
        self.arm_joint_target(rows, arm_target[rows], buffers)
        self.gripper_target(rows, self.q_closed[rows], buffers)
        closest_arrived = (
            self.base_advance_closest_fallback[rows] & self.base_arrival_confirmed[rows]
        )
        physical, physical_conditions = self._terminal_physical_conditions(state, rows)
        recontact_station_ready = prefix_done & (reachable | closest_arrived) & physical
        _, settled, stable = update_robot_stability(
            state["root_states"][rows],
            self.push_recovery_settle_steps[rows],
            required_frames=10,
            max_linear_speed_m_s=0.04,
            max_angular_speed_rad_s=TERMINAL_BASE_ANGULAR_SPEED_RAD_S,
            min_base_height_m=self.through_min_base_height[rows],
            min_upright_cos=THROUGH_ENTRY_UPRIGHT_COS,
            additional_condition=(
                recontact_station_ready
                & (state["door_joint_velocity"][rows, self.hinge_idx].abs()
                   < self.turn_release_max_hinge_speed[rows])
            ),
        )
        self.push_recovery_settle_steps[rows] = settled
        base = state["root_states"][rows]
        base_linear_speed = fixed_norm(base[:, 7:10])
        base_angular_speed = fixed_norm(base[:, 10:13])
        base_up = _quat_rotate(
            base[:, 3:7],
            torch.tensor([0.0, 0.0, 1.0], device=self.device).expand(len(rows), -1),
        )[:, 2]
        door_speed = state["door_joint_velocity"][rows, self.hinge_idx].abs()
        self.record_acceptance(
            stage,
            rows,
            {
                **physical_conditions,
                "recontact_station_ready": (
                    recontact_station_ready,
                    reach,
                    "<=entry_radius_or_bounded_station_arrived",
                    self.push_reengage_reach_radius[rows],
                ),
                "base_linear_speed_m_s": (base_linear_speed < 0.04, base_linear_speed, "<", 0.04),
                "base_angular_speed_rad_s": (
                    base_angular_speed < TERMINAL_BASE_ANGULAR_SPEED_RAD_S,
                    base_angular_speed,
                    "<",
                    TERMINAL_BASE_ANGULAR_SPEED_RAD_S,
                ),
                "base_height_m": (
                    base[:, 2] >= self.through_min_base_height[rows],
                    base[:, 2],
                    ">=",
                    self.through_min_base_height[rows],
                ),
                "base_upright_cos": (
                    base_up >= THROUGH_ENTRY_UPRIGHT_COS,
                    base_up,
                    ">=",
                    THROUGH_ENTRY_UPRIGHT_COS,
                ),
                "door_speed_rad_s": (
                    door_speed < self.turn_release_max_hinge_speed[rows],
                    door_speed,
                    "<",
                    self.turn_release_max_hinge_speed[rows],
                ),
                "robot_stable": (stable, stable.to(torch.float32), "==", 1.0),
            },
            required_streak=10,
        )

    def advance_advance_to_next_push_station(self, state: dict[str, torch.Tensor]) -> torch.Tensor:
        return self._advance_push_station(state, self.Stage.ADVANCE_TO_NEXT_PUSH_STATION)

    def _advance_push_station(self, state, stage):
        rows = torch.where(self.mask(stage))[0]
        if not len(rows):
            return torch.empty(0, dtype=torch.int64, device=self.device)
        completed = rows[self.push_recovery_settle_steps[rows] >= 10]
        if len(completed):
            hinge = state["door_joint_position"][completed, self.hinge_idx]
            delta = self.hinge_axis_sign[completed] * (
                hinge - self.push_start_hinge_angle[completed]
            )
            self.panel_contact_orientation_seed[completed] = _quat_multiply(
                _yaw_quat(delta), self.push_orientation[completed]
            )
            self.panel_contact_orientation_seed_valid[completed] = True
            from gr00t.rl.robot_control.ee_commands import ee_command_start
            self.ee_command_world[completed], self.ee_orientation_command[completed] = ee_command_start(state, completed, getattr(self, "env", None))
            self.panel_contact_plan_valid[completed] = False
            self.panel_contact_settle_steps[completed] = 0
            self.transition(completed, self.Stage.MOVE_TO_PANEL_STANDOFF)
            self.stage_steps[completed] = 1
        active = self.mask(stage)
        self.stage_steps[active] += 1
        return completed

    def begin_pass_through_doorway(self, rows: torch.Tensor, *, rolling: bool = False) -> None:
        self.through_trajectory.clear(rows)
        self.through_retracted_joint_target[rows] = self.env.arm_joint_safety_targets[rows]
        self.through_path_previous_index[rows] = 0
        self.through_best_station_error[rows] = torch.inf
        self.through_no_progress_steps[rows] = 0
        self.through_settle_steps[rows] = 0
        self.through_middle_ready_steps[rows] = 0
        self.reset_base_arrival(rows, THROUGH_ARRIVAL)
        self.through_arm_only[rows] = False
        self.through_reset_started[rows] = False
        self.through_motion_ready[rows] = rolling
        self.through_entry_stable_steps[rows] = 0
        self.transition(rows, self.Stage.PASS_THROUGH_DOORWAY)
        self.stage_steps[rows] = 1

    def begin_middle_after_crossing(self, rows: torch.Tensor) -> None:
        """Reuse the terminal preset and acceptance at a stationary crossed base.

        No coupled route is needed after dog crossing. Actual joint
        feedback must still pass the ordinary middle and stability gates.
        """
        self.begin_pass_through_doorway(rows)
        self.through_arm_only[rows] = True
        self.through_reset_started[rows] = True

    def _middle_reset_front_clear(self,state,rows):
        from types import SimpleNamespace
        from gr00t.rl.auto_open.traversal_reference import front_space_clear
        self.through_reset_scene.update(state)
        request=SimpleNamespace(env=self.env,model=self.env._shared_robot_collision_model,
            state=state,target=self.middle_arm_joint_target,fullscene=self.through_reset_scene)
        pose=torch.cat((state['root_states'][rows,:2],
                        _yaw_from_wxyz(state['root_states'][rows,3:7])[:,None]),-1)
        return front_space_clear(request,pose[:,None],rows)[:,0]

    def command_pass_through_doorway(
        self, state: dict[str, torch.Tensor], buffers: TensorCommandBuffers
    ) -> None:
        rows = torch.where(
            self.mask(self.Stage.PASS_THROUGH_DOORWAY) | self.mask(self.Stage.SUCCESS)
        )[0]
        if getattr(self, "terminal_stage", self.Stage.PASS_THROUGH_DOORWAY) != self.Stage.PASS_THROUGH_DOORWAY:
            # A prefix SUCCESS must hold, never start the doorway traversal.
            rows = rows[self.stage[rows] != int(self.Stage.SUCCESS)]
        if not len(rows):
            return
        through = self.stage[rows] == int(self.Stage.PASS_THROUGH_DOORWAY)
        arm_only = self.through_arm_only[rows]
        motion_ready = ~through | self.through_motion_ready[rows]
        # A stage-entry planning event installs the goal and collision-checked route.
        planned = self.through_trajectory.length[rows] > 0
        motion_ready &= planned
        clock = self.through_trajectory.index[rows].clone()
        switches=self.through_preset_start[rows]
        due=through & planned & ~self.through_reset_started[rows] & (clock>=switches) & (switches>=0)
        if due.any():
            ready=self._middle_reset_front_clear(state,rows[due])
            self.through_reset_started[rows[due][ready]]=True
        waiting=due & ~self.through_reset_started[rows]

        # Follow the entire admitted route. Crossing the door plane is only
        # a terminal safety check, never a reason to stop route execution.
        endpoint_reference = planned & (clock >= self.through_trajectory.length[rows] - 1)
        reference = torch.cat(
            (state["root_states"][rows, :2], _yaw_from_wxyz(state["root_states"][rows, 3:7])[:, None]), -1)
        velocity = torch.zeros_like(reference)
        reference[planned] = self.through_trajectory.poses[rows[planned], clock[planned]]
        moving = motion_ready & ~waiting & ~arm_only
        if moving.any():
            reference[moving], velocity[moving], _ = self.through_trajectory.sample(rows[moving])
        _, distance, yaw_error = self.base_target(
            state,
            rows,
            reference[:, :2],
            reference[:, 2],
            buffers,
            acceptance_xy=self.through_command_xy[rows],
            acceptance_yaw=self.through_command_yaw[rows],
            reference_velocity_world=velocity,
            task_stop=arm_only,
            arrival=True,
            arrival_enabled=endpoint_reference & ~waiting,
            motion_allowed=motion_ready & ~arm_only,
            final_allowed=through,
            toward_target_only=True,
            zero_crossing=True,
        )
        self.pending_station_distance[rows] = distance
        self.pending_yaw_error[rows] = yaw_error
        # Before the preset, publish only the certified continuous EE reference.
        # At/after its invocation publish the SAME preset, letting the existing
        # joint limiters execute their fixed move-to-preset process.
        ee=through & planned & ~self.through_reset_started[rows]
        if ee.any():
            rr=rows[ee];tt=torch.where(waiting[ee],(switches[ee]-1).clamp_min(0),clock[ee])
            position,orientation=self.through_ee.at(rr,tt)
            self.arm_pose_target(rr,position,orientation,buffers,frame=self.through_ee.reference_frame)
        preset=(planned & ~ee) | arm_only
        if preset.any():
            self.arm_joint_target(rows[preset],self.middle_arm_joint_target[rows[preset]],buffers)
        unplanned=through & ~planned & ~arm_only
        if unplanned.any():
            self.arm_joint_target(rows[unplanned],self.through_retracted_joint_target[rows[unplanned]],buffers)
        self.gripper_target(rows, self.q_closed[rows], buffers)



    def _dog_tail_clearance(self, state, rows):
        """Crossing for takeover routing excludes the independently moving arm."""
        if self.through_dog_collider_mask is None:
            from gr00t.rl.robot_control.robot_collision_model import arm_mask
            model = self.env._shared_robot_collision_model
            arm_bodies = model.body_indices[arm_mask(model, self.env)]
            self.through_dog_collider_mask = ~torch.isin(self.through_collision_body_indices, arm_bodies)
        return self._tail_clearance(state, rows, collider_mask=self.through_dog_collider_mask)

    def _tail_clearance(self, state: dict[str, torch.Tensor], rows: torch.Tensor,
                        *, collider_mask=None) -> torch.Tensor:
        from gr00t.rl.auto_open.traversal_planning import crossing_clearance
        body = state["robot_body_state_w"][rows[:, None], self.through_collision_body_indices[None]]
        local = self.through_collision_points[None].expand(len(rows), -1, -1, -1)
        quaternion = body[:, :, None, 3:7].expand(*local.shape[:-1], 4)
        corners = (_quat_rotate(quaternion.reshape(-1, 4), local.reshape(-1, 3)).reshape_as(local)
                   + body[:, :, None, :3])
        return crossing_clearance(corners, self.through_plane_origin[rows], self.door_forward[rows],
                                  active=None if collider_mask is None else collider_mask[None])

    def advance_pass_through_doorway(self, state: dict[str, torch.Tensor]) -> torch.Tensor:
        rows = torch.where(self.mask(self.Stage.PASS_THROUGH_DOORWAY))[0]
        if not len(rows):
            return torch.empty(0, dtype=torch.int64, device=self.device)
        base = state["root_states"][rows]
        hinge = state["door_joint_position"][rows, self.hinge_idx]
        up = _quat_rotate(
            base[:, 3:7],
            torch.tensor([0.0, 0.0, 1.0], device=self.device).expand(len(rows), -1),
        )[:, 2]
        entry_confirmed, entry_steps, _ = update_robot_stability(
            base,
            self.through_entry_stable_steps[rows],
            required_frames=THROUGH_ENTRY_STABILITY_FRAMES,
            max_linear_speed_m_s=TERMINAL_BASE_LINEAR_SPEED_M_S,
            max_angular_speed_rad_s=TERMINAL_BASE_ANGULAR_SPEED_RAD_S,
            min_base_height_m=self.through_min_base_height[rows],
            min_upright_cos=THROUGH_ENTRY_UPRIGHT_COS,
        )
        self.through_entry_stable_steps[rows] = entry_steps
        self.through_motion_ready[rows] |= entry_confirmed
        distance = self.pending_station_distance[rows]
        improved = distance < self.through_best_station_error[rows] - 0.01
        path_progress = self.through_trajectory.index[rows] > self.through_path_previous_index[rows]
        self.through_path_previous_index[rows] = self.through_trajectory.index[rows]
        self.through_best_station_error[rows] = torch.where(
            improved, distance, self.through_best_station_error[rows]
        )
        no_progress = torch.where(
            ~self.through_motion_ready[rows]
            | self.through_arm_only[rows]
            | improved
            | path_progress
            | (distance < BASE_STATION_TOLERANCE_M),
            0,
            self.through_no_progress_steps[rows] + 1,
        )
        self.through_no_progress_steps[rows] = no_progress
        arm_ids = self.env.arm_joint_ids.to(device=self.device, dtype=torch.int64)
        arm_position = state["dof_pos"][rows[:, None], arm_ids[None, :]]
        arm_velocity = self.control_joint_speed(state, rows, arm_ids)
        middle_error = (arm_position - self.middle_arm_joint_target[rows]).abs().amax(dim=-1)
        arm_speed = arm_velocity.abs().amax(dim=-1)
        gripper_id = int(self.env.gripper_joint_ids[0].item())
        gripper_speed = self.control_joint_speed(state, rows, gripper_id)
        # The recorder confirms reset completion before counting inactive hold frames.
        middle_reached = (
            (middle_error < MIDDLE_PRESET_POSITION_TOLERANCE_RAD)
            & (arm_speed < TERMINAL_ARM_JOINT_SPEED_RAD_S)
        )
        previous_ready_steps = self.through_middle_ready_steps[rows]
        middle_ready_steps = torch.where(
            previous_ready_steps >= MIDDLE_PRESET_STABLE_FRAMES,
            previous_ready_steps,
            consecutive_steps(middle_reached, previous_ready_steps),
        )
        self.through_middle_ready_steps[rows] = middle_ready_steps
        middle_ready = middle_ready_steps >= MIDDLE_PRESET_STABLE_FRAMES
        tail = self._tail_clearance(state, rows)
        endpoint_reached = self.through_arm_only[rows] | (
            (self.through_trajectory.length[rows] > 0)
            & (self.through_trajectory.index[rows] >= self.through_trajectory.length[rows] - 1)
            & self.base_arrival_confirmed[rows]
        )
        terminal_extra = (
            (tail >= 0.)
            & endpoint_reached
            & middle_ready
            & middle_reached
            & (gripper_speed < TERMINAL_GRIPPER_SPEED_RAD_S)
        )
        terminal_confirmed, settled, terminal_stable = update_robot_stability(
            base,
            self.through_settle_steps[rows],
            required_frames=TERMINAL_STABILITY_FRAMES + 1,
            max_linear_speed_m_s=TERMINAL_BASE_LINEAR_SPEED_M_S,
            max_angular_speed_rad_s=TERMINAL_BASE_ANGULAR_SPEED_RAD_S,
            min_base_height_m=self.through_min_base_height[rows],
            min_upright_cos=THROUGH_ENTRY_UPRIGHT_COS,
            additional_condition=terminal_extra,
        )
        self.through_settle_steps[rows] = settled
        base_linear_speed = fixed_norm(base[:, 7:10])
        base_angular_speed = fixed_norm(base[:, 10:13])
        self.record_acceptance(
            self.Stage.PASS_THROUGH_DOORWAY,
            rows,
            {
                "tail_clearance_reached": (
                    tail >= 0.,
                    tail,
                    ">=",
                    0.,
                ),
                "planned_endpoint_reached": (
                    endpoint_reached, endpoint_reached.to(torch.float32), "==", 1.0,
                ),
                "middle_joint_error_rad": (
                    middle_error < MIDDLE_PRESET_POSITION_TOLERANCE_RAD,
                    middle_error,
                    "<",
                    MIDDLE_PRESET_POSITION_TOLERANCE_RAD,
                ),
                "middle_reset_confirmed": (
                    middle_ready, middle_ready_steps, ">=", MIDDLE_PRESET_STABLE_FRAMES,
                ),
                "arm_speed_rad_s": (
                    arm_speed < TERMINAL_ARM_JOINT_SPEED_RAD_S,
                    arm_speed,
                    "<",
                    TERMINAL_ARM_JOINT_SPEED_RAD_S,
                ),
                "gripper_speed_rad_s": (
                    gripper_speed < TERMINAL_GRIPPER_SPEED_RAD_S,
                    gripper_speed,
                    "<",
                    TERMINAL_GRIPPER_SPEED_RAD_S,
                ),
                "base_linear_speed_m_s": (
                    base_linear_speed < TERMINAL_BASE_LINEAR_SPEED_M_S,
                    base_linear_speed,
                    "<",
                    TERMINAL_BASE_LINEAR_SPEED_M_S,
                ),
                "base_angular_speed_rad_s": (
                    base_angular_speed < TERMINAL_BASE_ANGULAR_SPEED_RAD_S,
                    base_angular_speed,
                    "<",
                    TERMINAL_BASE_ANGULAR_SPEED_RAD_S,
                ),
                "base_height_m": (
                    base[:, 2] >= self.through_min_base_height[rows],
                    base[:, 2],
                    ">=",
                    self.through_min_base_height[rows],
                ),
                "base_upright_cos": (
                    up >= THROUGH_ENTRY_UPRIGHT_COS,
                    up,
                    ">=",
                    THROUGH_ENTRY_UPRIGHT_COS,
                ),
                "terminal_stable": (terminal_stable, terminal_stable.to(torch.float32), "==", 1.0),
            },
            required_streak=TERMINAL_STABILITY_FRAMES + 1,
        )
        fallen = (up < 0.75) | (base[:, 2] < 0.30)
        swingback = (hinge < math.radians(65.0)) & (tail < 0.)
        stalled = (distance >= BASE_STATION_TOLERANCE_M) & (no_progress > 150)
        swingback_only = (~fallen) & swingback
        stalled_only = (~fallen) & (~swingback) & stalled
        failure = fallen | swingback_only | stalled_only
        self.fail(rows[fallen], 30)
        self.fail(rows[swingback_only], 31)
        self.fail(rows[stalled_only], 32)
        success = rows[(~failure) & terminal_confirmed]
        self.stage[success] = int(self.Stage.SUCCESS)
        self.stage_steps[rows[(~failure) & ~terminal_confirmed]] += 1
        return success

    def apply_timeouts(self) -> torch.Tensor:
        active = ~(self.mask(self.Stage.SUCCESS) | self.mask(self.Stage.FAILURE))
        selected = getattr(self, '_control_rows_mask', None)
        if selected is not None:
            active &= selected
        limits = self.stage_limits[self.stage].clone()
        retracting = (self.mask(self.Stage.STOW_ARM_AND_CLOSE_GRIPPER) |
                      self.mask(self.Stage.STOW_ARM_AFTER_PULL) | self.mask(self.Stage.STOW_ARM_AFTER_PUSH))
        retract_ticks = self.release_restore_path.length+100
        limits = torch.where(retracting,torch.maximum(limits,retract_ticks),limits)
        if hasattr(self, 'panel_ee_recovery_budget'):
            panel = self.mask(self.Stage.MOVE_TO_PANEL_STANDOFF)
            same_visit = self.panel_ee_recovery_visit == self.stage_visit[:,int(self.Stage.MOVE_TO_PANEL_STANDOFF)]
            # The original EE arrival budget remains intact after the certified
            # EE recovery and its ten-frame stability handoff.
            limits += torch.where(panel & same_visit,self.panel_ee_recovery_budget,0)
        if hasattr(self, 'through_trajectory'):
            passing = self.mask(self.Stage.PASS_THROUGH_DOORWAY)
            limits = torch.where(passing, torch.maximum(limits, self.through_trajectory.length+250), limits)
        timed_out = active & (limits > 0) & (self.stage_steps >= limits)
        timed_out_rows = torch.where(timed_out)[0]
        if len(timed_out_rows):
            timed_out_stages = self.stage[timed_out_rows].clone()
            for stage_id in torch.unique(timed_out_stages).tolist():
                stage_rows = timed_out_rows[timed_out_stages == int(stage_id)]
                self.fail(stage_rows, 100 + int(stage_id))
        return torch.where(timed_out)[0]

    def command(
        self,
        state: dict[str, torch.Tensor],
        buffers: TensorCommandBuffers,
        *,
        finger_clearance: torch.Tensor,
        manage_cartesian: bool = True,
    ) -> None:
        """Issue one command for every active env using stage masks only."""
        if manage_cartesian:
            self.prepare_cartesian_feedback(state)
        terminal = self.mask(self.Stage.SUCCESS) | self.mask(self.Stage.FAILURE)
        self.stop_base(terminal, buffers)
        self.command_approach_handle(state, buffers)
        self.command_joint_grasp(state, buffers)
        self.command_press_handle(state, buffers)
        self.command_open_door_with_handle(state, buffers)
        self.command_reset_handle(state, buffers)
        self.command_stow_arm_and_close_gripper(state, buffers)
        self.command_gap_or_wall_station(state, buffers)
        self.command_insert_into_door_gap(state, buffers)
        self.command_pry_door_open(state, buffers)
        self.command_move_to_panel_station(state, buffers)
        self.command_move_to_panel_standoff(state, buffers)
        self.command_push_panel_open(state, finger_clearance, buffers)
        self.command_stow_arm_after_push(state, buffers)
        self.command_advance_to_next_push_station(state, buffers)
        self.command_pass_through_doorway(state, buffers)
        if manage_cartesian:
            self.complete_cartesian_feedback(buffers)

    def advance(
        self,
        state: dict[str, torch.Tensor],
        *,
        finger_clearance: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        """Advance all envs once and return sparse planning event masks."""
        self.update_control_joint_velocity(state)
        events: dict[str, torch.Tensor] = {}
        # Reverse stage order prevents a forward transition from being
        # evaluated a second time in the same physics frame.
        events["success"] = self.advance_pass_through_doorway(state)
        push_to_through = self.advance_push_panel_open(state)
        if len(push_to_through) and not self.pull_door:
            self.begin_pass_through_doorway(push_to_through)
        events["contact_replan"] = self.advance_advance_to_next_push_station(state)
        self.advance_stow_arm_after_push(state)
        push_rows = torch.where(self.mask(self.Stage.PUSH_PANEL_OPEN))[0]
        self.stage_steps[push_rows] += 1
        contact_to_push = self.advance_move_to_panel_standoff(state, finger_clearance)
        if len(contact_to_push):
            self.begin_push_panel_open(state, contact_to_push, finger_clearance)
        events["contact_plan"] = self.advance_move_to_panel_station(state)
        pull_retract = self.advance_pry_door_open(state)
        pull_insert_ready = self.advance_insert_into_door_gap(state)
        events["pull_open_plan"] = pull_insert_ready[
            self.stage[pull_insert_ready] == int(self.Stage.PRY_DOOR_OPEN)
        ]
        pull_retract = torch.cat(
            (
                pull_retract,
                pull_insert_ready[
                    self.stage[pull_insert_ready] == int(self.Stage.STOW_ARM_AFTER_PULL)
                ],
            )
        )
        pull_next_insert = self.advance_follow_wall_to_panel(state)
        events["contact_plan"] = torch.cat(
            (
                events["contact_plan"],
                pull_next_insert[
                    self.stage[pull_next_insert] == int(self.Stage.MOVE_TO_PANEL_STANDOFF)
                ],
            )
        )
        pull_station_complete = self.advance_move_to_gap_station(state)
        events["pull_insert_plan"] = pull_station_complete[
            self.stage[pull_station_complete] == int(self.Stage.INSERT_INTO_DOOR_GAP)
        ]
        restored = self.advance_stow_arm_and_close_gripper(state)
        events["pull_station_plan"] = restored[
            self.stage[restored] == int(self.Stage.MOVE_TO_GAP_STATION)
        ]
        events["restore_plan"] = torch.cat((self.advance_reset_handle(state), pull_retract))
        push_pull_to_return = self.advance_open_door_with_handle(state)
        if len(push_pull_to_return):
            self.begin_reset_handle(state, push_pull_to_return)
        events["return_handle_plan"] = push_pull_to_return
        recovered = self.advance_handle_recovery(state)
        press_to_push_pull = self.advance_press_handle(state)
        if len(press_to_push_pull):
            self.begin_open_door_with_handle(state, press_to_push_pull)
        grasp_to_turn = self.advance_joint_grasp(state)
        if len(grasp_to_turn) and self.terminal_stage == self.Stage.GRASP_HANDLE:
            self.transition(grasp_to_turn, self.Stage.SUCCESS)
            grasp_to_turn = grasp_to_turn[:0]
        if len(grasp_to_turn):
            self.begin_handle_operation(state, grasp_to_turn, recover=False)
        routed = torch.cat((recovered, grasp_to_turn))
        events["press_handle_plan"] = routed[self.stage[routed] == int(self.Stage.PRESS_HANDLE)]
        events["push_pull_plan"] = torch.cat((press_to_push_pull,
            routed[self.stage[routed] == int(self.Stage.OPEN_DOOR_WITH_HANDLE)]))
        events["return_handle_plan"] = torch.cat((events["return_handle_plan"],
            recovered[self.stage[recovered] == int(self.Stage.RESET_HANDLE)]))
        events["grasp_plan"] = self.advance_approach_handle(state)
        events["through_plan"] = torch.where(
            self.mask(self.Stage.PASS_THROUGH_DOORWAY) & self.through_motion_ready
            & (self.through_trajectory.length == 0))[0]
        events["timeout"] = self.apply_timeouts()
        return events
