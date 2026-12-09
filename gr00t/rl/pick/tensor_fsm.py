"""Pick stage definitions on the shared tensor execution/acceptance lifecycle."""

import math

import torch

from gr00t.rl.robot_control.acceptance import (
    BILATERAL_CONTACT_FORCE_N,
    BILATERAL_CONTACT_MEMORY_FRAMES,
    StageAcceptanceMixin,
    TensorContactWindow,
    TensorStabilityWindow,
    consecutive_steps,
)
from gr00t.rl.robot_control.base_trajectory import BasePoseTrajectory
from gr00t.rl.pick.task_config import APPROACH_ARRIVAL
from gr00t.rl.robot_control.execution import StageExecutionMixin
from gr00t.rl.robot_control.motion_math import _quat_distance
from gr00t.rl.pick.motion_frame import PickMotionFrame, PickPathBank
from gr00t.rl.robot_control.planning_geometry import _quat_rotate
from gr00t.rl.robot_control.precision import PLANNING_DTYPE, command_tensor, planning_tensor
from gr00t.rl.robot_control.stages import TensorStageLifecycle
from gr00t.rl.pick.closing import BilateralClosingFeedback
from gr00t.rl.pick.command_compensation import LowTargetCommandCompensation
from gr00t.rl.pick.controller import PickStage, pose_window_speed
from gr00t.rl.pick.gaze import gaze_from_actual_camera
from gr00t.rl.pick.lift import (
    LIFT_TARGET_MIN_M,
)
from gr00t.rl.pick.retention import HOLD_FRAMES, retention_conditions
from gr00t.rl.pick.stages import stage_definitions
from gr00t.rl.pick.target_tracking import CartesianTargetTracking
from gr00t.rl.pick.straight_insertion import StraightInsertionFeedback
from gr00t.rl.pick.preclose_recovery import PrecloseRecoveryGuard

FAILURES = {
    1: "unexpected_nonfoot_scene_contact_over_20N_for_3_frames",
    2: "robot_base_height_below_0.18m",
    3: "object_lost_from_gripper",
    4: "stage_acceptance_timeout",
    6: "basket_object_or_robot_outside_safe_bounds",
    7: "approach_gaze_no_collision_free_aimed_trajectory",
    8: "episode_step_budget_exhausted",
    9: "stage_entry_planning_failed",
    13: "missing_grasp_support",
    15: "placement_has_no_permitted_grasp",
    17: "precomputed_arm_trajectory_unreachable",
    18: "no_reachable_collision_free_pregrasp_route_after_position_search",
    20: "arm_trajectory_exceeds_storage_capacity",
    21: "no_reachable_collision_free_preset_transfer",
    22: "no_reachable_collision_free_release_pose",
    23: "approach_no_predicted_collision_free_pose_and_route_after_50_samples",
    24: "no_reachable_collision_free_lift_route",
    25: "insertion_root_or_support_endpoint_not_found",
    26: "nonzero_base_command_during_axial_insert",
    27: "target_not_entered_AF_and_outside_insertion_corridor_after_retry",
    28: "empty_gripper_closed_after_retry",
}

# A completed empty close, rather than an obstructed or still-moving jaw.
EMPTY_CLOSE_TOLERANCE_RAD = .01


class TensorPickFSM(TensorStageLifecycle, StageExecutionMixin, StageAcceptanceMixin):
    initialization_failure_codes = (10,)
    Stage = PickStage

    def __init__(self, env, controllers):
        self.env, self.device, self.num_envs = env, env.device, env.num_envs
        if len(controllers) != env.num_envs:
            raise ValueError("Each batch row requires its own task configuration")
        self.controllers = controllers
        from gr00t.rl.pick.task_config import places_object

        operations = {places_object(c.episode) for c in controllers}
        if len(operations) != 1:
            raise ValueError("A pick GPU rank must use one pick_operation")
        self.place_enabled = operations.pop()
        self.start_held = controllers[0].episode.get("pick_operation") == "place_only"
        if len({c.episode.get("pick_operation", "pick_only") for c in controllers}) != 1:
            raise ValueError("A pick GPU rank must use one pick_operation")
        if self.start_held:
            self.held_joints = torch.tensor([c.episode["initial_arm_joints"] for c in controllers], device=self.device)
        self.Stage, self.stage_specs, self.interfaces = stage_definitions(
            basket=getattr(controllers[0], "basket", None) is not None,
            place=self.place_enabled,
            start_held=self.start_held,
        )
        self.rows = torch.arange(self.num_envs, device=self.device)
        self.stage = torch.tensor([int(c.current_stage) for c in controllers], device=self.device)
        self.stage_entry_from = self.stage.clone()
        self.stage_steps = torch.zeros(self.num_envs, device=self.device, dtype=torch.int32)
        stage_count = max(int(stage) for stage in self.Stage) + 1
        self.stage_visit = torch.zeros(
            self.num_envs, stage_count, device=self.device, dtype=torch.int32
        )
        self.stage_visit[self.rows, self.stage] = 1
        self.stage_limits = torch.zeros(stage_count, device=self.device, dtype=torch.int32)
        for stage, spec in self.stage_specs.items():
            self.stage_limits[int(stage)] = spec.budget_steps or 0
        self._acceptance = {}
        self.failure_code = torch.zeros_like(self.stage)
        self.failure_from_stage = torch.zeros_like(self.stage)
        self.settled = torch.zeros_like(self.stage_steps)
        self.collision_steps = torch.zeros_like(self.stage_steps)
        self.drop_steps = torch.zeros_like(self.stage_steps)
        self.grasp_retry_steps = torch.zeros_like(self.stage_steps)
        self.axial_open_angle = torch.full((self.num_envs,), math.pi / 3, device=self.device)
        self.awaiting_axial_open = torch.zeros(self.num_envs, device=self.device, dtype=torch.bool)
        self.axial_motion_started = torch.zeros_like(self.awaiting_axial_open)
        self.axial_open_previous = torch.zeros(self.num_envs, device=self.device)
        self.axial_open_still_time = torch.zeros_like(self.axial_open_previous)
        self.insertion_feedback = StraightInsertionFeedback(self.num_envs,self.device)
        self.preclose_recovery = PrecloseRecoveryGuard(self.num_envs,self.device)
        self.axial_phase = torch.zeros(self.num_envs, device=self.device, dtype=torch.long)
        self.axial_translation_axis = torch.zeros(self.num_envs, 3, device=self.device)
        self.axial_reference_ready = torch.zeros(self.num_envs,device=self.device,dtype=torch.bool)
        self.pregrasp_tilt_ready = torch.zeros_like(self.axial_reference_ready)
        # Geometric anchors are not controller targets: retain double precision
        # through rigid transforms and subtraction in the native frame.
        self.pregrasp_anchor_body = torch.zeros(self.num_envs,3,device=self.device,dtype=PLANNING_DTYPE)
        self.pregrasp_anchor_native = torch.zeros_like(self.pregrasp_anchor_body)
        self.axial_reference_object = torch.zeros(self.num_envs,13,device=self.device)
        self.axial_reference_root = torch.zeros(self.num_envs,13,device=self.device)
        self.axial_start = torch.zeros(self.num_envs,3,device=self.device)
        self.axial_goal = torch.zeros(self.num_envs, 3, device=self.device)
        self.axial_orientation = torch.zeros(self.num_envs, 4, device=self.device)
        self.closing_feedback = BilateralClosingFeedback(self.num_envs, self.device)
        self.closing_hulls = self.closing_hull_mask = None
        self.arm_stability = TensorStabilityWindow(
            self.num_envs, self.device, max_position_span_m=0.003, max_orientation_span_rad=0.015
        )
        self.object_stability = TensorStabilityWindow(
            self.num_envs, self.device, max_position_span_m=0.003, max_orientation_span_rad=0.03
        )
        self.contact_window = TensorContactWindow(
            self.num_envs,
            2,
            self.device,
            memory_frames=BILATERAL_CONTACT_MEMORY_FRAMES,
            min_force_n=BILATERAL_CONTACT_FORCE_N,
            inclusive=True,
        )
        self.motion_frame = PickMotionFrame(env, self.height_invariant_rows)
        self.arm_path = PickPathBank(self.num_envs, 4096, self.device, self.motion_frame)
        self.base_path = BasePoseTrajectory(self.num_envs, self.device)
        for name, value in vars(controllers[0]).items():
            if name.startswith("base_") or name in ("arm_induced_pitch", "through_min_base_height"):
                if torch.is_tensor(value) and value.ndim and value.shape[0] == 1:
                    setattr(self, name, torch.cat([getattr(c, name) for c in controllers]))
        self.hold_xy = torch.cat([c.hold_xy for c in controllers])
        self.hold_yaw = torch.cat([c.hold_yaw for c in controllers])
        self.target = torch.cat([c.target for c in controllers])
        self.approach_target = self.target.new_tensor(
            [c.episode.get("external_support", c.episode)["object_position"] for c in controllers]
        )
        self.gaze_offsets = torch.cat(
            [getattr(c, "gaze_offsets", self.hold_xy.new_zeros(1, 3)) for c in controllers]
        )
        self.approach_entry_pending = torch.ones(
            self.num_envs, device=self.device, dtype=torch.bool
        )
        self.approach_adjusting = torch.zeros_like(self.approach_entry_pending)
        self.approach_keep_arm = torch.zeros_like(self.approach_entry_pending)
        self.approach_gaze_valid = torch.tensor(
            [c.approach_gaze_valid for c in controllers], device=self.device
        )
        self.initial_object_z = torch.cat([c.initial_object_z for c in controllers])
        self.min_lift_m = self.hold_yaw.new_full((self.num_envs,), LIFT_TARGET_MIN_M)
        self.grasp_object_relative = self.hold_xy.new_zeros(self.num_envs, 3)
        self.workflow_retries = torch.zeros_like(self.stage_steps)
        self.support_z = self.hold_yaw.new_tensor(
            [c.episode.get("support_z", 0.0) for c in controllers]
        )
        self.last_ee_command_world = torch.cat([c.arm_path.positions[:, :1] for c in controllers])[
            :, 0
        ].clone()
        self.last_ee_command_orientation = torch.cat(
            [c.arm_path.orientations[:, :1] for c in controllers]
        )[:, 0].clone()
        self.last_ee_native_position = self.last_ee_command_world.clone()
        self.last_ee_native_orientation = self.last_ee_command_orientation.clone()
        self.last_ee_physical_native = self.last_ee_native_position.clone()
        self.hold_physical_native = self.last_ee_native_position.clone()
        self.hold_physical_ready = torch.zeros(self.num_envs, device=self.device, dtype=torch.bool)
        self.closing_reference_native = self.last_ee_native_position.clone()
        self.closing_inherited_offset = torch.zeros_like(self.last_ee_native_position)
        self.last_ee_native_following = torch.zeros(self.num_envs, device=self.device, dtype=torch.bool)
        # Joint targets invalidate Cartesian command history. Only that mode
        # boundary may initialize a new EE reference from a measurement.
        self.ee_command_valid = ~env.teleop_arm_joint_control_mask.clone()
        self.lift_physical_path = PickPathBank(self.num_envs, 4096, self.device, self.motion_frame)
        self.axial_physical_path = PickPathBank(self.num_envs, 4096, self.device, self.motion_frame)
        self.grasp_retries = torch.zeros_like(self.stage_steps)
        self.nonfoot_contact_ids = controllers[0].nonfoot_contact_ids
        self.contact_body_names = controllers[0].contact_body_names
        self.jaw_contact_ids = controllers[0].jaw_contact_ids
        self.basket = getattr(controllers[0], "basket", None)
        self.command_compensation = LowTargetCommandCompensation(self.num_envs, self.device)
        self.target_tracking = CartesianTargetTracking(self.num_envs, self.device)
        if self.command_compensation is not None:
            self.command_compensation.ground_z[:] = self.target.new_tensor(
                [c.episode.get("batch_scene_origin_m", [0, 0, 0])[2] for c in controllers]
            )
        self.transfer = None
        if self.place_enabled:
            from gr00t.rl.pick.transfer import TransferRuntime

            self.transfer = TransferRuntime(self, controllers)
        if self.basket is not None:
            from gr00t.rl.pick.tensor_rows import pad_device_rows

            self.object_support, self.object_support_mask = pad_device_rows(
                [c.object_support_points for c in controllers]
            )
        self.install_plans(self.rows, controllers, initial=True)
        self.fail(
            torch.where(self.mask(self.Stage.APPROACH_OBJECT) & ~self.approach_gaze_valid)[0], 7
        )

    def install_plans(self, rows, controllers, *, initial=False):
        """Batch configuration/path installation, never read an individual device scalar."""
        from gr00t.rl.pick.tensor_rows import pack_scalars

        old = self.stage[rows].clone()
        stages = self.stage.new_tensor([int(c.current_stage) for c in controllers])
        failed = stages == int(self.Stage.FAILURE)
        self.fail(rows[failed], 9)
        if len(rows[failed]):
            self.failure_is_planning[rows[failed]] = True
        if not initial:
            for stage in self.Stage:
                if stage != self.Stage.FAILURE:
                    self.transition(rows[(stages == int(stage)) & (stages != old)], stage)
        self.stage_steps[rows] = 0
        self.settled[rows] = 0
        self.grasp_retry_steps[rows] = 0
        self.arm_stability.clear(rows)
        self.hold_xy[rows] = torch.cat([c.hold_xy for c in controllers])
        self.hold_yaw[rows] = torch.cat([c.hold_yaw for c in controllers])
        self.grasp_retries[rows] = self.grasp_retries.new_tensor(
            [c.grasp_retries for c in controllers]
        )
        self.min_lift_m[rows] = pack_scalars([c.min_lift_m for c in controllers], self.min_lift_m)
        lengths = torch.cat([c.arm_path.length for c in controllers])
        hold = stages == int(self.Stage.GRASP_OBJECT)
        active = torch.where((lengths > 0) & (~hold | initial))[0]
        self.arm_path.install_tensor(
            rows[active],
            torch.cat([c.arm_path.positions for c in controllers])[active],
            torch.cat([c.arm_path.orientations for c in controllers])[active],
            lengths[active],
        )
        if initial:
            for name in ("poses", "velocities", "length", "index"):
                getattr(self.base_path, name)[rows] = torch.cat(
                    [getattr(c.base_path, name) for c in controllers]
                )
        # Controller-side rejected plans name their consumer explicitly. Do
        # not replace it with the phase that happened to install the plan.
        for stage in self.Stage:
            if stage == self.Stage.FAILURE:
                continue
            selected = [i for i,c in enumerate(controllers)
                        if int(c.current_stage) == int(self.Stage.FAILURE)
                        and getattr(c, 'failure_stage', None) == stage.name]
            if selected:
                owners = rows[selected]
                self.failure_from_stage[owners] = int(stage)
                self.failure_is_planning[owners] = True

    def height_invariant_rows(self, rows):
        stage = self.stage[rows]
        grasp = (stage == 2) | (stage == 3) | (stage == 4) | (stage == 14)
        grasp |= (stage == 7) & ~torch.full_like(stage, self.place_enabled, dtype=torch.bool)
        place = (stage == 18) | (stage == 19) | (stage == 20) | (stage == 22)
        to_basket = self.place_enabled and self.basket is None and not self.start_held
        return (grasp & (self.basket is not None)) | (place & to_basket)

    def pregrasp_tilt_offset(self, state, rows):
        """Basket-only translation of the planned anchor under body tilt."""
        if self.basket is None:
            return self.pregrasp_anchor_native[rows] * 0
        root = self.motion_frame.rigid_state(rows, planning_tensor(state['root_states'][rows]))
        anchor = root[:,:3] + _quat_rotate(root[:,3:7], self.pregrasp_anchor_body[rows])
        offset = anchor - self.pregrasp_anchor_native[rows]
        return torch.where(self.pregrasp_tilt_ready[rows,None], offset, 0.)

    def arm_trajectory(self, rows, path, buffers, *, advance=True, command_offset_native=None,
                       physical_native=None):
        # Feedback offsets use the same native frame as the stored path.
        position, orientation = path.native_current(rows, advance=advance)
        if physical_native is None:
            physical_native = torch.where(self.hold_physical_ready[rows, None],
                                           self.hold_physical_native[rows], position)
        physical_native = command_tensor(physical_native)
        if command_offset_native is not None:
            # The complete corrected native target crosses the command boundary
            # here; never truncate the geometric anchor to fit a control buffer.
            position = command_tensor(planning_tensor(position) + command_offset_native)
        relative = path.following[rows]
        world_rows = rows[~relative]
        if len(world_rows):
            self.arm_pose_target(world_rows, position[~relative], orientation[~relative], buffers)
            self.last_ee_physical_native[world_rows] = physical_native[~relative]
        local_rows = rows[relative]
        if not len(local_rows):
            return
        local_position, local_orientation = position[relative], orientation[relative]
        world_orientation = self.motion_frame.orientation(
            local_rows, local_orientation, to_world=True, following=relative[relative])
        self.arm_pose_target(
            local_rows, self.motion_frame.command_position(local_rows, local_position),
            world_orientation, buffers, frame="goal_reference_local")
        # World values are only for provenance and subsequent world geometry.
        self.last_ee_command_world[local_rows] = self.motion_frame.point(
            local_rows, local_position, to_world=True, following=relative[relative])
        self.last_ee_command_orientation[local_rows] = world_orientation
        self.last_ee_native_position[local_rows] = local_position
        self.last_ee_native_orientation[local_rows] = local_orientation
        self.last_ee_native_following[local_rows] = True
        self.ee_command_valid[local_rows] = True
        self.last_ee_physical_native[local_rows] = physical_native[relative]

    def last_command_in_world(self, rows):
        following = self.last_ee_native_following[rows]
        position = self.motion_frame.point(rows, self.last_ee_native_position[rows],
                                           to_world=True, following=following)
        orientation = self.motion_frame.orientation(rows, self.last_ee_native_orientation[rows],
                                                     to_world=True, following=following)
        return (torch.where(following[:, None], position, self.last_ee_command_world[rows]),
                torch.where(following[:, None], orientation, self.last_ee_command_orientation[rows]))

    def ee_path_start(self, state, rows):
        """Continue EE commands; a joint-to-EE handoff starts at measurement."""
        position, orientation = self.last_command_in_world(rows)
        valid = self.ee_command_valid[rows, None]
        return (torch.where(valid, position, state['ee_pos'][rows]),
                torch.where(valid, orientation, state['ee_orn'][rows]))

    def physical_path_start(self, state, rows):
        """Geometric reference stays separate from the corrected EE command."""
        physical = self.motion_frame.point(rows, self.last_ee_physical_native[rows],
            to_world=True, following=self.last_ee_native_following[rows])
        return torch.where(self.ee_command_valid[rows, None], physical, state['ee_pos'][rows])

    def axial_physical_reference(self, rows):
        reference, _ = self.arm_path.native_current(rows, advance=False)
        physical = self.axial_physical_path.positions[rows, self.arm_path.index[rows]]
        # Preinstalled uncompensated paths have identical command/geometry.
        return torch.where((self.axial_physical_path.length[rows] > 0)[:, None], physical, reference)

    def hold_ee_target(self, state, rows):
        """Retain the complete dispatched target, including its native frame."""
        position, orientation = self.ee_path_start(state, rows)
        physical = self.physical_path_start(state, rows)
        native_position = self.motion_frame.point(rows, position)
        native_orientation = self.motion_frame.orientation(rows, orientation)
        following = self.height_invariant_rows(rows)
        same_frame = self.ee_command_valid[rows] & (self.last_ee_native_following[rows] == following)
        native_position = torch.where(same_frame[:,None], self.last_ee_native_position[rows], native_position)
        native_orientation = torch.where(same_frame[:,None], self.last_ee_native_orientation[rows], native_orientation)
        self.arm_path.install_native_tensor(
            rows, native_position[:,None], native_orientation[:,None],
            torch.ones(len(rows),device=self.device,dtype=torch.long), following)
        self.hold_physical_native[rows] = command_tensor(self.motion_frame.point(rows, physical))
        self.hold_physical_ready[rows] = True

    def arm_joint_target(self, rows, target, buffers, **options):
        super().arm_joint_target(rows, target, buffers, **options)
        self.ee_command_valid[rows] = False

    def clear_command_calibration(self, rows):
        """A new path already contains its inherited complete command offset."""
        self.command_compensation.bias[rows] = 0
        self.command_compensation.applied[rows] = 0
        self.target_tracking.offset[rows] = 0

    def remember_world_command(self, rows, position, orientation):
        self.ee_command_valid[rows] = True
        self.last_ee_command_world[rows] = position
        self.last_ee_command_orientation[rows] = orientation
        self.last_ee_native_position[rows] = self.motion_frame.point(rows, position)
        self.last_ee_physical_native[rows] = self.last_ee_native_position[rows]
        self.last_ee_native_orientation[rows] = self.motion_frame.orientation(rows, orientation)
        self.last_ee_native_following[rows] = self.height_invariant_rows(rows)

    def arm_pose_target(self, rows, target_world, orientation_world, buffers, *, frame="world"):
        super().arm_pose_target(rows, target_world, orientation_world, buffers, frame=frame)
        if frame == "world":
            self.remember_world_command(rows, target_world, orientation_world)

    def begin_approach_arrival(self, state, rows):
        """Latch motion only outside the high thresholds, including stage entry."""
        rows = rows[self.approach_entry_pending[rows]]
        if not len(rows):
            return
        root = state["root_states"][rows]
        w, x, y, z = root[:, 3:7].unbind(-1)
        yaw = torch.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
        distance = (root[:, :2] - self.hold_xy[rows]).norm(dim=-1)
        delta = self.hold_yaw[rows] - yaw
        angle = torch.atan2(delta.sin(), delta.cos()).abs()
        adjusting = (distance >= APPROACH_ARRIVAL.outer_distance_m) | (
            angle >= APPROACH_ARRIVAL.outer_yaw_rad
        )
        self.reset_base_arrival(rows, APPROACH_ARRIVAL)
        self.approach_adjusting[rows] = adjusting
        self.approach_keep_arm[rows] = ~adjusting
        # This marks the hold latch, not physical stability: the normal
        # zero-command speed/pose window must still be observed before arrival.
        self.base_arrival_confirmed[rows] = ~adjusting
        self.approach_entry_pending[rows] = False

    def command(self, state, buffers):
        compensation = getattr(self, "command_compensation", None)
        terminal = (self.stage == 7) | (self.stage == 8)
        self.stop_base(torch.where(terminal)[0], buffers)
        approach = torch.where(self.stage == int(PickStage.APPROACH_OBJECT))[0]
        if len(approach):
            self.begin_approach_arrival(state, approach)
            root = state["root_states"][approach]
            w, x, y, z = root[:, 3:7].unbind(-1)
            yaw = torch.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
            distance = (root[:, :2] - self.hold_xy[approach]).norm(dim=-1)
            delta = self.hold_yaw[approach] - yaw
            angle = torch.atan2(delta.sin(), delta.cos()).abs()
            inside_low = (distance < APPROACH_ARRIVAL.inner_distance_m) & (
                angle < APPROACH_ARRIVAL.inner_yaw_rad
            )
            outside_high = (distance >= APPROACH_ARRIVAL.outer_distance_m) | (
                angle >= APPROACH_ARRIVAL.outer_yaw_rad
            )
            reached_low = self.approach_adjusting[approach] & inside_low
            arrived = approach[reached_low]
            self.base_path.index[arrived] = (self.base_path.length[arrived] - 1).clamp_min(0)
            adjusting = outside_high | (self.approach_adjusting[approach] & ~inside_low)
            self.approach_adjusting[approach] = adjusting
            moving = adjusting
            self.base_arrival_confirmed[approach[~adjusting]] = True
            pose, velocity, complete = self.base_path.sample(approach, advance=moving)
            hold = self.approach_keep_arm[approach]
            station = torch.cat((self.hold_xy[approach], self.hold_yaw[approach, None]), -1)
            pose = torch.where(hold[:, None], station, pose)
            velocity = torch.where(hold[:, None], 0.0, velocity)
            self.base_target(
                state,
                approach,
                pose[:, :2],
                pose[:, 2],
                buffers,
                acceptance_xy=self.hold_xy[approach],
                acceptance_yaw=self.hold_yaw[approach],
                reference_velocity_world=velocity,
                arrival=True,
                arrival_enabled=complete | ~adjusting,
                motion_allowed=moving,
                final_allowed=moving,
                stability_condition=~adjusting,
                toward_target_only=True,
            )
            stopped = approach[~moving]
            self.stop_base(stopped, buffers)
            if self.start_held:
                self.arm_joint_target(approach, self.held_joints[approach], buffers)
            else:
                p, q = self.arm_path.current(approach, advance=True)
                blend = (
                    (self.stage_steps[approach] - self.base_path.length[approach]) * self.env.dt / 0.5
                ).clamp(0, 1)
                p, q = gaze_from_actual_camera(
                    p,
                    q,
                    state["ee_pos"][approach],
                    state["ee_orn"][approach],
                    self.approach_target[approach],
                    self.gaze_offsets[approach],
                    blend,
                )
                # Staying within the high thresholds does not require a new gaze
                # posture; preserve the previous EE command through this hold.
                hold_position, hold_orientation = self.ee_path_start(state, approach)
                p = torch.where(hold[:, None], hold_position, p)
                q = torch.where(hold[:, None], hold_orientation, q)
                if compensation is not None:
                    disabled = torch.zeros(len(approach), device=self.device, dtype=torch.bool)
                    compensation.apply(
                        approach,
                        p,
                        state["ee_pos"][approach],
                        adapt=disabled,
                        retain=disabled,
                        reset=~disabled,
                        dt=float(self.env.dt),
                    )
                self.arm_pose_target(approach, p, q, buffers)
        clearing = torch.where(self.mask(self.Stage.CLEAR_FOR_RESET))[0]
        if len(clearing):
            pose, velocity, complete = self.base_path.sample(clearing)
            self.base_target(
                state,
                clearing,
                pose[:, :2],
                pose[:, 2],
                buffers,
                acceptance_xy=self.hold_xy[clearing],
                acceptance_yaw=self.hold_yaw[clearing],
                reference_velocity_world=velocity,
                arrival=True,
                arrival_enabled=complete,
            )
        normal = torch.where(
            ~terminal & (self.stage != 1) & ~self.mask(self.Stage.CLEAR_FOR_RESET)
        )[0]
        if len(normal):
            self.stop_base(normal, buffers)
        lifting = torch.where(self.mask(self.Stage.LIFT_OBJECT))[0]
        if len(lifting):
            roots = state['root_states'][lifting]
            w, x, y, z = roots[:, 3:7].unbind(-1)
            yaw = torch.atan2(2 * (w*z+x*y), 1-2*(y*y+z*z))
            yaw_error = self.hold_yaw[lifting]-yaw
            yaw_error = torch.atan2(yaw_error.sin(),yaw_error.cos())
            self._update_base_arrival(
                state, lifting, (roots[:,:2]-self.hold_xy[lifting]).norm(dim=-1), yaw_error)
        # Insertion must never publish a base motion command. Fail in this
        # command cycle, before advancing the arm or flushing command buffers.
        insertion_rows = torch.where(self.mask(self.Stage.AXIAL_INSERT))[0]
        base_motion = (buffers.base[insertion_rows] != 0).any(dim=-1)
        failed = insertion_rows[base_motion]
        if len(failed):
            self.fail(failed, 26)
            self.stop_base(failed, buffers)
        task_state = self.motion_frame.control_state(state, self.rows)
        for stage_enum in self.Stage:
            if stage_enum in (self.Stage.APPROACH_OBJECT, self.Stage.SUCCESS, self.Stage.FAILURE):
                continue
            stage = int(stage_enum)
            rows = torch.where(self.stage == stage)[0]
            if not len(rows):
                continue
            if stage_enum == self.Stage.CLEAR_FOR_RESET:
                from legged_gym.utils.ee_steady_inverse_gpu import _matrix_to_quaternion_wxyz

                from gr00t.rl.robot_control.kinematics import b2z1_gripper_pose_and_jacobian

                joints = self.transfer.reset_joints[rows]
                self.arm_joint_target(rows, joints, buffers)
                roots = state["root_states"][rows]
                pos, rot, _ = b2z1_gripper_pose_and_jacobian(
                    roots[:, :3], roots[:, [4, 5, 6, 3]], joints
                )
                self.last_ee_command_world[rows] = pos
                self.last_ee_command_orientation[rows] = _matrix_to_quaternion_wxyz(rot)
                continue
            if stage_enum in (
                self.Stage.PREPARE_BASKET,
                self.Stage.TRANSFER_PRESET,
                self.Stage.RETURN_MIDDLE,
            ):
                index = self.arm_path.index[rows]
                self.arm_joint_target(rows, self.transfer.joint_paths[rows, index], buffers)
                self.last_ee_command_world[rows], self.last_ee_command_orientation[rows] = (
                    self.arm_path.current(rows, advance=True)
                )
                continue
            if stage_enum == self.Stage.MOVE_TO_GRASP:
                tilt = self.pregrasp_tilt_offset(state, rows)
                reference, _ = self.arm_path.native_current(rows, advance=False)
                self.arm_trajectory(rows, self.arm_path, buffers, advance=True,
                    command_offset_native=tilt, physical_native=planning_tensor(reference) + tilt)
                continue
            command_offset = None
            intended, orientation = self.arm_path.native_current(rows, advance=False)
            physical = torch.where(self.hold_physical_ready[rows, None],
                                   self.hold_physical_native[rows], intended)
            if stage == int(PickStage.GRASP_OBJECT):
                reference = self.closing_reference_native[rows]
                aperture = -state["dof_pos"][rows, self.env.gripper_joint_ids[0]]
                lateral, _ = self.closing_feedback.update(
                    rows,
                    dict(task_state, insertion_axis_world=self.axial_translation_axis),
                    self.closing_hulls[rows],
                    self.closing_hull_mask[rows],
                    aperture,
                    float(self.env.dt),
                    reference_position=intended,
                )
                physical = reference + lateral
                command_offset = physical + self.closing_inherited_offset[rows] - intended
            open_loop = stage == int(self.Stage.LIFT_OBJECT)
            if compensation is not None and open_loop:
                if stage == int(self.Stage.LIFT_OBJECT):
                    index = self.arm_path.index[rows]
                    physical = self.lift_physical_path.positions[rows, index]
                compensation.intended[rows] = physical
                compensation.applied[rows] = intended[:, 2] - physical[:, 2]
            if compensation is not None and not open_loop and stage != int(PickStage.AXIAL_INSERT):
                calibrate = (
                    self.arm_path.complete(rows)
                    & (_quat_distance(task_state["ee_orn"][rows], orientation) < 0.10)
                    & (
                        (stage == int(PickStage.GRASP_OBJECT))
                        | (stage == int(PickStage.MOVE_TO_PLACE))
                    )
                )
                commanded = compensation.apply(
                    rows,
                    physical,
                    task_state["ee_pos"][rows],
                    adapt=calibrate
                    & ((self.basket is None) or stage == int(PickStage.MOVE_TO_PLACE))
                    & ((self.stage_steps[rows] > 0) | (stage != int(PickStage.GRASP_OBJECT))),
                    retain=torch.full_like(calibrate, stage in (2, 3, 4, 14, 18, 19, 20, 22)),
                    reset=(self.stage_steps[rows] == 0) & (stage in (2, 18, 22)),
                    dt=float(self.env.dt),
                )
                if stage == int(PickStage.GRASP_OBJECT):
                    commanded = commanded + self.closing_inherited_offset[rows]
                command_offset = commanded - intended
            if (self.basket is not None or stage in (3, 18, 19, 20, 22)) and stage != int(PickStage.AXIAL_INSERT):
                reference = intended if command_offset is None else intended + command_offset
                track = self.arm_path.complete(rows) & torch.full_like(
                    rows, stage in (2, 14, 18, 22), dtype=torch.bool
                )
                transverse_axis = None
                axes = None
                if self.basket is None or stage in (18, 19, 20, 22):
                    # Low Z already has its own downward-only feedback. Do not
                    # stack a second integrator onto that command correction.
                    axes = torch.ones_like(reference)
                    axes[:, 2] = (physical[:, 2] - compensation.ground_z[rows] >= 0.30).to(
                        reference.dtype
                    )
                command = self.target_tracking.apply(
                    rows,
                    reference,
                    task_state["ee_pos"][rows],
                    adapt=track,
                    reset=(self.stage_steps[rows] == 0) & (stage in (2, 14, 18, 22)),
                    retain=torch.full_like(
                        rows, stage in (2, 3, 14, 18, 19, 20, 22), dtype=torch.bool
                    ),
                    dt=float(self.env.dt),
                    axes=axes,
                    transverse_axis=transverse_axis,
                )
                command_offset = command - intended
            if stage == int(PickStage.AXIAL_INSERT):
                moving = rows[self.axial_phase[rows] == 2]
                reference = self.axial_physical_reference(moving)
                corrected = self.insertion_feedback.command(moving,reference,task_state['ee_pos'][moving],float(self.env.dt))
                command_offset = torch.zeros_like(intended)
                command_offset[self.axial_phase[rows] == 2] = corrected-reference
                physical[self.axial_phase[rows] == 2] = reference
            self.arm_trajectory(
                rows,
                self.arm_path,
                buffers,
                advance=stage in (2, 4, 18, 22),
                physical_native=physical,
                **({"command_offset_native": command_offset} if command_offset is not None else {}),
            )
            if stage == int(PickStage.AXIAL_INSERT):
                self.arm_path.native_current(rows[self.axial_phase[rows] == 2],advance=True)
        closed = self.mask(self.Stage.GRASP_OBJECT) | self.mask(self.Stage.LIFT_OBJECT)
        closed |= self.mask(self.Stage.SUCCESS)
        closed |= (
            self.mask(self.Stage.PREPARE_BASKET)
            | self.mask(self.Stage.TRANSFER_PRESET)
            | self.mask(self.Stage.MOVE_TO_PLACE)
            | self.mask(self.Stage.CLOSE_AFTER_PLACE)
            | self.mask(self.Stage.RETURN_MIDDLE)
            | self.mask(self.Stage.CLEAR_FOR_RESET)
        )
        closed |= self.mask(self.Stage.APPROACH_OBJECT) | self.mask(self.Stage.MOVE_TO_GRASP)
        active_rows = self.rows[self.active_mask()]
        self.gripper_target(
            active_rows,
            torch.where(closed[active_rows], 0.0, -self.axial_open_angle[active_rows]),
            buffers,
        )
        closing_rows = self.rows[self.mask(self.Stage.GRASP_OBJECT)]
        self.gripper_target(closing_rows, -self.closing_feedback.aperture[closing_rows], buffers)

    def transition(self, rows, stage):
        destination = self.Stage(int(stage))
        allowed = torch.zeros(len(rows), device=self.device, dtype=torch.bool)
        for source, spec in self.stage_specs.items():
            if destination in spec.successors:
                allowed |= self.mask(source)[rows]
        if not bool(allowed.all()):
            raise ValueError(f"Invalid pick stage transition to {destination.name}")
        self.stage_entry_from[rows] = self.stage[rows]
        super().transition(rows, destination)
        self.settled[rows] = 0
        self.grasp_retry_steps[rows] = 0
        self.arm_stability.clear(rows)
        if destination == self.Stage.APPROACH_OBJECT:
            self.approach_entry_pending[rows] = True
        if destination == self.Stage.AXIAL_INSERT:
            self.awaiting_axial_open[rows] = True
            self.axial_motion_started[rows] = False
            self.axial_phase[rows] = 0
        elif destination in (
            self.Stage.LIFT_OBJECT,
            self.Stage.RELEASE_OBJECT,
        ):
            self.object_stability.clear(rows)

    def unexpected_contact_forces(self, state):
        forces = state["contact_forces_w"].clone()
        for jaw, body in enumerate(self.jaw_contact_ids):
            if body is not None:
                forces[:, body] -= state["object_finger_forces"][:, jaw]
        if self.basket is not None or getattr(self, "transfer", None) is not None:
            body = self.contact_body_names.index("base_link")
            forces[:, body] -= state["basket_payload_normal_reaction_w"]
        return forces

    def advance(self, state):
        events = {}
        completed = {}
        expired_by_stage = {}
        active = (self.stage != 7) & (self.stage != 8)
        lifting_at_start = self.mask(self.Stage.LIFT_OBJECT).clone()
        self.stage_steps[active] += 1
        self.begin_acceptance_frame()
        task_state = self.motion_frame.control_state(state, self.rows)
        stable, _, _ = self.arm_stability.update(task_state, self.rows)
        end = (self.arm_path.length - 1).clamp_min(0).long()
        endpoint = self.arm_path.positions[self.rows, end]
        tilt = self.pregrasp_tilt_offset(state, self.rows)
        endpoint = command_tensor(planning_tensor(endpoint)
            + torch.where(self.mask(self.Stage.MOVE_TO_GRASP)[:,None], tilt, 0.))
        error = (task_state["ee_pos"] - endpoint).norm(dim=-1)
        angle = _quat_distance(task_state["ee_orn"], self.arm_path.orientations[self.rows, end])
        recent, _, contact_age = self.contact_window.update(
            state["object_finger_forces"]
        )
        measured_points = state['object_finger_contact_points']
        present = (state['object_finger_forces'].norm(dim=-1)>=BILATERAL_CONTACT_FORCE_N)&torch.isfinite(measured_points).all(-1)
        self.contact_window.last_points = torch.where(present[...,None],measured_points,self.contact_window.last_points)
        closing = _quat_rotate(state["ee_orn"], self.target.new_tensor([0, 0, 1]))
        signed = (
            (self.contact_window.last_points - state["object_state"][:, None, :3])
            * closing[:, None]
        ).sum(-1)
        opposed = torch.isfinite(signed).all(-1) & (signed[:, 0] * signed[:, 1] < 0)
        contact = recent.all(-1) & opposed
        gripper_position = state["dof_pos"][:, self.env.gripper_joint_ids]
        open_error = (
            (state["dof_pos"][:, self.env.gripper_joint_ids] + self.axial_open_angle[:, None])
            .abs()
            .amax(-1)
        )
        opening = self.mask(self.Stage.AXIAL_INSERT)&self.awaiting_axial_open
        aperture = -state['dof_pos'][:,self.env.gripper_joint_ids[0]]
        changing = (aperture-self.axial_open_previous).abs()>=.001
        self.axial_open_still_time = torch.where(opening&~changing,self.axial_open_still_time+float(self.env.dt),0.)
        self.axial_open_previous.copy_(aperture)
        opened = torch.where(opening&((open_error<.05)|(self.axial_open_still_time>=1.5)))[0]
        self.awaiting_axial_open[opened] = False
        if len(opened):
            events['axial_insert_motion_plan'] = opened
        moving = torch.where(self.mask(self.Stage.AXIAL_INSERT)&(self.axial_phase==2))[0]
        reference = self.axial_physical_reference(moving)
        _,reference_q = self.arm_path.native_current(moving,advance=False)
        self.insertion_feedback.observe(moving,task_state['ee_pos'][moving],reference,float(self.env.dt),task_state['ee_orn'][moving],reference_q)
        object_stable, _, _ = self.object_stability.update(
            {"ee_pos": task_state["object_state"][:, :3], "ee_orn": task_state["object_state"][:, 3:7]},
            self.rows,
        )
        speed = pose_window_speed(self.object_stability.positions, float(self.env.dt))
        force = (
            self.unexpected_contact_forces(state)[:, self.nonfoot_contact_ids].norm(dim=-1).amax(-1)
            if len(self.nonfoot_contact_ids)
            else self.hold_yaw.new_zeros(self.num_envs)
        )
        normal = active & ~self.mask(self.Stage.AXIAL_INSERT) & ~self.mask(self.Stage.GRASP_OBJECT)
        contact_protected = normal & ~self.mask(self.Stage.LIFT_OBJECT)
        self.collision_steps[~contact_protected] = 0
        self.collision_steps[contact_protected] = consecutive_steps(
            force[contact_protected] >= 20, self.collision_steps[contact_protected]
        )
        # Sliding or reseating between the jaws is not detachment. Require
        # actual target contact to disappear from BOTH jaws for ten ticks.
        # The 1 N grasp-qualification threshold must not turn weak contact
        # into a false drop; any nonzero measured target contact retains it.
        detached = ~(state["object_finger_forces"].abs().amax(-1) > 0).any(-1)
        detached = torch.where(self.mask(self.Stage.LIFT_OBJECT),
                               ~state['object_gripper_contact'], detached)
        carrying = self.mask(self.Stage.TRANSFER_PRESET) | self.mask(self.Stage.MOVE_TO_PLACE)
        if self.start_held:
            carrying |= self.mask(self.Stage.APPROACH_OBJECT)
        self.drop_steps = consecutive_steps(
            detached
            & (
                self.mask(self.Stage.LIFT_OBJECT) | carrying
            ),
            self.drop_steps,
        )
        # Stage transitions are committed after all current-stage evaluations.
        # A row is never evaluated twice in one physics frame, including cycles.
        for stage_enum, spec in self.stage_specs.items():
            stage = int(stage_enum)
            if stage_enum in (self.Stage.SUCCESS, self.Stage.FAILURE):
                continue
            rows = torch.where(self.stage == stage)[0]
            if not len(rows):
                continue
            conditions = {
                "base_height_m": (
                    state["root_states"][:, 2] >= 0.18,
                    state["root_states"][:, 2],
                    ">=",
                    0.18,
                ),
                "unexpected_scene_contact_n": (force < 20, force, "<", 20),
            }
            if stage_enum == self.Stage.LIFT_OBJECT:
                del conditions["unexpected_scene_contact_n"]
            from gr00t.rl.robot_control.path_acceptance import (
                PHYSICAL_JOINT_TOLERANCE_RAD, physical_arm_margin,
            )

            arm = state["dof_pos"][:, self.env.arm_joint_ids]
            margin = physical_arm_margin(self.env, state, self.rows)
            conditions["physical_arm_joint_margin_rad"] = (
                torch.isfinite(arm).all(-1) & (margin >= -PHYSICAL_JOINT_TOLERANCE_RAD),
                margin, ">=", -PHYSICAL_JOINT_TOLERANCE_RAD,
            )
            if stage == 1:
                distance = (state["root_states"][:, :2] - self.hold_xy).norm(dim=-1)
                conditions.update(
                    base_distance_m=(
                        distance < APPROACH_ARRIVAL.outer_distance_m,
                        distance,
                        "<",
                        APPROACH_ARRIVAL.outer_distance_m,
                    ),
                    base_stable=(
                        self.base_stability_confirmed,
                        self.base_stability_confirmed.float(),
                        "==",
                        1,
                    ),
                )
                if self.start_held:
                    retained = state["object_gripper_contact"] & ~state["object_support_contact"]
                    conditions["object_retained"] = (retained, retained.float(), "==", 1)
            elif stage in (2, 4, 14):
                complete = self.arm_path.complete(self.rows)
                conditions.update(
                    path_complete=(complete, complete.float(), "==", 1),
                    ee_position_error_m=(error < 0.012, error, "<", 0.012),
                    ee_orientation_error_rad=(angle < 0.06, angle, "<", 0.06),
                    arm_stable=(stable, stable.float(), "==", 1),
                )
            if stage in (16, 17, 21):
                joint_error = (
                    (state["dof_pos"][:, self.env.arm_joint_ids] - self.transfer.joint_goal)
                    .abs()
                    .amax(-1)
                )
                complete = self.arm_path.complete(self.rows)
                conditions.update(
                    path_complete=(complete, complete.float(), "==", 1),
                    preset_joint_error_rad=(joint_error < 0.05, joint_error, "<", 0.05),
                    arm_stable=(stable, stable.float(), "==", 1),
                )
            if stage in (18, 22):
                complete = self.arm_path.complete(self.rows)
                conditions.update(
                    path_complete=(complete, complete.float(), "==", 1),
                    ee_position_error_m=(error < 0.012, error, "<", 0.012),
                    ee_orientation_error_rad=(angle < 0.06, angle, "<", 0.06),
                    arm_stable=(stable, stable.float(), "==", 1),
                )
            if stage == 22:
                geometry = self.transfer.scene(
                    self.transfer.exit_coordinator, state, include_target=True
                )
                model = self.transfer.exit_coordinator.controllers[0].collision
                gap = model.gripper_closing_clearance(
                    geometry,
                    state["ee_pos"][:, None],
                    state["ee_orn"][:, None],
                    error.new_zeros(self.num_envs, 1),
                    maximum_distance_m=0.0061,
                )[:, 0]
                conditions["safe_closing_clearance_m"] = (gap >= 0.006, gap, ">=", 0.006)
                conditions["ee_position_error_m"] = (error < 0.004, error, "<", 0.004)
            if stage == 23:
                from gr00t.rl.pick.task_config import RESET_ARRIVAL

                distance = (state["root_states"][:, :2] - self.hold_xy).norm(dim=-1)
                complete = self.base_path.index >= self.base_path.length - 1
                conditions.update(
                    base_path_complete=(complete, complete.float(), "==", 1),
                    base_distance_m=(distance < RESET_ARRIVAL.outer_distance_m,
                                     distance, "<", RESET_ARRIVAL.outer_distance_m),
                    base_stable=(
                        self.base_stability_confirmed,
                        self.base_stability_confirmed.float(),
                        "==",
                        1,
                    ),
                )
            if stage in (19, 20, 21, 22, 23):
                supported = self.transfer.placement_supported(state)
                conditions.update(
                    placed_on_intended_support=(supported, supported.float(), "==", 1),
                    placed_object_stable=(object_stable, object_stable.float(), "==", 1),
                    placed_object_speed_m_s=(speed < 0.03, speed, "<", 0.03),
                )
            if stage == 19:
                # The support may carry the released object while a finger
                # still brushes it. Only sustained bilateral loading forbids
                # declaring release complete; do not demand a 6mm empty gap.
                bilateral_load = opposed & (
                    state["object_finger_forces"].norm(dim=-1) >= BILATERAL_CONTACT_FORCE_N
                ).all(-1)
                conditions["released_without_bilateral_load"] = (
                    ~bilateral_load, bilateral_load.float(), "==", 0,
                )
                conditions["gripper_open_error_rad"] = (open_error < 0.05, open_error, "<", 0.05)
            if stage == 20:
                closed_error = gripper_position.abs().amax(-1)
                conditions["empty_gripper_closed_error_rad"] = (
                    closed_error < 0.05,
                    closed_error,
                    "<",
                    0.05,
                )
            if stage == int(self.Stage.AXIAL_INSERT):
                # Arrival is signed progress along the planned insertion axis.
                # Lateral tracking error must not keep an already deep enough
                # gripper open, and overshooting the endpoint is also arrival.
                endpoint = self.arm_path.positions[self.rows, end]
                axis = self.axial_translation_axis
                axial_remaining = ((endpoint-task_state['ee_pos'])*axis).sum(-1)
                reached = (axis.norm(dim=-1)>.5)&(axial_remaining<=.004)
                finished = (self.axial_phase==2)&(reached|self.insertion_feedback.stalled)
                conditions = {'endpoint_or_persistent_no_motion':(finished,finished.float(),'==',1)}
            if stage == 3:
                conditions = {
                    'fixed_jaw_contact_age_frames':(recent[:,0],contact_age[:,0],'<=',5),
                    'moving_jaw_contact_age_frames':(recent[:,1],contact_age[:,1],'<=',5),
                }
            if stage == int(self.Stage.LIFT_OBJECT):
                conditions = retention_conditions(state)
                # Count retention only while the measured EE is stable. A loss
                # of stability resets the same streak as either contact guard.
                conditions["arm_stable"] = (stable, stable.float(), "==", 1)
            local = {
                name: (
                    value[0][rows],
                    value[1][rows],
                    value[2],
                    value[3][rows] if torch.is_tensor(value[3]) and value[3].ndim else value[3],
                )
                for name, value in conditions.items()
            }
            required = 1 if stage == int(self.Stage.AXIAL_INSERT) else HOLD_FRAMES if stage == int(self.Stage.LIFT_OBJECT) else 30 if stage == 19 else 10
            passed = self.record_acceptance(
                self.Stage(stage), rows, local, required_streak=required
            )
            self.settled[rows] = consecutive_steps(passed, self.settled[rows])
            ready = rows[self.settled[rows] >= required]
            completed[stage_enum] = ready
            limit = self.stage_limits[stage]
            if stage in (16, 17, 21):
                # Preserve the upstream duration: let long splines finish and
                # allow one second for measured-joint arrival, per environment.
                limit = torch.maximum(limit, self.arm_path.length[rows] + math.ceil(1. / self.env.dt))
            timed_out = self.stage_steps[rows] >= limit
            expired = rows[timed_out & (self.settled[rows] < required)]
            expired_by_stage[stage_enum] = expired
        self.fail(torch.where(self.active_mask() & contact_protected & (self.collision_steps >= 3))[0], 1)
        self.fail(
            torch.where(self.active_mask() & normal & (state["root_states"][:, 2] < 0.18))[0], 2
        )
        # A grasp band fully outside the jaw corridor ends insertion and starts closing.
        # This condition never invalidates an ongoing close or requests a retry.
        preclose = self.mask(self.Stage.AXIAL_INSERT) & (self.axial_phase == 2)
        self.preclose_recovery.steps[~preclose] = 0
        checked = torch.where(preclose & self.preclose_recovery.ready)[0]
        stop_insertion = checked[self.preclose_recovery.observe(
            checked, dict(
                {key:task_state[key][checked] for key in ('ee_pos','ee_orn','object_state')},
                gripper_aperture=-state['dof_pos'][checked, self.env.gripper_joint_ids[0]],
            ), float(self.env.dt))]
        self.preclose_recovery.ready[stop_insertion] = False
        if len(stop_insertion):
            completed[self.Stage.AXIAL_INSERT] = torch.unique(torch.cat((
                completed.get(self.Stage.AXIAL_INSERT, stop_insertion[:0]), stop_insertion)))
        if self.Stage.AXIAL_INSERT in expired_by_stage:
            expired = expired_by_stage[self.Stage.AXIAL_INSERT]
            expired_by_stage[self.Stage.AXIAL_INSERT] = expired[~torch.isin(expired, stop_insertion)]
        empty_closed = torch.where(
            self.mask(self.Stage.GRASP_OBJECT)
            & self.closing_feedback.initialized
            & (gripper_position.abs().amax(-1) <= EMPTY_CLOSE_TOLERANCE_RAD)
            & (self.closing_feedback.aperture <= EMPTY_CLOSE_TOLERANCE_RAD)
            & ~recent.any(-1)
        )[0]
        lift_rows = empty_closed
        self.transition(lift_rows, self.Stage.LIFT_OBJECT)
        events['lift_object_plan'] = lift_rows
        if 'axial_insert_motion_plan' in events:
            events['axial_insert_motion_plan'] = opened[self.mask(self.Stage.AXIAL_INSERT)[opened]]
        # Loss during lifting never interrupts its motion. Decide only at the
        # actual endpoint, with sustained contact absence (not jaw aperture).
        arrived = self.arm_path.complete(self.rows) & (error < .012) & (angle < .06) & stable
        empty_at_lift = torch.where(
            lifting_at_start & self.mask(self.Stage.LIFT_OBJECT) & arrived & (self.drop_steps >= 10)
        )[0]
        allowed_retry = self.workflow_retries[empty_at_lift] < 1
        retry_lift, exhausted_lift = empty_at_lift[allowed_retry], empty_at_lift[~allowed_retry]
        self.workflow_retries[retry_lift] += 1
        self.fail(exhausted_lift, 3)
        events['retry_pick_plan'] = retry_lift
        # Placement losses also use the common lift before another attempt.
        dropped_carry = torch.where(
            self.active_mask() & (self.drop_steps >= 10)
            & carrying
        )[0]
        if self.start_held:
            self.fail(dropped_carry, 3)
        else:
            self.transition(dropped_carry, self.Stage.LIFT_OBJECT)
            events['lift_object_plan'] = torch.cat((events['lift_object_plan'], dropped_carry))
        self.fail(
            torch.where(self.active_mask() & (self.stage == 1) & ~self.approach_gaze_valid)[0], 7
        )
        for stage, rows in expired_by_stage.items():
            rows = rows[self.mask(stage)[rows]]
            if stage == self.Stage.GRASP_OBJECT:
                self.transition(rows, self.Stage.LIFT_OBJECT)
                events['lift_object_plan'] = torch.cat((events['lift_object_plan'], rows))
                rows = rows[:0]
            elif stage == self.Stage.LIFT_OBJECT:
                # A retry chosen at arrival takes precedence over the stage budget.
                rows = rows[~torch.isin(rows, retry_lift)]
            self.fail(rows, 4)
        for source, rows in completed.items():
            completed[source] = rows[self.mask(source)[rows]]
        for source, rows in completed.items():
            if source == self.Stage.AXIAL_INSERT:
                # Hold the last dispatched pose, including insertion feedback.
                # Do not replace it with measurement or advance to a path sample
                # that has never been commanded. Resolve body-following targets
                # through the same native frame used during insertion.
                self.hold_ee_target(state, rows)
                self.closing_reference_native[rows] = self.hold_physical_native[rows]
                command, _ = self.arm_path.native_current(rows, advance=False)
                self.closing_inherited_offset[rows] = command - self.closing_reference_native[rows]
                # The full correction is now in the held reference. Dormant
                # pre-insertion calibrations must not be added a second time.
                self.clear_command_calibration(rows)
            if source == self.Stage.RELEASE_OBJECT and self.place_enabled:
                direct_close = self.transfer.external_top[rows] | self.transfer.to_basket
                stationary = rows[direct_close]
                self.transition(stationary, self.Stage.CLOSE_AFTER_PLACE)
                label = "close_after_place_plan"
                events[label] = torch.cat((events.get(label, stationary[:0]), stationary))
                rows = rows[~direct_close]
            destination = self.stage_specs[source].successors[0]
            self.transition(rows, destination)
            label = (
                "success"
                if destination == self.Stage.SUCCESS
                else destination.name.lower() + "_plan"
            )
            events[label] = torch.cat((events.get(label, rows[:0]), rows))
        events["timeout"] = torch.where(self.mask(self.Stage.FAILURE) & (self.failure_code == 4))[0]
        return events

    def active_mask(self):
        return ~self.mask(self.Stage.SUCCESS) & ~self.mask(self.Stage.FAILURE)
