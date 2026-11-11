"""Pick stage definitions on the shared tensor execution/acceptance lifecycle."""

import math

import torch

from gr00t.rl.auto_open.acceptance import (
    BILATERAL_CONTACT_FORCE_N,
    BILATERAL_CONTACT_MEMORY_FRAMES,
    GRASP_CONTACT_FORCE_LIMIT_N,
    GRASP_JOINT_SPEED_LIMIT_RAD_S,
    StageAcceptanceMixin,
    TensorContactWindow,
    TensorStabilityWindow,
    consecutive_steps,
)
from gr00t.rl.auto_open.base_trajectory import BasePoseTrajectory
from gr00t.rl.auto_open.control import APPROACH_ARRIVAL
from gr00t.rl.auto_open.execution import StageExecutionMixin
from gr00t.rl.auto_open.motion_math import _quat_distance
from gr00t.rl.auto_open.motion_targets import PaddedPathBank
from gr00t.rl.auto_open.planning_geometry import _quat_rotate
from gr00t.rl.auto_open.stages import TensorStageLifecycle
from gr00t.rl.pick.closing import BilateralClosingFeedback
from gr00t.rl.pick.command_compensation import LowTargetCommandCompensation
from gr00t.rl.pick.controller import PickStage, pose_window_speed
from gr00t.rl.pick.gaze import gaze_from_actual_camera
from gr00t.rl.pick.lift import (
    LIFT_ACCEPTANCE_MIN_M,
    LIFT_HEIGHT_ACCEPTANCE_MIN_M,
    LIFT_TARGET_MIN_M,
)
from gr00t.rl.pick.stages import stage_definitions
from gr00t.rl.pick.target_tracking import CartesianTargetTracking
from gr00t.rl.pick.straight_insertion import StraightInsertionFeedback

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
    15: "retry_placement_has_no_permitted_grasp",
    17: "precomputed_arm_trajectory_unreachable",
    18: "no_reachable_collision_free_pregrasp_route_after_position_search",
    19: "no_reachable_clear_drop_retreat",
    20: "arm_trajectory_exceeds_storage_capacity",
    21: "no_reachable_collision_free_preset_transfer",
    22: "no_reachable_collision_free_release_pose",
}


class TensorPickFSM(TensorStageLifecycle, StageExecutionMixin, StageAcceptanceMixin):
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
        self.Stage, self.stage_specs, self.interfaces = stage_definitions(
            basket=getattr(controllers[0], "basket", None) is not None,
            place=self.place_enabled,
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
        self.recovery_retreat_steps = torch.zeros_like(self.stage_steps)
        self.grasp_retry_steps = torch.zeros_like(self.stage_steps)
        self.axial_open_angle = torch.full((self.num_envs,), math.pi / 3, device=self.device)
        self.awaiting_axial_open = torch.zeros(self.num_envs, device=self.device, dtype=torch.bool)
        self.axial_motion_started = torch.zeros_like(self.awaiting_axial_open)
        self.axial_open_previous = torch.zeros(self.num_envs, device=self.device)
        self.axial_open_still_time = torch.zeros_like(self.axial_open_previous)
        self.insertion_feedback = StraightInsertionFeedback(self.num_envs,self.device)
        self.axial_phase = torch.zeros(self.num_envs, device=self.device, dtype=torch.long)
        self.axial_translation_axis = torch.zeros(self.num_envs, 3, device=self.device)
        self.axial_reference_ready = torch.zeros(self.num_envs,device=self.device,dtype=torch.bool)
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
        self.previous_gripper_position = None
        self.contact_window = TensorContactWindow(
            self.num_envs,
            2,
            self.device,
            memory_frames=BILATERAL_CONTACT_MEMORY_FRAMES,
            min_force_n=BILATERAL_CONTACT_FORCE_N,
            inclusive=True,
        )
        self.arm_path = PaddedPathBank(self.num_envs, 4096, self.device)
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
        self.lift_physical_path = PaddedPathBank(self.num_envs, 4096, self.device)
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

            self.basket_target_sizes = self.target.new_tensor(
                [c.episode["asset"]["size_m"] for c in controllers]
            )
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
        hold = (stages == int(self.Stage.GRASP_OBJECT)) | (
            stages == int(self.Stage.VERIFY_RETENTION)
        )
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
        self.failure_from_stage[rows[failed]] = old[failed]

    def arm_pose_target(self, rows, target_world, orientation_world, buffers, *, frame="world"):
        super().arm_pose_target(rows, target_world, orientation_world, buffers, frame=frame)
        if frame == "world":
            self.last_ee_command_world[rows] = target_world
            self.last_ee_command_orientation[rows] = orientation_world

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
            self.base_command_previous[stopped] = 0
            for name in ("pending_sign", "pending_steps", "lock_steps"):
                getattr(self, "base_reversal_" + name)[stopped] = 0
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
            p = torch.where(hold[:, None], self.last_ee_command_world[approach], p)
            q = torch.where(hold[:, None], self.last_ee_command_orientation[approach], q)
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
            if self.basket is not None:
                self.stop_base(normal, buffers)
            else:
                self.base_target(
                    state,
                    normal,
                    self.hold_xy[normal],
                    self.hold_yaw[normal],
                    buffers,
                    arrival=True,
                )
        for stage_enum in self.Stage:
            if stage_enum in (self.Stage.APPROACH_OBJECT, self.Stage.SUCCESS, self.Stage.FAILURE):
                continue
            stage = int(stage_enum)
            rows = torch.where(self.stage == stage)[0]
            if not len(rows):
                continue
            if stage_enum == self.Stage.CLEAR_FOR_RESET:
                from legged_gym.utils.ee_steady_inverse_gpu import _matrix_to_quaternion_wxyz

                from gr00t.rl.envs.door.b2z1_reset_geometry import b2z1_gripper_pose_and_jacobian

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
                # A validated, fixed reference: no measured-state correction or
                # inherited Cartesian bias is added during arm alignment.
                self.arm_trajectory(rows, self.arm_path, buffers, advance=True)
                continue
            command_offset = None
            intended, orientation = self.arm_path.current(rows, advance=False)
            physical = intended
            if stage == int(PickStage.GRASP_OBJECT):
                aperture = -state["dof_pos"][rows, self.env.gripper_joint_ids[0]]
                lateral, _ = self.closing_feedback.update(
                    rows,
                    state,
                    self.closing_hulls[rows],
                    self.closing_hull_mask[rows],
                    aperture,
                    float(self.env.dt),
                    reference_position=intended,
                )
                physical = intended + lateral
                command_offset = lateral
            open_loop = stage in (4, 6, 15)
            if compensation is not None and open_loop:
                if stage in (4, 6):
                    index = self.arm_path.index[rows]
                    physical = self.lift_physical_path.positions[rows, index]
                compensation.intended[rows] = physical
                compensation.applied[rows] = intended[:, 2] - physical[:, 2]
            if compensation is not None and not open_loop and stage != int(PickStage.AXIAL_INSERT):
                calibrate = (
                    self.arm_path.complete(rows)
                    & (_quat_distance(state["ee_orn"][rows], orientation) < 0.10)
                    & (
                        (stage == int(PickStage.GRASP_OBJECT))
                        | (stage == int(PickStage.MOVE_TO_PLACE))
                    )
                )
                commanded = compensation.apply(
                    rows,
                    physical,
                    state["ee_pos"][rows],
                    adapt=calibrate
                    & ((self.basket is None) or stage == int(PickStage.MOVE_TO_PLACE)),
                    retain=torch.full_like(calibrate, stage in (2, 3, 4, 6, 14, 18, 19, 20, 22)),
                    reset=(self.stage_steps[rows] == 0) & (stage in (2, 18, 22)),
                    dt=float(self.env.dt),
                )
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
                    state["ee_pos"][rows],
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
                reference,_ = self.arm_path.current(moving,advance=False)
                corrected = self.insertion_feedback.command(moving,reference,state['ee_pos'][moving],float(self.env.dt))
                command_offset = torch.zeros_like(intended)
                command_offset[self.axial_phase[rows] == 2] = corrected-reference
            self.arm_trajectory(
                rows,
                self.arm_path,
                buffers,
                advance=stage in (2, 4, 15, 18, 22),
                **({"command_offset_world": command_offset} if command_offset is not None else {}),
            )
            if stage == int(PickStage.AXIAL_INSERT):
                self.arm_path.current(rows[self.axial_phase[rows] == 2],advance=True)
        closed = self.mask(self.Stage.GRASP_OBJECT) | self.mask(self.Stage.LIFT_OBJECT)
        closed |= self.mask(self.Stage.VERIFY_RETENTION) | self.mask(self.Stage.SUCCESS)
        closed |= (
            self.mask(self.Stage.PREPARE_BASKET)
            | self.mask(self.Stage.TRANSFER_PRESET)
            | self.mask(self.Stage.MOVE_TO_PLACE)
            | self.mask(self.Stage.CLOSE_AFTER_PLACE)
            | self.mask(self.Stage.RETURN_MIDDLE)
            | self.mask(self.Stage.CLEAR_FOR_RESET)
        )
        # Only the initial approach keeps the jaws shut. Drop recovery has
        # already opened them; retain the requested aperture throughout retry
        # approach/pregrasp, including direct updates for a changed object pose.
        initial_approach = self.workflow_retries == 0
        closed |= initial_approach & (
            self.mask(self.Stage.APPROACH_OBJECT) | self.mask(self.Stage.MOVE_TO_GRASP)
        )
        active_rows = self.rows[~terminal]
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
            self.Stage.VERIFY_RETENTION,
            self.Stage.RECOVER_DROPPED_OBJECT,
            self.Stage.RELEASE_OBJECT,
        ):
            self.object_stability.clear(rows)
        if destination == self.Stage.RECOVER_DROPPED_OBJECT:
            self.drop_steps[rows] = 0
            self.recovery_retreat_steps[rows] = 0
            self.contact_window.last_seen[rows] = -1000000
            self.contact_window.last_force[rows] = 0
            self.contact_window.last_points[rows] = torch.nan

    def unexpected_contact_forces(self, state):
        forces = state["contact_forces_w"].clone()
        for jaw, body in enumerate(self.jaw_contact_ids):
            if body is not None:
                forces[:, body] -= state["object_finger_forces"][:, jaw]
        if self.basket is not None or getattr(self, "transfer", None) is not None:
            body = self.contact_body_names.index("base_link")
            forces[:, body] -= state["basket_payload_normal_reaction_w"]
        return forces

    def _basket_measures(self, state):
        pose = state["object_state"]
        signs = torch.cartesian_prod(*[self.target.new_tensor([-1, 1])] * 3)
        corners = (
            _quat_rotate(pose[:, None, 3:7], signs[None] * self.basket_target_sizes[:, None] / 2)
            + pose[:, None, :3]
        )
        root = state["root_states"]
        inverse = root[:, 3:7].clone()
        inverse[:, 1:] *= -1
        local = _quat_rotate(inverse[:, None], corners - root[:, None, :3])
        center = (local.amin(1) + local.amax(1)) / 2
        margin = torch.minimum(
            center[:, :2] - self.basket.floor_lower[:2],
            self.basket.floor_upper[:2] - center[:, :2],
        ).amin(-1)
        return margin

    def advance(self, state):
        events = {}
        completed = {}
        expired_by_stage = {}
        active = (self.stage != 7) & (self.stage != 8)
        self.stage_steps[active] += 1
        self.begin_acceptance_frame()
        stable, _, _ = self.arm_stability.update(state, self.rows)
        end = (self.arm_path.length - 1).clamp_min(0).long()
        error = (state["ee_pos"] - self.arm_path.positions[self.rows, end]).norm(dim=-1)
        angle = _quat_distance(state["ee_orn"], self.arm_path.orientations[self.rows, end])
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
        # Match door acceptance: control-frame displacement, not substep dof_vel.
        if self.previous_gripper_position is None:
            self.previous_gripper_position = gripper_position.clone()
        gripper_speed = (
            ((gripper_position - self.previous_gripper_position) / self.env.dt).abs().amax(-1)
        )
        self.previous_gripper_position.copy_(gripper_position)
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
        reference,reference_q = self.arm_path.current(moving,advance=False)
        self.insertion_feedback.observe(moving,state['ee_pos'][moving],reference,float(self.env.dt),state['ee_orn'][moving],reference_q)
        inverse = state["ee_orn"].clone()
        inverse[:, 1:] *= -1
        relative = _quat_rotate(inverse, state["object_state"][:, :3] - state["ee_pos"])
        drift = (relative - self.grasp_object_relative).norm(dim=-1)
        elevation = state["object_state"][:, 2] - self.initial_object_z
        object_stable, _, _ = self.object_stability.update(
            {"ee_pos": state["object_state"][:, :3], "ee_orn": state["object_state"][:, 3:7]},
            self.rows,
        )
        speed = pose_window_speed(self.object_stability.positions, float(self.env.dt))
        force = (
            self.unexpected_contact_forces(state)[:, self.nonfoot_contact_ids].norm(dim=-1).amax(-1)
            if len(self.nonfoot_contact_ids)
            else self.hold_yaw.new_zeros(self.num_envs)
        )
        normal = active & ~self.mask(self.Stage.AXIAL_INSERT) & ~self.mask(self.Stage.GRASP_OBJECT)
        self.collision_steps[normal] = consecutive_steps(
            force[normal] >= 20, self.collision_steps[normal]
        )
        self.drop_steps = consecutive_steps(
            (drift >= 0.015)
            & (
                self.mask(self.Stage.LIFT_OBJECT)
                | self.mask(self.Stage.VERIFY_RETENTION)
                | self.mask(self.Stage.TRANSFER_PRESET)
                | self.mask(self.Stage.MOVE_TO_PLACE)
            ),
            self.drop_steps,
        )
        basket = self._basket_measures(state) if self.basket is not None else None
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
            from gr00t.rl.auto_open.path_acceptance import (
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
            elif stage in (2, 4, 14, 15):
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
            if stage in (17, 18):
                conditions["carried_object_relative_error_m"] = (drift < 0.015, drift, "<", 0.015)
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
                reached = self.arm_path.complete(self.rows)&(error<.004)
                finished = (self.axial_phase==2)&(reached|self.insertion_feedback.stalled)
                conditions = {'endpoint_or_persistent_no_motion':(finished,finished.float(),'==',1)}
            if stage == 3:
                conditions = {
                    'fixed_jaw_contact_age_frames':(recent[:,0],contact_age[:,0],'<=',5),
                    'moving_jaw_contact_age_frames':(recent[:,1],contact_age[:,1],'<=',5),
                }
            if stage == 15:
                # Recovery is a safe release, not a precision grasp pose. Its
                # measured height, clearance and stability below decide when
                # replanning can begin; tracking bias at this arbitrary point
                # must not block an otherwise safe retry.
                conditions.pop("ee_position_error_m")
                ground = (
                    self.command_compensation.ground_z
                    if self.command_compensation is not None
                    else 0
                )
                height = state["ee_pos"][:, 2] - ground
                clearance = height.new_full(height.shape, -torch.inf)
                recovery_rows = self.rows[self.mask(self.Stage.RECOVER_DROPPED_OBJECT)]
                if len(recovery_rows) and hasattr(self, "recovery_clearance_query"):
                    clearance[recovery_rows] = self.recovery_clearance_query(
                        self, state, recovery_rows
                    )
                    # The fallen object may settle back toward a previously clear
                    # held wrist. Retreat from the new pose rather than waiting out
                    # the entire recovery budget against a now stale hold target.
                    blocked = (
                        self.arm_path.complete(recovery_rows)
                        & object_stable[recovery_rows]
                        & (open_error[recovery_rows] < 0.05)
                        & (clearance[recovery_rows] < 0.006)
                    )
                    self.recovery_retreat_steps[recovery_rows] = consecutive_steps(
                        blocked, self.recovery_retreat_steps[recovery_rows]
                    )
                    retreat = recovery_rows[self.recovery_retreat_steps[recovery_rows] >= 10]
                    if len(retreat):
                        events["recover_dropped_object_plan"] = retreat
                        self.recovery_retreat_steps[retreat] = 0
                conditions.update(
                    recovery_ee_height_m=(height >= 0.30, height, ">=", 0.30),
                    recovery_gripper_clearance_m=(clearance >= 0.006, clearance, ">=", 0.006),
                    recovery_gripper_open_error_rad=(open_error < 0.05, open_error, "<", 0.05),
                    fallen_object_stable=(object_stable, object_stable.float(), "==", 1),
                    fallen_object_speed_m_s=(speed < 0.02, speed, "<", 0.02),
                )
            if stage in (4, 6):
                accepted_lift = self.min_lift_m - (LIFT_TARGET_MIN_M - LIFT_ACCEPTANCE_MIN_M)
                conditions.update(
                    object_lift_m=(elevation >= accepted_lift, elevation, ">=", accepted_lift),
                    object_height_above_ground_m=(
                        state["object_state"][:, 2]
                        - (
                            self.command_compensation.ground_z
                            if self.command_compensation is not None
                            else 0
                        )
                        >= LIFT_HEIGHT_ACCEPTANCE_MIN_M,
                        state["object_state"][:, 2]
                        - (
                            self.command_compensation.ground_z
                            if self.command_compensation is not None
                            else 0
                        ),
                        ">=",
                        LIFT_HEIGHT_ACCEPTANCE_MIN_M,
                    ),
                    carried_object_relative_error_m=(drift < 0.015, drift, "<", 0.015),
                )
            if stage == 6:
                conditions.update(
                    object_speed_m_s=(speed < 0.05, speed, "<", 0.05),
                    bilateral_contact=(contact, contact.float(), "==", 1),
                    object_pose_stable=(object_stable, object_stable.float(), "==", 1),
                    ee_height_world_m=(
                        state["ee_pos"][:, 2]
                        - (
                            self.command_compensation.ground_z
                            if self.command_compensation is not None
                            else 0
                        )
                        >= LIFT_HEIGHT_ACCEPTANCE_MIN_M,
                        state["ee_pos"][:, 2]
                        - (
                            self.command_compensation.ground_z
                            if self.command_compensation is not None
                            else 0
                        ),
                        ">=",
                        LIFT_HEIGHT_ACCEPTANCE_MIN_M,
                    ),
                )
            local = {
                name: (
                    value[0][rows],
                    value[1][rows],
                    value[2],
                    value[3][rows] if torch.is_tensor(value[3]) and value[3].ndim else value[3],
                )
                for name, value in conditions.items()
            }
            required = 1 if stage == int(self.Stage.AXIAL_INSERT) else 50 if stage == 6 else 30 if stage in (15, 19) else 10
            passed = self.record_acceptance(
                self.Stage(stage), rows, local, required_streak=required
            )
            self.settled[rows] = consecutive_steps(passed, self.settled[rows])
            ready = rows[self.settled[rows] >= required]
            completed[stage_enum] = ready
            limit = (
                torch.maximum(self.arm_path.length[rows] + 150, self.stage_limits[stage])
                if stage in (2, 4, 14, 15, 16, 17, 18, 21, 22)
                else self.stage_limits[stage]
            )
            expired = rows[(self.stage_steps[rows] > limit) & (self.settled[rows] < required)]
            expired_by_stage[stage_enum] = expired
        retry = torch.zeros_like(active)
        self.fail(torch.where(self.active_mask() & normal & (self.collision_steps >= 3))[0], 1)
        self.fail(
            torch.where(self.active_mask() & normal & (state["root_states"][:, 2] < 0.18))[0], 2
        )
        dropped = torch.where(self.active_mask() & (self.drop_steps >= 10))[0]
        retry_drop = dropped[
            (self.workflow_retries[dropped] < 1)
            & (
                (self.stage[dropped] == int(self.Stage.LIFT_OBJECT))
                | (self.stage[dropped] == int(self.Stage.VERIFY_RETENTION))
                | (self.stage[dropped] == int(self.Stage.TRANSFER_PRESET))
                | (self.stage[dropped] == int(self.Stage.MOVE_TO_PLACE))
            )
        ]
        self.workflow_retries[retry_drop] += 1
        self.transition(retry_drop, self.Stage.RECOVER_DROPPED_OBJECT)
        events["recover_dropped_object_plan"] = torch.cat(
            (events.get("recover_dropped_object_plan", retry_drop[:0]), retry_drop)
        )
        dropped = dropped[~self.mask(self.Stage.RECOVER_DROPPED_OBJECT)[dropped]]
        self.fail(dropped, 3)
        self.fail(
            torch.where(self.active_mask() & (self.stage == 1) & ~self.approach_gaze_valid)[0], 7
        )
        if basket is not None:
            unsafe = (basket < 0) | (state["root_states"][:, 2] < 0.18)
            self.fail(
                torch.where(
                    self.active_mask()
                    & (
                        self.mask(self.Stage.RECOVER_DROPPED_OBJECT)
                    )
                    & unsafe
                )[0],
                6,
            )
        for stage, rows in expired_by_stage.items():
            if stage == self.Stage.AXIAL_INSERT:
                continue
            rows = rows[self.mask(stage)[rows] & ~retry[rows]]
            self.fail(rows, 4)
        for source, rows in completed.items():
            completed[source] = rows[self.mask(source)[rows]]
        retry_rows = torch.where(retry & self.mask(self.Stage.MOVE_TO_GRASP))[0]
        for source, rows in completed.items():
            if source == self.Stage.AXIAL_INSERT:
                # A blocked line stops at the actual pose, not the unreachable goal.
                self.arm_path.install_tensor(rows,state['ee_pos'][rows,None],state['ee_orn'][rows,None],torch.ones(len(rows),device=self.device,dtype=torch.long))
                self.last_ee_command_world[rows] = state['ee_pos'][rows]
                self.last_ee_command_orientation[rows] = state['ee_orn'][rows]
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
        self.transition(retry_rows, self.Stage.MOVE_TO_GRASP)
        label = "move_to_grasp_plan"
        events[label] = torch.cat((events.get(label, retry_rows[:0]), retry_rows))
        events["timeout"] = torch.where(self.mask(self.Stage.FAILURE) & (self.failure_code == 4))[0]
        return events

    def active_mask(self):
        return ~self.mask(self.Stage.SUCCESS) & ~self.mask(self.Stage.FAILURE)
