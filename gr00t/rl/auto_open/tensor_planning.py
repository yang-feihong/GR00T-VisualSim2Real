"""GPU batch planning at FSM stage boundaries; host access is output-only."""

from __future__ import annotations

import math

import torch

from gr00t.rl.auto_open.control import APPROACH_ARRIVAL
from gr00t.rl.auto_open.first_pull_entry import insertion_endpoint_radius, plan_first_pull_entry
from gr00t.rl.auto_open.first_pull_station import (
    first_insertion_residuals,
    station_candidates,
    station_clearances,
)
from gr00t.rl.robot_control.motion_math import _yaw_from_wxyz
from gr00t.rl.robot_control.precision import planning_tensor, command_tensor
from gr00t.rl.auto_open.panel_motion import PullPanelConfig
from gr00t.rl.robot_control.pose_planning import PosePlanningMixin, best_feasible, first_feasible
from gr00t.rl.auto_open.pull_entry_gpu import PullEntryGPU, quat_rotate
from gr00t.rl.robot_control.stages import StagePlanningEvents
from gr00t.rl.auto_open.tensor_stage_planning import GPUStagePlanningMixin


class TensorPlanningCoordinator(StagePlanningEvents, GPUStagePlanningMixin, PosePlanningMixin):
    """Generate, solve, and select whole path banks without per-env dispatch."""

    planning_events = {
        "pregrasp_plan": "plan_pregrasp",
        "grasp_plan": "plan_grasp",
        "press_handle_plan": "plan_pose_path",
        "push_pull_plan": "plan_pose_path",
        "return_handle_plan": "plan_pose_path",
        "pull_station_plan": "plan_initial_pull_station",
        "pull_insert_plan": "plan_pull_insert",
        "pull_open_plan": "plan_pull_open",
        "through_plan": "plan_doorway_traversal",
        "release_open_plan": "plan_release_open",
        "retreat_plan": "plan_retreat",
        "restore_plan": "plan_restore",
        # These requests are consumed before command publication on the next tick.
        "contact_plan": None,
        "contact_replan": None,
    }

    def __init__(self, controllers, stage_enum):
        self.controllers = controllers
        self.Stage = stage_enum
        self.num_envs = len(controllers)
        env = controllers[0].env
        self.pregrasp_environment = env
        self.arm_joint_ids = env.arm_joint_ids.to(dtype=torch.int64)
        self.joint_limits = env.dof_pos_limits[self.arm_joint_ids]
        self.stats = {"batches": 0, "requests": 0, "errors": 0, "labels": {}}
        self.path_diagnostics = []
        self.initialize_gpu_stage_constants()
        from gr00t.rl.auto_open.joint_grasp import GripperContactModel
        from gr00t.rl.auto_open.joint_grasp_scene import GraspScene
        from gr00t.rl.auto_open.joint_grasp_lever import LeverSurfaces
        initial_state = controllers[0].runner.get_control_state()
        self.joint_grasp_scene = GraspScene(env, controllers, initial_state)
        self.retract_scene = GraspScene(env, controllers, initial_state, include_handle=True)
        self.joint_grasp_lever = LeverSurfaces.from_env(env, controllers, initial_state, self.gpu_stage_constants["geometry"])
        self.joint_grasp_model = GripperContactModel.from_state(
            initial_state, controllers[0].center_geometry, self.gpu_stage_constants["geometry"])
        self.pull_geometry = PullEntryGPU.from_controllers(
            controllers, device=self.joint_limits.device, config=PullPanelConfig(), max_samples=1024
        )

    def _record_stats(self, label, requests, errors=None):
        self.stats["batches"] += 1
        self.stats["requests"] += requests
        if errors is not None:
            self.stats["errors"] = self.stats["errors"] + errors
        labels = self.stats["labels"]
        labels[label] = labels.get(label, 0) + requests

    def plan_pose_path(
        self,
        fsm,
        device_state,
        rows,
        *,
        bank_name="turn_path",
        label="turn_stage_path",
        prediction_tolerance=None,
        truncate_at_first_unreachable=False,
    ):
        if not len(rows):
            return
        bank = getattr(fsm, bank_name)
        lengths = bank.length[rows].clone()
        desired_positions = bank.positions[rows].clone()
        desired_orientations = bank.orientations[rows].clone()
        result, owner, sample = self._inverse_pose_bank(
            fsm, device_state, rows, desired_positions, desired_orientations, lengths
        )
        bank.positions[rows[owner], sample] = result.command_position_world.to(bank.positions)
        bank.orientations[rows[owner], sample] = result.command_orientation_world_wxyz.to(bank.orientations)
        if prediction_tolerance is not None:
            error = torch.linalg.vector_norm(result.position_error, dim=-1)
            angle = 2.0 * torch.asin(
                torch.linalg.vector_norm(result.orientation_error, dim=-1).clamp(0.0, 1.0)
            )
            from gr00t.rl.robot_control.path_acceptance import packed_prefix_allowance

            accepted_error = error - packed_prefix_allowance(
                error, prediction_tolerance, desired_positions, desired_orientations, owner, sample)
            accepted_angle = angle - packed_prefix_allowance(
                angle, math.radians(1.0), desired_positions, desired_orientations, owner, sample)
            bad = (
                (accepted_error > prediction_tolerance + 1e-9)
                | (accepted_angle > math.radians(1.0) + 1e-9)
                | ~torch.isfinite(error)
                | ~torch.isfinite(angle)
            )
            first_bad = torch.full_like(lengths, desired_positions.shape[1], dtype=torch.int64)
            first_bad.scatter_reduce_(0, owner[bad], sample[bad], reduce="amin")
            if truncate_at_first_unreachable:
                shortened = (first_bad >= 2) & (first_bad < lengths)
                lengths = torch.where(shortened, first_bad, lengths)
                bank.length[rows] = lengths.to(bank.length.dtype)
            retained = sample < lengths[owner]
            rejection_count = torch.zeros(len(rows), device=fsm.device, dtype=torch.int32)
            rejection_count.scatter_reduce_(
                0, owner, (bad & retained).to(torch.int32), reduce="amax"
            )
            rejected = rejection_count != 0
            diagnostic_error = torch.nan_to_num(error, nan=torch.inf, posinf=torch.inf)
            diagnostic_angle = torch.nan_to_num(angle, nan=torch.inf, posinf=torch.inf)
            max_position = torch.zeros(len(rows), device=fsm.device).scatter_reduce_(
                0, owner[retained], diagnostic_error[retained].to(torch.float32), reduce="amax"
            )
            max_orientation = torch.zeros_like(max_position).scatter_reduce_(
                0, owner[retained], diagnostic_angle[retained].to(torch.float32), reduce="amax"
            )
            worst = torch.full_like(lengths, len(sample), dtype=torch.int64)
            batch_index = torch.arange(len(sample), device=fsm.device)
            maxima = retained & (diagnostic_error == max_position[owner])
            worst.scatter_reduce_(0, owner[maxima], batch_index[maxima], reduce="amin")
            worst = worst.clamp_max(max(len(sample) - 1, 0))
            accepted_max_p = torch.zeros_like(max_position).scatter_reduce_(
                0, owner[retained], torch.nan_to_num(accepted_error[retained], nan=torch.inf).to(max_position), reduce="amax")
            accepted_max_q = torch.zeros_like(max_orientation).scatter_reduce_(
                0, owner[retained], torch.nan_to_num(accepted_angle[retained], nan=torch.inf).to(max_orientation), reduce="amax")
            conditions = {
                "path_inverse_position_residual_m": (
                    accepted_max_p <= prediction_tolerance + 1e-9,
                    max_position,
                    "<=",
                    prediction_tolerance,
                ),
                "path_inverse_orientation_residual_rad": (
                    accepted_max_q <= math.radians(1.0) + 1e-9,
                    max_orientation,
                    "<=",
                    math.radians(1.0),
                ),
            }
            for stage in (
                self.Stage.PRESS_HANDLE,
                self.Stage.OPEN_DOOR_WITH_HANDLE,
                self.Stage.RESET_HANDLE,
                self.Stage.PRY_DOOR_OPEN,
            ):
                selected = fsm.stage[rows] == int(stage)
                stage_conditions = {
                    name: (passed[selected], values[selected], relation, threshold)
                    for name, (passed, values, relation, threshold) in conditions.items()
                }
                fsm.record_acceptance(stage, rows[selected], stage_conditions)
            fsm.fail(rows[rejected], 49)
            self.path_diagnostics.append(
                (
                    label,
                    rows.clone(),
                    {
                        "sample_count": lengths.clone(),
                        "max_position_error_m": max_position,
                        "max_orientation_error_rad": max_orientation,
                        "worst_position_sample": sample[worst],
                        "desired_position_world_m": desired_positions[
                            torch.arange(len(rows), device=fsm.device), sample[worst]
                        ],
                        "predicted_position_world_m": desired_positions[
                            torch.arange(len(rows), device=fsm.device), sample[worst]
                        ]
                        + result.position_error[worst],
                        "inverse_command_position_world_m": result.command_position_world[worst],
                        "solved_arm_joints_rad": result.arm_joint_positions[worst],
                        "first_unreachable_sample": first_bad,
                    },
                )
            )
            self.stats["errors"] = self.stats["errors"] + rejected.sum()
        from gr00t.rl.data_collection.planning import record_trajectory
        record_trajectory(rows=rows, label=label, channels={"ee_position_world_m": bank.positions[rows],
                          "ee_orientation_world_wxyz": bank.orientations[rows]}, lengths=bank.length[rows],
                          accepted=fsm.stage[rows] != int(self.Stage.FAILURE))
        self._record_stats(label, len(rows))

    def plan_pull_open(self, fsm, device_state, rows):
        if not len(rows):
            return
        from gr00t.rl.auto_open.panel_motion import panel_fingertip_reference, fingertip_arc_position
        from gr00t.rl.auto_open.panel_push_forecast import fit_panel_surface
        from gr00t.rl.robot_control.motion_math import _rotate_about_z, _quat_conjugate

        state = planning_tensor(device_state)
        hinge = fsm.hinge_world[rows].double()
        start = state['door_joint_position'][rows, fsm.hinge_idx]
        angle = fsm.hinge_axis_sign[rows].double() * start
        zero = torch.zeros_like(hinge)
        normal = _rotate_about_z(fsm.door_normal[rows].double(), zero, angle)
        midplane = _rotate_about_z(fsm.panel_center_world[rows].double(), hinge, angle)
        entry, q = state['ee_pos'][rows], state['ee_orn'][rows]
        side = torch.where(((entry - midplane) * normal).sum(-1) >= 0., 1., -1.)
        normal = normal * side[:, None]
        local = torch.cat([
            self.pull_geometry._local(self.pull_geometry.clouds[name], state, rows)
            for name in ('fixed_finger', 'moving_finger')
        ], 1)
        offsets = quat_rotate(q[:, None], local)
        depth = quat_rotate(q, fsm.depth_axis_local[rows].double())
        tip_offset, _ = panel_fingertip_reference(entry, offsets, depth, normal, torch.zeros_like(start))
        probe = entry + tip_offset
        outer = midplane + normal * fsm.panel_half_thickness[rows, None].double()
        probe += ((outer - probe) * normal).sum(-1)[:, None] * normal
        bank = dict(targets=entry[:, None], tip_surface=probe[:, None],
                    geometry_valid=torch.ones((len(rows), 1), dtype=torch.bool, device=rows.device))
        self.joint_grasp_scene.update(state)
        fit_panel_surface(bank, self.joint_grasp_scene, rows, normal, fsm.panel_body_idx)
        valid = bank['geometry_valid'][:, 0]
        fsm.fail(rows[~valid], 45)
        rows, hinge, start, tip_offset, q = (v[valid] for v in (rows, hinge, start, tip_offset, q))
        if not len(rows):
            return
        surface = bank['tip_surface'][valid, 0]
        fraction = torch.linspace(0., 1., 181, device=rows.device, dtype=surface.dtype)
        delta = (fsm.hinge_axis_sign[rows, None].double()
                 * (fsm.push_goal_hinge_angle[rows].double() - start)[:, None] * fraction)
        points = fingertip_arc_position(surface[:, None], tip_offset[:, None], hinge[:, None], delta)
        reference = fsm.env.get_goal_reference_quat()[rows].double()
        local = quat_rotate(_quat_conjugate(reference)[:, None],
                            points - fsm.env.get_goal_reference_origin()[rows, None].double())
        local -= fsm.env.get_goal_center_offset_local()[rows, None].double()
        outside = torch.linalg.vector_norm(local[..., :2], dim=-1) > fsm.push_comfort_reach_radius[rows, None]
        lengths = torch.where(outside.any(-1), (outside.long().argmax(-1) + 1).clamp_min(2), 181)
        fsm.pull_open_path.positions[rows, :181] = points.to(fsm.pull_open_path.positions)
        fsm.pull_open_path.orientations[rows, :181] = q[:, None].to(fsm.pull_open_path.orientations)
        fsm.pull_open_path.length[rows] = lengths.to(fsm.pull_open_path.length)
        fsm.pull_panel_contact[rows] = surface.to(fsm.pull_panel_contact)
        fsm.pull_face_offset_local[rows] = quat_rotate(_quat_conjugate(q), tip_offset).to(fsm.pull_face_offset_local)
        self.plan_pose_path(
            fsm,
            device_state,
            rows,
            bank_name="pull_open_path",
            label="pull_panel_arc",
            prediction_tolerance=fsm.pull_panel_config.position_tolerance_m,
            truncate_at_first_unreachable=True,
        )

    def plan_doorway_traversal(self, fsm, state, rows):
        from gr00t.rl.auto_open.traversal_planning import plan_traversal
        from gr00t.rl.robot_control.pose_collision import RobotPoseCollision, approach_pose_collision_margin
        old_offset = fsm.through_lateral_offset[rows]
        direction = fsm.passage_lateral_direction[rows]
        offset = fsm.doorway_projection.passage_offset(
            state['door_joint_position'][rows, fsm.hinge_idx], rows, old_offset, direction,
            fsm.passage_frame_room[rows], fsm.passage_sampling_radius[rows])
        fsm.through_lateral_offset[rows] = offset
        fsm.doorway_projection.robot_lower[rows] += direction*(offset-old_offset)
        fsm.doorway_projection.robot_upper[rows] += direction*(offset-old_offset)
        self.retract_scene.update(state)
        scene = self.retract_scene
        if hasattr(fsm.env, 'vlnverse_doorways'):
            from gr00t.rl.vlnverse_doors.room_geometry import NativeFloorSupport
            from gr00t.rl.auto_open.traversal_planning import SupportedScene
            if not hasattr(self, 'traversal_support'):
                self.traversal_support = NativeFloorSupport(
                    fsm.env.vlnverse_doorways, fsm.env.scene.env_origins, fsm.env.device)
            self.traversal_support.prepare(rows)
            RobotPoseCollision.from_env(fsm.env, state, scene)
            model = fsm.env._shared_robot_collision_model
            scene = SupportedScene(scene, self.traversal_support, ~model.nonfoot)
        checker = RobotPoseCollision.from_env(fsm.env, state, scene)
        checker.margin = approach_pose_collision_margin(state['root_states'])
        middle_state = dict(state)
        middle_state['dof_pos'] = state['dof_pos'].clone()
        middle_state['dof_pos'][:, self.arm_joint_ids] = fsm.middle_arm_joint_target
        middle = RobotPoseCollision.from_env(fsm.env, middle_state, scene)
        middle.margin = middle.margin.new_tensor([.05, .05, .025])
        root = state['root_states'][rows]
        start = torch.cat((root[:, :2], _yaw_from_wxyz(root[:, 3:7])[:, None]), -1)
        forward = fsm.door_forward[rows]
        lateral = torch.stack((-forward[:, 1], forward[:, 0]), -1)
        # At an open doorway the panel occupies the hinge side.
        away = torch.where(((fsm.initial_door_root[rows, :2]-fsm.hinge_world[rows, :2])
                            * lateral).sum(-1) >= 0, 1., -1.)
        goal, route, valid, report = plan_traversal(
            checker, middle, rows, start, fsm.through_plane_origin[rows], forward,
            away, torch.full((len(rows),), fsm.pull_door, device=rows.device, dtype=torch.bool),
            fsm.through_seeds[rows], lateral_offset=fsm.through_lateral_offset[rows])
        accepted = rows[valid]
        fsm.through_command_xy[accepted] = command_tensor(goal[valid, :2])
        fsm.through_command_yaw[accepted] = command_tensor(goal[valid, 2])
        depth = ((goal[valid, :2]-fsm.initial_door_root[accepted, :2])
                 * fsm.door_forward[accepted, :2]).sum(-1)
        fsm.room_traversal_depth[accepted] = depth.to(fsm.room_traversal_depth)
        fsm.through_retracted_joint_target[accepted] = state['dof_pos'][accepted[:, None], self.arm_joint_ids[None]]
        fsm.through_trajectory.install(accepted, start[valid], route[valid], fsm.dt)
        fsm.fail(rows[~valid], 33)
        self.path_diagnostics.append(('doorway_traversal', rows, {**report, 'valid': valid, 'goal': goal}))

    def _pull_station_scene_clear(self, fsm, state, rows, xy, yaw):
        from gr00t.rl.robot_control.pose_collision import (
            RobotPoseCollision, approach_pose_collision_margin, ROUTE_SAMPLING_RESOLUTION_M)
        self.retract_scene.update(state)
        checker = RobotPoseCollision.from_env(fsm.env, state, self.retract_scene)
        checker.margin = approach_pose_collision_margin(state['root_states'])
        poses = torch.cat((xy, yaw[..., None]), -1)
        owners = rows[:, None].expand(xy.shape[:2])
        return checker.clear(owners.reshape(-1), poses.reshape(-1, 3),
            sampling_margin=ROUTE_SAMPLING_RESOLUTION_M/2).reshape(xy.shape[:2])

    def _pull_station_routes(self, fsm, state, rows, xy, yaw, feasible, selected):
        from gr00t.rl.robot_control.pose_collision import (
            RobotPoseCollision, plan_pose_routes, search_pose_routes, route_is_clear,
            approach_pose_collision_margin)
        self.retract_scene.update(state)
        checker = RobotPoseCollision.from_env(fsm.env, state, self.retract_scene)
        checker.margin = approach_pose_collision_margin(state['root_states'])
        checker.allow_initial_contact = True
        checker.departure_dt = fsm.dt
        checker.departure_config = fsm.pull_base_trajectory.config
        roots = state['root_states'][rows]
        start = torch.cat((roots[:, :2], _yaw_from_wxyz(roots[:, 3:7])[:, None]), -1)
        goals = torch.cat((xy, yaw[..., None]), -1)
        goal = goals[torch.arange(len(rows), device=rows.device), selected]
        routes = goal[:, None].expand(-1, 64, -1).clone()
        found = torch.zeros_like(selected, dtype=torch.bool)
        active = torch.where(feasible.any(-1))[0]
        if len(active):
            local, valid, _ = plan_pose_routes(checker, rows[active], start[active], goal[active])
            routes[active, :4] = local.to(routes)
            found[active] = valid
            pending = active[~valid]
            if len(pending):
                detour, valid = search_pose_routes(
                    checker, rows[pending], start[pending], goal[pending],
                    goal_candidates=goals[pending], goal_candidate_mask=feasible[pending])
                routes[pending] = detour.to(routes)
                found[pending] = valid
            accepted = torch.where(found)[0]
            if len(accepted):
                # Check the command-precision waypoints that execution will interpolate.
                found[accepted] &= route_is_clear(
                    checker, rows[accepted], start[accepted], routes[accepted])
        difference = goals - routes[:, -1, None]
        difference[..., 2] = torch.atan2(difference[..., 2].sin(), difference[..., 2].cos())
        choice = difference.square().sum(-1).masked_fill(~feasible, torch.inf).argmin(-1)
        return routes, found, choice

    def plan_initial_pull_station(
        self, fsm, device_state, rows, *, arrival_xy_error=None, arrival_yaw_error=None
    ):
        if not len(rows):
            return
        config = fsm.pull_station_config
        fsm.pull_first_station_attempts[rows] += 1
        xy, yaw, local = station_candidates(
            fsm.hinge_world[rows],
            fsm.door_normal[rows],
            fsm.pull_free_direction[rows],
            fsm.pull_frame_edge[rows],
            fsm.pull_wall_front[rows],
            fsm.sample_initial_pull_stations(rows),
            config,
        )
        wall, frame = station_clearances(
            device_state["root_states"][rows],
            device_state["robot_body_state_w"][rows],
            fsm.pull_motion_points,
            fsm.pull_motion_body_indices,
            xy,
            yaw,
            fsm.door_normal[rows],
            fsm.pull_free_direction[rows],
            fsm.hinge_world[rows],
            fsm.pull_frame_edge[rows],
            fsm.pull_wall_front[rows],
        )
        clearance_safe = (wall >= config.wall_clearance_m + config.planning_margin_m) & (
            frame >= config.clearance_m + config.planning_margin_m
        )
        scene_clear = self._pull_station_scene_clear(fsm, device_state, rows, xy, yaw)
        clearance_safe &= scene_clear
        nominal_clearance_safe = clearance_safe.clone()
        candidate_count = xy.shape[1]
        evaluation_xy, evaluation_yaw, evaluation_safe = xy, yaw, clearance_safe
        if arrival_xy_error is not None:
            forecast_xy = xy + arrival_xy_error[:, None]
            forecast_yaw = yaw + arrival_yaw_error[:, None]
            forecast_wall, forecast_frame = station_clearances(
                device_state["root_states"][rows],
                device_state["robot_body_state_w"][rows],
                fsm.pull_motion_points,
                fsm.pull_motion_body_indices,
                forecast_xy,
                forecast_yaw,
                fsm.door_normal[rows],
                fsm.pull_free_direction[rows],
                fsm.hinge_world[rows],
                fsm.pull_frame_edge[rows],
                fsm.pull_wall_front[rows],
            )
            forecast_safe = (
                forecast_wall >= config.wall_clearance_m + config.planning_margin_m
            ) & (forecast_frame >= config.clearance_m + config.planning_margin_m)
            forecast_safe &= self._pull_station_scene_clear(
                fsm, device_state, rows, forecast_xy, forecast_yaw)
            distance = torch.linalg.vector_norm(
                xy - device_state["root_states"][rows, None, :2], dim=-1
            )
            angle_delta = yaw - _yaw_from_wxyz(device_state["root_states"][rows, 3:7])[:, None]
            angle_distance = torch.atan2(angle_delta.sin(), angle_delta.cos()).abs()
            # A fresh arrival latch would otherwise immediately stop without
            # moving the rejected actual stance to the new nominal target.
            moves = (distance >= APPROACH_ARRIVAL.inner_distance_m) | (
                angle_distance >= APPROACH_ARRIVAL.inner_yaw_rad
            )
            clearance_safe &= forecast_safe & moves
            evaluation_xy = torch.cat((xy, forecast_xy), dim=1)
            evaluation_yaw = torch.cat((yaw, forecast_yaw), dim=1)
            evaluation_safe = torch.cat((clearance_safe, clearance_safe), dim=1)
        inverse_safe, error, angle = first_insertion_residuals(
            self.pull_geometry,
            device_state,
            rows,
            evaluation_xy,
            evaluation_yaw,
            evaluation_safe,
            fsm.pull_cycle_pose_grid,
            self.arm_joint_ids,
            self.joint_limits,
            fsm.pull_frame_edge[rows],
            fsm.pull_wall_front[rows],
            fsm.pull_hardware_z[rows],
            fsm.pull_panel_config,
            (
                fsm.env.get_goal_reference_origin(),
                fsm.env.get_goal_reference_quat(),
                fsm.env.get_goal_center_offset_local(),
            ),
        )
        forecast_feasible = torch.ones_like(clearance_safe)
        forecast_score = torch.zeros_like(wall)
        if arrival_xy_error is not None:
            forecast_feasible = inverse_safe[:, candidate_count:].any(-1)
            forecast_score = torch.maximum(
                error[:, candidate_count:] / fsm.pull_panel_config.position_tolerance_m,
                angle[:, candidate_count:] / math.radians(1.0),
            ).amin(-1)
            forecast_score = torch.nan_to_num(forecast_score, nan=torch.finfo(wall.dtype).max)
            inverse_safe = inverse_safe[:, :candidate_count]
        feasible = clearance_safe & inverse_safe.any(-1)
        accepted = feasible.any(-1)
        selected, _ = best_feasible(feasible, forecast_score)
        routes, route_found, selected = self._pull_station_routes(
            fsm, device_state, rows, xy, yaw, feasible, selected)
        accepted &= route_found
        from gr00t.rl.data_collection.planning import record_search
        record_search(rows=rows, parameters={"station_xy_world_m": xy, "station_yaw_rad": yaw},
                      checks={"scene_collision_clear": scene_clear,
                              "clearance_safe": clearance_safe, "inverse_safe": inverse_safe.any(-1),
                              "feasible": feasible}, scores={"forecast_score": forecast_score,
                              "wall_clearance_m": wall, "frame_clearance_m": frame},
                      selected_index=torch.where(accepted, selected, -1), policy="minimum_forecast_score_feasible_station")
        owners = torch.arange(len(rows), device=fsm.device)
        chosen_owner = owners[accepted]
        chosen = selected[accepted]
        rotation = (
            0.5
            * fsm.hinge_axis_sign[rows]
            * device_state["door_joint_position"][rows, fsm.hinge_idx]
        )
        tangent = fsm.pull_free_direction[rows]
        c, s = rotation.cos(), rotation.sin()
        # Gap midpoint is diagnostic only; station coordinates use the frame edge.
        edge = fsm.pull_free_edge[rows, None] * tangent
        rotated = torch.stack(
            (c * edge[:, 0] - s * edge[:, 1], s * edge[:, 0] + c * edge[:, 1]), -1
        )
        gap = fsm.hinge_world[rows, :2] + c[:, None] * rotated
        fsm.install_initial_pull_station(
            rows[accepted],
            xy[chosen_owner, chosen],
            yaw[chosen_owner, chosen],
            gap[accepted],
            frame[chosen_owner, chosen],
            wall[chosen_owner, chosen],
            route=routes[accepted],
        )
        fsm.pull_initial_station_history.append_batch(
            rows,
            {
                "entry_root_state": device_state["root_states"][rows].clone(),
                "entry_arm_joint_position_rad": device_state["dof_pos"][rows][
                    :, self.arm_joint_ids
                ].clone(),
                "candidate_local_x_y_yaw_deg": local,
                "candidate_xy_world_m": xy,
                "candidate_yaw_world_rad": yaw,
                "wall_clearance_m": wall,
                "frame_clearance_m": frame,
                "nominal_clearance_safe": nominal_clearance_safe,
                "scene_collision_clear": scene_clear,
                "clearance_safe": clearance_safe,
                "insertion_candidate_feasible": inverse_safe,
                "path_max_position_error_m": error[:, :candidate_count],
                "path_max_orientation_error_rad": angle[:, :candidate_count],
                "forecast_path_max_position_error_m": error[:, candidate_count:],
                "forecast_path_max_orientation_error_rad": angle[:, candidate_count:],
                "forecast_is_ranking_only": True,
                "candidate_feasible": feasible,
                "base_route_found": route_found,
                "base_route_world_xy_yaw": routes,
                "selected_attempt": torch.where(accepted, selected, -1),
                "station_attempt": fsm.pull_first_station_attempts[rows].clone(),
                "arrival_xy_error_world_m": torch.zeros_like(xy[:, 0])
                if arrival_xy_error is None
                else arrival_xy_error,
                "arrival_yaw_error_rad": torch.zeros_like(yaw[:, 0])
                if arrival_yaw_error is None
                else arrival_yaw_error,
                "forecast_insertion_feasible": forecast_feasible,
            },
        )
        fsm.record_acceptance(
            self.Stage.MOVE_TO_GAP_STATION,
            rows,
            {
                "station_clearance_candidate_exists": (
                    clearance_safe.any(-1),
                    clearance_safe.sum(-1),
                    ">=",
                    1,
                ),
                "station_full_insertion_candidate_exists": (accepted, feasible.sum(-1), ">=", 1),
                "station_collision_free_route_exists": (route_found, route_found.to(torch.int32), ">=", 1),
            },
        )
        fsm.fail(rows[~accepted], 55)
        self._record_stats("first_pull_station", len(rows), (~accepted).sum())

    def retry_first_pull_station(self, fsm, device_state, rows):
        """Re-enter the same station controller, with measured arrival error."""
        xy_error = device_state["root_states"][rows, :2] - fsm.pull_station_xy[rows]
        yaw_error = (
            _yaw_from_wxyz(device_state["root_states"][rows, 3:7]) - fsm.pull_station_yaw[rows]
        )
        yaw_error = torch.atan2(yaw_error.sin(), yaw_error.cos())
        fsm.pull_cycle[rows] = 0
        fsm.begin_move_to_gap_station(device_state, rows)
        self.plan_initial_pull_station(
            fsm, device_state, rows, arrival_xy_error=xy_error, arrival_yaw_error=yaw_error
        )

    def plan_pull_insert(self, fsm, device_state, rows):
        if not len(rows):
            return
        cycle = fsm.pull_cycle[rows].clone()
        draws = fsm.pull_insert_candidates(rows)
        sample_names = ("height_m", "insertion_m")
        samples = dict(zip(sample_names, draws.unbind(-1)))
        first_entry = cycle == 0
        geometry = {}
        for initial in (True, False):
            selected = torch.where(first_entry == initial)[0]
            if not len(selected):
                continue
            group = rows[selected]
            group_samples = {key: value[selected] for key, value in samples.items()}
            kwargs = dict(
                frame_edge_m=fsm.pull_frame_edge[group],
                wall_front_m=fsm.pull_wall_front[group],
                hardware_height_bounds=fsm.pull_hardware_z[group],
            )
            reference = (
                fsm.env.get_goal_reference_origin()[group],
                fsm.env.get_goal_reference_quat()[group],
                fsm.env.get_goal_center_offset_local()[group],
            )
            if initial:
                result = plan_first_pull_entry(
                    self.pull_geometry,
                    device_state,
                    group,
                    group_samples,
                    config=fsm.pull_panel_config,
                    goal_reference=reference,
                    include_approach=True,
                    **kwargs,
                )
            else:
                result = self.pull_geometry.plan(device_state, group, group_samples, **kwargs)
            result = planning_tensor(result)
            radius = insertion_endpoint_radius(
                result["endpoint"], device_state["root_states"][group], reference
            )
            safe = radius <= fsm.pull_panel_config.insertion_max_horizontal_radius_m
            result["endpoint_horizontal_radius_m"] = radius
            result["endpoint_radius_safe"] = safe
            result["feasible"] &= safe
            for key, value in result.items():
                if key not in geometry:
                    geometry[key] = value.new_empty((len(rows), *value.shape[1:]))
                geometry[key][selected] = value
        feasible_geometry = geometry["feasible"]
        candidate_owner, attempt = torch.where(feasible_geometry)
        positions = geometry["positions"][candidate_owner, attempt]
        orientations = geometry["orientations"][candidate_owner, attempt]
        lengths = geometry["lengths"][candidate_owner, attempt]
        max_position = positions.new_full(feasible_geometry.shape, torch.inf)
        max_orientation = torch.full_like(max_position, torch.inf)
        face_gap = torch.full_like(max_position, torch.inf)
        worst_sample = torch.full(feasible_geometry.shape, -1, device=fsm.device, dtype=torch.int64)
        worst_desired = positions.new_full((*feasible_geometry.shape, 3), torch.nan)
        worst_predicted = torch.full_like(worst_desired, torch.nan)
        worst_command = torch.full_like(worst_desired, torch.nan)
        worst_joints = positions.new_full((*feasible_geometry.shape, 6), torch.nan)
        # Only measured-start paths inherit the measured-state allowance.
        # A candidate-only bank (without the actual prefix) remains strict.
        measured_start = ((positions[:, 0] - device_state["ee_pos"][rows[candidate_owner]])
                          .abs().amax(-1) <= 1e-6)
        solved_positions = positions.clone()
        solved_orientations = orientations.clone()
        solved_joints = positions.new_zeros((*positions.shape[:2], 6))
        wall_clearance = torch.full_like(max_position, torch.inf)
        accepted_wall_clearance = wall_clearance.clone()
        accepted_max_position = max_position.clone()
        accepted_max_orientation = max_orientation.clone()
        if len(candidate_owner):
            result, owner, sample = self._inverse_pose_bank(
                fsm, device_state, rows[candidate_owner], positions, orientations, lengths
            )
            solved_positions[owner, sample] = result.command_position_world
            solved_orientations[owner, sample] = result.command_orientation_world_wxyz
            solved_joints[owner, sample] = result.arm_joint_positions.to(solved_joints)
            initial_points = torch.where(first_entry[candidate_owner[owner]])[0]
            if len(initial_points):
                from gr00t.rl.auto_open.first_pull_wall import FirstPullArmWallGPU

                if not hasattr(self, "_first_pull_wall"):
                    self._first_pull_wall = FirstPullArmWallGPU(device=fsm.device)
                env_rows = rows[candidate_owner[owner[initial_points]]]
                gap = self._first_pull_wall.clearance(
                    device_state["root_states"][env_rows],
                    result.arm_joint_positions[initial_points],
                    fsm.q_closed[env_rows],
                    self.pull_geometry.hinge_world[env_rows],
                    self.pull_geometry.door_normal[env_rows],
                    self.pull_geometry.tangent[env_rows],
                    fsm.pull_frame_edge[env_rows],
                    fsm.pull_wall_front[env_rows],
                )
                per_candidate_gap = torch.full(
                    (len(candidate_owner),), torch.inf, device=fsm.device, dtype=gap.dtype
                )
                from gr00t.rl.robot_control.path_acceptance import packed_contact_departure
                from gr00t.rl.auto_open.first_pull_wall import first_pull_path_steps

                steps = first_pull_path_steps(solved_positions, solved_orientations, solved_joints, lengths)
                contact_times = torch.cat((steps.new_zeros(len(steps),1),steps.cumsum(1)),1)*fsm.dt

                contact_ok = packed_contact_departure(
                    gap, positions, owner[initial_points], sample[initial_points], fsm.dt,
                    allow_escape=measured_start, endpoint_clearance_m=.01, sample_times_s=contact_times)
                accepted_gap = torch.where(contact_ok, gap.clamp_min(.01), gap.clamp_max(.01-1e-6))
                accepted_per_candidate_gap = per_candidate_gap.clone()
                accepted_per_candidate_gap.scatter_reduce_(0, owner[initial_points], accepted_gap, reduce="amin")
                accepted_wall_clearance[candidate_owner, attempt] = accepted_per_candidate_gap.to(accepted_wall_clearance)
                per_candidate_gap.scatter_reduce_(0, owner[initial_points], gap, reduce="amin")
                wall_clearance[candidate_owner, attempt] = per_candidate_gap.to(wall_clearance)
            error = torch.linalg.vector_norm(result.position_error, dim=-1)
            angle = 2.0 * torch.asin(
                torch.linalg.vector_norm(result.orientation_error, dim=-1).clamp(0.0, 1.0)
            )
            from gr00t.rl.robot_control.path_acceptance import packed_prefix_allowance

            # Only acceptance residuals change; solved commands stay untouched.
            accepted_error = (error - packed_prefix_allowance(
                error, fsm.pull_panel_config.position_tolerance_m,
                positions, orientations, owner, sample, start_mask=measured_start)).clamp_min(0)
            accepted_angle = (angle - packed_prefix_allowance(
                angle, math.radians(1.0), positions, orientations, owner, sample, start_mask=measured_start)).clamp_min(0)
            accepted_max_position[candidate_owner, attempt] = torch.zeros(
                len(candidate_owner), device=fsm.device, dtype=positions.dtype).scatter_reduce_(
                    0, owner, torch.nan_to_num(accepted_error, nan=torch.inf), reduce="amax")
            accepted_max_orientation[candidate_owner, attempt] = torch.zeros(
                len(candidate_owner), device=fsm.device, dtype=positions.dtype).scatter_reduce_(
                    0, owner, torch.nan_to_num(accepted_angle, nan=torch.inf), reduce="amax")
            per_candidate_position = torch.zeros(
                len(candidate_owner), device=fsm.device, dtype=positions.dtype
            ).scatter_reduce_(0, owner, torch.nan_to_num(error, nan=torch.inf), reduce="amax")
            per_candidate_orientation = torch.zeros_like(per_candidate_position).scatter_reduce_(
                0, owner, torch.nan_to_num(angle, nan=torch.inf), reduce="amax"
            )
            max_position[candidate_owner, attempt] = per_candidate_position
            max_orientation[candidate_owner, attempt] = per_candidate_orientation
            worst = torch.full(
                (len(candidate_owner),), len(sample), dtype=torch.int64, device=fsm.device
            )
            diagnostic_error = torch.nan_to_num(error, nan=torch.inf, posinf=torch.inf)
            maxima = diagnostic_error == per_candidate_position[owner]
            indices = torch.arange(len(sample), device=fsm.device)
            worst.scatter_reduce_(0, owner[maxima], indices[maxima], reduce="amin")
            worst = worst.clamp_max(max(len(sample) - 1, 0))
            worst_sample[candidate_owner, attempt] = sample[worst]
            desired = positions[
                torch.arange(len(candidate_owner), device=fsm.device), sample[worst]
            ]
            worst_desired[candidate_owner, attempt] = desired
            worst_predicted[candidate_owner, attempt] = desired + result.position_error[worst]
            worst_command[candidate_owner, attempt] = result.command_position_world[worst]
            worst_joints[candidate_owner, attempt] = result.arm_joint_positions[worst]
            endpoint = lengths.to(torch.int64) - 1
            candidate_index = torch.arange(len(candidate_owner), device=fsm.device)
            face = solved_positions[candidate_index, endpoint] + quat_rotate(
                solved_orientations[candidate_index, endpoint],
                geometry["face_offset_local"][candidate_owner, attempt],
            )
            face_gap[candidate_owner, attempt] = (
                (geometry["contact_point"][candidate_owner, attempt] - face)
                * geometry["normal"][candidate_owner, attempt]
            ).sum(-1)
        tolerance = fsm.pull_panel_config.position_tolerance_m
        feasible = (
            feasible_geometry
            & (accepted_max_position <= tolerance + 1e-9)
            & (accepted_max_orientation <= math.radians(1.0) + 1e-9)
            & (first_entry[:, None] | ((face_gap >= -0.001) & (face_gap <= 0.010)))
        )
        valid_segments = (
            torch.arange(solved_joints.shape[1] - 1, device=fsm.device)[None] < lengths[:, None] - 1
        )
        joint_delta = (solved_joints[:, 1:] - solved_joints[:, :-1]).abs().amax(-1)
        timed_lengths = 1 + torch.where(
            valid_segments, torch.ceil(joint_delta / 0.01).clamp_min(1), 0
        ).sum(1)
        path_smooth = torch.where(valid_segments, joint_delta, 0.0).amax(1) <= 0.15
        path_safe = (
            (accepted_wall_clearance[candidate_owner, attempt] >= 0.01 - 1e-9)
            & path_smooth
            & (timed_lengths <= positions.shape[1])
        )
        feasible[candidate_owner, attempt] &= ~first_entry[candidate_owner] | path_safe
        selected, _ = first_feasible(feasible)
        accepted = feasible.any(1)
        from gr00t.rl.data_collection.planning import record_search
        record_search(rows=rows, parameters={key: value for key, value in geometry.items()
                      if torch.is_tensor(value) and value.ndim >= 2 and value.shape[:2] == feasible.shape},
                      checks={"geometry_feasible": feasible_geometry, "feasible": feasible},
                      scores={"position_error_m": max_position, "orientation_error_rad": max_orientation,
                              "wall_clearance_m": wall_clearance},
                      selected_index=torch.where(accepted, selected, -1), policy="first_feasible_insertion")
        best_score = torch.maximum(max_position / tolerance, max_orientation / math.radians(1.0))
        diagnostic_attempt = torch.where(accepted, selected, best_score.argmin(1))
        local_rows = torch.arange(len(rows), device=fsm.device)
        fsm.record_acceptance(
            self.Stage.INSERT_INTO_DOOR_GAP,
            rows,
            {
                "endpoint_horizontal_radius_m": (
                    geometry["endpoint_radius_safe"][local_rows, diagnostic_attempt],
                    geometry["endpoint_horizontal_radius_m"][local_rows, diagnostic_attempt],
                    "<=",
                    fsm.pull_panel_config.insertion_max_horizontal_radius_m,
                ),
                "path_inverse_position_residual_m": (
                    accepted_max_position[local_rows, diagnostic_attempt] <= tolerance + 1e-9,
                    max_position[local_rows, diagnostic_attempt],
                    "<=",
                    tolerance,
                ),
                "path_inverse_orientation_residual_rad": (
                    accepted_max_orientation[local_rows, diagnostic_attempt] <= math.radians(1.0) + 1e-9,
                    max_orientation[local_rows, diagnostic_attempt],
                    "<=",
                    math.radians(1.0),
                ),
                "insertion_candidate_feasible": (accepted, accepted.to(torch.float32), "==", 1.0),
                "first_approach_wall_clearance_m": (
                    ~first_entry | (accepted_wall_clearance[local_rows, diagnostic_attempt] >= 0.01 - 1e-9),
                    wall_clearance[local_rows, diagnostic_attempt],
                    ">=",
                    0.01,
                ),
            },
        )
        lookup = torch.full(feasible.shape, -1, dtype=torch.int64, device=fsm.device)
        lookup[candidate_owner, attempt] = torch.arange(len(candidate_owner), device=fsm.device)
        chosen = lookup[local_rows[accepted], selected[accepted]]
        accepted_rows = rows[accepted]
        chosen_attempt = selected[accepted]
        chosen_owner = local_rows[accepted]
        final_positions = solved_positions[chosen].clone()
        final_orientations = solved_orientations[chosen].clone()
        final_lengths = lengths[chosen].clone()
        initial_chosen = torch.where(first_entry[chosen_owner])[0]
        if len(initial_chosen):
            from gr00t.rl.auto_open.first_pull_wall import retime_first_pull_paths

            timed_p, timed_q, timed_n, _ = retime_first_pull_paths(
                final_positions[initial_chosen],
                final_orientations[initial_chosen],
                solved_joints[chosen[initial_chosen]],
                final_lengths[initial_chosen],
            )
            final_positions[initial_chosen], final_orientations[initial_chosen] = timed_p, timed_q
            final_lengths[initial_chosen] = timed_n
        from gr00t.rl.data_collection.planning import record_trajectory
        record_trajectory(rows=accepted_rows, label="pull_insert", channels={"ee_position_world_m": final_positions,
                          "ee_orientation_world_wxyz": final_orientations}, lengths=final_lengths,
                          accepted=torch.ones(len(accepted_rows), device=rows.device, dtype=torch.bool))
        fsm.install_pull_insert_tensor(
            accepted_rows,
            final_positions,
            final_orientations,
            final_lengths,
            geometry["contact_point"][chosen_owner, chosen_attempt],
            geometry["orientation"][chosen_owner, chosen_attempt],
            geometry["face_offset_local"][chosen_owner, chosen_attempt],
            endpoint=geometry["endpoint"][chosen_owner, chosen_attempt],
        )
        fsm.record_pull_cycle(
            rows,
            {
                "cycle": cycle,
                "candidate_samples": draws,
                "analytic_first_entry": first_entry,
                "first_approach_wall_clearance_m": wall_clearance,
                "first_entry_continuous_approach": first_entry,
                "pointwise_collision_checked": ~first_entry,
                "entry_ee_position_world_m": device_state["ee_pos"][rows].clone(),
                "entry_ee_orientation_world_wxyz": device_state["ee_orn"][rows].clone(),
                "entry_root_state": device_state["root_states"][rows].clone(),
                "entry_robot_body_poses_world_wxyz": device_state["robot_body_state_w"][
                    rows, :, :7
                ].clone(),
                "candidate_endpoint_world_m": geometry["endpoint"],
                "endpoint_horizontal_radius_m": geometry["endpoint_horizontal_radius_m"],
                "endpoint_radius_safe": geometry["endpoint_radius_safe"],
                "insertion_max_horizontal_radius_m": torch.full_like(
                    selected,
                    fsm.pull_panel_config.insertion_max_horizontal_radius_m,
                    dtype=torch.float32,
                ),
                "candidate_orientation_world_wxyz": geometry["orientation"],
                "candidate_face_offset_local_m": geometry["face_offset_local"],
                "geometry_feasible": feasible_geometry,
                "candidate_feasible": feasible,
                "geometry_constraints_pass": geometry.get("geometry_safe", feasible_geometry),
                "route_clear": geometry.get("route_safe", feasible_geometry),
                "route_start_free": geometry.get("route_start_free", feasible_geometry),
                "route_end_free": geometry.get("route_end_free", feasible_geometry),
                "route_direct": geometry.get("route_direct", feasible_geometry),
                "collision_clear": geometry.get("collision_safe", feasible_geometry),
                "path_buffer_overflow": geometry.get(
                    "overflow", torch.zeros_like(feasible_geometry)
                ),
                "max_position_error_m": max_position,
                "max_orientation_error_rad": max_orientation,
                "max_position_error_after_prefix_allowance_m": accepted_max_position,
                "max_orientation_error_after_prefix_allowance_rad": accepted_max_orientation,
                "wall_clearance_after_prefix_allowance_m": accepted_wall_clearance,
                "predicted_face_gap_m": face_gap,
                "worst_sample": worst_sample,
                "worst_desired_position_world_m": worst_desired,
                "worst_predicted_position_world_m": worst_predicted,
                "worst_command_position_world_m": worst_command,
                "worst_arm_joints_rad": worst_joints,
                "selected_attempt": torch.where(accepted, selected, -1),
                "tip_radius_m": geometry["tip_radius_m"][local_rows, diagnostic_attempt],
                "ee_tangent_radius_m": geometry["ee_tangent_radius_m"][
                    local_rows, diagnostic_attempt
                ],
                "gripper_height_bounds_m": geometry["gripper_height_bounds_m"][
                    local_rows, diagnostic_attempt
                ],
                "hardware_height_bounds_m": fsm.pull_hardware_z[rows].clone(),
            },
        )
        retry = torch.zeros_like(accepted)
        initial_rejected = torch.where(first_entry & ~accepted)[0]
        if len(initial_rejected):
            retry[initial_rejected] = (
                fsm.pull_first_station_attempts[rows[initial_rejected]]
                < fsm.pull_station_config.first_max_station_attempts
            )
        fsm.fail(rows[~feasible_geometry.any(1) & ~retry], 50)
        fsm.fail(rows[feasible_geometry.any(1) & ~accepted & ~retry], 49)
        if len(rows[retry]):
            self.retry_first_pull_station(fsm, device_state, rows[retry])
        self._record_stats("pull_panel_insertion", len(rows), (~accepted).sum())

    def finalize_diagnostics(self):
        """Materialize device diagnostics only after simulation has ended."""
        self.finalize_gpu_stage_diagnostics()
        for label, rows, quantities in self.path_diagnostics:
            values = {name: value.detach().cpu().tolist() for name, value in quantities.items()}
            for index, env_id in enumerate(rows.detach().cpu().tolist()):
                self.controllers[env_id].last_acceptance_diagnostics[f"{label}_inverse"] = {
                    name: value[index] for name, value in values.items()
                }
        errors = self.stats["errors"]
        if isinstance(errors, torch.Tensor):
            self.stats["errors"] = int(errors.item())
