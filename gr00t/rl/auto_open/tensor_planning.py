"""GPU batch planning at FSM stage boundaries; host access is output-only."""

from __future__ import annotations

import math

import torch

from gr00t.rl.auto_open.control import APPROACH_ARRIVAL
from gr00t.rl.auto_open.first_pull_station import (
    station_candidates,
    station_clearances,
)
from gr00t.rl.robot_control.motion_math import _yaw_from_wxyz
from gr00t.rl.robot_control.precision import planning_tensor, command_tensor
from gr00t.rl.auto_open.panel_motion import PullPanelConfig
from gr00t.rl.robot_control.pose_planning import PosePlanningMixin, best_feasible
from gr00t.rl.auto_open.pull_entry_gpu import PullEntryGPU, quat_rotate
from gr00t.rl.robot_control.stages import StagePlanningEvents
from gr00t.rl.auto_open.tensor_stage_planning import GPUStagePlanningMixin


class TensorPlanningCoordinator(StagePlanningEvents, GPUStagePlanningMixin, PosePlanningMixin):
    """Generate, solve, and select whole path banks without per-env dispatch."""

    planning_events = {
        "grasp_plan": "plan_grasp",
        "press_handle_plan": "plan_pose_path",
        "push_pull_plan": "plan_pose_path",
        "return_handle_plan": "plan_pose_path",
        "pull_station_plan": "plan_initial_pull_station",
        "pull_insert_plan": "plan_pull_insert",
        "pull_open_plan": "plan_pull_open",
        "through_plan": "plan_doorway_traversal",
        "release_open_plan": "plan_release_open",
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
        self.planning_environment = env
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
        self.pull_geometry.target_scene = self.retract_scene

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
        from gr00t.rl.robot_control.ee_commands import ee_command_start
        start, start_q = ee_command_start(device_state, rows, fsm.env)
        bank.positions[rows, 0] = start.to(bank.positions)
        bank.orientations[rows, 0] = start_q.to(bank.orientations)
        desired_positions = bank.positions[rows].clone()
        desired_orientations = bank.orientations[rows].clone()
        result, owner, sample = self._inverse_pose_bank(
            fsm, device_state, rows, desired_positions, desired_orientations, lengths
        )
        bank.positions[rows[owner], sample] = result.command_position_world.to(bank.positions)
        bank.orientations[rows[owner], sample] = result.command_orientation_world_wxyz.to(bank.orientations)
        bank.positions[rows, 0] = start.to(bank.positions)
        bank.orientations[rows, 0] = start_q.to(bank.orientations)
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

    def _store_pull_open(self, fsm, rows, plan, valid):
        if not hasattr(self, 'pull_open_cache'):
            self.pull_open_cache = {}
        for key, value in plan.items():
            if key not in self.pull_open_cache:
                self.pull_open_cache[key] = value.new_zeros((len(fsm.pull_cycle), *value.shape[1:]))
            self.pull_open_cache[key][rows] = value
        self.pull_open_cache['valid'][rows] = valid & plan['valid']

    def plan_pull_open(self, fsm, device_state, rows):
        """Install the pry planned with insertion; never run a second search."""
        if not len(rows):
            return
        if not hasattr(self, 'pull_open_cache'):
            fsm.fail(rows, 45)
            return
        cache = self.pull_open_cache
        ready = cache['valid'][rows]
        fsm.fail(rows[~ready], 45)
        selected = rows[ready]
        if not len(selected):
            return
        points, orientations, lengths = (cache[k][selected] for k in ('positions', 'orientations', 'lengths'))
        width = points.shape[1]
        fsm.pull_open_path.positions[selected, :width] = points.to(fsm.pull_open_path.positions)
        fsm.pull_open_path.orientations[selected, :width] = orientations.to(fsm.pull_open_path.orientations)
        fsm.pull_open_path.length[selected] = lengths.to(fsm.pull_open_path.length)
        fsm.pull_open_path.index[selected] = 0
        fsm.pull_panel_contact[selected] = cache['contact'][selected].to(fsm.pull_panel_contact)
        fsm.pull_face_offset_local[selected] = cache['tip_local'][selected].to(fsm.pull_face_offset_local)
        # The selected line's 181 samples span its own measured start to 30deg,
        # independently of the later full-door opening goal.
        fsm.push_start_hinge_angle[selected] = cache['start_hinge_angle'][selected].to(fsm.push_start_hinge_angle)
        fsm.pull_open_end_hinge_angle[selected] = cache['end_hinge_angle'][selected].to(fsm.pull_open_end_hinge_angle)
        cache['valid'][selected] = False
        fsm.fail(selected[lengths < 2], 49)
        from gr00t.rl.data_collection.planning import record_trajectory
        record_trajectory(rows=selected, label='pull_panel_arc', channels={
            'ee_position_world_m': points, 'ee_orientation_world_wxyz': orientations},
            lengths=lengths, accepted=lengths >= 2)
        self._record_stats('pull_panel_arc_reused', len(selected), (lengths < 2).sum())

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
        from gr00t.rl.auto_open.scene_adapters import floor_support_from_env
        from gr00t.rl.auto_open.traversal_planning import SupportedScene
        if not hasattr(self,'traversal_support'):
            self.traversal_support=floor_support_from_env(fsm.env)
        self.traversal_support.prepare(rows)
        RobotPoseCollision.from_env(fsm.env,state,scene)
        model=fsm.env._shared_robot_collision_model
        # Use the same horizontal/vertical distance certificate as middle
        # preparation. Axis-padding can reject a legal 5cm gap when the dog
        # is rotated, even though both goals and an entire route are clear.
        scene=SupportedScene(scene,self.traversal_support,~model.nonfoot,
                             distance_margin=True)
        checker = RobotPoseCollision.from_env(fsm.env, state, scene)
        checker.margin = approach_pose_collision_margin(state['root_states'])
        checker.departure_dt = fsm.dt
        checker.departure_config = fsm.through_trajectory.config
        middle_state = dict(state)
        middle_state['dof_pos'] = state['dof_pos'].clone()
        middle_state['dof_pos'][:, self.arm_joint_ids] = fsm.middle_arm_joint_target
        middle = RobotPoseCollision.from_env(fsm.env, middle_state, scene)
        middle.margin = middle.margin.new_tensor([.05, .05, .025])
        # Reuse the collision checker's exact real-start pose. Recomputing yaw
        # from float32 state on CUDA can differ from its float64 yaw by >1e-7,
        # falsely classifying this measured start as a virtual search node.
        start = checker.departure_start[rows].clone()
        forward = fsm.door_forward[rows]
        lateral = torch.stack((-forward[:, 1], forward[:, 0]), -1)
        # At an open doorway the panel occupies the hinge side.
        away = torch.where(((fsm.initial_door_root[rows, :2]-fsm.hinge_world[rows, :2])
                            * lateral).sum(-1) >= 0, 1., -1.)
        from gr00t.rl.auto_open.traversal_cost import frame_ray_origins, quadruped_collider_mask
        frame_points = frame_ray_origins(fsm.through_plane_origin[rows], fsm.hinge_world[rows], forward)
        body_mask = (quadruped_collider_mask(model) if hasattr(model, 'body_indices')
                     else torch.ones(checker.corners.shape[1], device=rows.device, dtype=torch.bool))
        # Match approach: plan the dog route without freezing the arm on it,
        # then accept only routes with a synchronous certified arm realization.
        from copy import copy
        from gr00t.rl.auto_open.coupled_approach import arm_mask
        from gr00t.rl.auto_open.coupled_traversal import CoupledTraversalAcceptance
        keep = ~arm_mask(model, fsm.env)
        body_checker = copy(checker)
        body_checker.corners = checker.corners[:, keep]
        body_checker.nonfoot = checker.nonfoot[keep]
        body_checker.radius = body_checker.corners[..., :2].norm(dim=-1).amax((1, 2))
        body_checker.obstacles = SupportedScene(self.retract_scene, self.traversal_support,
                                                (~model.nonfoot)[keep], distance_margin=True)
        coupled = CoupledTraversalAcceptance(fsm.env, state, fsm.middle_arm_joint_target,
                                             self.retract_scene, capacity=fsm.through_trajectory.capacity)
        goal = start.clone()
        route = start[:, None].expand(-1, 64, -1).clone()
        valid = torch.zeros(len(rows), device=rows.device, dtype=torch.bool)
        report = {}
        exclusions = None
        available = torch.zeros_like(valid)
        # Failed arm realizations try another existing goal, never a fixed-base stow.
        for _ in range(4):
            pending = torch.where(~valid)[0]
            if not len(pending):
                break
            cg, cr, cv, detail = plan_traversal(
                body_checker, middle, rows[pending], start[pending], fsm.through_plane_origin[rows[pending]],
                forward[pending], away[pending],
                torch.full((len(pending),), fsm.pull_door, device=rows.device, dtype=torch.bool),
                fsm.through_seeds[rows[pending]], lateral_offset=fsm.through_lateral_offset[rows[pending]],
                frame_points=frame_points[pending], body_mask=body_mask[keep], route_acceptor=coupled,
                excluded=None if exclusions is None else exclusions[pending])
            available[pending] |= detail['endpoint_available']
            goal[pending], route[pending], valid[pending] = cg, cr, cv
            if exclusions is None:
                exclusions = torch.zeros((len(rows), detail['candidate_feasible'].shape[1]),
                                         device=rows.device, dtype=torch.bool)
            exclusions[pending, detail['selected_candidate']] = True
            for name, value in detail.items():
                if torch.is_tensor(value) and value.ndim and len(value) == len(pending):
                    if name not in report:
                        report[name] = value.new_zeros((len(rows), *value.shape[1:]))
                    report[name][pending] = value
                else:
                    report[name] = value
        report['endpoint_available'] = available
        report['coupled_arm_route_valid'] = valid.clone()
        for name, value in coupled.report.items():
            report[name] = value[rows]
        # Install precisely the certified shared clock, including any terminal
        # samples needed to reach middle. There is no initial middle wait.
        if not hasattr(fsm, 'through_arm_joint_commands'):
            fsm.through_arm_joint_commands = coupled.commands.new_zeros(coupled.commands.shape)
        accepted = rows[valid]
        for name in ('poses', 'velocities', 'length', 'index', 'first_segment_end'):
            getattr(fsm.through_trajectory, name)[accepted] = getattr(coupled.timeline, name)[accepted]
        fsm.through_arm_joint_commands[accepted] = coupled.commands[accepted]
        fsm.through_retracted_joint_target[accepted] = coupled.origin[accepted]
        accepted = rows[valid]
        fsm.through_command_xy[accepted] = command_tensor(goal[valid, :2])
        fsm.through_command_yaw[accepted] = command_tensor(goal[valid, 2])
        depth = ((goal[valid, :2]-fsm.initial_door_root[accepted, :2])
                 * fsm.door_forward[accepted, :2]).sum(-1)
        fsm.room_traversal_depth[accepted] = depth.to(fsm.room_traversal_depth)
        from gr00t.rl.data_collection.planning import record_trajectory
        record_trajectory(rows=rows,label='doorway_base_waypoints',
            channels={'base_pose_world_xy_yaw':route},
            lengths=torch.full_like(rows,route.shape[1]),accepted=valid)
        record_trajectory(rows=accepted, label='doorway_coupled_arm',
            channels={'arm_joint_targets_rad': fsm.through_arm_joint_commands[accepted]},
            lengths=fsm.through_trajectory.length[accepted], accepted=torch.ones_like(accepted, dtype=torch.bool))
        fsm.fail(rows[~report['endpoint_available']], 33)
        fsm.fail(rows[report['endpoint_available'] & ~valid], 58)
        self.path_diagnostics.append(('doorway_traversal', rows, {**report, 'valid': valid, 'goal': goal}))

    def _pull_station_scene_clear(self, fsm, state, rows, xy, yaw):
        from gr00t.rl.auto_open.first_pull_station import station_scene_clear
        return station_scene_clear(fsm.env,state,self.retract_scene,rows,xy,yaw)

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
        self.retract_scene.update(device_state)
        fsm.pull_station_scene = self.retract_scene
        config = fsm.pull_station_config
        fsm.pull_first_station_attempts[rows] += 1
        # Opening magnitude only bounds the physical terminal angle; clearance selects support.
        opening_deg = torch.rad2deg(
            device_state['door_joint_position'][rows, fsm.hinge_idx].abs())
        from gr00t.rl.auto_open.gap_clearance_scene import runtime_clearance
        clearance = runtime_clearance(fsm, rows,
            device_state['door_joint_position'][rows, fsm.hinge_idx])
        xy, yaw, local = station_candidates(
            fsm.hinge_world[rows],
            fsm.door_normal[rows],
            fsm.pull_free_direction[rows],
            fsm.pull_free_edge[rows],
            torch.zeros_like(fsm.pull_wall_front[rows]),
            fsm.sample_initial_pull_stations(rows),
            config,
            start_xy_world=device_state['root_states'][rows, :2],
            door_width_m=fsm.pull_free_edge[rows],
            # Physical upper bound, independent of the world hinge-axis sign.
            start_angle_deg=opening_deg,
            clearance_m=clearance,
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
        # Keep the wall-plane constraint. A jamb is finite scene geometry,
        # not an infinite additional plane along the door-width direction.
        clearance_safe = wall >= max(config.wall_clearance_m, config.planning_margin_m)
        scene_clear = self._pull_station_scene_clear(fsm, device_state, rows, xy, yaw)
        clearance_safe &= scene_clear & torch.isfinite(local).all(-1)
        nominal_clearance_safe = clearance_safe.clone()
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
                forecast_wall >= max(config.wall_clearance_m, config.planning_margin_m)
            )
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
        # The offline prior supplies manipulation feasibility. Station choice
        # only applies current body clearance and base navigation; insertion
        # and pry searches start after the robot actually reaches the station.
        feasible = clearance_safe
        selected, _ = best_feasible(feasible, torch.zeros_like(wall))
        routes, route_found, selected = self._pull_station_routes(
            fsm, device_state, rows, xy, yaw, feasible, selected)
        accepted = route_found
        from gr00t.rl.data_collection.planning import record_search
        record_search(rows=rows, parameters={"station_xy_world_m": xy, "station_yaw_rad": yaw},
                      checks={"scene_collision_clear": scene_clear,
                              "clearance_safe": clearance_safe,
                              "feasible": feasible,
                              "manipulation_precheck_enabled":torch.zeros_like(feasible)},
                      scores={"wall_clearance_m": wall, "frame_clearance_m": frame},
                      selected_index=torch.where(accepted, selected, -1),
                      policy="offline_stance_prior_with_body_clearance_and_base_route_only")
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
                "sampling_start_angle_deg": opening_deg,
                "sampling_clearance_m": clearance,
                "sampling_origin_world_xy": fsm.hinge_world[rows, :2]
                    + fsm.pull_free_edge[rows, None] * fsm.pull_free_direction[rows],
                "candidate_local_x_y_yaw_deg": local,
                "candidate_xy_world_m": xy,
                "candidate_yaw_world_rad": yaw,
                "wall_clearance_m": wall,
                "frame_clearance_m": frame,
                "nominal_clearance_safe": nominal_clearance_safe,
                "scene_collision_clear": scene_clear,
                "clearance_safe": clearance_safe,
                "manipulation_precheck_enabled": False,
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
                "station_collision_free_route_exists": (route_found, route_found.to(torch.int32), ">=", 1),
            },
        )
        fsm.fail(rows[~accepted], 55)
        self._record_stats("first_pull_station", len(rows), (~accepted).sum())


    def _gap_prediction_model(self, fsm):
        from gr00t.rl.robot_control.robot_collision_model import RobotCollisionModel

        env = fsm.env
        model = getattr(env, '_shared_robot_collision_model', None)
        if model is None:
            model = RobotCollisionModel(list(env.dof_names), env.device)
            env._shared_robot_collision_model = model
        return model, list(env.body_names)

    def _plan_gap_insert(self, fsm, device_state, rows, *, goal_reference=None, wall_checker=None, contact_panel=False):
        """Shared fixed-pair field -> one sampled line -> insertion and cached pry.

        Pointwise feasibility stays separate from exact selected-path certification.
        No continuation runs a second height/depth/yaw lattice search.
        """
        from gr00t.rl.auto_open.pull_insert_planning import plan_insertion
        from gr00t.rl.auto_open.pull_gap_qualification import predict_gap_state

        self.retract_scene.update(device_state)
        model, body_names = self._gap_prediction_model(fsm)
        if goal_reference is None:
            goal_reference = (fsm.env.get_goal_reference_origin()[rows],
                              fsm.env.get_goal_reference_quat()[rows],
                              fsm.env.get_goal_center_offset_local()[rows])
        from gr00t.rl.auto_open.pull_gap_precomputation import precompute_gap, select_yaw_sequence, reconstruct_linear_arc
        from gr00t.rl.auto_open.pull_pry_planning import certify_linear_arc
        from gr00t.rl.auto_open.pull_insert_planning import closed_geometry
        if contact_panel:
            fsm.pull_insert_candidates(rows)  # Preserve the existing cycle accounting.
        field = precompute_gap(self.pull_geometry, planning_tensor(device_state), rows,
            fsm.pull_cycle_pose_grid.double(), self.joint_limits, self.arm_joint_ids,
            start_angles=device_state['door_joint_position'][rows, fsm.hinge_idx].double(),
            hinge_sign=fsm.hinge_axis_sign[rows].double(),
            hardware_bounds=fsm.pull_hardware_z[rows].double(),config=fsm.pull_panel_config,
            reference=tuple(v.double() for v in goal_reference),scene=self.retract_scene)
        sequence = select_yaw_sequence(field)
        arc = reconstruct_linear_arc(self.pull_geometry, planning_tensor(device_state), rows,
                                     field, sequence, self.retract_scene)
        p, q = arc['positions'][:, :1], arc['orientations'][:, :1]
        tip = arc['tip_local'][:, None]
        targets = dict(endpoint=p, orientation=q, contact_point=p+quat_rotate(q,tip),
                       face_offset_local=tip, feasible=sequence['valid'][:, None])
        draws = torch.stack((field['height_m'], field['insertion_m']),-1)[:,None]

        continuation_diagnostics = {}

        def continuation(local_rows, end, q, seeds):
            rr = rows[local_rows]
            hypothetical = predict_gap_state(device_state, rr, model, body_names,
                self.arm_joint_ids, arm_joints=seeds)
            try:
                self.retract_scene.update(hypothetical)
                geometry, _ = closed_geometry(self.pull_geometry, planning_tensor(hypothetical), rr, self.retract_scene)
                selected_arc = {key:value[local_rows] for key,value in arc.items()}
                certified = certify_linear_arc(planning_tensor(hypothetical), rr, selected_arc, geometry,
                    self.retract_scene, field['hinge'][local_rows], fsm.panel_body_idx,
                    self.joint_limits, self.arm_joint_ids,
                    tuple(v[local_rows].double() for v in goal_reference),
                    fsm.push_comfort_reach_radius[rr], fsm.push_target_angular_speed[rr], fsm.dt)
                for key, value in certified.pop('diagnostics', {}).items():
                    if key not in continuation_diagnostics:
                        continuation_diagnostics[key] = value.new_zeros(len(rows))
                    continuation_diagnostics[key][local_rows] = value
                return certified
            finally:
                self.retract_scene.update(device_state)

        from gr00t.rl.auto_open.pull_continuation_cache import PullContinuationWitnesses
        witnesses = PullContinuationWitnesses(len(rows), rows.device, continuation)
        result = plan_insertion(self.pull_geometry, device_state, rows,
            dict(zip(('height_m', 'insertion_m'), draws.unbind(-1))),
            self.retract_scene, self.arm_joint_ids, self.joint_limits,
            frame_edge_m=fsm.pull_frame_edge[rows], wall_front_m=fsm.pull_wall_front[rows],
            hardware_height_bounds=fsm.pull_hardware_z[rows], config=fsm.pull_panel_config,
            goal_reference=goal_reference, dt=fsm.dt, goal_acceptor=witnesses,
            wall_checker=wall_checker, contact_panel=contact_panel,
            precomputed_targets=targets, panel_index=fsm.panel_body_idx)
        diagnostics = result.setdefault('diagnostics', {})
        diagnostics['linear_sequence_valid'] = sequence['valid']
        diagnostics['pointwise_field_valid'] = field['valid']
        diagnostics.update({'pry_'+key:value for key,value in continuation_diagnostics.items()})
        for key in ('yaw_deg', 'slope_deg_per_door_deg', 'tested_lines'):
            if key in sequence:
                diagnostics['selected_line_' + key] = sequence[key]
        result['pointwise_precomputation_valid'] = field['valid']
        result['pry_plan'] = witnesses.result()
        result['valid'] &= result['pry_plan']['valid']
        return result

    def plan_first_pull_insert(self, fsm, device_state, rows, *, contact_panel=False):
        if not contact_panel:
            fsm.pull_cycle[rows] += 1
        if hasattr(self, 'pull_open_cache'):
            self.pull_open_cache['valid'][rows] = False
        result = self._plan_gap_insert(fsm, device_state, rows, contact_panel=contact_panel)
        if 'pry_plan' in result:
            self._store_pull_open(fsm, rows, result['pry_plan'], result['valid'])
        valid = result['valid']
        fsm.record_acceptance(self.Stage.INSERT_INTO_DOOR_GAP, rows, {
            'collision_free_horizontal_goal_exists':
                (result['candidate_feasible'].any(-1), result['candidate_feasible'].sum(-1), '>=', 1),
            'shared_ee_route_exists': (valid, valid.to(torch.int32), '>=', 1)})
        if contact_panel:
            goals_exist = result['candidate_feasible'].any(-1)
            fsm.fail(rows[~valid & ~goals_exist], 50)
            fsm.fail(rows[~valid & goals_exist], 49)
        else:
            fsm.fail(rows[~valid], 45)
        fsm.install_pull_insert_tensor(rows[valid], result['positions'][valid],
            result['orientations'][valid], result['lengths'][valid], result['contact_point'][valid],
            result['orientation'][valid], result['face_offset_local'][valid], endpoint=result['endpoint'][valid])
        fsm.record_pull_cycle(rows, dict(cycle=fsm.pull_cycle[rows].clone(),
            shared_ee_planning=True, pointwise_collision_checked=True,
            candidate_feasible=result['candidate_feasible'], selected_attempt=result['selected'],
            endpoint_world_m=result['endpoint'], orientation_world_wxyz=result['orientation'],
            contact_panel=contact_panel, search_diagnostics=result.get('diagnostics',{})))
        from gr00t.rl.data_collection.planning import record_trajectory
        record_trajectory(rows=rows, label='pull_insert', channels={
            'ee_position_world_m':result['positions'], 'ee_orientation_world_wxyz':result['orientations']},
            lengths=result['lengths'], accepted=valid)
        self._record_stats('pull_panel_insertion' if contact_panel else 'first_pull_insert', len(rows), (~valid).sum())

    def plan_pull_insert(self, fsm, device_state, rows):
        if not len(rows):
            return
        first = fsm.pull_cycle[rows] == 0
        if first.any():
            self.plan_first_pull_insert(fsm, device_state, rows[first])
        later = rows[~first]
        if len(later):
            self.plan_first_pull_insert(fsm, device_state, later, contact_panel=True)

    def finalize_diagnostics(self):
        """Materialize device diagnostics only after simulation has ended."""
        self.finalize_gpu_stage_diagnostics()
        for label, rows, quantities in self.path_diagnostics:
            values = {name: value.detach().cpu().tolist() if torch.is_tensor(value) else value
                      for name, value in quantities.items()}
            for index, env_id in enumerate(rows.detach().cpu().tolist()):
                self.controllers[env_id].last_acceptance_diagnostics[f"{label}_inverse"] = {
                    name: value[index] if torch.is_tensor(quantities[name]) and quantities[name].ndim else value
                    for name, value in values.items()
                }
        errors = self.stats["errors"]
        if isinstance(errors, torch.Tensor):
            self.stats["errors"] = int(errors.item())
