"""Pick stage-entry planners; the shared runtime owns policy/physics stepping."""

import copy

import torch

from gr00t.rl.robot_control.precision import command_tensor, planning_tensor

from gr00t.rl.pick.task_config import APPROACH_ARRIVAL
from gr00t.rl.robot_control.motion_math import _quat_multiply
from gr00t.rl.robot_control.planning_geometry import _quat_rotate
from gr00t.rl.robot_control.stages import StagePlanningEvents
from gr00t.rl.pick.approach_collision import plan_pick_approach
from gr00t.rl.pick.basket_geometry import BasketGeometryBatch
from gr00t.rl.scene.batched_geometry import BatchedSceneGeometry
from gr00t.rl.pick.gaze import plan_approach_gaze_batch
from gr00t.rl.pick.grasp_rules import placement_profile
from gr00t.rl.pick.rule_grasp import plan_rule_grasp
from gr00t.rl.pick.straight_insertion import plan_straight_insertion
from gr00t.rl.pick.stages import PickStage
from gr00t.rl.pick.whole_body_reachability import validate_pick_pose_path


class EpisodeEnvironmentView:
    """A stage planner's row view, never a separate simulator or policy runner."""

    def __init__(self, env, row, state, *, distractor_count):
        self.batch, self.row, self.state = env, row, state
        self.num_envs = 1
        self.distractor_count = distractor_count
        self.gripper_control_options = dict(env.gripper_control_options)

    def __getattr__(self, name):
        value = getattr(self.batch, name)
        if name in ("robot", "pick_object"):
            return _AssetRow(value, self.row)
        if name == "pick_distractors":
            return [_AssetRow(item, self.row) for item in value[: self.distractor_count]]
        if torch.is_tensor(value) and name not in (
            "arm_joint_ids",
            "gripper_joint_ids",
            "dof_pos_limits",
            "pick_arm_joint_limits",
        ):
            if value.ndim and value.shape[0] == self.batch.num_envs:
                return value[self.row : self.row + 1]
        return value

    def get_control_state(self):
        state = {
            name: value[self.row : self.row + 1]
            if torch.is_tensor(value) and value.ndim and value.shape[0] == self.batch.num_envs
            else value
            for name, value in self.state.items()
        }
        state["distractor_states"] = state["distractor_states"][:, : self.distractor_count]
        return state

    def get_goal_reference_origin(self):
        return self.batch.get_goal_reference_origin()[self.row : self.row + 1]

    def get_goal_reference_quat(self):
        return self.batch.get_goal_reference_quat()[self.row : self.row + 1]

    def get_goal_center_offset_local(self):
        return self.batch.get_goal_center_offset_local()[self.row : self.row + 1]


class _DataRow:
    def __init__(self, data, row):
        self.source, self.row = data, row

    def __getattr__(self, name):
        value = getattr(self.source, name)
        return value[self.row : self.row + 1] if torch.is_tensor(value) and value.ndim else value


class _AssetRow:
    def __init__(self, asset, row):
        self.source, self.row = asset, row
        self.data = _DataRow(asset.data, row)

    def write_root_state_to_sim(self, state, env_ids=None):
        ids = torch.tensor([self.row], device=state.device)
        self.source.write_root_state_to_sim(state, env_ids=ids)


def episode_in_world(episode, origin):
    result = copy.deepcopy(episode)
    from gr00t.rl.robot_control.tensor_metadata import to_host

    offset = to_host(origin) if torch.is_tensor(origin) else origin
    for descriptor in (
        result,
        *result.get("distractors", []),
        *([result["external_support"]] if "external_support" in result else []),
    ):
        descriptor["object_position"] = [
            a + b for a, b in zip(descriptor["object_position"], offset)
        ]
        descriptor["support_z"] += offset[2]
    for name in ("base_xy", "station_xy"):
        result[name] = [a + b for a, b in zip(result[name], offset[:2])]
    result["batch_scene_origin_m"] = offset
    return result


class TensorPickPlanningCoordinator(StagePlanningEvents):
    planning_target_stages = {
        "plan_approach": "APPROACH_OBJECT",
        "plan_move_to_grasp": "MOVE_TO_GRASP",
        "begin_axial_insert": "AXIAL_INSERT",
        "plan_axial_insert": "AXIAL_INSERT",
        "begin_external_close": "GRASP_OBJECT",
        "plan_lift": "LIFT_OBJECT",
        "retry_pick": "MOVE_TO_GRASP",
        "plan_place": "MOVE_TO_PLACE",
        "plan_placement_withdrawal": "RETRACT_AFTER_PLACE",
        "plan_reset_clearance": "CLEAR_FOR_RESET",
    }

    planning_events = {
        "move_to_grasp_plan": "plan_move_to_grasp",
        "axial_insert_plan": "begin_axial_insert",
        "axial_insert_motion_plan": "plan_axial_insert",
        "grasp_object_plan": "begin_external_close",
        "lift_object_plan": "plan_lift",
        "retry_pick_plan": "retry_pick",
        "approach_object_plan": "plan_approach",
        "prepare_basket_plan": "plan_transfer_preset",
        "transfer_preset_plan": "plan_transfer_preset",
        "move_to_place_plan": "plan_place",
        "release_object_plan": None,
        "retract_after_place_plan": "plan_placement_withdrawal",
        "clear_for_reset_plan": "plan_reset_clearance",
        "close_after_place_plan": None,
        "return_middle_plan": "plan_transfer_preset",
    }

    def __init__(self, controllers):
        self.controllers = controllers
        self.planning_events = dict(type(self).planning_events)
        self.external_geometry = getattr(controllers[0].geometry, "external_geometry_factory", None)
        self.carry_geometry = (
            self.external_geometry.geometry if self.external_geometry is not None else None
        )
        self.basket_geometry = getattr(controllers[0].geometry, "basket_geometry_factory", None)
        self.carry_diagnostics = []
        self.grasp_metadata = None

    def _install_arm_path(
        self,
        fsm,
        state,
        rows,
        positions,
        orientations,
        lengths,
        *,
        label,
        roots=None,
        joints=None,
        inherited_until_z=None,
        physical_positions=None,
    ):
        """The sole publication gate for precomputed pick command trajectories."""
        from gr00t.rl.robot_control.precision import command_pose_path

        positions, orientations, physical_positions = command_pose_path(
            positions, orientations, physical_positions)
        if physical_positions is not None:
            physical_positions = command_tensor(physical_positions)
        live = fsm.stage[rows] != int(PickStage.FAILURE)
        accepted = torch.zeros(len(rows), device=rows.device, dtype=torch.bool)
        selected = rows[live]
        if not len(selected):
            return accepted
        if label in ('open_hold', 'axial_extension'):
            if label == 'open_hold':
                fsm.hold_ee_target(state, selected)
            else:
                fsm.arm_path.install_tensor(selected, positions[live], orientations[live], lengths[live])
                fsm.hold_physical_ready[selected] = False
            accepted[live] = True
            return accepted
        env = fsm.env
        feedback_options = {}
        if label == "place":
            feedback_options["feedback_ground_z"] = fsm.command_compensation.ground_z[selected]
            endpoint = (lengths[live] - 1).clamp_min(0).long()
            owner = torch.arange(len(selected), device=selected.device)
            feedback_options["descent_target_z"] = positions[live][owner, endpoint, 2]
        if label in (
            "lift",
            "approach_gaze",
            "pregrasp",
            "place",
            "place_withdrawal",
        ):
            feedback_options["start_residual_fade_m"] = 0.05
        valid, diagnostics = validate_pick_pose_path(
            positions[live],
            orientations[live],
            lengths[live],
            state["root_states"][selected] if roots is None else roots[live],
            state["dof_pos"][selected][:, env.arm_joint_ids] if joints is None else joints[live],
            env.dof_pos_limits[env.arm_joint_ids],
            **(
                {"inherited_until_z": inherited_until_z[live]}
                if inherited_until_z is not None
                else {}
            ),
            **(
                {"physical_positions": physical_positions[live]}
                if physical_positions is not None
                else {}
            ),
            **feedback_options,
        )
        from gr00t.rl.data_collection.planning import record_trajectory
        record_trajectory(rows=selected, label=label, channels={
            "ee_position_world_m": positions[live], "ee_orientation_world_wxyz": orientations[live]},
            lengths=lengths[live], accepted=valid)
        fsm.fail(selected[~valid], 17)
        if label == 'approach_gaze':
            accepted_rows=selected[valid]
            width=positions.shape[1]
            fsm.coupled_approach_ee.install_plan(accepted_rows,
                fsm.base_path.poses[accepted_rows,:width],fsm.command_compensation.ground_z[accepted_rows],
                fsm.env.get_goal_center_offset_local()[accepted_rows],
                positions[live][valid],orientations[live][valid],lengths[live][valid])
        else:
            fsm.arm_path.install_tensor(
                selected[valid], positions[live][valid], orientations[live][valid], lengths[live][valid]
            )
        fsm.hold_physical_ready[selected[valid]] = False
        accepted[live] = valid
        if label in ('pregrasp', 'place', 'place_withdrawal', 'approach_gaze'):
            fsm.restart_motion_observation(selected[valid])
        self.carry_diagnostics.append(
            (selected.clone(), "trajectory_reachability." + label, valid, diagnostics)
        )
        return accepted

    def _external_scene_geometry(self, state=None):
        if getattr(self.controllers[0], "basket", None) is not None:
            if self.basket_geometry is None:
                self.basket_geometry = BasketGeometryBatch(self.controllers)
            self.carry_geometry = (
                self.basket_geometry.update(state)
                if state is not None
                else self.basket_geometry.geometry
            )
            return self.carry_geometry
        factory = getattr(self, "external_geometry", None)
        if factory is not None:
            self.carry_geometry = factory.geometry if state is None else factory.update(state)
        elif self.carry_geometry is None:
            self.carry_geometry = BatchedSceneGeometry.from_views(
                [c.geometry for c in self.controllers]
            )
        return self.carry_geometry

    def plan_transfer_preset(self, fsm, state, rows):
        from gr00t.rl.pick.transfer import JOINT_STAGES, plan_preset_batch

        runtime = fsm.transfer
        for stage in JOINT_STAGES:
            selected = rows[fsm.stage[rows] == int(stage)]
            if not len(selected):
                continue
            carrying = stage == PickStage.TRANSFER_PRESET
            local = {
                key: state[key][selected]
                for key in ("root_states", "ee_pos", "ee_orn", "object_state")
            }
            local["arm_joint_positions"] = state["dof_pos"][selected][:, fsm.env.arm_joint_ids]
            goal = runtime.preset(selected, stage)
            commands, path, valid, report = plan_preset_batch(
                local,
                goal,
                self.controllers[0].limits,
                self.controllers[0].collision,
                None,  # Deployment preset planning only reads its pinned URDF.
                float(fsm.env.dt),
                points=runtime.points[selected],
                mask=runtime.point_mask[selected],
                aperture=-state["dof_pos"][selected, fsm.env.gripper_joint_ids[0]],
                carrying=carrying,
                capacity=fsm.arm_path.capacity,
                physical_limits=runtime.physical_limits,
                allow_goal_adjustment=carrying,
            )
            from gr00t.rl.data_collection.planning import record_trajectory
            record_trajectory(rows=selected, label=stage.name, channels={"arm_joints_rad": commands,
                              "ee_position_world_m": path[0], "ee_orientation_world_wxyz": path[1]},
                              lengths=path[2], accepted=valid)
            overflow = report["trajectory_capacity_exceeded"]
            fsm.fail(selected[overflow], 20)
            fsm.fail(selected[~valid & ~overflow], 21)
            accepted = selected[valid]
            fsm.arm_path.install_tensor(accepted, path[0][valid], path[1][valid], path[2][valid])
            runtime.joint_paths[accepted] = command_tensor(commands[valid])
            runtime.joint_goal[accepted] = command_tensor(commands[valid, -1])
            self.carry_diagnostics.append((selected.clone(), stage.name.lower(), valid, report))

    def plan_placement_withdrawal(self, fsm, state, rows):
        from gr00t.rl.pick.placement_exit import plan_withdrawal

        reference_state = dict(state)
        from gr00t.rl.robot_control.ee_commands import ee_contact_origin
        reference_state.update(ee_contact_origin(state,fsm.rows))
        reference_state['ee_pos'], reference_state['ee_orn'] = fsm.ee_path_start(state, fsm.rows)
        path, valid, report = plan_withdrawal(fsm.transfer, self, reference_state, rows)
        fsm.fail(rows[~valid], 22)
        accepted = self._install_arm_path(fsm, state, rows, *path, label="place_withdrawal")
        self.carry_diagnostics.append((rows.clone(), "place_withdrawal", accepted, report))

    def plan_reset_clearance(self, fsm, state, rows):
        from gr00t.rl.pick.placement_exit import install_reset_clearance

        install_reset_clearance(fsm.transfer, self, state, rows)

    def plan_place(self, fsm, state, rows):
        from gr00t.rl.pick.transfer import plan_place_batch

        if not len(rows):
            return
        path, valid, report = plan_place_batch(fsm.transfer, self, state, rows)
        fsm.fail(rows[~valid], 22)
        published = self._install_arm_path(fsm, state, rows, *path, label="place")
        self.carry_diagnostics.append((rows.clone(), "place", published, report))

    def plan_move_to_grasp(self, fsm, state, rows):
        if not len(rows):
            return
        if self.grasp_metadata is None:
            self._cache_grasp_metadata(fsm)
        eligible, hulls, hull_mask = self.grasp_metadata
        fsm.fail(rows[~eligible[rows]], 13)
        rows = rows[eligible[rows]]
        if not len(rows):
            return
        fsm.target[rows] = state["object_state"][rows, :3]
        fsm.initial_object_z[rows] = state["object_state"][rows, 2]
        retry = fsm.stage_entry_from[rows] == int(PickStage.MOVE_TO_GRASP)
        fsm.grasp_retries[rows] = torch.where(retry, fsm.grasp_retries[rows] + 1, 0)
        fsm.awaiting_axial_open[rows] = False
        fsm.axial_motion_started[rows] = False
        fsm.axial_phase[rows] = 0
        self._external_scene_geometry(state)
        local = {
            key: state[key][rows]
            for key in ("root_states", "ee_pos", "ee_orn", "object_state", "dof_pos")
        }
        ground = state["ee_pos"].new_tensor(
            [c.episode.get("batch_scene_origin_m", [0, 0, 0])[2] for c in self.controllers]
        )[rows]
        previous_end = (fsm.arm_path.length[rows] - 1).clamp_min(0).long()
        previous_error = (local["ee_pos"] - fsm.arm_path.world_at(rows, previous_end)[0]).norm(dim=-1)
        from gr00t.rl.robot_control.ee_commands import ee_contact_origin
        local.update(ee_contact_origin(state,rows))
        local['ee_pos'], local['ee_orn'] = fsm.ee_path_start(state, rows)
        transit_geometry = None
        target_geometry = None
        factory = (
            self.basket_geometry
            if fsm.basket is not None
            else getattr(self, "external_geometry", None)
        )
        if factory is not None:
            transit_geometry, target_geometry = factory.with_target(state)
            transit_geometry = transit_geometry.select(rows)
            target_geometry = target_geometry.select(rows)
        local["arm_joint_positions"] = local["dof_pos"][:, fsm.env.arm_joint_ids]
        if fsm.basket is None:
            # Alignment may follow a stationary drop wait without an approach.
            # Refresh this shared input from the current, settled object pose.
            profile = self.current_approach_profile(fsm, state, rows)
            fsm.support_z[rows] = (profile['object_top_above_ground_m']
                                  - profile['object_height_m'] + ground)
            local['support_z'] = fsm.support_z[rows]
        from gr00t.rl.data_collection.planning import recording_rows
        with recording_rows(rows):
            path, diagnostics = plan_rule_grasp(
                local,
                hulls[rows],
                hull_mask[rows],
                ground,
                self.controllers[0].limits,
                self.controllers[0].collision,
                self.carry_geometry.select(rows),
                float(fsm.env.dt),
                capacity=fsm.arm_path.capacity,
                force_top_down=fsm.basket is not None,
                target_geometry=target_geometry,
                **({"transit_geometry": transit_geometry} if transit_geometry is not None else {}),
            )
        diagnostics.update(
            execution_entry_is_retry=retry,
            entry_previous_goal_error_m=previous_error,
            entry_base_position_world=local["root_states"][:, :3],
            grasp_retry_index=fsm.grasp_retries[rows].clone(),
        )
        fsm.hold_xy[rows] = local["root_states"][:, :2]
        w, x, y, z = local["root_states"][:, 3:7].unbind(-1)
        fsm.hold_yaw[rows] = torch.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
        from gr00t.rl.pick.insertion import nominal_insertion_direction
        fsm.axial_translation_axis[rows] = command_tensor(fsm.motion_frame.vector(rows, nominal_insertion_direction(diagnostics['pregrasp_orientation_world_wxyz'])))
        fsm.axial_start[rows] = command_tensor(fsm.motion_frame.point(rows, path[0][torch.arange(len(rows),device=rows.device),(path[2]-1).long()]))
        fsm.axial_orientation[rows] = command_tensor(fsm.motion_frame.orientation(rows, diagnostics['pregrasp_orientation_world_wxyz']))
        fsm.axial_reference_object[rows] = fsm.motion_frame.rigid_state(rows, state['object_state'][rows])
        fsm.axial_reference_root[rows] = fsm.motion_frame.rigid_state(rows, state['root_states'][rows])
        fsm.axial_reference_ready[rows] = True
        fsm.preclose_recovery.begin(
            rows, dict(object_state=fsm.axial_reference_object[rows]), hulls, hull_mask,
            fsm.axial_orientation[rows], fsm.axial_translation_axis[rows],
            target_topology=self.grasp_edges)
        route_found = diagnostics.get("transit_collision_free_route_found")
        if route_found is not None:
            fsm.fail(rows[~route_found], 18)
        published = self._install_arm_path(fsm, state, rows, *path, label="pregrasp")
        fsm.pregrasp_tilt_ready[rows] = False
        if fsm.basket is not None:
            # These are geometry references, not published controller targets.
            anchor = planning_tensor(diagnostics.get('pregrasp_target_center_world_m', local['object_state'][:,:3]))
            root = planning_tensor(local['root_states'])
            inverse = root[:,3:7].clone(); inverse[:,1:] *= -1
            fsm.pregrasp_anchor_body[rows] = _quat_rotate(inverse, anchor-root[:,:3])
            fsm.pregrasp_anchor_native[rows] = fsm.motion_frame.point(rows, anchor)
            fsm.pregrasp_tilt_ready[rows] = published
        fsm.stage_steps[rows] = 0
        fsm.settled[rows] = 0
        fsm.grasp_retry_steps[rows] = 0
        fsm.arm_stability.clear(rows)
        # Clear old tracking/low-height biases inherited from a prior attempt.
        # Basket pregrasp tilt compensation above uses separate anchor buffers.
        fsm.restart_motion_observation(rows)
        self.carry_diagnostics.append((rows.clone(), "grasp", published, diagnostics))

    def begin_axial_insert(self, fsm, state, rows):
        """Hold the inherited complete EE command while the jaws open."""
        if not len(rows):
            return
        position, orientation = fsm.ee_path_start(state, rows)
        fsm.axial_physical_path.clear(rows)
        # The reached command includes pregrasp tracking/tilt compensation.
        # Use it for both opening hold and subsequent insertion planning.
        physical = fsm.physical_path_start(state, rows)
        fsm.axial_start[rows] = command_tensor(fsm.motion_frame.point(rows, physical))
        fsm.axial_orientation[rows] = command_tensor(fsm.motion_frame.orientation(rows, orientation))
        fsm.axial_reference_object[rows] = fsm.motion_frame.rigid_state(rows, state['object_state'][rows])
        fsm.axial_reference_root[rows] = fsm.motion_frame.rigid_state(rows, state['root_states'][rows])
        fsm.axial_reference_ready[rows] = True
        fsm.pregrasp_tilt_ready[rows] = False
        fsm.axial_open_angle[rows] = torch.pi/3
        fsm.axial_open_previous[rows] = -state['dof_pos'][rows, fsm.env.gripper_joint_ids[0]]
        fsm.axial_open_still_time[rows] = 0
        self._install_arm_path(
            fsm,
            state,
            rows,
            position[:, None],
            orientation[:, None],
            torch.ones(len(rows), device=rows.device, dtype=torch.long),
            label="open_hold",
        )
        fsm.arm_stability.clear(rows)

    def plan_axial_insert(self, fsm, state, rows):
        if not len(rows):
            return
        if self.grasp_metadata is None:
            self._cache_grasp_metadata(fsm)
        _, hulls, hull_mask = self.grasp_metadata
        local = {
            key: state[key][rows]
            for key in ("root_states", "ee_pos", "ee_orn", "object_state", "dof_pos")
        }
        # Feedback must recover the chosen ideal line, never redefine it from drift.
        from gr00t.rl.robot_control.ee_commands import ee_contact_origin
        local.update(ee_contact_origin(state,rows))
        local['ee_pos'], local['ee_orn'] = fsm.ee_path_start(state, rows)
        ready = fsm.axial_reference_ready[rows]
        local['ee_pos'] = torch.where(ready[:,None],fsm.motion_frame.point(rows, fsm.axial_start[rows], to_world=True),local['ee_pos'])
        local['ee_orn'] = torch.where(ready[:,None],fsm.motion_frame.orientation(rows, fsm.axial_orientation[rows], to_world=True),local['ee_orn'])
        local['object_state'] = torch.where(ready[:,None],fsm.motion_frame.rigid_state(rows, fsm.axial_reference_object[rows], to_world=True),local['object_state'])
        local['root_states'] = torch.where(ready[:,None],fsm.motion_frame.rigid_state(rows, fsm.axial_reference_root[rows], to_world=True),local['root_states'])
        object_points = _quat_rotate(local['object_state'][:,None,3:7], hulls[rows])
        fsm.support_z[rows] = local['object_state'][:,2]+object_points[...,2].masked_fill(~hull_mask[rows],torch.inf).amin(-1)
        local['support_z'] = fsm.support_z[rows]
        from gr00t.rl.pick.insertion import nominal_insertion_direction
        chosen_axis = fsm.motion_frame.vector(rows, fsm.axial_translation_axis[rows], to_world=True)
        local['insertion_axis_world'] = torch.where((chosen_axis.norm(dim=-1)>0)[:,None],chosen_axis,nominal_insertion_direction(local['ee_orn']))
        if fsm.basket is not None:
            local['insertion_axis_world'][:] = local['ee_pos'].new_tensor([0,0,-1])
            roots = local['root_states']
            normal = _quat_rotate(roots[:,3:7], roots.new_tensor([0,0,1]))
            point = fsm.basket.floor_upper.to(roots).expand(len(rows),-1).clone()
            point[:,:2] = 0
            local['support_point_world'] = roots[:,:3]+_quat_rotate(roots[:,3:7],point)
            local['support_normal_world'] = normal
        self._external_scene_geometry(state)
        factory = self.basket_geometry if fsm.basket is not None else self.external_geometry
        target_geometry = factory.with_target(state)[1]
        from gr00t.rl.pick.scene_object_geometry import bind_rigid_frames
        insertion_target = target_geometry.select(rows)
        bind_rigid_frames(insertion_target,local['object_state'][:,:3],local['object_state'][:,3:7])
        path, diagnostics = plan_straight_insertion(
            local,hulls[rows],hull_mask[rows],float(fsm.env.dt),capacity=fsm.arm_path.capacity,
            collision=self.controllers[0].collision,target_geometry=insertion_target,
        )
        fsm.fail(rows[~diagnostics['depth_search_found']], 25)
        fsm.closing_hulls, fsm.closing_hull_mask = hulls, hull_mask
        fsm.axial_translation_axis[rows] = command_tensor(fsm.motion_frame.vector(rows, diagnostics['insertion_axis_world']))
        fsm.axial_goal[rows] = command_tensor(fsm.motion_frame.point(rows, diagnostics['grasp_goal_world_m']))
        fsm.axial_orientation[rows] = command_tensor(fsm.motion_frame.orientation(rows, diagnostics['grasp_orientation_world_wxyz']))
        fsm.axial_phase[rows] = 2
        fsm.axial_motion_started[rows] = True
        fsm.cartesian_execution.restart(rows)
        # Plan geometry on the inherited physical line. The independently
        # published command retains its full starting correction and releases
        # it over the existing continuation prefix, never redefining the line.
        from gr00t.rl.robot_control.path_acceptance import prefix_weight
        start_command, _ = fsm.ee_path_start(state, rows)
        opening_command, _ = fsm.arm_path.current(rows, advance=False)
        start_command = torch.where(ready[:, None], opening_command, start_command)
        weight = prefix_weight(path[0], path[1])
        command_positions = path[0] + weight[..., None] * (start_command-path[0][:, 0])[:, None]
        published = self._install_arm_path(
            fsm,state,rows,command_positions,path[1],path[2],label='axial_extension')
        fsm.axial_physical_path.install_tensor(rows[published], path[0][published],
                                               path[1][published], path[2][published])
        # Jaw opening and line motion share the same AXIAL_INSERT budget.
        fsm.settled[rows] = 0
        fsm.arm_stability.clear(rows)
        self.carry_diagnostics.append((rows.clone(),'axial_insertion',published,diagnostics))

    def begin_external_close(self, fsm, state, rows):
        if not len(rows):
            return
        # Retain the physical insertion reference; command bias is separate.
        fsm.closing_feedback.begin(rows, -state["dof_pos"][rows, fsm.env.gripper_joint_ids[0]])
        fsm.arm_stability.clear(rows)
        fsm.object_stability.clear(rows)

    def _cache_grasp_metadata(self, fsm):
        """Upload immutable asset metadata once; stage geometry remains device-side."""

        eligible = torch.tensor(
            [c.object_support_points is not None for c in self.controllers],
            device=fsm.device,
        )
        from gr00t.rl.pick.tensor_rows import pad_device_rows

        empty = fsm.target.new_empty(0, 3)
        hulls, mask = pad_device_rows(
            [
                c.object_support_points if c.object_support_points is not None else empty
                for c in self.controllers
            ],
            fill=torch.nan,
        )
        from gr00t.rl.pick.grasp_band import target_edges
        self.grasp_edges = target_edges(hulls, mask)
        self.grasp_metadata = eligible, hulls, mask

    def plan_lift(self, fsm, state, rows):
        if not len(rows):
            return
        local = {k: state[k][rows] for k in ("ee_pos", "ee_orn", "object_state")}
        command, orientation = fsm.ee_path_start(state, rows)
        physical = fsm.physical_path_start(state, rows)
        if fsm.basket is not None:
            physical[:, :2] = command[:, :2]
        lift_origin_z = torch.maximum(fsm.initial_object_z[rows], local["object_state"][:, 2])
        minimum_height = lift_origin_z + fsm.min_lift_m[rows]
        from gr00t.rl.pick.lift_routes import plan_reachable_lift
        from gr00t.rl.utils.b2z1_asset import read_arm_mount

        root = state["root_states"][rows]
        mount = root[:, :3] + _quat_rotate(root[:, 3:7], root.new_tensor(read_arm_mount()[0]))
        local["root_states"] = root
        local["arm_joint_positions"] = state["dof_pos"][rows][:, fsm.env.arm_joint_ids]
        local["arm_joint_limits"] = fsm.env.dof_pos_limits[fsm.env.arm_joint_ids]
        local["gripper_aperture"] = -state["dof_pos"][rows, fsm.env.gripper_joint_ids[0]]
        if self.grasp_metadata is None:
            self._cache_grasp_metadata(fsm)
        _, support, support_mask = self.grasp_metadata
        path, intended, diagnostics = plan_reachable_lift(
            local,
            command,
            physical,
            orientation,
            fsm.command_compensation.ground_z[rows],
            float(fsm.env.dt),
            toward_mount=mount[:, :2] - command[:, :2],
            minimum_object_height=minimum_height,
            capacity=fsm.arm_path.capacity,
            collision=self.controllers[0].collision,
            geometry=lambda: self._external_scene_geometry(state).select(rows),
            object_points=support[rows],
            object_mask=support_mask[rows],
            external_feedback=fsm.basket is None,
        )
        from gr00t.rl.robot_control.precision import command_pose_path

        command_p, command_q, intended = command_pose_path(path[0], path[1], intended)
        intended = command_tensor(intended)
        path = (command_p, command_q, path[2])
        too_long = diagnostics["trajectory_capacity_exceeded"]
        fsm.fail(rows[too_long], 20)
        fsm.fail(rows[~diagnostics["lift_route_search_found"] & ~too_long], 24)
        published = self._install_arm_path(
            fsm,
            state,
            rows,
            *path,
            label="lift",
            inherited_until_z=fsm.command_compensation.ground_z[rows] + 0.30,
            physical_positions=intended if fsm.basket is None else None,
        )
        fsm.lift_physical_path.install_tensor(rows, intended, path[1], path[2])
        fsm.initial_object_z[rows] = lift_origin_z
        diagnostics["acceptance_lift_origin_world_z_m"] = lift_origin_z.clone()
        inverse = local["ee_orn"].clone()
        inverse[:, 1:] *= -1
        fsm.grasp_object_relative[rows] = _quat_rotate(
            inverse, local["object_state"][:, :3] - local["ee_pos"]
        )
        fsm.drop_steps[rows] = 0
        self.carry_diagnostics.append((rows.clone(), "lift", published, diagnostics))

    def current_approach_profile(self, fsm, state, rows):
        if self.grasp_metadata is None:
            self._cache_grasp_metadata(fsm)
        _, hulls, mask = self.grasp_metadata
        return placement_profile(
            hulls[rows],mask[rows],state['object_state'][rows,:3],
            state['object_state'][rows,3:7],fsm.command_compensation.ground_z[rows])

    def retry_pick(self, fsm, state, rows):
        """Use the same station sampler and arrival bounds for a settled target."""
        if not len(rows):
            return
        rows = rows[fsm.mask(PickStage.LIFT_OBJECT)[rows]]
        if not len(rows):
            return
        if fsm.basket is not None:
            direct = rows
            walking = rows[:0]
        else:
            from gr00t.rl.pick.approach_station import approach_station
            profile = self.current_approach_profile(fsm,state,rows)
            permitted = profile['mode_available']
            fsm.fail(rows[~permitted],15)
            rows = rows[permitted]
            if not len(rows):
                return
            profile = {key:value[permitted] for key,value in profile.items()}
            roots = state['root_states'][rows]
            w,x,y,z = roots[:,3:7].unbind(-1)
            yaw = torch.atan2(2*(w*z+x*y),1-2*(y*y+z*z))
            support = profile['object_top_above_ground_m']-profile['object_height_m']
            seeds = torch.tensor([c.episode['seed'] for c in self.controllers],device=fsm.device)[rows]
            station, _ = approach_station(
                roots[:,:2],state['object_state'][rows,:2],support,seeds,
                self.controllers[0].collision.base_outline_points)
            distance = (roots[:,:2]-station[:,:2]).norm(dim=-1)
            yaw_error = station[:,2]-yaw
            yaw_error = torch.atan2(yaw_error.sin(),yaw_error.cos()).abs()
            arrived = ((distance < APPROACH_ARRIVAL.outer_distance_m)
                       & (yaw_error < APPROACH_ARRIVAL.outer_yaw_rad)
                       & fsm.base_stability_confirmed[rows])
            direct,walking = rows[arrived],rows[~arrived]
            self.carry_diagnostics.append((rows.clone(),'lift_retry',permitted.new_ones(len(rows)),dict(
                direct_to_alignment=arrived,station_world=station,
                base_distance_m=distance,base_yaw_error_rad=yaw_error,
                base_stable=fsm.base_stability_confirmed[rows].clone(),
                object_pose_world=state['object_state'][rows,:7].clone())))
        if len(direct):
            fsm.transition(direct,PickStage.MOVE_TO_GRASP)
            self.execute_plan("plan_move_to_grasp",fsm,state,direct)
        if len(walking):
            fsm.transition(walking,PickStage.APPROACH_OBJECT)
            self.execute_plan("plan_approach",fsm,state,walking)

    def plan_approach(self, fsm, state, rows):
        if not len(rows):
            return
        to_external_place = getattr(fsm, "start_held", False) or (fsm.basket is not None and fsm.place_enabled)
        if to_external_place:
            # Walk to the fixed placement region before reaching into the basket.
            # The carried object's current height is not an external grasp gate.
            descriptors = [c.episode["external_support"] for c in self.controllers]
            target = state["object_state"].new_tensor(
                [item["object_position"] for item in descriptors]
            )[rows]
            support = state["object_state"].new_tensor(
                [item["support_z"] for item in descriptors]
            )[rows] - fsm.command_compensation.ground_z[rows]
            profile = {}
            allowed = torch.ones(len(rows), device=rows.device, dtype=torch.bool)
        else:
            profile = self.current_approach_profile(fsm,state,rows)
            allowed = profile["mode_available"]
            target = state["object_state"][rows, :3]
            support = profile["object_top_above_ground_m"] - profile["object_height_m"]
        fsm.fail(rows[~allowed], 15)
        rows = rows[allowed]
        if not len(rows):
            return
        target, support = target[allowed], support[allowed]
        profile = {k: v[allowed] for k, v in profile.items()}
        roots = state["root_states"][rows]
        fsm.support_z[rows] = support + fsm.command_compensation.ground_z[rows]
        seeds = torch.tensor([c.episode["seed"] for c in self.controllers], device=fsm.device)[rows]
        w, x, y, z = roots[:, 3:7].unbind(-1)
        yaw = torch.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
        start_pose = torch.cat((roots[:, :2], yaw[:, None]), -1)
        geometry = self._external_scene_geometry(state)
        factory = getattr(self, "external_geometry", None)
        if factory is not None and not to_external_place:
            geometry, _ = factory.with_target(state)
        route_options = {}
        if getattr(fsm, "start_held", False):
            points, mask = fsm.transfer.points, fsm.transfer.point_mask
            lower = points.masked_fill(~mask[..., None], torch.inf).amin(1)
            upper = points.masked_fill(~mask[..., None], -torch.inf).amax(1)
            signs = points.new_tensor([[x, y, z] for x in (0, 1) for y in (0, 1) for z in (0, 1)])
            corners = lower[:, None] + signs * (upper - lower)[:, None]
            obj = state["object_state"]
            carried = obj[:, None, :3] + _quat_rotate(obj[:, None, 3:7], corners)
            route_options["carried_corners"] = carried[:, None]
        destination, routes, route_valid, diagnostics = plan_pick_approach(
            fsm.env, state, geometry, fsm.command_compensation.ground_z, rows,
            start_pose, roots[:, :2], target[:, :2], support, seeds,
            self.controllers[0].collision.base_outline_points, **route_options,
        )
        diagnostics["approach_target_world_m"] = target.clone()
        diagnostics["approach_support_height_above_ground_m"] = support.clone()
        self.carry_diagnostics.append((rows.clone(), "approach_station", route_valid, diagnostics))
        fsm.fail(rows[~route_valid], 23)
        fsm.base_path.clear(rows[~route_valid])
        fsm.coupled_approach_ee.clear(rows[~route_valid])
        # Remove failures before later entry handlers, which may transition stages.
        roots, yaw, destination, routes = (value[route_valid] for value in (roots, yaw, destination, routes))
        rows = rows[route_valid]
        target, support = target[route_valid], support[route_valid]
        profile = {key: value[route_valid] for key, value in profile.items()}
        diagnostics = {key: value[route_valid] for key, value in diagnostics.items()}
        if not len(rows):
            return
        fsm.base_path.install(rows, start_pose[route_valid], routes, float(fsm.env.dt))
        fsm.hold_xy[rows] = destination[:, :2].to(fsm.hold_xy)
        fsm.hold_yaw[rows] = destination[:, 2].to(fsm.hold_yaw)
        fsm.approach_entry_pending[rows] = True
        fsm.begin_approach_arrival(state, rows)
        held = rows[fsm.approach_keep_arm[rows]]
        hold_position, hold_orientation = fsm.ee_path_start(state, held)
        if len(held):
            from gr00t.rl.robot_control.coupled_reference import compile_hi_reference
            ground=fsm.command_compensation.ground_z[held]
            center=fsm.env.get_goal_center_offset_local()[held]
            hp,hq=compile_hi_reference(fsm.base_path.poses[held,:1],ground,center,
                hold_position[:,None],hold_orientation[:,None])
            width=fsm.base_path.capacity
            fsm.coupled_approach_ee.install_tensor(held,hp.expand(-1,width,-1),hq.expand(-1,width,-1),
                fsm.base_path.length[held].clamp_min(1))
        count = int(fsm.base_path.length[rows].max())
        poses = fsm.base_path.poses[rows, :count]
        from gr00t.rl.data_collection.planning import record_trajectory
        record_trajectory(rows=rows, label="base_approach", channels={"base_pose_world_xy_yaw_rad": poses},
                          lengths=fsm.base_path.length[rows], accepted=torch.ones(len(rows), device=rows.device, dtype=torch.bool))
        if getattr(fsm, "start_held", False):
            fsm.approach_gaze_valid[rows] = True
            fsm.target[rows] = state["ee_pos"][rows].to(fsm.target)
            return  # Keep joint-mode carrying; the shared route checks arm and payload boxes.
        root_path = roots[:, None].expand(-1, count, -1).clone()
        root_path[..., :2] = poses[..., :2]
        delta = poses[..., 2] - yaw[:, None]
        turn = torch.stack(((delta / 2).cos(), delta * 0, delta * 0, (delta / 2).sin()), -1)
        root_path[..., 3:7] = _quat_multiply(turn, root_path[..., 3:7])
        moving = ~fsm.approach_keep_arm[rows]
        valid = torch.ones(len(rows), device=rows.device, dtype=torch.bool)
        if bool(moving.any()):
            active = rows[moving]
            self._external_scene_geometry(state)
            from gr00t.rl.data_collection.planning import recording_rows
            start_position, start_orientation = fsm.ee_path_start(state, active)
            with recording_rows(active):
                positions, orientations, gaze = plan_approach_gaze_batch(
                    root_path[moving],
                    state["dof_pos"][active][:, fsm.env.arm_joint_ids],
                    target[moving],
                    self.controllers[0].limits,
                    float(fsm.env.dt),
                    self.controllers[0].collision,
                    self.carry_geometry.select(active),
                    fsm.gaze_offsets[active],
                    lengths=fsm.base_path.length[active],
                    start_position=start_position,
                    start_orientation=start_orientation,
                )
            if "sampled_heading_offset_rad" in diagnostics:
                gaze["random_offsets_rad.base_heading"] = diagnostics["sampled_heading_offset_rad"][moving]
            for index, name in enumerate(("optical_yaw", "optical_pitch", "optical_roll")):
                gaze["random_offsets_rad." + name] = fsm.gaze_offsets[active, index]
            for key in ("candidate_q2_offset_deg", "candidate_optical_roll_offset_deg"):
                if key in gaze:
                    gaze[key] = gaze[key][None].expand(len(active), -1)
            self.carry_diagnostics.append((active.clone(), "approach_gaze", gaze["valid"], gaze))
            fsm.fail(active[~gaze["valid"]], 7)
            reachable = self._install_arm_path(
                fsm,
                state,
                active,
                positions,
                orientations,
                fsm.base_path.length[active],
                label="approach_gaze",
                roots=root_path[moving],
            )
            valid[moving] = gaze["valid"] & reachable
        fsm.target[rows] = target
        fsm.approach_target[rows] = target
        fsm.hold_xy[rows] = destination[:, :2].to(fsm.hold_xy)
        fsm.hold_yaw[rows] = destination[:, 2].to(fsm.hold_yaw)
        fsm.initial_object_z[rows] = state["object_state"][rows, 2]
        fsm.grasp_retries[rows] = 0
        fsm.awaiting_axial_open[rows] = False
        fsm.axial_motion_started[rows] = False
        fsm.axial_phase[rows] = 0
        fsm.approach_gaze_valid[rows] = valid
        diagnostics.update(profile)
        diagnostics["adjustment_required"] = moving
        diagnostics["arrival_inner_distance_m"] = APPROACH_ARRIVAL.inner_distance_m
        diagnostics["arrival_outer_distance_m"] = APPROACH_ARRIVAL.outer_distance_m
        diagnostics["workflow_retry"] = fsm.workflow_retries[rows].clone()
        diagnostics["object_pose_world"] = state["object_state"][rows, :7].clone()
        self.carry_diagnostics.append((rows.clone(), "approach", valid, diagnostics))

    def finish_diagnostics(self):
        """Serialize approach, pregrasp, insertion and lift diagnostics."""
        from gr00t.rl.robot_control.tensor_metadata import to_host

        host_records = to_host(self.carry_diagnostics)
        for (_, name, _, diagnostics), (rows, _, accepted, host) in zip(
            self.carry_diagnostics, host_records, strict=True
        ):
            for offset, row in enumerate(rows):
                report = {
                    key: value[offset] if torch.is_tensor(diagnostics[key]) else value
                    for key, value in host.items()
                }
                if not accepted[offset] and name == "approach_station":
                    report["failure"] = "approach_no_predicted_collision_free_pose_and_route_after_50_samples"
                elif name == "axial_insertion" and not report["depth_search_found"]:
                    report["failure"] = "insertion_root_or_support_endpoint_not_found"
                elif not accepted[offset]:
                    report["failure"] = (
                        "precomputed_arm_trajectory_unreachable"
                        if name.startswith("trajectory_reachability.") or name != "approach_gaze"
                        else "approach_gaze_no_collision_free_aimed_trajectory"
                    )
                if name == "approach_gaze":
                    report["random_offsets_rad"] = {
                        key.split(".", 1)[1]: report.pop(key)
                        for key in list(report)
                        if key.startswith("random_offsets_rad.")
                    }
                if name == "grasp":
                    attempts = self.controllers[row].planning_diagnostics.setdefault(
                        "grasp_attempts", []
                    )
                    if report.get("execution_entry_is_retry") and attempts:
                        attempts[-1]["execution_rejection"] = {
                            "reason": "steady_ee_pose_outside_tolerance",
                            "position_error_m": [report["entry_previous_goal_error_m"]],
                            "base_position_world": [report["entry_base_position_world"]],
                        }
                    attempts.append(report)
                self.controllers[row].planning_diagnostics[name] = report
        self.carry_diagnostics.clear()
