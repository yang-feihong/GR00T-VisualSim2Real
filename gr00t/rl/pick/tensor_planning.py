"""Pick stage-entry planners; the shared runtime owns policy/physics stepping."""

import copy

import torch
from torch.nn.utils.rnn import pad_sequence

from gr00t.rl.pick.task_config import APPROACH_ARRIVAL
from gr00t.rl.robot_control.motion_math import _quat_multiply
from gr00t.rl.robot_control.planning_geometry import _quat_rotate
from gr00t.rl.robot_control.stages import StagePlanningEvents
from gr00t.rl.pick.approach_collision import plan_pick_approach
from gr00t.rl.pick.basket_geometry import BasketGeometryBatch
from gr00t.rl.pick.batched_geometry import BatchedSceneGeometry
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
    planning_events = {
        "move_to_grasp_plan": "plan_move_to_grasp",
        "axial_insert_plan": "begin_axial_insert",
        "axial_insert_motion_plan": "plan_axial_insert",
        "grasp_object_plan": "begin_external_close",
        "lift_object_plan": "plan_lift",
        "recover_dropped_object_plan": "plan_drop_recovery",
        "approach_object_plan": "plan_retry_approach",
        "verify_retention_plan": None,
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
        live = fsm.stage[rows] != int(PickStage.FAILURE)
        accepted = torch.zeros(len(rows), device=rows.device, dtype=torch.bool)
        selected = rows[live]
        if not len(selected):
            return accepted
        if label in ('open_hold', 'axial_extension'):
            fsm.arm_path.install_tensor(selected, positions[live], orientations[live], lengths[live])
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
            "pregrasp",
            "drop_recovery",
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
        fsm.fail(selected[~valid], 17)
        fsm.arm_path.install_tensor(
            selected[valid], positions[live][valid], orientations[live][valid], lengths[live][valid]
        )
        accepted[live] = valid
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

    def install_initial_external_gaze(self, fsm):
        """Pool external gaze initialization before the first common control tick."""
        configured = [
            (row, controller)
            for row, controller in enumerate(self.controllers)
            if hasattr(controller, "approach_root_path") and not bool(fsm.stage[row] == int(fsm.Stage.FAILURE))
        ]
        if not configured:
            return
        self._external_scene_geometry()
        rows = torch.tensor([row for row, _ in configured], device=fsm.device)
        paths = [c.approach_root_path[0] for _, c in configured]
        lengths = torch.cat(
            [
                c.approach_path_length
                if hasattr(c, "approach_path_length")
                else torch.tensor([len(path)], device=fsm.device)
                for (_, c), path in zip(configured, paths)
            ]
        )
        roots = pad_sequence(paths, batch_first=True)
        active = torch.arange(roots.shape[1], device=fsm.device)[None] < lengths[:, None]
        roots = torch.where(
            active[..., None],
            roots,
            roots[torch.arange(len(rows), device=fsm.device), lengths - 1, None],
        )
        position, orientation, diagnostics = plan_approach_gaze_batch(
            roots,
            torch.cat([c.initial_joints for _, c in configured]),
            fsm.approach_target[rows],
            self.controllers[0].limits,
            float(fsm.env.dt),
            self.controllers[0].collision,
            self.carry_geometry.select(rows),
            fsm.gaze_offsets[rows],
            lengths=lengths,
        )
        fsm.fail(rows[~diagnostics["valid"]], 7)
        reachable = self._install_arm_path(
            fsm,
            fsm.env.get_control_state(),
            rows,
            position,
            orientation,
            lengths,
            label="approach_gaze",
            roots=roots,
            joints=torch.cat([c.initial_joints for _, c in configured]),
        )
        diagnostics["valid"] &= reachable
        fsm.approach_gaze_valid[rows] = diagnostics["valid"]
        for key in ("candidate_q2_offset_deg", "candidate_optical_roll_offset_deg"):
            diagnostics[key] = diagnostics[key][None].expand(len(rows), -1)
        offsets = torch.cat([c.approach_random_offsets for _, c in configured])
        for index, name in enumerate(
            ("base_heading", "optical_yaw", "optical_pitch", "optical_roll")
        ):
            diagnostics["random_offsets_rad." + name] = offsets[:, index]
        self.carry_diagnostics.append((rows, "approach_gaze", diagnostics["valid"], diagnostics))
        for _, controller in configured:
            del controller.approach_root_path
            del controller.approach_random_offsets
            if hasattr(controller, "approach_path_length"):
                del controller.approach_path_length

    def install_initial_external_stations(self, fsm, state):
        """Prepare initial stations and common base paths in one device batch."""
        configured = [
            (row, c)
            for row, c in enumerate(self.controllers)
            if getattr(c, "deferred_initial_station", False)
        ]
        if not configured:
            return
        if self.grasp_metadata is None:
            self._cache_grasp_metadata(fsm)
        rows = torch.tensor([row for row, _ in configured], device=fsm.device)
        roots = state["root_states"][rows]
        if fsm.basket is None:
            fsm.approach_target[rows] = state["object_state"][rows, :3]
        initial_xy = roots.new_tensor([c.episode["base_xy"] for _, c in configured])
        height = roots.new_tensor(
            [
                c.episode.get("external_support", c.episode)["support_z"]
                - c.episode.get("batch_scene_origin_m", [0, 0, 0])[2]
                for _, c in configured
            ]
        )
        seeds = torch.tensor(
            [c.episode["seed"] for _, c in configured], device=fsm.device, dtype=torch.long
        )
        initial_yaw = roots.new_tensor([c.episode["base_yaw"] for _, c in configured])
        start_pose = torch.cat((roots[:, :2], initial_yaw[:, None]), -1)
        geometry = self._external_scene_geometry(state)
        factory = getattr(self, "external_geometry", None)
        if factory is not None:
            geometry, _ = factory.with_target(state)
        destination, routes, valid, diagnostics = plan_pick_approach(
            fsm.env, state, geometry, fsm.command_compensation.ground_z, rows,
            start_pose, initial_xy, fsm.approach_target[rows, :2], height, seeds,
            self.controllers[0].collision.base_outline_points,
        )
        self.carry_diagnostics.append((rows, "approach_station", valid, diagnostics))
        fsm.fail(rows[~valid], 23)
        # Failed rows get a stationary reference and remain failed; never execute a fallback.
        fsm.base_path.install(rows, start_pose, routes, float(fsm.env.dt))
        # One batch-wide allocation bound, not a per-environment planning decision.
        count = int(fsm.base_path.length[rows].max())
        planned = fsm.base_path.poses[rows, :count]
        root_path = roots[:, None].expand(-1, count, -1).clone()
        root_path[..., :2] = planned[..., :2]
        delta = planned[..., 2] - initial_yaw[:, None]
        rotation = torch.stack(((delta / 2).cos(), delta * 0, delta * 0, (delta / 2).sin()), -1)
        root_path[..., 3:7] = _quat_multiply(rotation, root_path[..., 3:7])
        fsm.hold_xy[rows], fsm.hold_yaw[rows] = destination[:, :2], destination[:, 2]
        for index, (row, controller) in enumerate(configured):
            controller.approach_random_offsets = controller.approach_random_offsets.clone()
            controller.approach_random_offsets[:, 0] = diagnostics["sampled_heading_offset_rad"][
                index
            ]
            controller.approach_root_path = root_path[index : index + 1]
            controller.approach_path_length = fsm.base_path.length[row : row + 1].clone()
            controller.hold_xy = destination[index : index + 1, :2]
            controller.hold_yaw = destination[index : index + 1, 2]
            del controller.deferred_initial_station

    def install_initial_basket_plans(self, fsm, state):
        """Start basket picking at the same measured-state pregrasp planner."""
        rows = fsm.rows[fsm.mask(fsm.Stage.MOVE_TO_GRASP)]
        self.plan_move_to_grasp(fsm, state, rows)

    def plan_transfer_preset(self, fsm, state, rows):
        from gr00t.rl.pick.transfer import JOINT_STAGES, plan_preset_batch

        runtime = fsm.transfer
        for stage in JOINT_STAGES:
            selected = rows[fsm.stage[rows] == int(stage)]
            if not len(selected):
                continue
            carrying = stage == PickStage.TRANSFER_PRESET
            geometry = runtime.scene(self, state, include_target=not carrying)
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
                geometry.select(selected),
                float(fsm.env.dt),
                points=runtime.points[selected],
                mask=runtime.point_mask[selected],
                aperture=-state["dof_pos"][selected, fsm.env.gripper_joint_ids[0]],
                carrying=carrying,
                capacity=fsm.arm_path.capacity,
                physical_limits=runtime.physical_limits,
                allow_goal_adjustment=carrying,
            )
            fsm.fail(selected[~valid], 21)
            accepted = selected[valid]
            fsm.arm_path.install_tensor(accepted, path[0][valid], path[1][valid], path[2][valid])
            runtime.joint_paths[accepted] = commands[valid]
            runtime.joint_goal[accepted] = commands[valid, -1]
            self.carry_diagnostics.append((selected.clone(), stage.name.lower(), valid, report))

    def plan_placement_withdrawal(self, fsm, state, rows):
        from gr00t.rl.pick.placement_exit import plan_withdrawal

        path, valid, report = plan_withdrawal(fsm.transfer, self, state, rows)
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
        recovery = rows[fsm.stage_entry_from[rows] == int(PickStage.RECOVER_DROPPED_OBJECT)]
        fsm.target[recovery] = state["object_state"][recovery, :3]
        fsm.initial_object_z[recovery] = state["object_state"][recovery, 2]
        fsm.grasp_retries[recovery] = 0
        fsm.awaiting_axial_open[recovery] = False
        fsm.axial_motion_started[recovery] = False
        fsm.axial_phase[recovery] = 0
        retry = fsm.stage_entry_from[rows] == int(PickStage.MOVE_TO_GRASP)
        fsm.grasp_retries[rows] += retry.long()
        self._external_scene_geometry(state)
        local = {
            key: state[key][rows]
            for key in ("root_states", "ee_pos", "ee_orn", "object_state", "dof_pos")
        }
        ground = state["ee_pos"].new_tensor(
            [c.episode.get("batch_scene_origin_m", [0, 0, 0])[2] for c in self.controllers]
        )[rows]
        previous_end = (fsm.arm_path.length[rows] - 1).clamp_min(0).long()
        previous_error = (local["ee_pos"] - fsm.arm_path.positions[rows, previous_end]).norm(dim=-1)
        transit_geometry = None
        factory = (
            self.basket_geometry
            if fsm.basket is not None
            else getattr(self, "external_geometry", None)
        )
        if factory is not None:
            transit_geometry, _ = factory.with_target(state)
            transit_geometry = transit_geometry.select(rows)
        local["arm_joint_positions"] = local["dof_pos"][:, fsm.env.arm_joint_ids]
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
            pregrasp_standoff_m=0.04 if fsm.basket is not None else 0.08,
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
        fsm.axial_translation_axis[rows] = nominal_insertion_direction(diagnostics['pregrasp_orientation_world_wxyz'])
        fsm.axial_start[rows] = path[0][torch.arange(len(rows),device=rows.device),(path[2]-1).long()]
        fsm.axial_orientation[rows] = diagnostics['pregrasp_orientation_world_wxyz']
        fsm.axial_reference_object[rows] = state['object_state'][rows]
        fsm.axial_reference_root[rows] = state['root_states'][rows]
        fsm.axial_reference_ready[rows] = True
        route_found = diagnostics.get("transit_collision_free_route_found")
        if route_found is not None:
            fsm.fail(rows[~route_found], 18)
        published = self._install_arm_path(fsm, state, rows, *path, label="pregrasp")
        fsm.stage_steps[rows] = 0
        fsm.settled[rows] = 0
        fsm.grasp_retry_steps[rows] = 0
        fsm.arm_stability.clear(rows)
        # Clear corrections inherited from a prior attempt. Alignment neither
        # updates these buffers nor adds them to the precomputed reference.
        fsm.target_tracking.offset[rows] = 0
        fsm.command_compensation.bias[rows] = 0
        fsm.command_compensation.applied[rows] = 0
        self.carry_diagnostics.append((rows.clone(), "grasp", published, diagnostics))

    def begin_axial_insert(self, fsm, state, rows):
        """Hold the accepted measured pose while the jaws open in this stage."""
        if not len(rows):
            return
        fsm.axial_open_angle[rows] = torch.pi/3
        fsm.axial_open_previous[rows] = -state['dof_pos'][rows, fsm.env.gripper_joint_ids[0]]
        fsm.axial_open_still_time[rows] = 0
        self._install_arm_path(
            fsm,
            state,
            rows,
            state["ee_pos"][rows, None],
            state["ee_orn"][rows, None],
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
        ready = fsm.axial_reference_ready[rows]
        local['ee_pos'] = torch.where(ready[:,None],fsm.axial_start[rows],local['ee_pos'])
        local['ee_orn'] = torch.where(ready[:,None],fsm.axial_orientation[rows],local['ee_orn'])
        local['object_state'] = torch.where(ready[:,None],fsm.axial_reference_object[rows],local['object_state'])
        local['root_states'] = torch.where(ready[:,None],fsm.axial_reference_root[rows],local['root_states'])
        object_points = _quat_rotate(local['object_state'][:,None,3:7], hulls[rows])
        fsm.support_z[rows] = local['object_state'][:,2]+object_points[...,2].masked_fill(~hull_mask[rows],torch.inf).amin(-1)
        local['support_z'] = fsm.support_z[rows]
        from gr00t.rl.pick.insertion import nominal_insertion_direction
        chosen_axis = fsm.axial_translation_axis[rows]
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
        fsm.closing_hulls, fsm.closing_hull_mask = hulls, hull_mask
        fsm.axial_translation_axis[rows] = diagnostics['insertion_axis_world']
        fsm.axial_goal[rows] = diagnostics['grasp_goal_world_m']
        fsm.axial_orientation[rows] = diagnostics['grasp_orientation_world_wxyz']
        fsm.axial_phase[rows] = 2
        fsm.axial_motion_started[rows] = True
        fsm.insertion_feedback.begin(rows,state['ee_pos'][rows],state['ee_orn'][rows])
        published = self._install_arm_path(fsm,state,rows,*path,label='axial_extension')
        fsm.stage_steps[rows] = 0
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
        self.grasp_metadata = eligible, hulls, mask

    def plan_lift(self, fsm, state, rows):
        if not len(rows):
            return
        local = {k: state[k][rows] for k in ("ee_pos", "ee_orn", "object_state")}
        command = fsm.last_ee_command_world[rows].clone()
        orientation = fsm.last_ee_command_orientation[rows].clone()
        physical = fsm.command_compensation.intended[rows].clone()
        if fsm.basket is not None:
            physical[:, :2] = command[:, :2]
        end_xy = None
        if fsm.basket is not None:
            from gr00t.rl.utils.b2z1_asset import read_arm_mount

            root = state["root_states"][rows]
            mount = root[:, :3] + _quat_rotate(root[:, 3:7], root.new_tensor(read_arm_mount()[0]))
            inward = mount[:, :2] - command[:, :2]
            distance = inward.norm(dim=-1, keepdim=True).clamp_min(0.001)
            end_xy = command[:, :2] + inward / distance * (distance * 0.15).clamp_max(0.05)
        # First-attempt data admission measures rise from the episode's initial
        # pose; closing may have pushed the object down. Meet both references.
        # A retry instead starts a fresh lift from the newly seated object.
        lift_origin_z = torch.where(
            fsm.workflow_retries[rows] > 0,
            local["object_state"][:, 2],
            torch.maximum(fsm.initial_object_z[rows], local["object_state"][:, 2]),
        )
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
            end_xy=end_xy,
            toward_mount=mount[:, :2] - command[:, :2],
            minimum_object_height=minimum_height,
            capacity=fsm.arm_path.capacity,
            collision=self.controllers[0].collision,
            geometry=lambda: self._external_scene_geometry(state).select(rows),
            object_points=support[rows],
            object_mask=support_mask[rows],
            external_feedback=fsm.basket is None,
        )
        too_long = diagnostics.get("trajectory_capacity_exceeded")
        if too_long is not None:
            fsm.fail(rows[too_long], 20)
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

    def plan_drop_recovery(self, fsm, state, rows):
        if not len(rows):
            return
        command = fsm.last_ee_command_world[rows].clone()
        q = fsm.last_ee_command_orientation[rows].clone()
        from gr00t.rl.pick.drop_recovery import plan_drop_retreat

        self._external_scene_geometry(state)
        factory = self.basket_geometry if fsm.basket is not None else self.external_geometry
        geometry, _ = factory.with_target(state)
        local = {key: state[key][rows] for key in ("ee_pos", "ee_orn", "root_states", "dof_pos")}
        local["arm_joint_positions"] = local["dof_pos"][:, fsm.env.arm_joint_ids]
        path, intended, diagnostics = plan_drop_retreat(
            local,
            command,
            q,
            fsm.command_compensation.ground_z[rows],
            float(fsm.env.dt),
            limits=fsm.env.dof_pos_limits[fsm.env.arm_joint_ids],
            collision=self.controllers[0].collision,
            geometry=geometry.select(rows),
            capacity=fsm.arm_path.capacity,
            low_target_feedback=fsm.basket is None,
        )
        found = diagnostics["recovery_retreat_found"]
        fsm.fail(rows[~found], 19)
        published = self._install_arm_path(
            fsm,
            state,
            rows,
            *path,
            label="drop_recovery",
            inherited_until_z=fsm.command_compensation.ground_z[rows] + 0.30,
            physical_positions=intended if fsm.basket is None else None,
        )
        fsm.recovery_clearance_query = self.drop_recovery_clearance
        fsm.command_compensation.bias[rows] = 0
        fsm.command_compensation.applied[rows] = 0
        fsm.object_stability.clear(rows)
        fsm.arm_stability.clear(rows)
        diagnostics["workflow_retry"] = fsm.workflow_retries[rows].clone()
        self.carry_diagnostics.append((rows.clone(), "drop_recovery", published, diagnostics))

    def drop_recovery_clearance(self, fsm, state, rows):
        """Check the measured open-jaw pose before permitting a new grasp plan."""
        self._external_scene_geometry(state)
        factory = self.basket_geometry if fsm.basket is not None else self.external_geometry
        geometry, _ = factory.with_target(state)
        return self.controllers[0].collision.gripper_clearance(
            geometry.select(rows),
            state["ee_pos"][rows, None],
            state["ee_orn"][rows, None],
            maximum_distance_m=0.010,
        )[:, 0]

    def plan_retry_approach(self, fsm, state, rows):
        if not len(rows):
            return
        if self.grasp_metadata is None:
            self._cache_grasp_metadata(fsm)
        _, hulls, mask = self.grasp_metadata
        profile = placement_profile(
            hulls[rows],
            mask[rows],
            state["object_state"][rows, :3],
            state["object_state"][rows, 3:7],
            fsm.command_compensation.ground_z[rows],
        )
        allowed = profile["mode_available"]
        fsm.fail(rows[~allowed], 15)
        rows = rows[allowed]
        if not len(rows):
            return
        profile = {k: v[allowed] for k, v in profile.items()}
        roots = state["root_states"][rows]
        support = profile["object_top_above_ground_m"] - profile["object_height_m"]
        fsm.support_z[rows] = support + fsm.command_compensation.ground_z[rows]
        seeds = torch.tensor([c.episode["seed"] for c in self.controllers], device=fsm.device)[rows]
        w, x, y, z = roots[:, 3:7].unbind(-1)
        yaw = torch.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
        start_pose = torch.cat((roots[:, :2], yaw[:, None]), -1)
        geometry = self._external_scene_geometry(state)
        factory = getattr(self, "external_geometry", None)
        if factory is not None:
            geometry, _ = factory.with_target(state)
        destination, routes, route_valid, diagnostics = plan_pick_approach(
            fsm.env, state, geometry, fsm.command_compensation.ground_z, rows,
            start_pose, roots[:, :2], state["object_state"][rows, :2], support, seeds,
            self.controllers[0].collision.base_outline_points,
        )
        self.carry_diagnostics.append((rows.clone(), "retry_approach_route", route_valid, diagnostics))
        fsm.fail(rows[~route_valid], 23)
        # Remove failures before later entry handlers, which may transition stages.
        roots, yaw, destination, routes = (value[route_valid] for value in (roots, yaw, destination, routes))
        rows = rows[route_valid]
        profile = {key: value[route_valid] for key, value in profile.items()}
        diagnostics = {key: value[route_valid] for key, value in diagnostics.items()}
        if not len(rows):
            return
        fsm.base_path.install(rows, start_pose[route_valid], routes, float(fsm.env.dt))
        fsm.hold_xy[rows], fsm.hold_yaw[rows] = destination[:, :2], destination[:, 2]
        fsm.approach_entry_pending[rows] = True
        fsm.begin_approach_arrival(state, rows)
        held = rows[fsm.approach_keep_arm[rows]]
        fsm.arm_path.install_tensor(
            held,
            fsm.last_ee_command_world[held, None],
            fsm.last_ee_command_orientation[held, None],
            torch.ones(len(held), device=rows.device, dtype=torch.long),
        )
        count = int(fsm.base_path.length[rows].max())
        poses = fsm.base_path.poses[rows, :count]
        root_path = roots[:, None].expand(-1, count, -1).clone()
        root_path[..., :2] = poses[..., :2]
        delta = poses[..., 2] - yaw[:, None]
        turn = torch.stack(((delta / 2).cos(), delta * 0, delta * 0, (delta / 2).sin()), -1)
        root_path[..., 3:7] = _quat_multiply(turn, root_path[..., 3:7])
        target = state["object_state"][rows, :3]
        moving = ~fsm.approach_keep_arm[rows]
        valid = torch.ones(len(rows), device=rows.device, dtype=torch.bool)
        if bool(moving.any()):
            active = rows[moving]
            self._external_scene_geometry(state)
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
            )
            fsm.fail(active[~gaze["valid"]], 7)
            reachable = self._install_arm_path(
                fsm,
                state,
                active,
                positions,
                orientations,
                fsm.base_path.length[active],
                label="retry_approach_gaze",
                roots=root_path[moving],
            )
            valid[moving] = gaze["valid"] & reachable
        fsm.target[rows] = target
        fsm.approach_target[rows] = target
        fsm.hold_xy[rows], fsm.hold_yaw[rows] = destination[:, :2], destination[:, 2]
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
        self.carry_diagnostics.append((rows.clone(), "retry_approach", valid, diagnostics))

    def finish_diagnostics(self):
        """Serialize current approach, pregrasp, insertion, lift and retry diagnostics."""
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
                if not accepted[offset] and name in ("approach_station", "retry_approach_route"):
                    report["failure"] = "approach_no_predicted_collision_free_pose_and_route_after_50_samples"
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
                if name == "approach_station" and accepted[offset]:
                    self.controllers[row].planning_diagnostics["initial_station"] = report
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
