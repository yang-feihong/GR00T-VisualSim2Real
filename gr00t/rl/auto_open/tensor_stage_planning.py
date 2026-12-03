"""Device-only shared stage planning for the tensor FSM.

Put GPUStagePlanningMixin before the coordinator base in the MRO and call
initialize_gpu_stage_constants() once after setting controllers. The host owns
_inverse_pose_bank(fsm, state, rows, positions, orientations, lengths),
_record_stats(label, requests, errors=None), and path_diagnostics. Runtime stage
methods never read controllers or materialize tensor values on the host.
"""

from __future__ import annotations

import math

import torch

from gr00t.rl.robot_control.precision import planning_precision

from gr00t.rl.robot_control.motion_math import (
    _axis_angle_quat,
    _euler_xyz_quat,
    _quat_conjugate,
    _quat_multiply,
    _yaw_quat,
)
from gr00t.rl.robot_control.planning_geometry import (
    _normalize,
    _quat_rotate,
    align_vectors,
)
from gr00t.rl.robot_control.pose_planning import PLANNING_POSITION_TOLERANCE_M, first_feasible, pose_bank_errors




def grasp_noise_target(cache, nominal, nominal_q):
    """Apply the shared grasp-chain sample and asymmetric axial jaw margins."""
    depth = _normalize(_quat_rotate(nominal_q, cache["depth_axis"][:, None]))
    closing = _quat_rotate(nominal_q, cache["separation_axis"][:, None])
    closing = _normalize(closing - depth * (closing * depth).sum(-1, keepdim=True))
    handle_axis = _normalize(torch.cross(closing, depth, dim=-1))
    sample = cache["grasp_position_noise"][:, None]
    raw_delta = sample[..., :1] * depth + sample[..., 1:2] * handle_axis + sample[..., 2:] * closing
    quat = nominal_q
    target = nominal + raw_delta
    jaw_offsets = _quat_rotate(quat[:, :, None], cache["jaw_points"][:, None])
    free_axis = cache["handle_free_axis_world"][:, None]
    axial = (jaw_offsets * free_axis[:, :, None]).sum(-1)
    axial_min, axial_max = axial.amin(-1), axial.amax(-1)
    center_offset = ((target - cache["grasp_center_pos"][:, None]) * free_axis).sum(-1)
    outer = cache["outer_half_length"][:, None]
    low, high = (
        -outer + 0.025 - center_offset - axial_min,
        outer - 0.015 - center_offset - axial_max,
    )
    correction = torch.minimum(torch.maximum(torch.zeros_like(low), low), high)
    return target + correction[..., None] * free_axis, quat, raw_delta, axial_min, axial_max


def grasp_pitch_orientations(horizontal_orientation, pitches, pitch_increment_rad):
    """Shared endpoint pitch frames; independent of handle collision surfaces."""
    horizontal = horizontal_orientation[:, None].expand(-1, len(pitches), -1)
    axis_local = horizontal_orientation.new_zeros((len(horizontal_orientation), 3))
    axis_local[:, 1] = 1
    joint_axis = _quat_rotate(horizontal_orientation, axis_local)
    axis = joint_axis[:, None].expand(-1, len(pitches), -1).flatten(0, 1)
    angle = (
        torch.deg2rad(pitches)[None] + pitch_increment_rad[:, None]
    ).flatten()
    negative = _quat_multiply(_axis_angle_quat(axis, -angle), horizontal.flatten(0, 1))
    positive = _quat_multiply(_axis_angle_quat(axis, angle), horizontal.flatten(0, 1))
    shaft = torch.zeros_like(axis)
    shaft[:, 0] = 1
    choose_negative = _quat_rotate(negative, shaft)[:, 2] <= _quat_rotate(positive, shaft)[:, 2]
    nominal_q = _normalize(torch.where(choose_negative[:, None], negative, positive)).reshape_as(
        horizontal
    )
    return nominal_q, angle.reshape(len(horizontal), -1)


def grasp_pitch_constants(cache, pitches):
    """GPU equivalent of pitch candidates, effective grasp, and semantic noise."""
    nominal_q, angle = grasp_pitch_orientations(
        cache['horizontal_orientation'], pitches, cache['pregrasp_pitch_increment_rad'])
    nominal = cache["center_standoff"][:, None].expand(-1, len(pitches), -1).clone()
    nominal[..., 2] = (
        cache["fixed_surface_target_z"][:, None]
        - _quat_rotate(nominal_q, cache["fixed_inner_center_local"][:, None])[..., 2]
    )
    position, quat, raw_delta, axial_min, axial_max = grasp_noise_target(cache, nominal, nominal_q)
    return dict(
        actual_pitch_deg=torch.rad2deg(angle),
        nominal=nominal,
        nominal_q=nominal_q,
        position=position,
        quat=quat,
        raw_delta=raw_delta,
        axial_min=axial_min,
        axial_max=axial_max,
    )


def retract_pose_samples(base, radius, rotation_bound, seeds, entries, start, count=64):
    """Deterministic device-native uniform-volume ball and uniform RPY draws.

    This is a counter-based stream, not NumPy PCG64's bit stream. Environment
    seeds, entry indices and candidate indices are independent of sparse batches.
    """
    candidate = torch.arange(start, start + count, device=base.device, dtype=torch.int64)
    lane = torch.arange(8, device=base.device, dtype=torch.int64)
    counter = (
        seeds[:, None, None]
        + 0xA2E72AC7
        + entries[:, None, None] * 104729
        + candidate[None, :, None] * 1009
        + lane[None, None] * 9176
    )
    # Integer avalanche in 32 bits; mask after each product avoids signed shifts.
    counter = (counter ^ (counter >> 16)) * 0x45D9F3B & 0xFFFFFFFF
    counter = (counter ^ (counter >> 16)) * 0x45D9F3B & 0xFFFFFFFF
    counter = counter ^ (counter >> 16)
    uniform = (counter.to(torch.float64) + 0.5) / 4294967296.0
    normal_radius = torch.sqrt(-2 * torch.log(uniform[..., :2]))
    normal_angle = 2 * math.pi * uniform[..., 2:4]
    direction = torch.stack(
        (
            normal_radius[..., 0] * normal_angle[..., 0].cos(),
            normal_radius[..., 0] * normal_angle[..., 0].sin(),
            normal_radius[..., 1] * normal_angle[..., 1].cos(),
        ),
        -1,
    )
    delta = _normalize(direction) * (radius[:, None] * uniform[..., 4].pow(1 / 3))[..., None]
    rpy = (2 * uniform[..., 5:8] - 1) * rotation_bound[:, None, None]
    return base[:, None].to(torch.float64) + torch.cat((delta, rpy), -1)


class GPUStagePlanningMixin:
    """Shared GPU planners; initialize once, then operate only on tensors."""

    def initialize_gpu_stage_constants(self):
        # All controller/NumPy access is intentionally confined to initialization.
        import numpy as np

        from gr00t.rl.auto_open.geometry import _make_batched_geometry_cache

        device = self.controllers[0].env.device
        cache = {}

        def tensor(values, dtype=torch.float32):
            return torch.as_tensor(np.asarray(values), device=device, dtype=dtype)

        for name in (
            "grasp_center_pos",
            "handle_free_axis_world",
            "arm_retract_pose_local",
            "arm_retract_position_noise_radius_m",
            "arm_retract_rotation_noise_deg",
        ):
            cache[name] = tensor([getattr(c, name) for c in self.controllers])
        cache["retract_seeds"] = tensor(
            [c.arm_retract_random_seed for c in self.controllers], torch.int64
        )
        cache["retract_entries"] = tensor(
            [c.arm_retract_entry_count for c in self.controllers], torch.int64
        )
        cache["retract_lower"] = tensor(
            [c.arm_joint_limits[:, 0] for c in self.controllers], torch.float64
        )
        cache["retract_upper"] = tensor(
            [c.arm_joint_limits[:, 1] for c in self.controllers], torch.float64
        )
        cache["geometry"] = _make_batched_geometry_cache(self.controllers, device)
        for name in (
            "panel_half_thickness",
            "panel_push_preload",
            "panel_standoff_target_clearance",
            "panel_hinge_to_free_direction",
            "panel_hinge_to_free_edge",
            "panel_bottom_z",
            "panel_top_z",
            "panel_push_height_offset",
            "panel_contact_edge_margin",
        ):
            cache[name] = tensor([getattr(c, name) for c in self.controllers])
        for key, attribute in (
            ("horizontal_orientation", "grasp_orientation_quat"),
            ("center_standoff", "center_standoff_ee_world"),
            ("fixed_surface_target_z", "fixed_surface_target_z"),
            ("fixed_inner_center_local", "fixed_inner_center_local"),
        ):
            cache[key] = tensor([getattr(c, attribute) for c in self.controllers])
        for name in ("depth_axis", "separation_axis"):
            cache[name] = tensor([c.open_template[name] for c in self.controllers])
        cache["jaw_points"] = tensor(
            [
                np.concatenate(
                    (c.open_template["fixed_points"], c.open_template["moving_points"]), axis=0
                )
                for c in self.controllers
            ]
        )
        cache["outer_half_length"] = tensor([c.handle_half_length for c in self.controllers]) + (
            tensor([c.handle_upper_z for c in self.controllers])
            - tensor([c.handle_lower_z for c in self.controllers])
        ).mul(0.5).clamp_min(1.0e-4)
        noise_rows = []

        def pose_noise(controller, label, position_bounds, rotation_bounds):
            noise = controller.target_noise
            key = f"pose:{label}"
            sample = noise._samples.get(key)
            if sample is None:
                sample = dict(
                    semantic_position_delta=noise._signed_vector(
                        f"{key}:position", position_bounds
                    ),
                    semantic_rotation_delta=noise._signed_vector(
                        f"{key}:rotation", rotation_bounds
                    ),
                )
                noise._samples[key] = sample
            return sample["semantic_position_delta"], sample["semantic_rotation_delta"]

        for controller in self.controllers:
            config = controller.target_noise.config
            noise_rows.append(
                dict(
                    grasp=pose_noise(
                        controller,
                        "grasp_chain",
                        (config.grasp_depth_m, config.grasp_handle_axis_m, config.grasp_closing_m),
                        (0.0, 0.0, 0.0),
                    ),
                    panel=pose_noise(
                        controller,
                        "panel_push_chain",
                        (0.0, 0.0, config.panel_vertical_m),
                        (config.panel_roll_rad, 0.0, 0.0),
                    ),
                )
            )
        cache["grasp_position_noise"] = tensor([row["grasp"][0] for row in noise_rows])
        from gr00t.rl.robot_control.tensor_random import episode_uniform

        pitch_seeds = tensor(
            [c.target_noise._seed & 0x7FFFFFFFFFFFFFFF for c in self.controllers], torch.int64
        )
        pitch_bounds = tensor(
            [c.target_noise.config.pregrasp_pitch_increment_rad for c in self.controllers]
        )
        cache["pregrasp_pitch_increment_rad"] = (
            episode_uniform(pitch_seeds, 0x50495443, 1, lanes=1)[:, 0, 0] * pitch_bounds
        )
        from gr00t.rl.auto_open.grasp_adjustment import PITCH_CANDIDATES_DEG
        cache["pitch_deg"] = tensor(PITCH_CANDIDATES_DEG)
        cache.update(grasp_pitch_constants(cache, cache["pitch_deg"]))
        cache["panel_vertical_noise"] = tensor([row["panel"][0][2] for row in noise_rows])
        cache["panel_roll_noise"] = tensor([row["panel"][1][0] for row in noise_rows])
        cache["selected_pitch"] = torch.zeros(
            len(self.controllers), device=device, dtype=torch.int64
        )
        self.gpu_stage_constants = cache
        self.gpu_stage_metadata = []
        if not hasattr(self, "path_diagnostics"):
            self.path_diagnostics = []

    def _stage_path(
        self,
        fsm,
        state,
        rows,
        bank_name,
        label,
        end,
        end_q,
        *,
        steps=None,
        failure_code=44,
        samples=None,
        inverse_tolerance_m=None,
    ):
        bank = getattr(fsm, bank_name)
        route_found = torch.ones_like(rows, dtype=torch.bool)
        if samples is None:
            from gr00t.rl.auto_open.ee_stage_routes import sample_target_route
            positions, orientations, lengths, route_found = sample_target_route(
                self, state, rows, end, end_q, bank.capacity, minimum_steps=steps)
            samples = positions, orientations, lengths
        from gr00t.rl.robot_control.precision import planning_tensor

        positions, orientations, lengths = planning_tensor(samples)
        from gr00t.rl.robot_control.ee_commands import ee_command_start, prepare_ee_command_path
        start, start_q = ee_command_start(state, rows, fsm.env)
        positions, orientations, lengths, continuous = prepare_ee_command_path(
            positions, orientations, lengths, start, start_q, capacity=bank.capacity)
        positions, orientations = planning_tensor((positions, orientations))
        valid = route_found & continuous
        # Retiming changes contact deadlines. Certify the exact final references,
        # rather than the pre-publication samples supplied by the route search.
        selected = torch.where(valid)[0]
        if len(selected):
            valid[selected] &= self._retract_route_clear(
                state, rows[selected], positions[selected], orientations[selected], lengths[selected])
        self.path_diagnostics.append((label+'_route_admission',rows.clone(),dict(
            route_found=route_found,lengths=lengths,capacity=torch.full_like(lengths,bank.capacity),
            target_position_world_m=end,target_orientation_world_wxyz=end_q,
            admitted=valid.clone())))
        rejected = rows[~valid]
        fsm.fail(rejected, failure_code)
        rows, positions, orientations, lengths = (
            rows[valid],
            positions[valid],
            orientations[valid],
            lengths[valid],
        )
        if not len(rows):
            self._record_stats(label, 0, errors=torch.tensor(len(rejected), device=fsm.device))
            return rows, valid
        result, owner, sample = self._inverse_pose_bank(
            fsm, state, rows, positions, orientations, lengths
        )
        if inverse_tolerance_m is not None:
            from gr00t.rl.robot_control.path_acceptance import packed_prefix_allowance

            p_error = result.position_error.norm(dim=-1)
            q_error = result.orientation_error.norm(dim=-1)
            accepted_p_error = p_error - packed_prefix_allowance(
                p_error, inverse_tolerance_m, positions, orientations, owner, sample)
            accepted_q_error = q_error - packed_prefix_allowance(
                q_error, 1e-4, positions, orientations, owner, sample)
        # IK checks the quantized, continuous command path without rewriting it.
        finite = torch.isfinite(positions).all(dim=(1, 2)) & torch.isfinite(orientations).all(
            dim=(1, 2)
        )
        if inverse_tolerance_m is not None:
            worst_position, worst_rotation = pose_bank_errors(
                result.position_error, result.orientation_error, owner, len(rows)
            )
            bad = (~torch.isfinite(accepted_p_error) | ~torch.isfinite(accepted_q_error)
                   | (accepted_p_error > inverse_tolerance_m + 1e-9)
                   | (accepted_q_error > 1e-4 + 1e-9))
            failed = torch.zeros(len(rows), device=rows.device, dtype=torch.int64)
            failed.scatter_reduce_(0, owner, bad.long(), reduce="amax")
            finite &= failed == 0
            self.path_diagnostics.append(
                (
                    label + "_precision",
                    rows.clone(),
                    {
                        "max_position_error_m": worst_position,
                        "max_orientation_error": worst_rotation,
                        "within_tolerance": finite.clone(),
                    },
                )
            )
        self.path_diagnostics.append((label+'_published_admission',rows.clone(),dict(
            published_inverse_clear=finite.clone(),admitted=finite.clone())))
        failed = rows[~finite]
        fsm.fail(failed, failure_code)
        valid[valid.clone()] = finite
        rows, positions, orientations, lengths = (
            rows[finite],
            positions[finite],
            orientations[finite],
            lengths[finite],
        )
        from gr00t.rl.data_collection.planning import record_trajectory
        record_trajectory(rows=rows, label=label, channels={"ee_position_world_m": positions,
                          "ee_orientation_world_wxyz": orientations}, lengths=lengths,
                          accepted=torch.ones(len(rows), device=rows.device, dtype=torch.bool))
        bank.positions[rows] = positions.to(bank.positions.dtype)
        bank.orientations[rows] = orientations.to(bank.orientations.dtype)
        bank.length[rows] = lengths.to(bank.length.dtype)
        bank.index[rows] = 0
        self.path_diagnostics.append((label, rows.clone(), {"lengths": lengths.clone()}))
        self._record_stats(
            label, len(rows), errors=torch.tensor(len(rejected) + len(failed), device=fsm.device)
        )
        return rows, valid



    def plan_grasp(self, fsm, device_state, rows):
        if not len(rows):
            return
        cache = self.gpu_stage_constants
        from gr00t.rl.auto_open.joint_grasp_precheck import qualify_grasp
        qualification=qualify_grasp(self,fsm,device_state,rows)
        exact=qualification['valid']
        self.gpu_stage_metadata.append(('grasp_errors',rows.clone(),{
            **{key:value.clone() for key,value in qualification['errors'].items()},
            'pitch_deg':cache['actual_pitch_deg'][rows].clone(),
            'pitch_increment_rad':cache['pregrasp_pitch_increment_rad'][rows].clone(),
            'qualified':exact.clone(),
            'joint_checked':qualification['joint_checked'].clone(),
            'joint_ok':qualification['joint_ok'].clone(),
        }))
        self.path_diagnostics.append(('coupled_grasp_search',rows.clone(),{
            **qualification['diagnostics'],
            'pose_feasible':qualification['pose_ok'],
            'joint_checked':qualification['joint_checked'],
            'joint_feasible':qualification['joint_ok'],
            'followup_feasible':qualification['followup_ok'],
        }))
        accepted = exact.any(-1)
        selected, _ = first_feasible(exact)
        from gr00t.rl.data_collection.planning import record_search
        record_search(rows=rows, parameters={"pitch_deg": cache["actual_pitch_deg"][rows],
                      "position_world_m": qualification["candidate_positions"], "orientation_world_wxyz": qualification["candidate_orientations"]},
                      checks={"pose_feasible": qualification["pose_ok"],
                              "joint_feasible": qualification["joint_ok"],
                              "followup_feasible": qualification["followup_ok"], "feasible": exact},
                      evaluated={"joint_feasible": qualification["joint_checked"]},
                      scores={"failed_samples": qualification["failed_samples"]},
                      selected_index=torch.where(accepted, selected, -1), policy="first_feasible_complete_grasp")
        self.path_diagnostics.append(
            (
                "pregrasp_pitch",
                rows.clone(),
                {
                    "exact": exact,
                    "selected_pitch_deg": cache["actual_pitch_deg"][rows, selected],
                    "failed_samples": qualification["failed_samples"],
                },
            )
        )
        count_exhausted=qualification['diagnostics'].get('search_count_exhausted',torch.zeros_like(accepted))
        fsm.fail(rows[~accepted & ~count_exhausted], 47)
        if count_exhausted.any():
            fsm.fail(rows[~accepted & count_exhausted], 62)
        rows, selected = rows[accepted], selected[accepted]
        if not len(rows):
            return
        cache["selected_pitch"][rows] = selected
        # Qualification returns the same checked command bank used at runtime.
        # No intermediate pregrasp transition and no second grasp planning pass.
        result=qualification['plan']
        self.gpu_stage_metadata.append(('grasp',rows.clone(),{
            'pitch_deg':cache['actual_pitch_deg'][rows,selected],
            'orientation':result.orientations[accepted,-1].clone(),
            'end_position':result.positions[accepted,-1].clone(),
            'desired_target':result.positions[accepted,-1].clone(),
        }))
        self._install_grasp(fsm,rows,result.positions[accepted],result.orientations[accepted],
                            result.apertures[accepted],result.lengths[accepted])


    def _close_to_goal(self,fsm,rows,positions,orientations,apertures,lengths):
        """Append an EE-held closure to the exact closed goal before execution.

        `_close_local` stops the planned aperture where the moving jaw meets the
        handle, so a mid-width handle ends short of `q_closed` and runtime
        `closed_handle_capture` never opens its geometric path. Extend the tail
        at the published command speed limit, holding the terminal EE pose, so
        execution starts from a plan that actually reaches full closure.
        """
        from gr00t.rl.robot_control.execution import GRIPPER_COMMAND_MAX_SPEED_RAD_S
        capacity=fsm.grasp_path.capacity
        n=len(rows)
        index=(lengths-1).clamp_min(0)
        last=apertures.gather(1,index[:,None])[:,0]
        goal=fsm.q_closed[rows].to(apertures.dtype)
        step=GRIPPER_COMMAND_MAX_SPEED_RAD_S*float(fsm.dt)
        extra=((goal-last).clamp_min(0)/step).ceil().long()
        torch._assert_async((lengths+extra<=capacity).all(),
            'Grasp closure tail exceeds the padded path capacity')
        # Shape every buffer from the bank capacity, never from a device value,
        # so the tail stays inside the padding a certified route already leaves.
        end_p=positions.gather(1,index[:,None,None].expand(n,1,3))
        end_q=orientations.gather(1,index[:,None,None].expand(n,1,4))
        # Grow to the bank width once; padding carries the held pose and goal so
        # no slot can publish the stale origin a fresh buffer starts with.
        pad=max(0,capacity-apertures.shape[1])
        if pad:
            apertures=torch.cat((apertures,goal[:,None].expand(n,pad)),1)
            positions=torch.cat((positions,end_p.expand(n,pad,3)),1)
            orientations=torch.cat((orientations,end_q.expand(n,pad,4)),1)
        # Address each bank slot once. Clamping scatter destinations near the
        # bank end would let inactive ticks overwrite the final closure command.
        slots=torch.arange(capacity,device=rows.device)[None]
        tail=slots>=lengths[:,None]
        ticks=(slots-index[:,None]).clamp_min(0).to(apertures.dtype)
        ramp=(last[:,None]+ticks*step).clamp(max=goal[:,None])
        # Preserve the original route and hold its terminal EE pose throughout
        # the closure. Padding after the closure holds the exact closed goal.
        apertures=torch.where(tail,ramp,apertures)
        positions=torch.where(tail[...,None],end_p,positions)
        orientations=torch.where(tail[...,None],end_q,orientations)
        return positions,orientations,apertures,lengths+extra

    def _install_grasp(self,fsm,rows,positions,orientations,apertures,lengths):
        from gr00t.rl.auto_open.grasp_capture import closure_is_monotone
        valid=closure_is_monotone(apertures,lengths)
        fsm.fail(rows[~valid],47)
        rows,positions,orientations,apertures,lengths=(value[valid] for value in
            (rows,positions,orientations,apertures,lengths))
        if not len(rows):return
        positions,orientations,apertures,lengths=self._close_to_goal(
            fsm,rows,positions,orientations,apertures,lengths)
        from gr00t.rl.data_collection.planning import record_trajectory
        record_trajectory(rows=rows,label="coupled_grasp",channels={
            "ee_position_world_m":positions,"ee_orientation_world_wxyz":orientations,
            "gripper_aperture_rad":apertures},lengths=lengths,
            accepted=torch.ones(len(rows),device=rows.device,dtype=torch.bool))
        fsm.grasp_path.install_tensor(rows,positions.float(),orientations.float(),lengths)
        fsm.grasp_aperture_path[rows]=apertures.float()
        fsm.joint_grasp_scene=self.joint_grasp_scene
        fsm.joint_grasp_model=self.joint_grasp_model
        fsm.joint_grasp_lever=self.joint_grasp_lever
        fsm.grasp_capture_seen[rows]=False
        fsm.grasp_feedback.begin(rows)
        fsm.arm_stability.clear(rows)
        fsm.grasp_settle_steps[rows]=0
        fsm.transition(rows,fsm.Stage.GRASP_HANDLE)
        fsm.stage_steps[rows]=1

    def plan_release_open(self, fsm, device_state, rows):
        """Hold the inherited EE command and open the jaws; no release path."""
        if not len(rows):
            return
        from gr00t.rl.robot_control.ee_commands import ee_command_start
        from gr00t.rl.data_collection.planning import record_trajectory

        position, orientation = ee_command_start(device_state, rows, fsm.env)
        fsm.release_hold_position_world[rows] = position.to(fsm.release_hold_position_world)
        fsm.release_hold_orientation_world[rows] = orientation.to(fsm.release_hold_orientation_world)
        record_trajectory(rows=rows, label="release_open_hold", channels={
            "ee_position_world_m": position[:, None],
            "ee_orientation_world_wxyz": orientation[:, None],
            "gripper_position_rad": fsm.q_open[rows, None],
        }, lengths=torch.ones_like(rows), accepted=torch.ones_like(rows, dtype=torch.bool))
        fsm.transition(rows, fsm.Stage.RELEASE_HANDLE)
        fsm.stage_steps[rows] = 1

    def _stage_candidate_ik(self, fsm, state, rows, positions, orientations):
        from gr00t.rl.auto_open.planning_ik import solve_candidate_ik
        from gr00t.rl.robot_control.kinematics import quaternion_xyzw_to_matrix

        cache = self.gpu_stage_constants
        if not len(rows):
            empty = torch.empty(0, device=fsm.device, dtype=torch.float64)
            return empty.bool(), empty, empty, empty
        root = state["root_states"][rows].to(torch.float64)
        lower, upper = cache["retract_lower"][rows], cache["retract_upper"][rows]
        solution, position_error, orientation_error = solve_candidate_ik(
            root[:, :3],
            root[:, [4, 5, 6, 3]],
            positions.to(torch.float64),
            quaternion_xyzw_to_matrix(orientations.to(torch.float64)[:, [1, 2, 3, 0]]),
            state["dof_pos"][rows][:, self.arm_joint_ids].to(torch.float64),
            lower,
            upper,
            iterations=120,
            damping=0.03,
        )
        margin = torch.minimum(solution - lower, upper - solution).amin(-1)
        reachable = (position_error <= PLANNING_POSITION_TOLERANCE_M) & (orientation_error <= 2.0e-4) & (margin >= 0.002)
        return reachable, position_error, orientation_error, margin

    def _panel_handle_bounds(self, fsm, device_state, rows):
        handle_pose = device_state["door_body_state_w"][rows, fsm.handle_body_idx, :7]
        center = handle_pose[:, :3] + _quat_rotate(
            handle_pose[:, 3:7], fsm.handle_center_local[rows]
        )
        axis = _quat_rotate(handle_pose[:, 3:7], fsm.handle_axis_local[rows])
        half_height = axis[:, 2].abs() * fsm.handle_half_length[rows] + fsm.handle_radius[rows]
        return torch.stack((center[:, 2] - half_height, center[:, 2] + half_height), -1)

    def plan_contact(self, fsm, device_state, rows):
        if not len(rows):
            return
        cache = self.gpu_stage_constants
        geometry = cache["geometry"]
        angle = fsm.hinge_axis_sign[rows] * device_state["door_joint_position"][rows, fsm.hinge_idx]
        rotation = _yaw_quat(angle)
        normal_sign = fsm.panel_contact_normal_sign[rows]
        normal = _quat_rotate(rotation, fsm.door_normal[rows]) * normal_sign[:, None]
        seed = torch.where(
            fsm.panel_contact_orientation_seed_valid[rows, None],
            fsm.panel_contact_orientation_seed[rows],
            device_state["ee_orn"][rows],
        )
        fsm.panel_contact_orientation_seed_valid[rows] = False
        aligned = align_vectors(_quat_rotate(seed, fsm.depth_axis_local[rows]), -normal, seed)
        # Shift only in height; rotate only about the panel normal.
        noise_rotation = _axis_angle_quat(normal, cache["panel_roll_noise"][rows])
        orientation = _quat_multiply(noise_rotation, aligned)
        # Recover current collision points in EE coordinates, then reorient them.
        bodies = device_state["robot_body_state_w"]
        fixed_pose = bodies[rows, geometry["fixed_body_idx"], :7]
        moving_pose = bodies[rows, geometry["moving_body_idx"], :7]
        fixed = fixed_pose[:, None, :3] + _quat_rotate(
            fixed_pose[:, None, 3:7], geometry["fixed_points"][None].expand(len(rows), -1, -1)
        )
        moving = moving_pose[:, None, :3] + _quat_rotate(
            moving_pose[:, None, 3:7], geometry["moving_points"][None].expand(len(rows), -1, -1)
        )
        relative = torch.cat((fixed, moving), 1) - device_state["ee_pos"][rows, None]
        local = _quat_rotate(_quat_conjugate(device_state["ee_orn"][rows])[:, None], relative)
        offsets = _quat_rotate(orientation[:, None], local)
        min_normal = (offsets * normal[:, None]).sum(-1).amin(-1)
        midplane_offset = (
            (fsm.panel_center_world[rows] - fsm.hinge_world[rows]) * fsm.door_normal[rows]
        ).sum(-1)
        surface = fsm.hinge_world[rows] + normal * (
            normal_sign * midplane_offset + cache["panel_half_thickness"][rows]
        )[:, None]
        surface[:, 2] = cache["panel_bottom_z"][rows] + cache["panel_push_height_offset"][rows]
        current_tangent = _quat_rotate(rotation, cache["panel_hinge_to_free_direction"][rows])
        baseline = (
            surface
            + (cache["panel_standoff_target_clearance"][rows] - min_normal)[:, None] * normal
        )
        baseline[:, 2] += cache["panel_vertical_noise"][rows]
        handle_z_bounds = self._panel_handle_bounds(fsm, device_state, rows)
        planned = self._forecast_panel_push(
            fsm,
            device_state,
            rows,
            baseline,
            orientation,
            normal,
            current_tangent,
            local,
            handle_z_bounds,
        )
        self._publish_panel_contact(fsm, device_state, *planned)

    def _publish_panel_contact(self, fsm, device_state, rows, desired, orientation, normal):
        if not len(rows):
            return
        cache = self.gpu_stage_constants
        selected = torch.arange(len(rows), device=fsm.device)
        last = (fsm.panel_arrival_path.length[rows] - 1).long()
        command_positions = fsm.panel_arrival_path.positions[rows, last]
        command_orientations = fsm.panel_arrival_path.orientations[rows, last]
        errors = 0
        planned = rows[selected]
        fsm.panel_contact_target_world[planned] = (
            desired[selected]
            - (
                cache["panel_push_preload"][planned]
                + cache["panel_standoff_target_clearance"][planned]
            )[:, None]
            * normal[selected]
        )
        fsm.panel_contact_command_target_world[planned] = command_positions.to(torch.float32)
        fsm.panel_contact_command_orientation_world[planned] = command_orientations.to(
            torch.float32
        )
        initialize = planned[~fsm.ee_command_valid[planned]]
        fsm.ee_command_world[initialize] = fsm.panel_contact_command_target_world[initialize]
        fsm.ee_orientation_command[initialize] = fsm.panel_contact_command_orientation_world[
            initialize
        ]
        fsm.ee_command_valid[initialize] = True
        fsm.panel_contact_plan_valid[planned] = True
        self._record_stats("panel_contact", len(planned), errors=errors)

    def _forecast_panel_push(
        self, fsm, state, rows, desired, orientation, normal, tangent, jaw_local, handle_z_bounds,
        *, candidate_reach_radius=None, recover_arc_branches=False
    ):
        from gr00t.rl.auto_open.panel_motion import panel_two_point_arc_position, panel_second_point_local
        from gr00t.rl.auto_open.panel_push_forecast import (
            PANEL_CANDIDATE_REACH_RADIUS_M,
            PANEL_PUSH_JOINT_MARGIN_RAD,
            panel_candidate_bank,
            fit_panel_surface,
            select_panel_arc,
        )

        cache = self.gpu_stage_constants
        pull_door = getattr(fsm, "pull_door", False)
        sign = fsm.hinge_axis_sign[rows].double()
        bank = panel_candidate_bank(
            desired,
            orientation,
            normal,
            tangent,
            jaw_local,
            fsm.depth_axis_local[rows],
            fsm.hinge_world[rows],
            state["root_states"][rows],
            fsm.env.get_goal_center_offset_local()[rows],
            cache["panel_standoff_target_clearance"][rows],
            cache["panel_hinge_to_free_edge"][rows],
            cache["panel_bottom_z"][rows],
            cache["panel_top_z"][rows],
            cache["panel_contact_edge_margin"][rows],
            (torch.full_like(fsm.push_comfort_reach_radius[rows], PANEL_CANDIDATE_REACH_RADIUS_M)
             if candidate_reach_radius is None else candidate_reach_radius),
            handle_z_bounds,
            sign,
            second_tip_local=panel_second_point_local(state, rows, fsm.panel_station_moving_body),
            height_upper_offset_m=0.20 if pull_door else 0.30,
        )
        self.joint_grasp_scene.update(state)
        fit_panel_surface(bank, self.joint_grasp_scene, rows, normal, fsm.panel_body_idx)
        targets, quats = bank["targets"], bank["quats"]
        tip_offset, tip_surface = bank["tip_offset"], bank["tip_surface"]
        candidate_valid, parameters = bank["geometry_valid"], bank["parameters"]
        count = targets.shape[1]
        # Fixed-size buckets reuse candidate-IK CUDA graphs across request sizes.
        bucket = 1 << (len(rows) - 1).bit_length()
        owner = torch.arange(bucket, device=fsm.device).clamp_max(len(rows) - 1)
        reachable, _, _, _ = self._stage_candidate_ik(
            fsm,
            state,
            rows[owner].repeat_interleave(count),
            targets[owner].flatten(0, 1),
            quats[owner].flatten(0, 1),
        )
        static_valid = reachable.reshape(bucket, count)[: len(rows)]
        original_endpoint = (static_valid & candidate_valid).any(-1)
        from gr00t.rl.auto_open.panel_joint_arrival import recover_joint_goals
        static_valid = recover_joint_goals(self, fsm, state, rows, bank, static_valid,
                                          force=recover_arc_branches)
        start = state["door_joint_position"][rows, fsm.hinge_idx].double()
        goal = torch.maximum(start, fsm.through_goal_hinge[rows].double())
        angle = torch.minimum(
            start[:, None]
            + torch.deg2rad(torch.arange(91, device=fsm.device, dtype=torch.float64))[None],
            goal[:, None],
        )
        angle = angle[:, None].expand(-1, count, -1)
        arc = panel_two_point_arc_position(
            tip_surface[:, :, None],
            tip_offset[:, :, None],
            bank["second_tip_offset"][:, :, None],
            fsm.hinge_world[rows].double()[:, None, None],
            sign[:, None, None] * (angle - start[:, None, None]),
            normal.double()[:, None, None],
        )
        root = state["root_states"][rows].double()
        w, x, y, z = root[:, 3:7].unbind(-1)
        base_yaw = torch.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
        origin = root[:, :3].clone()
        origin[:, 2] = 0.0
        local = _quat_rotate(_yaw_quat(-base_yaw)[:, None, None], arc - origin[:, None, None])
        local -= fsm.env.get_goal_center_offset_local()[rows].double()[:, None, None]
        outside = (
            torch.linalg.vector_norm(local[..., :2], dim=-1)
            > fsm.push_comfort_reach_radius[rows, None, None]
        )
        index = torch.arange(91, device=fsm.device)[None, None]
        first_exit = torch.where(outside, index, angle.shape[-1]).amin(-1)
        first_goal = torch.where(angle >= goal[:, None, None] - 1.0e-8, index, 90).amin(-1)
        lengths = torch.minimum(first_exit + 1, first_goal + 2)
        lengths = torch.where(candidate_valid & static_valid, lengths, torch.zeros_like(lengths))
        positions = torch.cat((targets[:, :, None], arc), dim=2).flatten(0, 1)
        orientations = quats[:, :, None].expand(-1, -1, positions.shape[1], -1).flatten(0, 1)
        inverse_options = {}
        if 'joint_arrival_mask' in bank:
            initial = state['dof_pos'][rows][:,self.arm_joint_ids].double()[:,None].expand(-1,count,-1)
            initial = torch.where(bank['joint_arrival_mask'][...,None],bank['joint_arrival_goals'],initial)
            inverse_options['initial_arm_joint_positions'] = initial.flatten(0,1)[:,None].expand(-1,positions.shape[1],-1)
        result, owner, sample = self._inverse_pose_bank(
            fsm, state, rows.repeat_interleave(count), positions, orientations, lengths.flatten(), **inverse_options
        )
        errors = torch.linalg.vector_norm(result.position_error, dim=-1)
        rotation_error = 2 * torch.asin(
            torch.linalg.vector_norm(result.orientation_error, dim=-1).clamp(0.0, 1.0)
        )
        limits = self.joint_limits.to(result.arm_joint_positions)
        joint_margin = torch.minimum(
            result.arm_joint_positions - limits[:, 0], limits[:, 1] - result.arm_joint_positions
        ).amin(-1)
        good = (
            torch.isfinite(errors)
            & (errors <= PLANNING_POSITION_TOLERANCE_M)
            & (rotation_error <= 0.01)
            & (joint_margin >= PANEL_PUSH_JOINT_MARGIN_RAD)
        )
        entry_exact = torch.linalg.vector_norm(result.orientation_error, dim=-1) <= 1.0e-4
        good &= (sample != 0) | entry_exact
        valid = torch.ones(positions.shape[:2], dtype=torch.bool, device=fsm.device)
        valid[owner, sample] = good
        if hasattr(fsm, "panel_arrival_path"):
            from gr00t.rl.auto_open.panel_arrival import validate_panel_arrivals

            bank.update(
                normal=normal.double(), tangent=tangent.double(), jaw_local=jaw_local.double()
            )
            entry_joints = (
                state["dof_pos"][rows][:, self.arm_joint_ids]
                .double()[:, None]
                .expand(-1, count, -1)
                .clone()
            )
            first = sample == 0
            entry_joints.flatten(0, 1)[owner[first]] = result.arm_joint_positions[first].to(
                entry_joints.dtype
            )
            bank["entry_joints"] = entry_joints
            selected, accepted, stop, complete = validate_panel_arrivals(
                self,
                fsm,
                state,
                rows,
                bank,
                valid.reshape(len(rows), count, -1),
                lengths,
                angle,
                candidate_valid & static_valid,
            )
        else:
            selected, accepted, stop, complete = select_panel_arc(
                valid.reshape(len(rows), count, -1),
                lengths,
                angle,
                candidate_valid & static_valid,
                minimum_progress_rad=math.radians(5.0) if pull_door else 0.0,
                prefer_longest=not pull_door,
            )
        ids = torch.arange(len(rows), device=fsm.device)
        from gr00t.rl.data_collection.planning import record_search
        record_search(rows=rows, parameters={"tip_distance_height_yaw_m_m_deg": parameters},
                      checks={"candidate_valid": candidate_valid, "static_valid": static_valid,
                              "path_samples_valid": valid.reshape(len(rows), count, -1)},
                      scores={"path_length": lengths}, selected_index=torch.where(accepted, selected, -1),
                      policy="longest_valid_panel_arc" if not pull_door else "first_valid_panel_arc")
        diagnostics = {
            "selected_tip_hinge_distance_m": parameters[ids, selected, 0],
            "selected_height_offset_m": parameters[ids, selected, 1],
            "selected_yaw_deg": parameters[ids, selected, 2],
            "accepted": accepted,
            "complete_arc": complete,
            "stop_hinge_angle_rad": stop,
            "candidate_geometry_valid": candidate_valid,
            "candidate_static_valid": static_valid,
            "candidate_first_bad_sample": torch.where(
                ~valid.reshape(len(rows), count, -1),
                torch.arange(valid.shape[1], device=fsm.device)[None, None],
                valid.shape[1],
            ).amin(-1),
        }
        last_checked = torch.minimum(
            (diagnostics["candidate_first_bad_sample"][ids, selected] - 2).clamp(0, 90),
            (lengths[ids, selected] - 2).clamp(0, 90),
        )
        diagnostics["selected_checked_sweep_rad"] = angle[ids, selected, last_checked] - start
        diagnostics["minimum_progress_rad"] = torch.full_like(
            start, math.radians(5.0) if pull_door else 0.0
        )
        diagnostics["workspace_radial_bounds_m"] = bank["radial_bounds"]
        self.path_diagnostics.append(("panel_push_forecast", rows.clone(), diagnostics))
        retry = torch.zeros_like(accepted)
        if candidate_reach_radius is None:
            retry = ~accepted & (fsm.push_comfort_reach_radius[rows] > PANEL_CANDIDATE_REACH_RADIUS_M+1e-6)
        branch_retry = torch.zeros_like(accepted)
        joint_mode = state.get('arm_joint_control_mask')
        if not recover_arc_branches and joint_mode is not None:
            branch_retry = ~accepted & ~retry & original_endpoint & joint_mode[rows]
            if hasattr(fsm,'panel_joint_arrival_visit'):
                branch_retry &= fsm.panel_joint_arrival_visit[rows] != fsm.stage_visit[rows,int(fsm.Stage.MOVE_TO_PANEL_STANDOFF)]
        # The fast bank is a support subset, not a stricter workspace gate.
        # Preserve successes; retry misses on the actual workspace, then only
        # joint-controlled failed arcs on alternative IK branches, each once.
        fsm.fail(rows[~accepted & ~retry & ~branch_retry], 45)
        fsm.push_planned_stop_hinge[rows[accepted]] = stop[accepted].float()
        fsm.panel_push_tip_offset_local[rows[accepted]] = _quat_rotate(
            _quat_conjugate(quats[ids, selected][accepted]), tip_offset[ids, selected][accepted]
        ).float()
        fsm.panel_push_tip_surface_world[rows[accepted]] = tip_surface[ids, selected][
            accepted
        ].float()
        fsm.panel_push_tip_hinge_angle[rows[accepted]] = start[accepted].float()
        output = (
            rows[accepted],
            targets[ids, selected][accepted].float(),
            quats[ids, selected][accepted].float(),
            normal[accepted],
        )
        if bool(retry.any()):
            recovered = GPUStagePlanningMixin._forecast_panel_push(
                self,fsm,state,rows[retry],desired[retry],orientation[retry],normal[retry],
                tangent[retry],jaw_local[retry],handle_z_bounds[retry],
                candidate_reach_radius=fsm.push_comfort_reach_radius[rows[retry]])
            output=tuple(torch.cat((original,extra),0)for original,extra in zip(output,recovered))
        if bool(branch_retry.any()):
            radius=(torch.full_like(fsm.push_comfort_reach_radius[rows[branch_retry]],PANEL_CANDIDATE_REACH_RADIUS_M)
                    if candidate_reach_radius is None else candidate_reach_radius[branch_retry])
            recovered = GPUStagePlanningMixin._forecast_panel_push(
                self,fsm,state,rows[branch_retry],desired[branch_retry],orientation[branch_retry],normal[branch_retry],
                tangent[branch_retry],jaw_local[branch_retry],handle_z_bounds[branch_retry],
                candidate_reach_radius=radius,recover_arc_branches=True)
            output=tuple(torch.cat((original,extra),0)for original,extra in zip(output,recovered))
        return output

    def _retract_geometry(self, state, rows):
        from gr00t.rl.auto_open.gripper_transit_geometry import GripperTransitGeometry
        self.retract_scene.update(state)
        return GripperTransitGeometry(self.retract_scene, rows, self.joint_grasp_model,
                                      state['gripper_position'][rows])

    def _retract_soft_region(self, state, rows):
        from gr00t.rl.auto_open.gripper_soft_region import GripperSoftRegion
        self.retract_scene.update(state)
        return GripperSoftRegion(self.joint_grasp_model, self.retract_scene, rows,
                                 self.gpu_stage_constants['geometry']['panel_body_idx'])

    def _retract_handle_geometry(self, state, rows, apertures):
        """The handle-only soft objective, also at scheduled closing apertures."""
        from copy import copy
        from gr00t.rl.auto_open.gripper_transit_geometry import GripperTransitGeometry
        handle = copy(self.retract_scene)
        handle.room = None
        index = self.gpu_stage_constants['geometry']['handle_body_idx']
        handle.mesh_groups = [(i,g) for i,g in handle.mesh_groups if i == index]
        handle.box_groups = [(i,c,a,h) for i,c,a,h in handle.box_groups if i == index]
        return GripperTransitGeometry(handle, rows, self.joint_grasp_model, apertures)

    def _stow_endpoint_geometry(self, fsm, state, rows):
        from gr00t.rl.auto_open.gripper_transit_geometry import GripperTransitGeometry
        self.retract_scene.update(state)
        return GripperTransitGeometry(self.retract_scene, rows, self.joint_grasp_model,
                                      fsm.q_closed[rows, None])


    def _retract_route(self, state, rows, end, end_q, *, handle_cost=False):
        from gr00t.rl.robot_control.ee_planning import plan_ee_path
        geometry = self._retract_geometry(state, rows)
        from gr00t.rl.robot_control.ee_commands import ee_command_route_state
        local = ee_command_route_state(state, rows, self.planning_environment)
        local['arm_joint_positions'] = state['dof_pos'][rows][:, self.arm_joint_ids]
        if not handle_cost:
            return plan_ee_path(local, end, end_q, self.joint_limits, geometry, geometry,
                                dt=self.planning_environment.dt)
        handle_geometry = self._retract_handle_geometry(state, rows, state['gripper_position'][rows])
        from gr00t.rl.auto_open.gripper_soft_region import RED_REGION_COST_WEIGHT
        soft_region = self._retract_soft_region(state, rows)
        from gr00t.rl.auto_open.retract_guidance import RetractGuidance
        guidance = RetractGuidance(local, state['gripper_position'][rows, 0])
        def cost(owners, positions, orientations, active):
            selected = handle_geometry.select(owners)
            gap = selected.positive_clearance(positions, orientations, .0301, active)
            proximity = 8.*((.03-gap.clamp_min(0)).clamp_min(0)/.03).square()
            angles = state['gripper_position'][rows[owners], 0, None].expand(positions.shape[:2])
            exterior = soft_region.select(owners).penalty(positions, orientations, angles)
            return (proximity + guidance.penalty(owners, positions, orientations, gap)
                    + RED_REGION_COST_WEIGHT*exterior)
        return plan_ee_path(local, end, end_q, self.joint_limits, geometry, geometry,
                            dt=self.planning_environment.dt, clearance_cost=cost,
                            node_sampler=guidance.sample_nodes, max_pose_nodes=160)

    def _retract_route_clear(self, state, rows, positions, orientations, lengths):
        from gr00t.rl.robot_control.ee_planning import sampled_ee_contact_clear
        geometry = self._retract_geometry(state, rows)
        return sampled_ee_contact_clear(geometry,geometry,positions,orientations,lengths,
                                       self.planning_environment.dt)

    def _sample_gpu_retract(self, fsm, state, rows):
        from gr00t.rl.auto_open.planning_ik import solve_candidate_ik
        from gr00t.rl.robot_control.kinematics import quaternion_xyzw_to_matrix

        cache = self.gpu_stage_constants
        endpoint_geometry = self._stow_endpoint_geometry(fsm, state, rows)
        entries = cache["retract_entries"][rows].clone()
        cache["retract_entries"][rows] += 1
        accepted = torch.zeros(len(rows), dtype=torch.bool, device=fsm.device)
        poses = torch.zeros((len(rows), 6), device=fsm.device, dtype=torch.float64)
        draws = torch.full_like(rows, 4096)
        evaluated = torch.full_like(rows, 4096)
        accepted_errors = torch.full(
            (len(rows), 3), float("nan"), device=fsm.device, dtype=torch.float64
        )
        # Fixed candidate chunks, not environment loops; remove accepted rows.
        for start in range(0, 4096, 64):
            active = torch.where(~accepted)[0]
            if not len(active):
                break
            ids = rows[active]
            local = retract_pose_samples(
                cache["arm_retract_pose_local"][ids],
                cache["arm_retract_position_noise_radius_m"][ids],
                cache["arm_retract_rotation_noise_deg"][ids] * math.pi / 180,
                cache["retract_seeds"][ids],
                entries[active],
                start,
            )
            env_ids = ids.repeat_interleave(64)
            reference = fsm.env.get_goal_reference_quat()[env_ids].to(torch.float64)
            origin = fsm.env.get_goal_reference_origin()[env_ids].to(torch.float64)
            offset = fsm.env.get_goal_center_offset_local()[env_ids].to(torch.float64)
            flat = local.flatten(0, 1)
            world = origin + _quat_rotate(reference, flat[:, :3] + offset)
            quat = _quat_multiply(reference, _euler_xyz_quat(flat[:, 3:]))
            root = state["root_states"][env_ids].to(torch.float64)
            lower, upper = cache["retract_lower"][env_ids], cache["retract_upper"][env_ids]
            solution, position_error, orientation_error = solve_candidate_ik(
                root[:, :3],
                root[:, [4, 5, 6, 3]],
                world,
                quaternion_xyzw_to_matrix(quat[:, [1, 2, 3, 0]]),
                state["dof_pos"][env_ids][:, self.arm_joint_ids].to(torch.float64),
                lower,
                upper,
                iterations=120,
                damping=0.03,
            )
            margin = torch.minimum(solution - lower, upper - solution).amin(-1)
            reachable = (
                (position_error <= PLANNING_POSITION_TOLERANCE_M) & (orientation_error <= 2.0e-4) & (margin >= 0.002)
            ).reshape(-1, 64)
            gap = endpoint_geometry.select(active).clearance(
                world.reshape(-1, 64, 3), quat.reshape(-1, 64, 4), .0061, reachable)
            collision_clear = gap >= .006
            feasible = reachable & collision_clear
            self.gpu_stage_metadata.append(
                (
                    "retract_candidates",
                    ids.clone(),
                    {
                        "entry_index": entries[active].clone(),
                        "poses": local,
                        "position_error": position_error.reshape(-1, 64),
                        "orientation_error": orientation_error.reshape(-1, 64),
                        "joint_margin": margin.reshape(-1, 64),
                        "reachable": reachable,
                        "collision_clear": collision_clear,
                        "candidate_start": torch.full_like(ids, start),
                    },
                )
            )
            found = feasible.any(-1)
            first, _ = first_feasible(feasible)
            from gr00t.rl.data_collection.planning import record_search
            record_search(rows=ids, parameters={"local_pose_xyz_rpy_m_rad": local},
                          checks={"reachable": reachable, "collision_clear": collision_clear},
                          scores={"position_error_m": position_error.reshape(-1, 64),
                                  "orientation_error_rad": orientation_error.reshape(-1, 64),
                                  "joint_margin_rad": margin.reshape(-1, 64)},
                          candidate_ids=torch.arange(start, start + 64, device=ids.device)[None].expand(len(ids), -1),
                          selected_index=torch.where(found, first, -1), policy="first_reachable_collision_free_retract_pose")
            selected = active[found]
            poses[selected] = local[found, first[found]]
            accepted[selected] = True
            draws[selected] = start + first[found] + 1
            evaluated[selected] = start + 64
            accepted_errors[selected] = torch.stack(
                (position_error, orientation_error, margin), -1
            ).reshape(-1, 64, 3)[found, first[found]]
        self.gpu_stage_metadata.append(
            (
                "retract",
                rows.clone(),
                {
                    "entry_index": entries,
                    "stage": fsm.stage[rows].clone(),
                    "accepted": accepted,
                    "draws_until_acceptance": draws,
                    "evaluated_candidates": evaluated,
                    "accepted_pose_local": poses.clone(),
                    "accepted_errors": accepted_errors,
                },
            )
        )
        self.path_diagnostics.append(
            (
                "arm_retract_randomization",
                rows.clone(),
                {
                    "entry_index": entries,
                    "accepted": accepted,
                    "draws_until_acceptance": draws,
                    "accepted_pose_local": poses.clone(),
                },
            )
        )
        fsm.fail(rows[~accepted], 46)
        fsm.active_arm_retract_pose_local[rows[accepted]] = poses[accepted].to(torch.float32)
        return rows[accepted]

    def plan_restore(self, fsm, device_state, rows):
        if not len(rows):
            return
        rows = self._sample_gpu_retract(fsm, device_state, rows)
        if not len(rows):
            return
        local = fsm.active_arm_retract_pose_local[rows]
        reference = fsm.env.get_goal_reference_quat()[rows]
        end = fsm.env.get_goal_reference_origin()[rows] + _quat_rotate(
            reference, local[:, :3] + fsm.env.get_goal_center_offset_local()[rows]
        )
        end_q = _quat_multiply(reference, _euler_xyz_quat(local[:, 3:]))
        # Continue the previous EE command; measured state remains the IK seed
        # and physical collision/contact evidence, never a Cartesian reset.
        points, quats, waypoint_lengths, found = self._retract_route(
            device_state, rows, end, end_q, handle_cost=True)
        self.path_diagnostics.append(("retract_route", rows.clone(), {
            "route_found": found.clone(), "waypoint_lengths": waypoint_lengths.clone()}))
        fsm.fail(rows[~found], 44)
        rows, end, end_q = rows[found], end[found], end_q[found]
        if not len(rows):
            return
        positions, orientations, lengths, overflow = self.pull_geometry._sample(
            points[found], quats[found], waypoint_lengths[found])
        capacity = fsm.release_restore_path.capacity
        clear = (~overflow) & (lengths <= capacity)
        fsm.fail(rows[~clear], 44)
        rows, end, end_q = rows[clear], end[clear], end_q[clear]
        if not len(rows):
            return
        planned, valid = self._stage_path(
            fsm, device_state, rows, "release_restore_path", "release_restore_path", end, end_q,
            samples=(positions[clear, :capacity], orientations[clear, :capacity], lengths[clear]),
            inverse_tolerance_m=PLANNING_POSITION_TOLERANCE_M)
        if not len(planned):
            return
        # Certify the continued commands after IK and quantization. Measured
        # contact history is independent evidence, never a replacement command.
        from gr00t.rl.auto_open.gripper_transit_geometry import select_stow_closure
        published_clear, closure_delay, closure_checks = select_stow_closure(
            self, fsm, device_state, planned, fsm.release_restore_path.positions[planned],
            fsm.release_restore_path.orientations[planned], fsm.release_restore_path.length[planned])
        fsm.release_restore_closure_delay[planned] = closure_delay.to(fsm.release_restore_closure_delay)
        fsm.release_restore_gripper_hold[planned] = device_state['gripper_command'][planned,0].to(fsm.release_restore_gripper_hold)
        self.path_diagnostics.append(('release_restore_final_geometry',planned.clone(),dict(
            admitted=published_clear.clone(),**closure_checks)))
        from gr00t.rl.data_collection.planning import record_trajectory
        record_trajectory(rows=planned,label='release_restore_final',channels={
            'ee_position_world_m':fsm.release_restore_path.positions[planned],
            'ee_orientation_world_wxyz':fsm.release_restore_path.orientations[planned]},
            lengths=fsm.release_restore_path.length[planned],accepted=published_clear)
        fsm.fail(planned[~published_clear],44)
        end, end_q = end[valid][published_clear], end_q[valid][published_clear]
        planned = planned[published_clear]
        fsm.release_endpoint_world[planned] = end
        fsm.release_endpoint_quat[planned] = end_q
        fsm.release_stable_steps[planned] = 0
        fsm.arm_stability.clear(planned)
        pull = fsm.stage[planned] == int(fsm.Stage.STOW_ARM_AFTER_PULL)
        push = fsm.stage[planned] == int(fsm.Stage.STOW_ARM_AFTER_PUSH)
        fsm.transition(planned[pull], fsm.Stage.STOW_ARM_AFTER_PULL)
        fsm.transition(planned[push], fsm.Stage.STOW_ARM_AFTER_PUSH)
        fsm.transition(planned[~pull & ~push], fsm.Stage.STOW_ARM_AND_CLOSE_GRIPPER)
        fsm.stage_steps[planned] = 1

    def plan_push_retract(self, fsm, device_state, rows):
        if not len(rows):
            return
        if fsm.pull_door:
            fsm.transition(rows, fsm.Stage.STOW_ARM_AFTER_PULL)
            self.plan_restore(fsm, device_state, rows)
            return
        fsm.transition(rows, fsm.Stage.STOW_ARM_AFTER_PUSH)
        self.plan_restore(fsm, device_state, rows)
        fsm.push_arm_detached[rows] = True
        fsm.push_recovery_settle_steps[rows] = 0

    def finalize_gpu_stage_diagnostics(self):
        """Output-only: materialize controller metadata after the run ends."""
        import numpy as np

        from gr00t.rl.auto_open.debug_trace import apply_pregrasp_metadata

        rejected = {}
        for label, rows, tensors in self.gpu_stage_metadata:
            values = {key: value.detach().cpu().numpy() for key, value in tensors.items()}
            if label == "grasp_errors":
                count = values["pitch_deg"].shape[1]
                for index, env_id in enumerate(rows.detach().cpu().tolist()):
                    diagnostics = []
                    increment = float(values["pitch_increment_rad"][index])
                    if self.controllers[env_id].target_noise.config.pregrasp_pitch_increment_rad:
                        self.controllers[env_id].target_noise._samples[
                            "positive:pregrasp_pitch_increment_rad"
                        ] = {"delta": increment}
                    for pitch_index, pitch in enumerate(values["pitch_deg"][index]):
                        selected = values["candidate"] == index * count + pitch_index
                        position_error = values["position_error"][selected]
                        orientation_error = values["orientation_error"][selected]
                        failed = np.flatnonzero(
                            ~np.isfinite(position_error)
                            | ~np.isfinite(orientation_error)
                            | (position_error > PLANNING_POSITION_TOLERANCE_M)
                            | (orientation_error > 1.0e-4)
                        )
                        first = int(failed[0]) if len(failed) else None
                        qualified=bool(values['qualified'][index,pitch_index])
                        non_ik_failure=None
                        if first is None and not qualified and values['joint_checked'][index,pitch_index]:
                            non_ik_failure=dict(reason='joint_grasp_path_planning_failed' if not values['joint_ok'][index,pitch_index] else 'followup_inverse_failed')
                        diagnostics.append(
                            dict(
                                pitch_deg=float(pitch),
                                exact=qualified,
                                joint_grasp_checked=bool(values['joint_checked'][index,pitch_index]),
                                joint_grasp_feasible=bool(values['joint_ok'][index,pitch_index]),
                                sample_count=len(position_error),
                                max_position_error_m=float(
                                    np.nan_to_num(position_error, nan=np.inf).max(initial=0.)
                                ),
                                max_orientation_error=float(
                                    np.nan_to_num(orientation_error, nan=np.inf).max(initial=0.)
                                ),
                                first_failure=None if qualified else non_ik_failure
                                if first is None
                                else (None if qualified else dict(
                                    sample_index=first,
                                    position_error_m=float(position_error[first]),
                                    orientation_error=float(orientation_error[first]),
                                )),
                                position_errors_m=position_error.tolist(),
                                orientation_errors=orientation_error.tolist(),
                                desired_positions_world=values["positions"][selected].tolist(),
                                desired_orientations_world_wxyz=values["orientations"][
                                    selected
                                ].tolist(),
                            )
                        )
                    self.controllers[env_id].pregrasp_pitch_diagnostics = diagnostics
                continue
            for index, env_id in enumerate(rows.detach().cpu().tolist()):
                controller = self.controllers[env_id]
                if label == "grasp":
                    candidate = {
                        key: values[key][index]
                        for key in ("pitch_deg", "orientation", "end_position")
                    }
                    apply_pregrasp_metadata(controller, candidate)
                elif label == "retract_candidates":
                    key = (env_id, int(values["entry_index"][index]))
                    records = rejected.setdefault(key, [])
                    base = np.asarray(controller.arm_retract_pose_local)
                    for sample in np.flatnonzero(~values["reachable"][index]):
                        pose = values["poses"][index, sample]
                        records.append(
                            dict(
                                pose_local=pose.tolist(),
                                position_delta_m=(pose[:3] - base[:3]).tolist(),
                                rpy_delta_rad=(pose[3:] - base[3:]).tolist(),
                                position_error_m=float(values["position_error"][index, sample]),
                                orientation_error_rad=float(
                                    values["orientation_error"][index, sample]
                                ),
                                joint_margin_rad=float(values["joint_margin"][index, sample]),
                            )
                        )
                elif label == "retract":
                    entry = int(values["entry_index"][index])
                    accepted = bool(values["accepted"][index])
                    pose = values["accepted_pose_local"][index]
                    errors = values["accepted_errors"][index]
                    base = np.asarray(controller.arm_retract_pose_local)
                    stage = self.Stage(int(values["stage"][index]))
                    # Restore is also entered from RELEASE_HANDLE; preserve its label.
                    if stage not in (
                        self.Stage.STOW_ARM_AFTER_PULL,
                        self.Stage.STOW_ARM_AFTER_PUSH,
                    ):
                        stage = self.Stage.STOW_ARM_AND_CLOSE_GRIPPER
                    rejected_rows = rejected.pop((env_id, entry), [])
                    record = dict(
                        entry_index=entry,
                        stage=stage.name,
                        evaluated_candidates=int(values["evaluated_candidates"][index]),
                        unreachable_candidates=len(rejected_rows),
                        rejected=rejected_rows,
                        rejected_before_acceptance=int(values["draws_until_acceptance"][index]) - 1
                        if accepted
                        else 4096,
                        draws_until_acceptance=int(values["draws_until_acceptance"][index])
                        if accepted
                        else None,
                        accepted_pose_local=pose.tolist() if accepted else None,
                        accepted_position_delta_m=(pose[:3] - base[:3]).tolist()
                        if accepted
                        else None,
                        accepted_rpy_delta_rad=(pose[3:] - base[3:]).tolist() if accepted else None,
                        accepted_position_error_m=float(errors[0]) if accepted else None,
                        accepted_orientation_error_rad=float(errors[1]) if accepted else None,
                        accepted_joint_margin_rad=float(errors[2]) if accepted else None,
                    )
                    controller.arm_retract_randomization_records.append(record)
                    controller.arm_retract_entry_count = entry + 1
                    if accepted:
                        controller.active_arm_retract_pose_local = pose.astype(np.float32)
        self.gpu_stage_metadata.clear()
