"""Continuous lift alternatives with bounded wrist rotation and held-object clearance."""

import torch

from gr00t.rl.robot_control.planning_geometry import _quat_rotate
from gr00t.rl.robot_control.pose_planning import validate_pose_path
from gr00t.rl.pick.grasp_clearance import GRASP_CLEARANCE_M
from gr00t.rl.pick.lift import plan_continuous_lift
from gr00t.rl.robot_control.motion_math import _quat_multiply
from gr00t.rl.pick.whole_body_reachability import validate_pick_pose_path


def plan_reachable_lift(state, command, physical, orientation, ground_z, dt, *,
                        end_xy, toward_mount, minimum_object_height, capacity,
                        collision, geometry, object_points, object_mask, external_feedback=False):
    """Keep an executable nominal lift; otherwise pool several inward routes.

    All routes retain the previous command and orientation at their start.
    After a 4cm vertical release they may turn the wrist and move inward while
    still rising. The actual held object and closed gripper must both clear the
    environment; rotating the object must not reduce its required final height.
    """
    path, intended, diagnostics = plan_continuous_lift(
        state, command, physical, orientation, ground_z, dt, capacity=capacity,
        minimum_object_height=minimum_object_height, end_xy=end_xy,
    )
    def validate(path, references, roots, joints, limits, ground):
        return validate_pick_pose_path(
            *path, roots, joints, limits, start_residual_fade_m=.05,
            **(dict(physical_positions=references, inherited_until_z=ground + .30)
               if external_feedback else {}),
        )
    valid, _ = validate(
        path, intended, state['root_states'], state['arm_joint_positions'], state['arm_joint_limits'], ground_z,
    )
    valid &= ~diagnostics["trajectory_capacity_exceeded"]
    required_object_height = diagnostics['required_object_height_world_m'].clone()
    along, side = torch.meshgrid(command.new_tensor([0., .02, .04, .06, .08, .10, .12]),
                                command.new_tensor([0., -.04, .04]), indexing='ij')
    offsets = torch.stack((along.flatten(), side.flatten()), -1)
    # Local pitch/yaw alternatives are pooled, not one inverse solve per pose.
    rotations = command.new_tensor([(0, 0.)] + [(axis, deg) for axis in (1, 2)
                                               for deg in (-5., 5., -10., 10., -20., 20., -30., 30.)])
    offsets = offsets.repeat_interleave(len(rotations), 0)
    rotations = rotations.repeat(len(along.flatten()), 1)
    order = (offsets.norm(dim=-1) + rotations[:, 1].abs() * (torch.pi / 180) * .10).argsort(stable=True)
    offsets = offsets[order]
    rotations = rotations[order]
    count, choices = len(command), len(offsets)
    candidate_valid = torch.zeros(count, choices + 1, device=command.device, dtype=torch.bool)
    candidate_valid[:, 0] = valid
    gap = command.new_full((count, choices), -torch.inf)
    chosen = torch.where(valid, 0, -1)
    diagnostics['lift_route_nominal_reachable'] = valid.clone()
    rows = torch.where(~valid & ~diagnostics["trajectory_capacity_exceeded"])[0]
    if len(rows):
        owners = rows.repeat_interleave(choices)
        direction = toward_mount / toward_mount.norm(dim=-1, keepdim=True).clamp_min(.001)
        lateral = torch.stack((-direction[:, 1], direction[:, 0]), -1)
        targets = (command[rows, None, :2] + offsets[None, :, :1] * direction[rows, None]
                   + offsets[None, :, 1:] * lateral[rows, None])
        local = {key: value[owners] for key, value in state.items()
                 if key != 'arm_joint_limits'}
        limits = state['arm_joint_limits']
        local_limits = limits if limits.ndim == 2 else limits[owners]
        half = rotations[:, 1].repeat(len(rows)) * (torch.pi / 360)
        delta = command.new_zeros(len(owners), 4)
        delta[:, 0] = half.cos()
        delta[torch.arange(len(owners), device=command.device), rotations[:, 0].long().repeat(len(rows)) + 1] = half.sin()
        end_q = _quat_multiply(orientation[owners], delta)
        inverse = state['ee_orn'].clone()
        inverse[:, 1:] *= -1
        relative_center = _quat_rotate(inverse, state['object_state'][:, :3] - state['ee_pos'])
        end_offset_z = _quat_rotate(end_q, relative_center[owners])[:, 2]
        loss = (state['object_state'][owners, 2] - state['ee_pos'][owners, 2] - end_offset_z).clamp_min(0)
        routes, references, report = plan_continuous_lift(
            local, command[owners], physical[owners], orientation[owners], ground_z[owners], dt,
            capacity=capacity, minimum_object_height=minimum_object_height[owners] + loss,
            end_xy=targets.flatten(0, 1),
            end_orientation=end_q,
        )
        # Reject coarse failures in parallel before paying for every retimed
        # sample. Survivors still undergo the complete publication-equivalent IK.
        active = torch.arange(capacity, device=command.device)[None] < routes[2][:, None]
        coarse = active & ((torch.arange(capacity, device=command.device)[None] % 16 == 0)
                           | (torch.arange(capacity, device=command.device)[None] == routes[2][:, None] - 1))
        checked_positions = references if external_feedback else routes[0]
        reachable, _ = validate_pose_path(
            checked_positions, routes[1], routes[2], local['root_states'], local['arm_joint_positions'], local_limits,
            checked_mask=coarse, deduplicate_requests=True, start_residual_fade_m=.05,
            **(dict(inherited_until_z=ground_z[owners] + .30) if external_feedback else {}),
        )
        if external_feedback:
            # The full whole-body check, not the static coarse filter, decides
            # low compensated lifts that may require the existing body response.
            reachable |= references[:, 0, 2] < ground_z[owners] + .30
        survivors = torch.where(reachable & ~report['trajectory_capacity_exceeded'])[0]
        if len(survivors):
            ok, _ = validate(
                tuple(value[survivors] for value in routes), references[survivors],
                local['root_states'][survivors], local['arm_joint_positions'][survivors],
                local_limits if local_limits.ndim == 2 else local_limits[survivors],
                ground_z[owners[survivors]],
            )
            reachable[survivors] = ok
        # Use the actual grasped object pose; do not assume it is centred in EE.
        world = _quat_rotate(state['object_state'][:, None, 3:7], object_points)
        held = _quat_rotate(inverse[:, None], world + state['object_state'][:, None, :3]
                            - state['ee_pos'][:, None])
        checked = torch.where(reachable)[0]
        clearances = command.new_full((len(owners),), -torch.inf)
        scene_geometry = (geometry() if callable(geometry) else geometry) if len(checked) else None
        for offset in range(0, len(checked), 32):
            selected = checked[offset:offset + 32]
            owner = owners[selected]
            width = int(routes[2][selected].max())
            p, q = references[selected, :width], routes[1][selected, :width]
            active = torch.arange(width, device=command.device)[None] < routes[2][selected, None]
            # The prefix is identical to the existing vertical lift. Inspect all
            # new inward samples, beginning before any horizontal displacement.
            active &= references[selected, :width, 2] >= physical[owner, None, 2] + .04
            scene = scene_geometry.select(owner)
            options = dict(query_mask=active, maximum_distance_m=GRASP_CLEARANCE_M + .0001)
            gripper = collision.gripper_pose_clearance(
                scene, p, q, state['gripper_aperture'][owner, None].expand(-1, width), **options,
            )
            obj = scene.rigid_surface_clearance(
                p, q, held[owner], local_point_mask=object_mask[owner], **options,
            )
            minimum = torch.minimum(gripper, obj).masked_fill(~active, torch.inf).amin(-1)
            clearances[selected] = minimum
        end_index = routes[2] - 1
        predicted_center_z = references[torch.arange(len(owners), device=command.device), end_index, 2] + end_offset_z
        feasible = (reachable & ~report["trajectory_capacity_exceeded"] & (clearances >= GRASP_CLEARANCE_M)
                    & (predicted_center_z >= minimum_object_height[owners]))
        candidate_valid[rows, 1:] = feasible.reshape(len(rows), choices)
        gap[rows] = clearances.reshape(len(rows), choices)
        available = feasible.reshape(len(rows), choices)
        found = available.any(-1)
        choice = available.long().argmax(-1)
        accepted = rows[found]
        index = torch.arange(len(rows), device=rows.device)[found] * choices + choice[found]
        path[0][accepted], path[2][accepted] = routes[0][index], routes[2][index]
        path = (path[0], path[1].clone(), path[2])
        path[1][accepted] = routes[1][index]
        intended[accepted] = references[index]
        chosen[accepted] = choice[found] + 1
        for key, value in report.items():
            if torch.is_tensor(value) and value.ndim and value.shape[0] == len(owners):
                diagnostics[key][accepted] = value[index]
    diagnostics.update(
        lift_route_search_found=chosen >= 0,
        lift_route_selected_candidate=chosen,
        lift_route_candidate_valid=candidate_valid,
        lift_route_candidate_clearance_m=gap,
        lift_route_candidate_offsets_m=offsets[None].expand(count, -1, -1),
        lift_route_selected_offset_m=torch.where(
            (chosen > 0)[:, None], offsets[(chosen - 1).clamp_min(0)], command.new_zeros(count, 2)
        ),
        lift_route_rotation_candidates_axis_deg=rotations[None].expand(count, -1, -1),
        lift_route_selected_rotation_axis_deg=torch.where(
            (chosen > 0)[:, None], rotations[(chosen - 1).clamp_min(0)], command.new_zeros(count, 2)
        ),
    )
    end = (path[2] - 1).long()
    diagnostics['end_ee_world'] = path[0][torch.arange(count, device=command.device), end].clone()
    inverse = state['ee_orn'].clone()
    inverse[:, 1:] *= -1
    center = _quat_rotate(inverse, state['object_state'][:, :3] - state['ee_pos'])
    diagnostics['target_object_height_world_m'] = (
        intended[torch.arange(count, device=command.device), end, 2]
        + _quat_rotate(path[1][torch.arange(count, device=command.device), end], center)[:, 2]
    )
    diagnostics['required_object_height_world_m'] = required_object_height
    diagnostics['rotation_height_compensation_m'] = (
        state['object_state'][:, 2] - state['ee_pos'][:, 2]
        - _quat_rotate(path[1][torch.arange(count, device=command.device), end], center)[:, 2]
    ).clamp_min(0)
    return path, intended, diagnostics
