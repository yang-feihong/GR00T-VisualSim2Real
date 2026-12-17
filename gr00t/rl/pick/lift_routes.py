"""Unified lift candidate search with reachable, collision-checked trajectories."""

import torch

from gr00t.rl.robot_control.precision import planning_precision

from gr00t.rl.robot_control.planning_geometry import _quat_rotate
from gr00t.rl.robot_control.pose_planning import validate_pose_path
from gr00t.rl.pick.grasp_clearance import GRASP_CLEARANCE_M
from gr00t.rl.pick.lift import LIFT_TARGET_MIN_M, LIFT_HEIGHT_TARGET_MIN_M, plan_continuous_lift
from gr00t.rl.robot_control.motion_math import _quat_multiply
from gr00t.rl.pick.whole_body_reachability import validate_pick_pose_path
from gr00t.rl.robot_control.path_acceptance import contact_departure as _lift_contact_departure


@planning_precision
def plan_reachable_lift(state, command, physical, orientation, ground_z, dt, *,
                        toward_mount, minimum_object_height, capacity,
                        collision, geometry, object_points, object_mask, external_feedback=False):
    """Search cost-ordered lift candidates, including straight up, under one gate.

    Every candidate preserves the initial command and is checked from its first
    physical-reference sample. Translation/rotation timing and lift-height rules
    are shared; initial contact is allowed only during the first second and
    before predicted separation, with no depth monotonicity requirement.
    Reentry is rejected. Every endpoint needs the normal gap.
    """
    along, side = torch.meshgrid(command.new_tensor([0., .02, .04, .06, .08, .10, .12]),
                                command.new_tensor([0., -.04, .04]), indexing='ij')
    offsets = torch.stack((along.flatten(), side.flatten()), -1)
    rotations = command.new_tensor([(0, 0.)] + [(axis, deg) for axis in (1, 2)
                                               for deg in (-5., 5., -10., 10., -20., 20., -30., 30.)])
    offsets = offsets.repeat_interleave(len(rotations), 0)
    rotations = rotations.repeat(len(along.flatten()), 1)
    cost = offsets.norm(dim=-1) + rotations[:, 1].abs() * (torch.pi / 180) * .10
    order = cost.argsort(stable=True)
    offsets, rotations = offsets[order], rotations[order]
    count, choices = len(command), len(offsets)
    candidate_valid = torch.zeros(count, choices, device=command.device, dtype=torch.bool)
    evaluated = torch.zeros_like(candidate_valid)
    gap = command.new_full((count, choices), -torch.inf)
    chosen = torch.full((count,), -1, device=command.device, dtype=torch.long)
    capacity_exceeded = torch.ones(count, device=command.device, dtype=torch.bool)
    path = (command[:, None].expand(-1, capacity, -1).clone(),
            orientation[:, None].expand(-1, capacity, -1).clone(),
            torch.ones(count, device=command.device, dtype=torch.long))
    intended = physical[:, None].expand(-1, capacity, -1).clone()
    diagnostics = {}
    direction = toward_mount / toward_mount.norm(dim=-1, keepdim=True).clamp_min(.001)
    lateral = torch.stack((-direction[:, 1], direction[:, 0]), -1)
    inverse = state['ee_orn'].clone()
    inverse[:, 1:] *= -1
    relative_center = _quat_rotate(inverse, state['object_state'][:, :3] - state['ee_pos'])
    world = _quat_rotate(state['object_state'][:, None, 3:7], object_points)
    held = _quat_rotate(inverse[:, None], world + state['object_state'][:, None, :3]
                        - state['ee_pos'][:, None])
    scene_geometry = None
    # All environments share bounded candidate batches. Once a batch contains a
    # feasible candidate, later (higher-cost) batches cannot improve its rank.
    for begin in range(0, choices, 8):
        rows = torch.where(chosen < 0)[0]
        if not len(rows):
            break
        stop = min(begin + 8, choices)
        width = stop - begin
        owners = rows.repeat_interleave(width)
        selected_offsets, selected_rotations = offsets[begin:stop], rotations[begin:stop]
        targets = (physical[rows, None, :2] + selected_offsets[None, :, :1] * direction[rows, None]
                   + selected_offsets[None, :, 1:] * lateral[rows, None])
        local = {key: value[owners] for key, value in state.items() if key != 'arm_joint_limits'}
        limits = state['arm_joint_limits']
        local_limits = limits if limits.ndim == 2 else limits[owners]
        half = selected_rotations[:, 1].repeat(len(rows)) * (torch.pi / 360)
        delta = command.new_zeros(len(owners), 4)
        delta[:, 0] = half.cos()
        axes = selected_rotations[:, 0].long().repeat(len(rows)) + 1
        delta[torch.arange(len(owners), device=command.device), axes] = half.sin()
        end_q = _quat_multiply(orientation[owners], delta)
        end_offset_z = _quat_rotate(end_q, relative_center[owners])[:, 2]
        loss = (state['object_state'][owners, 2] - state['ee_pos'][owners, 2] - end_offset_z).clamp_min(0)
        routes, references, report = plan_continuous_lift(
            local, command[owners], physical[owners], orientation[owners], ground_z[owners], dt,
            capacity=capacity, minimum_object_height=minimum_object_height[owners] + loss,
            end_xy=targets.flatten(0, 1), end_orientation=end_q,
        )
        if not diagnostics:
            for key, value in report.items():
                if torch.is_tensor(value) and value.ndim and value.shape[0] == len(owners):
                    diagnostics[key] = value.reshape(count, width, *value.shape[1:])[:, 0].clone()
                else:
                    diagnostics[key] = value
        capacity_exceeded[rows] &= report['trajectory_capacity_exceeded'].reshape(-1, width).all(-1)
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
            reachable |= references[:, 0, 2] < ground_z[owners] + .30
        reachable &= ~report['trajectory_capacity_exceeded']
        survivors = torch.where(reachable)[0]
        if len(survivors):
            reachable[survivors], _ = validate_pick_pose_path(
                *(value[survivors] for value in routes), local['root_states'][survivors],
                local['arm_joint_positions'][survivors],
                local_limits if local_limits.ndim == 2 else local_limits[survivors],
                start_residual_fade_m=.05,
                **(dict(physical_positions=references[survivors], inherited_until_z=ground_z[owners[survivors]] + .30)
                   if external_feedback else {}),
            )
        checked = torch.where(reachable)[0]
        clearances = command.new_full((len(owners),), -torch.inf)
        collision_free = torch.zeros_like(reachable)
        if len(checked) and scene_geometry is None:
            scene_geometry = geometry() if callable(geometry) else geometry
        for offset in range(0, len(checked), 32):
            selected = checked[offset:offset + 32]
            owner = owners[selected]
            samples = int(routes[2][selected].max())
            p, q = references[selected, :samples], routes[1][selected, :samples]
            active = torch.arange(samples, device=command.device)[None] < routes[2][selected, None]
            scene = scene_geometry.select(owner)
            options = dict(query_mask=active, maximum_distance_m=GRASP_CLEARANCE_M + .0001)
            gripper = collision.gripper_pose_clearance(
                scene, p, q, state['gripper_aperture'][owner, None].expand(-1, samples), **options,
            )
            obj = scene.rigid_surface_clearance(
                p, q, held[owner], local_point_mask=object_mask[owner], **options,
            )
            clearances[selected] = torch.minimum(gripper, obj).masked_fill(~active, torch.inf).amin(-1)
            # Apply the same inherited-contact rule to every candidate, and
            # separately to jaws and payload so neither can borrow the other's
            # initial overlap allowance. Query the complete contact prefix.
            safe = torch.ones(len(selected), device=command.device, dtype=torch.bool)
            last_sample = (routes[2][selected] - 1)[:, None]
            actual_p=state.get('contact_ee_pos',state['ee_pos'])[owner,None]
            actual_q=state.get('contact_ee_orn',state['ee_orn'])[owner,None]
            actual_mask=torch.ones(actual_p.shape[:2],device=actual_p.device,dtype=torch.bool)
            actual_gripper=collision.gripper_pose_clearance(scene,actual_p,actual_q,
                state['gripper_aperture'][owner,None],query_mask=actual_mask,
                maximum_distance_m=GRASP_CLEARANCE_M+.0001)[:,0]
            actual_object=scene.rigid_surface_clearance(actual_p,actual_q,held[owner],
                local_point_mask=object_mask[owner],query_mask=actual_mask,
                maximum_distance_m=GRASP_CLEARANCE_M+.0001)[:,0]
            for distances,initial in ((gripper,actual_gripper),(obj,actual_object)):
                safe &= _lift_contact_departure(distances, active, dt,initial_gaps=initial)
                safe &= distances.gather(1, last_sample)[:, 0] >= GRASP_CLEARANCE_M
            collision_free[selected] = safe
        last = routes[2] - 1
        predicted_z = references[torch.arange(len(owners), device=command.device), last, 2] + end_offset_z
        feasible = reachable & collision_free & (predicted_z >= minimum_object_height[owners])
        candidate_valid[rows, begin:stop] = feasible.reshape(-1, width)
        evaluated[rows, begin:stop] = True
        gap[rows, begin:stop] = clearances.reshape(-1, width)
        available = feasible.reshape(-1, width)
        found = available.any(-1)
        choice = available.long().argmax(-1)
        accepted = rows[found]
        index = torch.arange(len(rows), device=command.device)[found] * width + choice[found]
        for target, value in zip(path, routes):
            target[accepted] = value[index]
        intended[accepted] = references[index]
        chosen[accepted] = begin + choice[found]
        for key, value in report.items():
            if torch.is_tensor(value) and value.ndim and value.shape[0] == len(owners):
                diagnostics[key][accepted] = value[index]
    from gr00t.rl.data_collection.planning import record_search
    record_search(parameters={"offset_m": offsets[None].expand(count, -1, -1),
                              "rotation_axis_deg": rotations[None].expand(count, -1, -1)},
                  checks={"feasible": candidate_valid}, evaluated={"feasible": evaluated},
                  scores={"clearance_m": gap}, selected_index=chosen,
                  policy="first_feasible_in_ordered_batches_of_eight")
    diagnostics.update(
        required_object_height_world_m=torch.maximum(
            torch.maximum(state["object_state"][:, 2] + LIFT_TARGET_MIN_M, ground_z + LIFT_HEIGHT_TARGET_MIN_M),
            minimum_object_height),
        trajectory_capacity_exceeded=capacity_exceeded,
        lift_route_search_found=chosen >= 0,
        lift_route_selected_candidate=chosen,
        lift_route_candidate_valid=candidate_valid,
        lift_route_candidate_evaluated=evaluated,
        lift_route_candidate_clearance_m=gap,
        lift_route_candidate_offsets_m=offsets[None].expand(count, -1, -1),
        lift_route_selected_offset_m=torch.where(
            (chosen >= 0)[:, None], offsets[chosen.clamp_min(0)], command.new_zeros(count, 2)),
        lift_route_rotation_candidates_axis_deg=rotations[None].expand(count, -1, -1),
        lift_route_selected_rotation_axis_deg=torch.where(
            (chosen >= 0)[:, None], rotations[chosen.clamp_min(0)], command.new_zeros(count, 2)),
    )
    end = (path[2] - 1).long()
    owner = torch.arange(count, device=command.device)
    diagnostics['end_ee_world'] = path[0][owner, end].clone()
    diagnostics['target_object_height_world_m'] = intended[owner, end, 2] + _quat_rotate(path[1][owner, end], relative_center)[:, 2]
    diagnostics['rotation_height_compensation_m'] = (
        state['object_state'][:, 2] - state['ee_pos'][:, 2]
        - _quat_rotate(path[1][owner, end], relative_center)[:, 2]).clamp_min(0)
    return path, intended, diagnostics
