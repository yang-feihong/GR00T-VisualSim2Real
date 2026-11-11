"""Reachable upward release before planning another grasp after a drop."""

import torch

from gr00t.rl.pick.grasp_clearance import GRASP_CLEARANCE_M
from gr00t.rl.pick.lift import vertical_command_path
from gr00t.rl.pick.whole_body_reachability import validate_pick_pose_path


def plan_drop_retreat(state, command, orientation, ground, dt, *, limits, collision,
                      geometry, capacity=4096, low_target_feedback=False):
    """Pool vertical retreats and keep the shortest reachable, clear endpoint.

    A release starts at an existing contact. That prefix may leave the contact;
    it is not required to have the final 6mm gap before any motion has occurred.
    Beyond the first 3cm, every sample must have the normal clearance again.
    """
    rises = command.new_tensor([0., .03, .05, .08, .12, .16])
    count, choices = len(command), len(rises)
    owners = torch.arange(count, device=command.device).repeat_interleave(choices)
    physical = state['ee_pos'][owners]
    nominal = torch.maximum(command[owners, 2], ground[owners] + .315)
    zero = rises.repeat(count) == 0
    holding = zero & (nominal == command[owners, 2])
    heights = torch.where(
        zero, nominal,
        torch.maximum(physical[:, 2] + rises.repeat(count), ground[owners] + .315),
    )
    reference = torch.where(holding[:, None], command[owners], physical)
    paths, intended, report = vertical_command_path(
        command[owners], reference, orientation[owners], heights, dt,
        capacity=capacity, speed=.05, release_height=ground[owners] + .30,
    )
    intended[holding] = physical[holding, None]
    options = ({'physical_positions': intended} if low_target_feedback else {})
    reachable, _ = validate_pick_pose_path(
        *paths, state['root_states'][owners], state['arm_joint_positions'][owners], limits,
        inherited_until_z=ground[owners] + .30, start_residual_fade_m=.05, **options,
    )
    width = int(paths[2].max())
    # Use the same open-jaw volume that the subsequent pregrasp planner needs.
    active = torch.arange(width, device=command.device)[None] < paths[2][:, None]
    late = intended[:, :width, 2] >= physical[:, None, 2] + .03 - 1e-6
    end = (paths[2] - 1).long()
    late[torch.arange(len(owners), device=command.device), end] = True
    checked = active & late
    gap = collision.gripper_clearance(
        geometry.select(owners), intended[:, :width], paths[1][:, :width],
        query_mask=checked, maximum_distance_m=GRASP_CLEARANCE_M + .004,
    )
    minimum = gap.masked_fill(~checked, torch.inf).amin(-1)
    # Four millimetres extra room tolerates normal EE tracking error at arrival.
    endpoint = gap[torch.arange(len(owners), device=command.device), end]
    endpoint_margin = torch.where(holding, endpoint.new_full(endpoint.shape, GRASP_CLEARANCE_M),
                                  endpoint.new_full(endpoint.shape, GRASP_CLEARANCE_M + .004))
    valid = (reachable & ~report["trajectory_capacity_exceeded"]
             & (minimum >= GRASP_CLEARANCE_M) & (endpoint >= endpoint_margin))
    measured_gap = collision.gripper_clearance(
        geometry, state['ee_pos'][:, None], state.get('ee_orn', orientation)[:, None],
        maximum_distance_m=GRASP_CLEARANCE_M + .0001,
    )[:, 0]
    hold_safe = torch.isfinite(measured_gap[owners]) & (measured_gap[owners] >= 0)
    valid = torch.where(holding, reachable & ~report["trajectory_capacity_exceeded"] & hold_safe, valid)
    valid = valid.reshape(count, choices)
    found = valid.any(-1)
    choice = valid.long().argmax(-1)
    selected = torch.arange(count, device=command.device) * choices + choice
    path = tuple(value[selected] for value in paths)
    diagnostics = {key: value[selected] if torch.is_tensor(value) and value.ndim else value
                   for key, value in report.items()}
    diagnostics.update(
        recovery_retreat_found=found,
        recovery_retreat_candidate_valid=valid,
        recovery_retreat_candidate_rises_m=rises[None].expand(count, -1),
        recovery_retreat_selected_rise_m=rises[choice],
        recovery_retreat_endpoint_clearance_m=endpoint.reshape(count, choices),
        recovery_retreat_clearance_after_escape_m=minimum.reshape(count, choices),
        recovery_retreat_start_world_m=state['ee_pos'].clone(),
    )
    return path, intended[selected], diagnostics
