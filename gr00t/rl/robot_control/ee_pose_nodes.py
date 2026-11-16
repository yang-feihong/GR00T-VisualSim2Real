"""Shared bounded FK proposals and local refinement for door and pick EE routes."""

import torch

from gr00t.rl.robot_control.precision import planning_precision


def _halton(count, base, reference):
    index = torch.arange(1, count + 1, device=reference.device, dtype=torch.long)
    result = reference.new_zeros(count)
    factor = 1.0
    for _ in range(7):
        factor /= base
        result += (index % base) * factor
        index = torch.div(index, base, rounding_mode="floor")
    return result


@planning_precision
def sample_pose_nodes(state, end, end_q, limits):
    """Map 128 bounded joint configurations to intermediate EE pose candidates.

    The bank mixes arm/wrist progress, folded poses, a Halton corridor,
    joint-order corners and two local wrist approaches to the fixed goal.
    Every returned pose still needs the shared collision and fixed-seed IK gates.
    """
    from gr00t.rl.robot_control.pose_planning import solve_pose_targets
    from gr00t.rl.robot_control.kinematics import b2z1_gripper_pose_and_jacobian
    from legged_gym.utils.ee_steady_inverse_gpu import _matrix_to_quaternion_wxyz

    roots, initial = state['root_states'], state['arm_joint_positions']
    result = solve_pose_targets(
        end, end_q, base_position_world=roots[:, :3],
        base_orientation_world_xyzw=roots[:, [4, 5, 6, 3]],
        initial_arm_joint_positions=initial, joint_limits=limits,
    )
    goal = result.arm_joint_positions
    along, turn = torch.meshgrid(
        torch.linspace(0,1,4,device=end.device,dtype=end.dtype),
        torch.linspace(0,1,4,device=end.device,dtype=end.dtype),indexing='ij')
    progress_by_joint = torch.stack((along,along,along,along,turn,turn),-1).reshape(16,6)
    chord = initial[:, None] + progress_by_joint[None] * (goal-initial)[:, None]
    elbow = end.new_zeros(8, 6)
    elbow[:, 1:4] = end.new_tensor([
        [.2, -.4, .2], [.4, -.8, .4], [.6, -1.2, .6],
        [-.2, .4, -.2], [-.4, .8, -.4], [-.6, 1.2, -.6],
        [0, -.3, .3], [0, .3, -.3],
    ])
    folded = torch.cat((initial[:, None] + elbow, goal[:, None] + elbow), 1)
    progress = _halton(32, 2, end)
    offsets = torch.stack([_halton(32, b, end) for b in (3, 5, 7, 11, 13, 17)], -1)*2-1
    radius = torch.minimum(.35 + .15*(goal-initial).abs(), .2*(limits[:, 1]-limits[:, 0]))
    surrounding = initial[:, None] + progress[None, :, None]*(goal-initial)[:, None]
    surrounding += radius[:, None] * offsets[None]
    ordered_progress = torch.cartesian_prod(*[end.new_tensor([0., 1.]) for _ in range(6)])[1:-1]
    ordered = initial[:, None] + ordered_progress[None]*(goal-initial)[:, None]
    wrist_shift = end.new_zeros(2, 6)
    wrist_shift[:, 5] = end.new_tensor([-.05, .05])
    wrist = goal[:, None] + wrist_shift
    joints = torch.cat((chord, folded, surrounding, ordered, wrist), 1)
    joints = torch.maximum(torch.minimum(joints, limits[:, 1]), limits[:, 0])
    count, width = joints.shape[:2]
    body = roots[:, None].expand(-1, width, -1).reshape(-1, roots.shape[-1])
    position, rotation, _ = b2z1_gripper_pose_and_jacobian(
        body[:, :3], body[:, [4, 5, 6, 3]], joints.reshape(-1, 6),
    )
    return position.reshape(count, width, 3), _matrix_to_quaternion_wxyz(rotation).reshape(count, width, 4)



@planning_precision
def refine_pose_nodes(state, positions, orientations, inverse, limits):
    """Project near-feasible interior proposals within a 3cm/0.15rad neighborhood.

    The fixed endpoints and already feasible proposals are preserved. Projected
    poses need another inverse from the same initial joints before substitution.
    """
    from dataclasses import fields
    from gr00t.rl.robot_control.kinematics import b2z1_gripper_pose_and_jacobian
    from gr00t.rl.robot_control.pose_planning import (
        PLANNING_POSITION_TOLERANCE_M, solve_pose_targets,
    )
    from legged_gym.utils.ee_steady_inverse_gpu import _matrix_to_quaternion_wxyz

    position_error = inverse.position_error.norm(dim=-1)
    orientation_error = inverse.orientation_error.norm(dim=-1)
    feasible = ((position_error <= PLANNING_POSITION_TOLERANCE_M)
                & (orientation_error <= 1e-4))
    rotation_radius = torch.sin(positions.new_tensor(.15 / 2))
    near = (position_error <= .03) & (orientation_error <= rotation_radius) & ~feasible
    near[:, 0] = False
    near[:, -1] = False
    score = (position_error / .03).square() + (orientation_error / rotation_radius).square()
    selected_scores, indices = score.masked_fill(~near, torch.inf).topk(
        min(16, positions.shape[1] - 2), largest=False)
    owner, slot = torch.where(torch.isfinite(selected_scores))
    column = indices[owner, slot]
    if not len(owner):
        return positions, orientations, inverse
    roots = state['root_states'][owner]
    projected, rotation, _ = b2z1_gripper_pose_and_jacobian(
        roots[:, :3], roots[:, [4, 5, 6, 3]], inverse.arm_joint_positions[owner, column])
    projected_q = _matrix_to_quaternion_wxyz(rotation)
    solved = solve_pose_targets(
        projected, projected_q, base_position_world=roots[:, :3],
        base_orientation_world_xyzw=roots[:, [4, 5, 6, 3]],
        initial_arm_joint_positions=state['arm_joint_positions'][owner], joint_limits=limits)
    margin = torch.minimum(solved.arm_joint_positions - limits[:, 0],
                           limits[:, 1] - solved.arm_joint_positions).amin(-1)
    accepted = ((solved.position_error.norm(dim=-1) <= PLANNING_POSITION_TOLERANCE_M)
                & (solved.orientation_error.norm(dim=-1) <= 1e-4) & (margin >= 0))
    selected_owner, selected_column = owner[accepted], column[accepted]
    pp, qq = positions.clone(), orientations.clone()
    pp[selected_owner, selected_column] = projected[accepted]
    qq[selected_owner, selected_column] = projected_q[accepted]
    refined_fields = {field.name: getattr(inverse, field.name).clone() for field in fields(inverse)}
    for field in fields(inverse):
        refined_fields[field.name][selected_owner, selected_column] = getattr(solved, field.name)[accepted]
    return pp, qq, type(inverse)(**refined_fields)


