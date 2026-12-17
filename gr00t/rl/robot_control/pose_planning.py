"""Standard direct-pose and candidate/path-bank planning on the input device.

Tasks generate geometry and feasibility predicates; they must not implement
another inverse or dispatch one inverse call per candidate or path point.
"""

import math
from dataclasses import fields

import torch

from gr00t.rl.robot_control.precision import planning_precision


# Door and pick candidate, route and publication checks share one position standard.
PLANNING_POSITION_TOLERANCE_M = 0.004


@planning_precision
def solve_pose_targets(*args, deduplicate_requests=False, **kwargs):
    from legged_gym.utils.ee_steady_inverse_gpu import batched_steady_ee_inverse_no_gravity

    if not deduplicate_requests or len(args[0]) < 128:
        return batched_steady_ee_inverse_no_gravity(*args, **kwargs)
    # The fused inverse is row-independent. Identical complete requests need
    # one solve, even when repeated by depth/axis/body hypotheses. No rounding
    # or approximate pose merging is permitted.
    position, orientation = args
    count = len(position)
    limits = kwargs["joint_limits"]
    if limits.ndim == 2:
        limits = limits.expand(count, -1, -1)
    packed = torch.cat((
        position, orientation, kwargs["base_position_world"],
        kwargs["base_orientation_world_xyzw"], kwargs["initial_arm_joint_positions"],
        limits.flatten(1),
    ), -1)
    unique, owners = torch.unique(packed, dim=0, return_inverse=True)
    if len(unique) == count:
        return batched_steady_ee_inverse_no_gravity(*args, **kwargs)
    options = {key: value for key, value in kwargs.items() if key not in (
        "base_position_world", "base_orientation_world_xyzw",
        "initial_arm_joint_positions", "joint_limits",
    )}
    result = batched_steady_ee_inverse_no_gravity(
        unique[:, :3], unique[:, 3:7], base_position_world=unique[:, 7:10],
        base_orientation_world_xyzw=unique[:, 10:14],
        initial_arm_joint_positions=unique[:, 14:20], joint_limits=unique[:, 20:].reshape(-1, 6, 2),
        **options,
    )
    return type(result)(**{field.name: getattr(result, field.name)[owners] for field in fields(result)})


@planning_precision
def solve_pose_grid(
    positions,
    orientations,
    roots,
    initial_joints,
    limits,
    *,
    query_mask=None,
    max_requests=65536,
    solver=None,
    deduplicate_requests=False,
    sample_seeds=None,
):
    """Solve shared paths over a hypothesis grid, bounding GPU workspace by requests.

    Paths are [M, T, xyz], seeds are [..., M, joints], and roots either
    [..., M, rigid-state] or [..., M, T, rigid-state]. Inactive results are
    NaN/false. An entirely empty request set returns None without invoking IK.
    """
    if positions.ndim != 3 or positions.shape[-1] != 3 or max_requests < 1:
        raise ValueError("Pose grids require [paths, samples, xyz] and a positive request limit")
    count, length = positions.shape[:2]
    if orientations.shape != (count, length, 4) or initial_joints.shape[-2:] != (count, 6):
        raise ValueError("Pose grid path and joint-seed dimensions disagree")
    leading = initial_joints.shape[:-1]
    if sample_seeds is not None and sample_seeds.shape != (*leading,length,6):
        raise ValueError('Per-sample inverse seeds must match the pose grid')
    moving = roots.shape == (*leading, length, 13)
    if not moving and roots.shape != (*leading, 13):
        raise ValueError("Pose grid body poses must match the seed/path dimensions")
    if query_mask is not None and query_mask.shape != (count, length):
        raise ValueError("Pose grid mask must match the shared paths")
    if query_mask is not None and query_mask.dtype != torch.bool:
        raise ValueError("Pose grid mask must be boolean")
    if limits.ndim == 2:
        if limits.shape != (6, 2):
            raise ValueError("Shared pose grid joint limits must have shape [6, 2]")
        limit_mode = "shared"
    elif limits.shape == (*leading, 6, 2):
        limit_mode = "seed"
    elif limits.shape == (*leading, length, 6, 2):
        limit_mode = "point"
    else:
        raise ValueError("Pose grid joint limits must be shared, per seed or per point")
    total = math.prod(leading) * length
    flat_roots = roots.reshape(-1, 13)
    flat_joints = initial_joints.reshape(-1, 6)
    flat_limits = limits if limit_mode == "shared" else limits.reshape(-1, 6, 2)
    dense, result_type = {}, None
    solve = solve_pose_targets if solver is None else solver
    for start in range(0, total, max_requests):
        block = torch.arange(start, min(start + max_requests, total), device=positions.device)
        if query_mask is not None:
            block = block[query_mask[(block // length) % count, block % length]]
        if not len(block):
            continue
        owner, time = (block // length) % count, block % length
        body = flat_roots[block if moving else block // length]
        joint_limits = limits
        if limit_mode != "shared":
            joint_limits = flat_limits[block // length if limit_mode == "seed" else block]
        result = solve(
            positions[owner, time],
            orientations[owner, time],
            base_position_world=body[:, :3],
            base_orientation_world_xyzw=body[:, [4, 5, 6, 3]],
            initial_arm_joint_positions=(flat_joints[block // length] if sample_seeds is None
                else sample_seeds.reshape(-1,6)[block]),
            joint_limits=joint_limits,
            **({"deduplicate_requests": True} if deduplicate_requests and solver is None else {}),
        )
        result_type = type(result)
        for field in fields(result):
            value = getattr(result, field.name)
            if field.name not in dense:
                dense[field.name] = torch.full(
                    (*leading, length, *value.shape[1:]),
                    False if value.dtype == torch.bool else torch.nan,
                    device=value.device,
                    dtype=value.dtype,
                )
            dense[field.name].reshape(-1, *value.shape[1:])[block] = value
    return None if result_type is None else result_type(**dense)


def first_feasible(feasible):
    """First valid entry of an already ordered candidate bank; no host reads."""
    return feasible.to(torch.int64).argmax(-1), feasible.any(-1)


def pose_bank_errors(position_error, orientation_error, owner, count):
    """Worst inverse residual per path; nonfinite samples always reject a path."""
    errors = []
    for residual in (position_error, orientation_error):
        value = torch.linalg.vector_norm(residual, dim=-1)
        worst = torch.zeros(count, device=value.device, dtype=value.dtype)
        worst.scatter_reduce_(
            0, owner, torch.nan_to_num(value, nan=torch.inf, posinf=torch.inf), reduce="amax"
        )
        errors.append(worst)
    return tuple(errors)


def low_target_feedback_mask(positions, ground_z=None):
    """Only opted-in task references below 30cm use runtime command calibration."""
    if ground_z is None:
        return torch.zeros(positions.shape[:-1], device=positions.device, dtype=torch.bool)
    return (positions[..., 2] - ground_z[:, None]) < 0.30


def pose_target_admissible(position_error, orientation_error, positions, *, ground_z=None):
    """Static inverse residual cannot veto a reference owned by low-height feedback."""
    finite = torch.isfinite(position_error).all(-1) & torch.isfinite(orientation_error).all(-1)
    exact = (position_error.norm(dim=-1) <= PLANNING_POSITION_TOLERANCE_M) & (orientation_error.norm(dim=-1) <= 1e-4)
    return finite & (exact | low_target_feedback_mask(positions, ground_z))


@planning_precision
def validate_pose_path(positions, orientations, lengths, roots, joints, limits,
                       *, inherited_until_z=None, feedback_ground_z=None, deduplicate_requests=False, checked_mask=None, start_residual_fade_m=None, terminal_residual_fade_m=None, sample_seeds=None, max_joint_step_rad=None, inverse_result=None):
    """Check task paths with the shared inverse and 4mm position tolerance.

    Validate the original references, without replacing commands by achieved poses.
    Moving-base paths must provide one predicted root pose per trajectory sample.
    An inverse_result may reuse the solve of this exact grid for CAD sweeps.
    """
    count, width = positions.shape[:2]
    active = torch.arange(width, device=positions.device)[None] < lengths[:, None]
    sample_ok = (
        torch.isfinite(positions).all(-1)
        & torch.isfinite(orientations).all(-1)
        & ((orientations.norm(dim=-1) - 1).abs() <= 1.0e-4)
    )
    query = active & sample_ok
    if checked_mask is not None:
        if checked_mask.shape != active.shape or checked_mask.dtype != torch.bool:
            raise ValueError("Checked sample mask must match the pose path")
        query &= checked_mask
    solve_query = query.clone()
    if terminal_residual_fade_m is not None:
        boundary = (lengths-1).clamp(0,width-1)
        solve_query[torch.arange(count,device=positions.device),boundary] = True
    feedback = low_target_feedback_mask(positions, feedback_ground_z) & active
    result = inverse_result if inverse_result is not None else solve_pose_grid(
        positions, orientations, roots, joints,
        limits, query_mask=solve_query, deduplicate_requests=deduplicate_requests,
        **({} if sample_seeds is None else {'sample_seeds':sample_seeds}),
    )
    if result is not None and (result.position_error.shape != (*positions.shape[:2],3)
                              or result.orientation_error.shape != (*positions.shape[:2],3)
                              or result.arm_joint_positions.shape != (*positions.shape[:2],6)):
        raise ValueError('Cached inverse result must match the exact pose grid')
    owner, sample = torch.where(query)
    if result is None:
        position_error = positions.new_full((count,), torch.inf)
        rotation_error = position_error.clone()
        joint_margin = -position_error
        bad = active.clone()
    else:
        position_error, rotation_error = pose_bank_errors(
            result.position_error[owner, sample], result.orientation_error[owner, sample],
            owner, count,
        )
        solution = result.arm_joint_positions[owner, sample]
        bounds = limits if limits.ndim == 2 else limits[owner]
        margin = torch.minimum(solution - bounds[..., 0], bounds[..., 1] - solution).amin(-1)
        margin = margin.to(position_error.dtype)
        joint_margin = torch.full_like(position_error, torch.inf)
        joint_margin.scatter_reduce_(
            0, owner, torch.nan_to_num(margin, nan=-torch.inf), reduce="amin"
        )
        position_tolerance = torch.full_like(result.position_error[..., 0], PLANNING_POSITION_TOLERANCE_M)
        orientation_tolerance = torch.full_like(position_tolerance, 1.0e-4)
        if feedback_ground_z is not None:
            # Alignment starts at the already measured, accepted pregrasp pose.
            # A few mm of inherited inverse residual above 30cm must not prevent
            # descent into the feedback region. Admit no increase: that residual
            # allowance shrinks to zero at 30cm; other high poses stay strict.
            last = (lengths - 1).clamp(0, width - 1).long()
            endpoint_low = feedback.gather(1, last[:, None])[:, 0]
            height = positions[..., 2] - feedback_ground_z[:, None] - 0.30
            weight = (height / height[:, :1].clamp_min(1e-6)).clamp(0, 1)
            weight *= endpoint_low[:, None] & (height[:, :1] > 0)
            position_tolerance += weight * result.position_error[:, 0].norm(dim=-1)[:, None]
            orientation_tolerance += weight * result.orientation_error[:, 0].norm(dim=-1)[:, None]
        if inherited_until_z is not None:
            # A low lift starts at an already published, compensated command.
            # Preserve that command instead of snapping it to measured state.
            # Its inherited residual must disappear as the command rises to 30cm;
            # no new or larger residual is admitted by this continuation rule.
            span = (inherited_until_z - positions[:, 0, 2]).clamp_min(1.0e-6)
            weight = ((inherited_until_z[:, None] - positions[..., 2]) / span[:, None]).clamp(0, 1)
            inherited = result.position_error[:, 0].norm(dim=-1)
            position_tolerance += weight * inherited[:, None]
            # The accepted low command can also have a constrained inverse's
            # orientation residual. Its continuation must not demand an instant
            # orientation correction at sample zero; no growth is allowed and
            # the original orientation standard resumes at 30cm.
            inherited_rotation = result.orientation_error[:, 0].norm(dim=-1)
            orientation_tolerance += weight * inherited_rotation[:, None]
        if start_residual_fade_m is not None:
            # Continue a previously accepted command instead of demanding an
            # instantaneous correction at sample zero. The inherited residual
            # may only shrink, and normal precision resumes after the prefix.
            span = positions.new_tensor(start_residual_fade_m) if not torch.is_tensor(start_residual_fade_m) else start_residual_fade_m.to(positions)
            span = span.expand(count)
            from gr00t.rl.robot_control.path_acceptance import prefix_weight
            weight = prefix_weight(positions, orientations, span)
            initial_p = result.position_error[:, 0].norm(dim=-1)
            initial_q = result.orientation_error[:, 0].norm(dim=-1)
            position_tolerance = torch.maximum(position_tolerance, initial_p[:, None] * weight)
            # Retain the inverse's ordinary angular precision around the
            # decaying inherited residual. Otherwise sub-tolerance solver
            # variation between almost identical starting poses rejects an
            # escape before it has travelled even a tenth of a millimetre.
            orientation_tolerance += initial_q[:, None] * weight
        if terminal_residual_fade_m is not None:
            from gr00t.rl.robot_control.path_acceptance import terminal_weight
            own = torch.arange(count,device=positions.device)
            weight = terminal_weight(positions,orientations,lengths,terminal_residual_fade_m)
            end_p = result.position_error[own,boundary].norm(dim=-1)
            end_q = result.orientation_error[own,boundary].norm(dim=-1)
            position_tolerance = torch.maximum(position_tolerance,end_p[:,None]*weight)
            orientation_tolerance += end_q[:,None]*weight
        bad = active & ~sample_ok
        bad[owner, sample] |= (
            (((result.position_error[owner, sample].norm(dim=-1) > position_tolerance[owner, sample])
              | (result.orientation_error[owner, sample].norm(dim=-1) > orientation_tolerance[owner, sample]))
             & ~feedback[owner, sample])
            | ~torch.isfinite(result.position_error[owner, sample]).all(-1)
            | ~torch.isfinite(result.orientation_error[owner, sample]).all(-1)
            | ~torch.isfinite(margin) | (margin < 0)
        )
        if sample_seeds is not None:
            # A different endpoint branch is not permission to teleport to it.
            # The witness must start at the actual arm configuration, and the
            # dense solved configurations must follow a bounded joint path.
            starts_here=(sample_seeds[:,0]-joints).abs().amax(-1)<=1e-7
            bad[:,0] |= ~starts_here
            if max_joint_step_rad is not None:
                adjacent=solve_query[:,1:] & solve_query[:,:-1]
                step=(result.arm_joint_positions[:,1:]-result.arm_joint_positions[:,:-1]).abs().amax(-1)
                guide_step=(sample_seeds[:,1:]-sample_seeds[:,:-1]).abs().amax(-1)
                bad[:,1:] |= adjacent & ((step>max_joint_step_rad+1e-7)
                                           | (guide_step>max_joint_step_rad+1e-7))
    valid = (~bad.any(-1) & (lengths > 0) & (lengths <= width)
             & torch.isfinite(position_error) & torch.isfinite(rotation_error)
             & torch.isfinite(joint_margin) & (joint_margin >= 0))
    first_bad = torch.where(bad, torch.arange(width, device=positions.device), width).amin(-1)
    return valid, {
        "reachable": valid,
        "max_position_error_m": position_error,
        "max_orientation_error": rotation_error,
        "minimum_joint_margin_rad": joint_margin,
        "first_unreachable_sample": torch.where(valid, -1, first_bad),
        "checked_samples": query.sum(-1),
        "static_reachable": valid & (position_error <= PLANNING_POSITION_TOLERANCE_M) & (rotation_error <= 1e-4),
        "low_target_feedback_samples": feedback.sum(-1),
        "inherits_low_command_offset": (
            torch.zeros(count, device=positions.device, dtype=torch.bool)
            if inherited_until_z is None else positions[:, 0, 2] < inherited_until_z
        ),
    }


def best_feasible(feasible, cost):
    """Minimum-cost valid entry, preserving the first index on ties."""
    return cost.masked_fill(~feasible, torch.inf).argmin(-1), feasible.any(-1)


class PosePlanningMixin:
    def _inverse_pose_bank(
        self,
        fsm,
        device_state,
        env_ids,
        desired_positions,
        desired_orientations,
        lengths,
        *,
        initial_arm_joint_positions=None,
    ):
        rows = torch.as_tensor(env_ids, dtype=torch.int64, device=fsm.device)
        arms = device_state["dof_pos"][rows][:, self.arm_joint_ids]
        roots = device_state["root_states"][rows]
        owner, sample = torch.where(
            torch.arange(desired_positions.shape[1], device=fsm.device)[None, :] < lengths[:, None]
        )
        result = solve_pose_targets(
            desired_positions[owner, sample],
            desired_orientations[owner, sample],
            base_position_world=roots[owner, :3],
            base_orientation_world_xyzw=roots[owner][:, [4, 5, 6, 3]],
            initial_arm_joint_positions=(
                arms[owner]
                if initial_arm_joint_positions is None
                else initial_arm_joint_positions[owner, sample]
            ),
            joint_limits=self.joint_limits,
        )
        return result, owner, sample
