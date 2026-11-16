"""Check complete EE paths against continuous whole-body descent forecasts.

The standing controller moves the body while following a world-frame EE command.
A frozen body is the first hypothesis, not proof that an EE descent is impossible.
All hypotheses use the shared inverse, joint limits and unchanged pose tolerances.
"""

import torch

from gr00t.rl.robot_control.precision import planning_precision

from gr00t.rl.robot_control.motion_math import _quat_multiply
from gr00t.rl.robot_control.pose_planning import validate_pose_path


@planning_precision
def descent_root_paths(positions, roots, ground_z, *, rising=False):
    """Continuous, bounded crouch/forward-pitch responses starting at measured root.

    Only external descents into the low-target feedback region opt into this bank.
    There is no walking/yaw command and no change to the tool's prescribed axes.
    One response must explain the entire path; samples cannot select different bodies.
    """
    follow, lean = torch.meshgrid(
        positions.new_tensor([.25, .5, .75, 1.]),
        positions.new_tensor([0., .5, 1.]), indexing="ij",
    )
    follow, lean = follow.flatten(), lean.flatten()
    dz = positions[..., 2] - positions[:, :1, 2]
    dz = dz.clamp(min=0) if rising else dz.clamp(max=0)
    forecast = roots[:, None, None].expand(-1, len(follow), positions.shape[1], -1).clone()
    # Observed successful low grasps crouch farther than this. Limit the forecast
    # to 10cm and retain at least 35cm body height (or its measured lower height).
    shift = (follow[None, :, None] * dz[:, None]).clamp(-.10, .18)
    floor = torch.minimum(roots[:, 2], ground_z + .35)
    ceiling = torch.maximum(roots[:, 2], ground_z + .60)
    forecast[..., 2] = torch.minimum(
        torch.maximum(roots[:, None, None, 2] + shift, floor[:, None, None]),
        ceiling[:, None, None],
    )
    pitch = (-dz[:, None] * lean[None, :, None]).clamp(-.17, .17)
    half = pitch / 2
    delta = torch.stack((half.cos(), half * 0, half.sin(), half * 0), -1)
    forecast[..., 3:7] = _quat_multiply(roots[:, None, None, 3:7], delta)
    return forecast


@planning_precision
def validate_pick_pose_path(positions, orientations, lengths, roots, joints, limits,
                            *, inherited_until_z=None, feedback_ground_z=None, descent_target_z=None,
                            physical_positions=None, start_residual_fade_m=None):
    """Try the measured body first, then pooled complete descent hypotheses.

    This models the existing whole-body controller; it does not publish a root
    teleport or suppress actual arrival/contact/retention checks. The selected
    forecast is recorded so physical validation can test the assumption.
    """
    published_positions = positions
    if physical_positions is not None:
        positions = physical_positions
    options = {"deduplicate_requests": True}
    if start_residual_fade_m is not None:
        options["start_residual_fade_m"] = positions.new_full((len(positions),), start_residual_fade_m) if not torch.is_tensor(start_residual_fade_m) else start_residual_fade_m
    if inherited_until_z is not None:
        options["inherited_until_z"] = inherited_until_z
    if feedback_ground_z is not None:
        options["feedback_ground_z"] = feedback_ground_z
    valid, diagnostics = validate_pose_path(
        positions, orientations, lengths, roots, joints, limits, **options
    )
    active = torch.arange(positions.shape[1], device=positions.device)[None] < lengths[:, None]
    finite_commands = (torch.isfinite(published_positions).all(-1) | ~active).all(-1)
    valid &= finite_commands
    diagnostics["validates_physical_reference"] = torch.full_like(valid, physical_positions is not None)
    diagnostics["fixed_body_reachable"] = valid.clone()
    diagnostics["descent_body_forecast_index"] = torch.full_like(lengths, -1)
    diagnostics["lift_body_forecast_index"] = torch.full_like(lengths, -1)
    rising = physical_positions is not None and inherited_until_z is not None
    if (feedback_ground_z is None and not rising) or roots.ndim != 2:
        return valid, diagnostics
    ground = inherited_until_z - .30 if rising else feedback_ground_z
    end = (lengths - 1).clamp(0, positions.shape[1] - 1).long()
    target_z = (positions[..., 2].gather(1, end[:, None])[:, 0]
                if descent_target_z is None else descent_target_z)
    low = (positions[:, 0, 2] < inherited_until_z if rising else target_z - ground < .30)
    # Every low-feedback inverse was already checked for finiteness and joint
    # bounds by the measured-body pass. Those samples defer their static pose
    # residual regardless of body hypothesis; don't repeat 12 doomed solves.
    sane = (torch.isfinite(diagnostics["max_position_error_m"])
            & torch.isfinite(diagnostics["max_orientation_error"])
            & (diagnostics["minimum_joint_margin_rad"] >= 0))
    pending = torch.where(~valid & sane & finite_commands & low
                          & (lengths > 0) & (lengths <= positions.shape[1]))[0]
    block_size = max(128, min(1024, 262144 // (12 * positions.shape[1])))
    for offset in range(0, len(pending), block_size):
        rows = pending[offset:offset + block_size]
        width = positions.shape[1]
        if width > 256:
            width = int(lengths[rows].max())
        p, q = positions[rows, :width], orientations[rows, :width]
        body = descent_root_paths(p, roots[rows], ground[rows], rising=rising)
        n, choices = body.shape[:2]
        expand = lambda value: value[:, None].expand(-1, choices, *value.shape[1:]).flatten(0, 1)
        alternative_options = {key: expand(value[rows]) for key, value in options.items()
                               if key != "deduplicate_requests"}
        alternative_limits = limits if limits.ndim == 2 else expand(limits[rows])
        checked = None
        if feedback_ground_z is not None and not rising:
            checked = p[..., 2] - feedback_ground_z[rows, None] >= .30
            checked[:, 0] = True  # The inherited-start calculation needs sample zero.
            checked = expand(checked)
        ok, report = validate_pose_path(
            expand(p), expand(q), expand(lengths[rows]), body.flatten(0, 1),
            expand(joints[rows]), alternative_limits, deduplicate_requests=True,
            checked_mask=checked, **alternative_options,
        )
        ok = ok.reshape(n, choices)
        found = ok.any(-1)
        choice = ok.long().argmax(-1)
        selected = torch.arange(n, device=positions.device) * choices + choice
        accepted = rows[found]
        valid[accepted] = True
        for key, value in report.items():
            diagnostics[key][accepted] = value[selected[found]]
        diagnostics["lift_body_forecast_index" if rising else "descent_body_forecast_index"][accepted] = choice[found]
    return valid, diagnostics
