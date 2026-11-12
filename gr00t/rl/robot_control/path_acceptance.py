"""Acceptance predicates for continuation from measured state; no motion generation."""

from functools import lru_cache

import torch


# Simulator stops are compliant. This covers numerical stop overshoot (including
# basket seed 132's 2.28e-5 rad), not the planner's inward joint safety margin.
PHYSICAL_JOINT_TOLERANCE_RAD = 1e-4


def prefix_weight(positions, orientations=None, distance_m=.05):
    """Inherited allowance expires over travelled distance, including rotation.

    Rotation uses a 10cm reference radius. Accumulated travel prevents a return
    to the initial pose from renewing the allowance. A stationary hold inherits
    the same allowance throughout; neither length nor endpoint creates a veto.
    """
    step = (positions[:, 1:] - positions[:, :-1]).norm(dim=-1)
    if orientations is not None:
        # Chord-to-angle form is well conditioned near identity; q and -q agree.
        a, b = orientations[:, 1:], orientations[:, :-1]
        chord = torch.minimum((a - b).norm(dim=-1), (a + b).norm(dim=-1))
        step = step + .4 * torch.asin((chord / 2).clamp(0, 1))
    travel = torch.cat((step.new_zeros(len(step), 1), step.cumsum(-1)), -1)
    span = torch.as_tensor(distance_m, device=step.device, dtype=step.dtype)
    return (1 - travel / span[..., None].clamp_min(1e-8)).clamp(0, 1) * (span[..., None] > 0)


def lower_bound_path(values, nominal, positions, active, *, orientations=None, distance_m=.03,
                     allow_escape=None):
    """Clearance may improve out of inherited overlap, never deepen or recur."""
    weight = prefix_weight(positions, orientations, distance_m)
    if allow_escape is not None:
        weight = weight * allow_escape[:, None]
    initial = values[:, :1].clamp_max(nominal)
    threshold = nominal + (initial - nominal) * weight
    gained = values.clamp_max(nominal).cummax(-1).values - 1e-6
    threshold = torch.maximum(threshold, gained)
    return (((values >= threshold - 1e-7) & torch.isfinite(values)) | ~active).all(-1)


def packed_prefix_allowance(values, nominal, positions, orientations, owner, sample,
                            *, lower=False, distance_m=.05, start_mask=None):
    """Return per-sample inherited allowance for packed, row-major path solves.

    Paths without a queried initial sample get no allowance. Virtual candidate
    targets must not use this function: only paths beginning at measured state.
    """
    initial = values.new_full((len(positions),), nominal)
    first = sample == 0
    initial[owner[first]] = values[first]
    excess = (nominal - initial if lower else initial - nominal).clamp_min(0)
    if start_mask is not None:
        excess = torch.where(start_mask, excess, torch.zeros_like(excess))
    weight = prefix_weight(positions, orientations, distance_m)[owner, sample]
    return excess[owner] * weight.to(values.dtype)


@lru_cache(maxsize=16)
def _urdf_physical_limits(device, dtype):
    from gr00t.rl.robot_control.arm_model import read_arm_joint_limits
    from gr00t.rl.utils.b2z1_asset import ROBOT_URDF

    return torch.as_tensor(read_arm_joint_limits(ROBOT_URDF, margin_rad=0).copy(),
                           device=device, dtype=dtype)


def physical_arm_margin(env, state, rows):
    """Actual physical stops, never the planner's inward safety margin."""
    arms = state["dof_pos"][rows][:, env.arm_joint_ids]
    bounds = getattr(env, "hard_dof_pos_limits", None)
    bounds = (_urdf_physical_limits(arms.device, arms.dtype) if bounds is None
              else bounds[env.arm_joint_ids].to(arms))
    return torch.minimum(arms - bounds[:, 0], bounds[:, 1] - arms).amin(-1)
