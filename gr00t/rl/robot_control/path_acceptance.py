"""Acceptance predicates for continuation from measured state; no motion generation."""

from functools import lru_cache

import torch


# Simulator stops are compliant. This covers numerical stop overshoot (including
# basket seed 132's 2.28e-5 rad), not the planner's inward joint safety margin.
PHYSICAL_JOINT_TOLERANCE_RAD = 1e-4
INITIAL_CONTACT_GRACE_S = 1.0


def contact_departure_mask(gaps, active, dt, *, sample_times_s=None, allow_escape=None):
    """Measured initial contact may last <1s; separation permanently ends it.

    No depth-monotonicity requirement. Unknown/padded samples cannot establish
    contact or separation, and a virtual path without sample zero inherits none.
    Callers retain their normal endpoint-clearance checks.
    """
    initial = active[:, :1] & (gaps[:, :1] <= 0)
    if allow_escape is not None:
        initial &= allow_escape[:, None]
    separated = ((gaps > 0) & active).cummax(1).values
    if sample_times_s is None:
        sample_times_s = torch.arange(gaps.shape[1], device=gaps.device,
                                      dtype=gaps.dtype)[None] * dt
    # A nominal t=1s must not slip under the deadline after float conversion.
    inherited = initial & ~separated & (sample_times_s < INITIAL_CONTACT_GRACE_S-1e-9)
    return (((gaps > 0) | inherited) & torch.isfinite(gaps)) | ~active


def contact_departure(gaps, active, dt, *, sample_times_s=None, allow_escape=None,
                      endpoint_clearance_m=None):
    valid = contact_departure_mask(gaps, active, dt, sample_times_s=sample_times_s,
                                   allow_escape=allow_escape).all(1)
    if endpoint_clearance_m is None:
        return valid
    last = (torch.arange(gaps.shape[1], device=gaps.device)[None]
            .expand_as(active).masked_fill(~active, -1).amax(1))
    endpoint = gaps.gather(1, last.clamp_min(0)[:, None])[:, 0]
    return valid & ((last < 0) | (endpoint >= endpoint_clearance_m))


def packed_contact_departure(gaps, positions, owner, sample, dt, *, allow_escape=None,
                             endpoint_clearance_m=0., sample_times_s=None):
    """Same predicate for packed IK collision queries; preserve original indices."""
    dense = gaps.new_zeros(positions.shape[:2])
    active = torch.zeros(positions.shape[:2], device=gaps.device, dtype=torch.bool)
    dense[owner, sample], active[owner, sample] = gaps, True
    okay = contact_departure_mask(dense, active, dt, allow_escape=allow_escape,
                                  sample_times_s=sample_times_s)
    last = torch.arange(dense.shape[1], device=gaps.device)[None].expand_as(active).masked_fill(~active, -1).amax(1)
    okay[owner, sample] &= (sample != last[owner]) | (gaps >= endpoint_clearance_m)
    return okay[owner, sample]


def prefix_weight(positions, orientations=None, distance_m=.05):
    """Numerical inverse-residual allowance fades over travelled distance.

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
