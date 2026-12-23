"""Opening measures and subordinate refinement, shared by grasp and release."""
import torch


def opening_timing_steps(raw, progress, control_times, maximum_step):
    """Independent opening-delay and closing-advance clock directions.

    Classify controls in source-curve progress, not their execution time.
    Each direction leaves the opposite ramp of the aperture peak alone;
    acceptance and backtracking therefore cannot veto the other direction.
    """
    indices=torch.arange(raw.shape[1],device=raw.device)[None].expand_as(raw)
    plateau=raw==raw.amin(-1,keepdim=True)
    first=indices.masked_fill(~plateau,raw.shape[1]).amin(-1).to(raw)/(raw.shape[1]-1)
    last=indices.masked_fill(~plateau,-1).amax(-1).to(raw)/(raw.shape[1]-1)
    current=control_times[:,1:-1].to(raw)+progress[...,0]
    canonical=current.clamp(0,1).cummax(-1).values
    correction=canonical-current
    # The plateau must participate: when it begins before the first interior
    # control, a "before first peak" mask gives an identically zero delay.
    delay=canonical.clamp(0,maximum_step)*(canonical<last[:,None])
    advance=(1-canonical).clamp(0,maximum_step)*(canonical>first[:,None])
    return correction-delay,correction+advance


def contract_opening(raw, terminal, fraction):
    """Shrink the effective opening, including a clipped maximum plateau.

    The ordinary aperture controls still choose the curve. This extra mode
    contracts the entire curve toward its prescribed grasp aperture; it does
    not assign a pose, a closing waypoint, or a phase of robot motion.
    """
    return raw + fraction.reshape(-1, 1) * (terminal[:, None]-raw).clamp_min(0)


def trim_opening_peak(raw, terminal, fraction):
    """Trim the maximum plateau while retaining its opening/closing ramps.

    Zero preserves the original control gradient. Applying an extra maximum
    at an equal boundary would otherwise split that gradient.
    """
    fraction=fraction.reshape(-1,1)
    peak=raw.amin(-1,keepdim=True)
    ceiling=peak+fraction*(terminal[:,None]-peak).clamp_min(0)
    return torch.where(fraction==0,raw,torch.maximum(raw,ceiling))


def opening_measures(a, lengths, dt):
    """Peak radians, actual opening exposure (rad s), and open seconds.

    Zero radians is physical closure; there is no invented angle threshold.
    Integrate the published piecewise-linear command, excluding padded samples.
    """
    active = torch.arange(a.shape[1]-1, device=a.device)[None] < lengths[:, None]-1
    opening = (-a).clamp_min(0)
    exposure = ((opening[:, :-1]+opening[:, 1:])*.5).masked_fill(~active, 0).sum(-1)*dt
    duration = active & ((opening[:, :-1] > 0) | (opening[:, 1:] > 0))
    valid = torch.arange(a.shape[1], device=a.device)[None] < lengths[:, None]
    peak = opening.masked_fill(~valid, 0).amax(-1)
    return torch.stack((peak, exposure, duration.sum(-1)*dt), -1)


def subordinate_improvement(primary, opening, reference_primary, reference_opening):
    """No weighted exchange: every other term and opening measure must not rise.

    Only arithmetic roundoff is tolerated, relative to each reference term;
    zero-valued losses therefore stay exactly zero. This is an optimization
    comparison, never a new collision or penetration admission condition.
    """
    eps = torch.finfo(primary.dtype).eps
    # Opening is subordinate to avoidance, not to each unrelated regularizer.
    no_primary_increase = primary[:,0] <= reference_primary[:,0] + 8*eps*reference_primary[:,0].abs()
    no_opening_increase = (opening <= reference_opening + 8*eps*reference_opening.abs()).all(-1)
    reduced = (opening < reference_opening - 8*eps*reference_opening.abs()).any(-1)
    return no_primary_increase & no_opening_increase & reduced
