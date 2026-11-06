"""Shared grasp-planning clearance for external and basket tasks."""

GRASP_CLEARANCE_M = 0.006


def path_clearance_with_escape(gap, positions, active, *, allow_escape=None, escape_distance_m=.03):
    """A close start may leave an obstacle; the path and endpoint must clear it.

    Permit nonpenetrating starts only. The required gap increases from its
    measured initial value to 6mm over the first 3cm, then stays at 6mm.
    """
    import torch

    if allow_escape is None:
        allow_escape = torch.ones(len(gap), device=gap.device, dtype=torch.bool)
    eligible = allow_escape & torch.isfinite(gap[:, 0]) & (gap[:, 0] >= 0) & (gap[:, 0] < GRASP_CLEARANCE_M)
    travel = torch.cat((positions.new_zeros(len(positions), 1),
                        (positions[:, 1:] - positions[:, :-1]).norm(dim=-1).cumsum(-1)), -1)
    progress = (travel / escape_distance_m).clamp(0, 1)
    initial = gap[:, :1].clamp(0, GRASP_CLEARANCE_M)
    threshold = torch.where(eligible[:, None], initial + progress * (GRASP_CLEARANCE_M - initial),
                            gap.new_full(gap.shape, GRASP_CLEARANCE_M))
    # Once extra clearance has been gained, do not spend it by moving back
    # toward the obstacle during the escape prefix.
    gained = gap.clamp(0, GRASP_CLEARANCE_M).cummax(-1).values - 1e-6
    threshold = torch.where(eligible[:, None], torch.maximum(threshold, gained), threshold)
    last = active.long().sum(-1).sub(1).clamp_min(0)
    threshold[torch.arange(len(gap), device=gap.device), last] = GRASP_CLEARANCE_M
    return (((gap >= threshold) & torch.isfinite(gap)) | ~active).all(-1)
