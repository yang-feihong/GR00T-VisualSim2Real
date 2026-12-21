"""Project compensation increments onto simultaneous loaded-contact constraints."""

from functools import lru_cache
from itertools import combinations

import torch


@lru_cache(maxsize=32)
def _active_sets(count, device):
    return tuple(torch.tensor(list(combinations(range(count), size)),
                              device=device, dtype=torch.long)
                 for size in range(1, min(count, 3) + 1))


def project_contact_increment(delta, normals, *, speed_step, axis, transverse_step,
                              transverse_limited,
                              previous=None, correction_limit_m=None):
    """Return the nearest increment satisfying n.dot(increment) >= 0.

    Callers supply unit reaction normals (or zero for inactive contacts).
    Magnitude limits join the same feasible set, so a later coordinate clamp
    cannot reintroduce an inward component. Up to three active planes suffice
    in three dimensions. A common scalar reapplies slew limits without rotating
    the selected direction. Geometry is evaluated in double precision.
    """
    if (previous is None) != (correction_limit_m is None):
        raise ValueError('Previous correction and its magnitude limit are a pair')
    d = delta.double()
    normals = normals.double()
    bounds = torch.zeros(normals.shape[:2], device=d.device, dtype=d.dtype)
    if previous is not None:
        # Include magnitude limits in the same feasible set. Clamping axes
        # after projection could rotate the increment into a loaded contact.
        eye = torch.eye(3, device=d.device, dtype=d.dtype)
        box_normals = torch.cat((eye, -eye))[None].expand(len(d), -1, -1)
        # Keep zero increment feasible for an out-of-box handoff anchor; the
        # inherited offset must unwind continuously, including under contact.
        lower = previous.double().clamp_max(-correction_limit_m)
        upper = previous.double().clamp_min(correction_limit_m)
        box_bounds = torch.cat((lower-previous.double(), previous.double()-upper), -1)
        normals = torch.cat((normals, box_normals), 1)
        bounds = torch.cat((bounds, box_bounds), 1)
    candidates = [torch.zeros_like(d)[:, None], d[:, None]]
    valid_sets = [torch.ones(len(d), 2, device=d.device, dtype=torch.bool)]
    for indices in _active_sets(normals.shape[1], str(delta.device)):
        n = normals[:, indices]
        b = bounds[:, indices]
        size = indices.shape[1]
        if size == 1:
            candidate = d[:, None] + n[:, :, 0] * (
                b[:, :, 0] - (n[:, :, 0] * d[:, None]).sum(-1))[..., None]
            valid = n[:, :, 0].square().sum(-1) > .5
        elif size == 2:
            a, c = n.unbind(-2)
            cosine = (a * c).sum(-1)
            determinant = 1 - cosine.square()
            rhs = b - (n * d[:, None, None]).sum(-1)
            denominator = determinant.clamp_min(1e-10)
            first = (rhs[:, :, 0] - cosine * rhs[:, :, 1]) / denominator
            second = (rhs[:, :, 1] - cosine * rhs[:, :, 0]) / denominator
            candidate = d[:, None] + first[..., None] * a + second[..., None] * c
            valid = (determinant > 1e-10) & (n.square().sum(-1) > .5).all(-1)
        else:
            a, c, e = n.unbind(-2)
            ce = torch.cross(c, e, dim=-1)
            ea = torch.cross(e, a, dim=-1)
            ac = torch.cross(a, c, dim=-1)
            determinant = (a * ce).sum(-1)
            valid = determinant.abs() > 1e-10
            denominator = torch.where(valid, determinant, torch.ones_like(determinant))
            candidate = (b[:, :, 0, None] * ce + b[:, :, 1, None] * ea
                         + b[:, :, 2, None] * ac) / denominator[..., None]
        candidates.append(candidate)
        valid_sets.append(valid)
    candidates = torch.cat(candidates, 1)
    valid = torch.cat(valid_sets, 1)
    feasible = ((candidates[:, :, None] * normals[:, None]).sum(-1)
                >= bounds[:, None] - 1e-12).all(-1)
    costs = (candidates - d[:, None]).square().sum(-1)
    costs = torch.where(valid & feasible & torch.isfinite(costs), costs, torch.inf)
    chosen = costs.argmin(-1)
    selected = candidates[torch.arange(len(d), device=d.device), chosen]
    # One scalar preserves every halfspace because all right-hand sides <= 0.
    scale = (speed_step / selected.abs().amax(-1).clamp_min(1e-12)).clamp_max(1)
    axis = axis.double()
    lateral = selected - (selected * axis).sum(-1, keepdim=True) * axis
    side_scale = (transverse_step.double() / lateral.norm(dim=-1).clamp_min(1e-12)).clamp_max(1)
    scale = torch.where(transverse_limited, torch.minimum(scale, side_scale), scale)
    selected = (selected * scale[:, None]).to(delta.dtype)
    return selected
