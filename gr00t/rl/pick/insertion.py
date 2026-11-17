"""One-dimensional static jaw support search and measured closing feedback."""

import torch

from gr00t.rl.robot_control.planning_geometry import _quat_rotate
from gr00t.rl.pick.pocket import gripper_contact_profiles


def tool_cloud(state, points, mask):
    inverse = state["ee_orn"].clone()
    inverse[:, 1:] *= -1
    local = _quat_rotate(
        inverse[:, None], _quat_rotate(state["object_state"][:, None, 3:7], points)
    )
    first = mask.long().argmax(-1)
    valid = local.gather(1, first[:, None, None].expand(-1, 1, 3))
    local = torch.where(mask[..., None], local, valid)
    relative = _quat_rotate(inverse, state["object_state"][:, :3] - state["ee_pos"])
    return local, relative


def moving_gap(local, centers, angle, profiles):
    if local.is_cuda:
        from gr00t.rl.pick.contact_profile_kernel import moving_profile_minimum

        return moving_profile_minimum(local, centers, angle, profiles.maps["moving"])
    extra = angle.ndim - centers.ndim + 1
    points = (local[:, :, None] + centers[..., None, :]).reshape(
        *centers.shape[:-1], *((1,) * extra), local.shape[-2], 3
    )
    c, s = angle.cos()[..., None], angle.sin()[..., None]
    x = points[..., 0] * c + points[..., 2] * s
    z = -points[..., 0] * s + points[..., 2] * c
    height, _, valid = profiles.sample(
        "moving", torch.stack((x, points[..., 1].expand_as(x)), -1), normals=False
    )
    return (height - z).masked_fill(~valid, torch.inf).amin(-1)


def fixed_touch(local, centers, profiles):
    if local.is_cuda:
        from gr00t.rl.pick.contact_profile_kernel import fixed_profile_centers

        return fixed_profile_centers(local, centers, profiles.maps["fixed"])
    p = local[:, :, None] + centers[..., None, :]
    height, _, valid = profiles.sample("fixed", p[..., :2], normals=False)
    required = (height - p[..., 2]).masked_fill(~valid, -torch.inf).amax(-1)
    result = centers.clone()
    result[..., 2] += torch.where(torch.isfinite(required), required, 0)
    return result, torch.isfinite(required)


def jaw_gaps(state, points, mask, aperture):
    """Signed actual gaps in the closing plane, using fixed object orientation."""
    local, relative = tool_cloud(state, points, mask)
    profiles = gripper_contact_profiles(str(local.device))
    centers = relative[:, None, None]
    touching, valid = fixed_touch(local[:, None], centers * centers.new_tensor([1, 1, 0]), profiles)
    # fixed_touch computes absolute object Z for first fixed-jaw contact.
    fixed = relative[:, 2] - touching[:, 0, 0, 2]
    moving = moving_gap(local[:, None], centers, aperture[:, None, None], profiles)[:, 0, 0]
    return torch.stack((fixed, moving), -1).masked_fill(~valid[:, 0, 0, None], torch.inf)


def balanced_placement(local, centers, profiles):
    """Place the fully open jaws with equal gaps around the target."""
    opening_angle = centers.new_full((len(centers), 1, 1), torch.pi / 3)
    touching, _ = fixed_touch(local[:, None], centers, profiles)
    opening = centers[..., 0] * 0 + opening_angle
    open_gap = moving_gap(local[:, None], touching, opening, profiles)
    # Place the open gripper on both sides with equal initial gaps. No contact
    # is requested during alignment or extension. Bisection is parallel in D.
    lower = touching[..., 2].clone()
    upper = lower + torch.nan_to_num(open_gap, posinf=0).clamp_min(0) + 0.05
    balanced = touching.clone()
    for _ in range(16):
        mid = (lower + upper) / 2
        balanced[..., 2] = mid
        mg = moving_gap(local[:, None], balanced, opening, profiles)
        fg = mid - touching[..., 2]
        lower = torch.where(mg > fg, mid, lower)
        upper = torch.where(mg > fg, upper, mid)
    balanced[..., 2] = (lower + upper) / 2
    return balanced


def nominal_insertion_direction(orientation):
    """Freeze translation before wrist tilt; top entry is exactly world down."""
    tool_axis = _quat_rotate(orientation, orientation.new_tensor([1, 0, 0]))
    horizontal = tool_axis.clone()
    horizontal[:, 2] = 0
    horizontal = horizontal / horizontal.norm(dim=-1, keepdim=True).clamp_min(1e-8)
    down = torch.zeros_like(tool_axis)
    down[:, 2] = -1
    return torch.where((tool_axis[:, 2] < -0.7)[:, None], down, horizontal)


def moving_gap_rates(state, points, mask, aperture):
    """Local jaw-angle/EE sensitivities at the same active contact witness.

    Different valid texels can become the minimum after a finite EE probe. Their
    distance jump is not a surface derivative; use the witness face normal.
    """
    local, relative = tool_cloud(state, points, mask)
    p = local + relative[:, None]
    c, s = aperture.cos()[:, None], aperture.sin()[:, None]
    x = p[..., 0] * c + p[..., 2] * s
    z = -p[..., 0] * s + p[..., 2] * c
    profiles = gripper_contact_profiles(str(points.device))
    height, normal, valid = profiles.sample('moving', torch.stack((x,p[..., 1]),-1))
    gap = (height-z).masked_fill(~valid | ~mask, torch.inf)
    witness = gap.argmin(-1)
    row = torch.arange(len(points), device=points.device)
    n = normal[row,witness]
    slope = -n[:,0] / torch.where(n[:,2].abs()>.001,n[:,2],torch.ones_like(n[:,2]))
    angle_rate = slope*z[row,witness]+x[row,witness]
    ee_rate = aperture.cos()-slope*aperture.sin()
    known = torch.isfinite(gap[row,witness]) & (n[:,2].abs()>.001)
    return angle_rate.masked_fill(~known,torch.nan), ee_rate.masked_fill(~known,torch.nan)
