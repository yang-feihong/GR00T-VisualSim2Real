"""One-dimensional static jaw support search and measured closing feedback."""

import torch

from gr00t.rl.auto_open.planning_geometry import _quat_rotate
from gr00t.rl.pick.grasp_clearance import GRASP_CLEARANCE_M
from gr00t.rl.pick.pocket import gripper_contact_profiles, gripper_pocket_geometry



def object_opening_angle(state, points, mask, *, clearance_m=0.012):
    """All grasp/regrasp openings are60deg; legacy clearance arg is ignored."""
    return points.new_full((len(points),), torch.pi / 3)


def axial_entry_metrics(near_tcp_x, far_tcp_x, tip_tcp_x):
    """Entry is a projection on gripper +X, never world-Z travel.

    Both object support bounds and the selected physical fingertip must be
    expressed in the same TCP frame. Negative entry means not yet inserted.
    """
    extent = far_tcp_x - near_tcp_x
    return tip_tcp_x - near_tcp_x, extent, torch.minimum(extent * .25, extent.new_full(extent.shape, .03))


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


def balanced_placement(state, local, centers, pocket, profiles, collision=None):
    q = state["ee_orn"]
    opening_angle = state.get("open_angle", torch.pi / 3)
    if torch.is_tensor(opening_angle) and opening_angle.ndim:
        opening_angle = opening_angle[:, None, None]
    # For horizontal side entry, fit the jaw width above the support plane.
    # This is transverse placement, independent of the 1-D depth candidates.
    if collision is not None and "support_z" in state:
        fixed_surface, moving_surface = collision._gripper_local_surfaces(state["ee_pos"])
        surface = torch.cat((fixed_surface, moving_surface))
        shape_low_z = _quat_rotate(q[:, None], surface[None])[..., 2].amin(-1)
        tool_y = _quat_rotate(q, q.new_tensor([0, 1, 0]))
        side = _quat_rotate(q, q.new_tensor([1, 0, 0]))[:, 2].abs() < 0.1
        # A preliminary balanced Z estimate determines the independent width
        # shift needed to keep the lowest open-jaw point above its support.
        provisional, _ = fixed_touch(local[:, None], centers, profiles)
        gap = moving_gap(local[:, None], provisional, centers[..., 0] * 0 + opening_angle, profiles)
        provisional[..., 2] += torch.nan_to_num(gap, posinf=0).clamp_min(0) / 2
        world = state["object_state"][:, None, :3] - _quat_rotate(q[:, None], provisional[:, 0])
        deficit = (
            state["support_z"][:, None]
            + GRASP_CLEARANCE_M
            + 0.001
            - world[..., 2]
            - shape_low_z[:, None]
        ).clamp_min(0)
        # Use the signed lateral axis, including robots facing either way.
        denominator = torch.where(tool_y[:, 2:3].abs() > 0.1, tool_y[:, 2:3], 1)
        shift = torch.where(side[:, None], deficit / denominator, 0)
        centers[:, 0, :, 1] -= shift
    touching, fixed_valid = fixed_touch(local[:, None], centers, profiles)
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
    return balanced, touching, fixed_valid, opening, open_gap


def nominal_insertion_direction(orientation):
    """Freeze translation before wrist tilt; top entry is exactly world down."""
    tool_axis = _quat_rotate(orientation, orientation.new_tensor([1, 0, 0]))
    horizontal = tool_axis.clone()
    horizontal[:, 2] = 0
    horizontal = horizontal / horizontal.norm(dim=-1, keepdim=True).clamp_min(1e-8)
    down = torch.zeros_like(tool_axis)
    down[:, 2] = -1
    return torch.where((tool_axis[:, 2] < -0.7)[:, None], down, horizontal)


