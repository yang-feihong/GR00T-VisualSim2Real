"""F/A fingertip and target projection gaps, independent of insertion depth."""

import torch
from functools import lru_cache

from gr00t.rl.pick.insertion import nominal_insertion_direction, tool_cloud
from gr00t.rl.pick.reference_placement import fingertips_in_tool, _open_fingertips
from gr00t.rl.robot_control.planning_geometry import _quat_rotate


@lru_cache(maxsize=16)
def _open_tips(device, dtype):
    return _open_fingertips().to(device=device, dtype=dtype)


def closing_axis(state):
    """Orient the transverse axis from fixed F toward open moving A.

    The open AF plane fixes its sign even when the tips meet during closure.
    Remove the insertion component so EE corrections cannot deepen insertion.
    """
    q = state['ee_orn']
    direction = state.get('insertion_axis_world')
    if direction is None:
        direction = nominal_insertion_direction(q)
    direction = direction / direction.norm(dim=-1, keepdim=True).clamp_min(1e-8)
    tips = _open_tips(str(q.device), q.dtype)
    af = _quat_rotate(q, tips[1] - tips[0])
    transverse = af - (af * direction).sum(-1, keepdim=True) * direction
    return transverse / transverse.norm(dim=-1, keepdim=True).clamp_min(1e-8)


def _local_axis(state):
    inverse = state['ee_orn'].clone()
    inverse[:, 1:] *= -1
    return _quat_rotate(inverse, closing_axis(state))


def jaw_gaps(state, points, mask, aperture):
    """Signed F-to-target-min and target-max-to-A transverse gaps."""
    local, relative = tool_cloud(state, points, mask)
    axis = _local_axis(state).to(local)
    projected = ((local + relative[:, None]) * axis[:, None]).sum(-1)
    lower = projected.masked_fill(~mask, torch.inf).amin(-1)
    upper = projected.masked_fill(~mask, -torch.inf).amax(-1)
    tips = fingertips_in_tool(aperture).to(local)
    tip_projection = (tips * axis[:, None]).sum(-1)
    return torch.stack((lower - tip_projection[:, 0], tip_projection[:, 1] - upper), -1)


def moving_gap_rates(state, points, mask, aperture):
    """Projected rigid-jaw sensitivity sampled centrally; no surface queries."""
    axis = _local_axis(state).to(aperture)
    step = 1e-3
    tips = fingertips_in_tool(torch.stack((aperture - step, aperture + step), -1))
    derivative = (tips[:, 1, 1] - tips[:, 0, 1]) / (2 * step)
    return (derivative * axis).sum(-1), torch.ones_like(aperture)
