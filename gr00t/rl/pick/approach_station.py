"""Height-dependent external approach endpoints on the initial object bearing."""

import torch

from gr00t.rl.auto_open.tensor_random import episode_uniform


def approach_station(
    initial_xy, object_xy, support_height, seeds, base_points, *, allow_retreat=False
):
    """Measure the front gap along the approach line using the deployed body outline."""
    delta = object_xy - initial_xy
    distance = delta.norm(dim=-1)
    torch._assert_async((distance > 1e-6).all(), "Initial base and object XY must differ")
    direction = delta / distance[:, None]
    heading = torch.atan2(direction[:, 1], direction[:, 0])
    blend = ((support_height - 0.20) / 0.20).clamp(0, 1)
    minimum = 0.20 + 0.10 * blend
    maximum = 0.30 + 0.10 * blend
    random = episode_uniform(seeds, 0x41505053, 1, lanes=2)[:, 0]
    gap = minimum + random[:, 0] * (maximum - minimum)
    yaw_offset = (random[:, 1] * 2 - 1) * (torch.pi / 12)
    yaw = heading + yaw_offset
    # Project the body outline towards the object after applying the chosen yaw.
    # This accounts for the front corner advancing when the dog turns off-axis.
    front = (
        base_points[None, :, 0] * yaw_offset[:, None].cos()
        - base_points[None, :, 1] * yaw_offset[:, None].sin()
    ).amax(-1)
    standoff = front + gap
    if not allow_retreat:
        torch._assert_async(
            (standoff <= distance).all(),
            "Approach endpoint must lie between initial base and object",
        )
    xy = object_xy - standoff[:, None] * direction
    yaw = torch.atan2(yaw.sin(), yaw.cos())
    pose = torch.cat((xy, yaw[:, None]), -1)
    return pose, {
        "selection_policy": "initial_object_line_height_dependent_front_gap",
        "selected_station": pose,
        "support_height_above_ground_m": support_height,
        "front_gap_min_m": minimum,
        "front_gap_max_m": maximum,
        "sampled_front_gap_m": gap,
        "sampled_heading_offset_rad": yaw_offset,
        "body_front_projection_m": front,
    }
