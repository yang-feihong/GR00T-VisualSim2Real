"""Stationary basket configuration for the shared pick state machine."""

import torch

from gr00t.rl.auto_open.planning_geometry import _quat_rotate
from gr00t.rl.pick.basket import BASKET_GRASP_CLEARANCE_M, BasketGeometry
from gr00t.rl.pick.controller import PickController


def basket_vertical_clearance(basket, root, object_state, object_points, support_mask=None):
    world = _quat_rotate(root[:, None, 3:7], basket.boxes.reshape(-1, 3)) + root[:, None, :3]
    rim = world[..., 2].amax(-1)
    rotated = _quat_rotate(object_state[:, None, 3:7], object_points)
    z = rotated[..., 2]
    if support_mask is not None:
        z = z.masked_fill(~support_mask, torch.inf)
    bottom = object_state[:, 2] + z.amin(-1)
    return bottom - rim, rim


class BasketPickController(PickController):
    def __init__(self, env, episode, geometry, **kwargs):
        self.basket = getattr(geometry, "basket_model", None) or BasketGeometry.from_robot_usd(
            device=env.device
        )
        self.lift_margin = float(episode.get("lift_above_rim_m", BASKET_GRASP_CLEARANCE_M))
        super().__init__(env, episode, geometry, **kwargs)
