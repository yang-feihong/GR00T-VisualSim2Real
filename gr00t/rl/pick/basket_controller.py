"""Stationary basket configuration for the shared pick state machine."""

from gr00t.rl.pick.basket import BasketGeometry
from gr00t.rl.pick.controller import PickController


class BasketPickController(PickController):
    def __init__(self, env, episode, geometry, **kwargs):
        self.basket = getattr(geometry, "basket_model", None) or BasketGeometry.from_robot_usd(
            device=env.device
        )
        super().__init__(env, episode, geometry, **kwargs)
