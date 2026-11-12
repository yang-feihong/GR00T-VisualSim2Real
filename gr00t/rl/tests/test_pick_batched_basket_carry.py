"""Held payload candidates and geometry remain independent across basket scenes."""

import pytest
import torch

from gr00t.rl.robot_control.motion_math import _euler_xyz_quat, _quat_multiply
from gr00t.rl.robot_control.planning_geometry import _quat_rotate
from gr00t.rl.pick.basket import BasketGeometry

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="GPU basket geometry")


def cases():
    root = torch.zeros(2, 13, device="cuda")
    root[:, :3] = root.new_tensor([[0, 0, 0.52], [10, 0, 0.47]])
    root[:, 3:7] = _euler_xyz_quat(root.new_tensor([[0, 0, 0], [0.12, 0.1, 1.0]]))
    obj = root.clone()
    obj[:, :3] = root[:, :3] + _quat_rotate(root[:, 3:7], root.new_tensor([[-0.2, 0, 0.16]]))
    ee = obj[:, :3] + _quat_rotate(root[:, 3:7], root.new_tensor([[0.1, 0, 0.1]]))
    ee_q = _quat_multiply(root[:, 3:7], _euler_xyz_quat(root.new_tensor([[0, 1.57, 0]])))
    state = {"root_states": root, "ee_pos": ee, "ee_orn": ee_q, "object_state": obj}
    signs = torch.cartesian_prod(*[root.new_tensor([-1, 1])] * 3)
    points = root.new_full((2, 12, 3), torch.nan)
    points[:, :8] = signs[None] * root.new_tensor([[[0.02, 0.02, 0.02]], [[0.025, 0.015, 0.02]]])
    points[1, 8:] = points[1, :4] * 0.8
    mask = torch.arange(12, device="cuda")[None] < torch.tensor([8, 12], device="cuda")[:, None]
    basket = BasketGeometry.__new__(BasketGeometry)
    basket.boxes = (signs * root.new_tensor([0.3, 0.3, 0.1]) + root.new_tensor([-0.2, 0, 0.1]))[
        None
    ]
    basket.faces = torch.tensor([[0, 1, 2]], device="cuda")
    basket.floor_lower = root.new_tensor([-0.5, -0.3, 0.1])
    basket.floor_upper = root.new_tensor([0.1, 0.3, 0.1])
    basket.rim_z = root.new_tensor(0.2)
    return state, points, mask, basket


class Geometry:
    def __init__(self, source):
        self.nonrobot_geometry = source

    def select(self, rows):
        return Geometry(self.nonrobot_geometry.select(rows))
