"""The production grasp candidate generator keeps heterogeneous GPU rows isolated."""

import pytest
import torch

from gr00t.rl.robot_control.motion_math import _euler_xyz_quat

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="GPU grasp geometry")


def cases():
    root = torch.zeros(2, 13, device="cuda")
    root[:, 3], root[:, 2] = 1, 0.52
    root[1, 0] = 32
    q = _euler_xyz_quat(torch.tensor([[0.0, 1.57, 0], [0.0, 0, 1.57]], device="cuda"))
    target = torch.tensor([[0.6, 0, 0.03], [32.6, 0.1, 0.72]], device="cuda")
    state = {"root_states": root, "ee_orn": q, "object_state": root.clone()}
    state["object_state"][:, :3] = target
    sizes = torch.tensor([[0.04, 0.04, 0.04], [0.06, 0.04, 0.05]], device="cuda")
    corners = torch.cartesian_prod(*[torch.tensor([-1.0, 1], device="cuda")] * 3)
    hulls = torch.full((2, 12, 3), torch.nan, device="cuda")
    hulls[:, :8] = corners[None] * sizes[:, None] / 2
    hulls[1, 8:] = hulls[1, :4] * 0.8
    mask = torch.arange(12, device="cuda")[None] < torch.tensor([8, 12], device="cuda")[:, None]
    return state, target, sizes, hulls, mask
