"""Sparse grasp inverse pooling preserves per-scene paths, hypotheses and candidates."""

import pytest
import torch

from gr00t.rl.robot_control.motion_math import _euler_xyz_quat
from gr00t.rl.third_party.visual_wholebody_lowlevel.legged_gym.utils.ee_steady_inverse_gpu import (
    BatchedSteadyEeInverseResult,
)

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="GPU grasp inverse pooling")


def case():
    roots = torch.zeros(3, 13, device="cuda")
    roots[:, 3] = 1
    roots[:, 0] = roots.new_tensor([0, 32, -32])
    roots[:, 2] = roots.new_tensor([0.52, 0.4, 0.3])
    target = roots[:, :3] + roots.new_tensor([[0.6, 0, -0.49], [0.6, 0, 0.3], [0.6, 0, 0.1]])
    q = _euler_xyz_quat(roots.new_tensor([[0, 1.4, 0], [0, 0.4, 0], [0, 0, 0]]))
    obj = roots.clone()
    obj[:, :3] = target
    state = {
        "root_states": roots,
        "ee_orn": q,
        "object_state": obj,
        "ee_pos": target + roots.new_tensor([-0.2, 0, 0.2]),
        "dof_pos": roots.new_zeros(3, 6),
    }
    state["dof_pos"][1] = 0.2
    orientations = q[:, None].expand(-1, 3, -1).clone()
    goals = target[:, None].expand(-1, 3, -1).clone()
    goals[:, :, 2] += roots.new_tensor([-0.01, 0.01, 0.02])
    quality = {
        "pocket_fit": torch.tensor(
            [[True, True, False], [False, True, False], [False] * 3], device="cuda"
        ),
        "antipodal_margin": roots.new_ones(3, 3),
        "environment_clearance_m": roots.new_ones(3, 3),
    }
    return state, (orientations, goals, quality, 3, 0), roots.new_tensor([[-3, 3]] * 6)


def fake_inverse(p, q, **kwargs):
    arm = kwargs["initial_arm_joint_positions"].clone()
    return BatchedSteadyEeInverseResult(
        p.clone(),
        q.clone(),
        arm,
        arm.clone(),
        torch.zeros_like(p),
        torch.zeros_like(p),
        torch.ones(len(p), device=p.device, dtype=torch.bool),
    )
