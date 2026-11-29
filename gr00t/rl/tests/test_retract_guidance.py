"""Geometry/sign and local-only behavior of the AF stow prior."""
import torch

from gr00t.rl.auto_open.retract_guidance import af_retreat_axis, RetractGuidance
from gr00t.rl.robot_control.planning_geometry import _quat_rotate


def test_af_normal_uses_actual_asymmetric_tips_and_rotates_with_tool():
    tips = torch.tensor([[[.10, 0., -.015], [.05, 0., .085]],
                         [[.10, .001, -.015], [.05, -.002, .085]]], dtype=torch.float64)
    q = torch.tensor([[1., 0., 0., 0.], [2**-.5, 0., 0., 2**-.5]], dtype=torch.float64)
    local = torch.tensor([[-2., 0., -1.]], dtype=torch.float64) / 5**.5
    direction = af_retreat_axis(tips, q)
    torch.testing.assert_close(direction, _quat_rotate(q, local.expand(2, -1)))
    af = _quat_rotate(q, (tips[:, 1] - tips[:, 0]) * tips.new_tensor([1, 0, 1]))
    torch.testing.assert_close((direction * af).sum(-1), torch.zeros(2, dtype=torch.float64))


def test_prior_is_soft_and_disappears_after_departure():
    guide = RetractGuidance.__new__(RetractGuidance)
    guide.start = torch.zeros(1, 3, dtype=torch.float64)
    guide.orientation = torch.tensor([[1., 0., 0., 0.]], dtype=torch.float64)
    guide.axis = torch.tensor([[-1., 0., 0.]], dtype=torch.float64)
    p = torch.tensor([[[-.02, 0., 0.], [0., .02, 0.], [0., .02, 0.],
                        [0., .20, 0.], [0., 0., 0.]]], dtype=torch.float64)
    q = guide.orientation[:, None].expand(1, 5, 4)
    penalty = guide.penalty(torch.tensor([0]), p, q,
                            torch.tensor([[0., 0., .031, 0., 0.]], dtype=torch.float64))
    assert torch.isfinite(penalty).all()
    assert penalty[0, 0] == 0 and penalty[0, 1] > 0
    assert torch.equal(penalty[0, 2:], torch.zeros(3, dtype=torch.float64))
