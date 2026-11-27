"""Two front points must share one panel contact/retreat rule."""
import math

import pytest
import torch

from gr00t.rl.auto_open.panel_motion import (
    PANEL_PUSH_SECOND_POINT_BODY_M,
    fingertip_arc_position,
    panel_second_point_local,
    panel_two_point_arc_position,
)
from gr00t.rl.robot_control.insertion_math import _yaw_rotate


@pytest.mark.parametrize('side', [-1., 1.])
@pytest.mark.parametrize('angle', [0., .5, 1.3])
@pytest.mark.parametrize('lead', [-math.radians(4), 0., math.radians(4)])
def test_nearer_front_point_controls_contact_and_negative_lead_detaches(side, angle, lead):
    # Two front corners across a 50 mm jaw; hold tool attitude as door turns.
    surface = torch.tensor([[.02*side, .23, 1.]], dtype=torch.float64)
    normal = torch.tensor([[side, 0., 0.]], dtype=torch.float64)
    hinge = torch.zeros_like(surface)
    p1 = torch.tensor([[-.1*side, -.025, .01]], dtype=torch.float64)
    p2 = torch.tensor([[-.1*side, .025, -.01]], dtype=torch.float64)
    delta = torch.tensor([side*(angle+lead)], dtype=torch.float64)
    target = panel_two_point_arc_position(surface, p1, p2, hinge, delta, normal)
    tips = target[:, None]+torch.stack((p1, p2), 1)
    # The nearer point touches the commanded face, for either opening side.
    commanded_surface = _yaw_rotate(delta, surface)
    commanded_normal = _yaw_rotate(delta, normal)
    commanded_gap = ((tips-commanded_surface[:, None])*commanded_normal[:, None]).sum(-1)
    torch.testing.assert_close(commanded_gap.amin(-1), torch.zeros(1, dtype=torch.float64), atol=1e-14, rtol=0)
    actual_angle = torch.tensor([side*angle], dtype=torch.float64)
    actual_surface = _yaw_rotate(actual_angle, surface)
    actual_normal = _yaw_rotate(actual_angle, normal)
    gap = ((tips-actual_surface[:, None])*actual_normal[:, None]).sum(-1).amin(-1).item()
    if lead < 0:
        assert gap > .01  # Both points detach, rather than P1 alone retreating.
    elif lead > 0:
        assert gap < -.01
    else:
        assert abs(gap) < 1e-14


def test_second_point_fixes_reference_retreat_with_opposite_corner_still_inside():
    surface = torch.tensor([[.02, .23, 1.]], dtype=torch.float64)
    normal = torch.tensor([[1., 0., 0.]], dtype=torch.float64)
    p1 = torch.tensor([[-.1, .025, 0.]], dtype=torch.float64)
    p2 = torch.tensor([[-.1, -.025, 0.]], dtype=torch.float64)
    hinge = torch.zeros_like(surface)
    angle = torch.tensor([1.3], dtype=torch.float64)
    command = angle-math.radians(4)
    face = _yaw_rotate(angle, surface)
    n = _yaw_rotate(angle, normal)
    old = fingertip_arc_position(surface, p1, hinge, command)
    old_gap = ((old[:, None]+torch.stack((p1, p2), 1)-face[:, None])*n[:, None]).sum(-1)
    assert old_gap[0, 0] > 0 and old_gap[0, 1] < 0
    new = panel_two_point_arc_position(surface, p1, p2, hinge, command, normal)
    new_gap = ((new[:, None]+torch.stack((p1, p2), 1)-face[:, None])*n[:, None]).sum(-1)
    assert (new_gap > 0).all()


def test_added_point_follows_moving_jaw_pose_in_current_tcp():
    c = math.sqrt(.5)
    state = dict(ee_pos=torch.tensor([[3., 4., 5.]], dtype=torch.float64),
                 ee_orn=torch.tensor([[1., 0., 0., 0.]], dtype=torch.float64),
                 robot_body_state_w=torch.tensor([[[3., 4., 5., c, 0., c, 0.]]], dtype=torch.float64))
    actual = panel_second_point_local(state, torch.tensor([0]), 0)
    x, y, z = PANEL_PUSH_SECOND_POINT_BODY_M
    torch.testing.assert_close(actual, torch.tensor([[z, y, -x]], dtype=torch.float64))
