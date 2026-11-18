"""Closing tracks signed tip/target projections even outside contact depth."""

import pytest
import torch

from gr00t.rl.pick.closing import BilateralClosingFeedback
from gr00t.rl.pick.closing_projection import closing_axis, jaw_gaps
from gr00t.rl.pick.reference_placement import fingertips_in_tool


def fixture(gaps=(.01, .02), angle=.8):
    aperture = torch.tensor([angle], dtype=torch.float64)
    tips = fingertips_in_tool(aperture)
    low = float(tips[0, 0, 2]) + gaps[0]
    high = float(tips[0, 1, 2]) - gaps[1]
    points = torch.tensor([[[x, y, z] for x in (.3, .35)
                            for y in (-.01, .01) for z in (low, high)]], dtype=torch.float64)
    state = dict(ee_pos=torch.zeros(1, 3, dtype=torch.float64),
                 ee_orn=torch.tensor([[1., 0, 0, 0]], dtype=torch.float64),
                 object_state=torch.tensor([[0., 0, 0, 1., 0, 0, 0, 0, 0, 0, 0, 0, 0]], dtype=torch.float64),
                 insertion_axis_world=torch.tensor([[1., 0, 0]], dtype=torch.float64),
                 object_finger_forces=torch.zeros(1, 2, 3, dtype=torch.float64))
    return state, points, torch.ones(1, 8, dtype=torch.bool), aperture


def test_tip_projection_gaps_remain_valid_without_axial_surface_overlap():
    state, points, mask, angle = fixture()
    torch.testing.assert_close(jaw_gaps(state, points, mask, angle),
                               torch.tensor([[.01, .02]], dtype=torch.float64))
    # Arbitrary insertion-depth separation has no effect on transverse gaps.
    state['object_state'][:, 0] += 2
    torch.testing.assert_close(jaw_gaps(state, points, mask, angle),
                               torch.tensor([[.01, .02]], dtype=torch.float64))
    state['ee_pos'][:, 2] += .003
    torch.testing.assert_close(jaw_gaps(state, points, mask, angle),
                               torch.tensor([[.007, .023]], dtype=torch.float64))


def test_top_closing_correction_has_no_insertion_component():
    state, points, mask, angle = fixture()
    from gr00t.rl.robot_control.motion_math import _axis_angle_quat
    state['ee_orn'] = _axis_angle_quat(torch.tensor([[0., 1., 0.]], dtype=torch.float64),
                                      torch.tensor([1.3], dtype=torch.float64))
    state['insertion_axis_world'][:] = torch.tensor([0., 0, -1.])
    axis = closing_axis(state)
    torch.testing.assert_close((axis * state['insertion_axis_world']).sum(-1),
                               torch.zeros(1, dtype=torch.float64), atol=1e-12, rtol=0)
    assert torch.isfinite(jaw_gaps(state, points, mask, angle)).all()


@pytest.mark.parametrize('previous_phase', [1, 2])
@pytest.mark.parametrize('touching_gap', [.013, -.002])
def test_physical_contact_preserves_nonzero_projected_tip_gap(monkeypatch, previous_phase, touching_gap):
    from gr00t.rl.pick import closing
    monkeypatch.setattr(closing, 'jaw_gaps', lambda *a: torch.tensor([[.009, touching_gap]]))
    monkeypatch.setattr(closing, 'moving_gap_rates',
                        lambda *a: (torch.tensor([.04]), torch.ones(1)))
    state, points, mask, angle = fixture()
    state['object_finger_forces'][0, 1, 2] = 2
    f = BilateralClosingFeedback(1, 'cpu')
    rows = torch.tensor([0])
    f.begin(rows, angle)
    f.phase[:] = previous_phase
    f.held_gap[:] = .007
    lateral, command = f.update(rows, state, points, mask, angle, .02)
    assert f.phase.tolist() == [2]
    torch.testing.assert_close(f.held_gap, torch.tensor([touching_gap]))
    # Hold the moving side's measured gap while the fixed side catches up.
    assert float(-command[0]) < float(angle[0])
    assert float(lateral[0, 2]) > 0


@pytest.mark.parametrize('near_side', [0, 1])
def test_larger_gap_closes_first_then_both_close_without_surface_queries(near_side):
    gaps = (.005, .025) if near_side == 0 else (.025, .005)
    state, points, mask, angle = fixture(gaps)
    feedback = BilateralClosingFeedback(1, 'cpu')
    feedback.begin(torch.tensor([0]), angle.float())
    reference = state['ee_pos'].clone()
    balanced = False
    for _ in range(600):
        measured_gaps = jaw_gaps(state, points, mask, angle)
        if measured_gaps.max() <= .001:
            break
        lateral, target = feedback.update(torch.tensor([0]), state, points, mask,
                                          angle, .02, reference_position=reference)
        if int(feedback.phase[0]) == 3:
            balanced = True
        if not balanced:
            assert abs(float(measured_gaps[0, near_side]) - .005) < .0012
        state['ee_pos'] = reference + lateral
        angle = -target.double()
    assert balanced
    assert float(jaw_gaps(state, points, mask, angle).max()) <= .001
