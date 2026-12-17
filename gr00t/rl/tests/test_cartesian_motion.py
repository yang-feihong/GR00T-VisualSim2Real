"""Shared feedback contracts independent of task graphs and scene geometry."""

import torch
import pytest

from gr00t.rl.robot_control.cartesian_motion import CartesianMotionFeedback, CartesianFeedbackConfig


def test_ideal_actuator_adds_no_correction_or_delay():
    feedback = CartesianMotionFeedback(3, "cpu")
    rows = torch.arange(3)
    reference = torch.tensor([[0.4, 0.2, 0.5], [0.1, -0.2, 0.3], [0.5, 0.1, 0.2]])
    feedback.begin(rows, reference)
    for _ in range(200):
        command = feedback.command(rows, reference, reference, 0.02)
        torch.testing.assert_close(command, reference, rtol=0, atol=0)
    assert not feedback.offset.any()


def test_curved_path_with_bias_and_delayed_actuator_converges_without_mutating_reference():
    feedback = CartesianMotionFeedback(2, "cpu")
    rows = torch.arange(2)
    actual = torch.zeros(2, 3)
    bias = torch.tensor([[0.025, -0.015, 0.035], [-0.02, 0.01, -0.03]])
    feedback.begin(rows, actual)
    queue = [actual.clone() for _ in range(3)]
    reference = actual.clone()
    tail = []
    for step in range(1000):
        t = min(step, 500) * 0.02
        reference = (
            torch.tensor([0.03 * t, 0.03 * torch.sin(torch.tensor(t * 0.3)), -0.01 * t])[None]
            .expand(2, -1)
            .clone()
        )
        original = reference.clone()
        command = feedback.command(rows, reference, actual, 0.02)
        queue.append(command)
        actual += 0.2 * (queue.pop(0) - bias - actual)
        torch.testing.assert_close(reference, original)
        if step >= 900:
            tail.append(actual - reference)
    errors = torch.stack(tail)
    assert errors.abs().max() < 0.001
    assert torch.diff(errors, dim=0).abs().max() < 0.0001


def test_sparse_restart_does_not_reset_another_motion_or_read_host_rows():
    feedback = CartesianMotionFeedback(4, "cpu")
    rows = torch.tensor([3, 1])
    actual = torch.zeros(2, 3)
    feedback.begin(rows, actual)
    feedback.command(rows, actual + 0.03, actual, 0.02)
    retained = feedback.offset[1].clone()
    feedback.begin(rows[:1], actual[:1])
    torch.testing.assert_close(feedback.offset[1], retained)
    assert not feedback.offset[3].any()
    assert not feedback.offset[[0, 2]].any()


def test_transverse_slew_is_explicit_and_does_not_change_axial_feedback():
    feedback = CartesianMotionFeedback(2, "cpu")
    rows = torch.arange(2)
    actual = torch.zeros(2, 3)
    axis = torch.tensor([[0.0, 0.0, -1.0]]).expand(2, -1)
    feedback.begin(rows, actual, axis=axis, transverse_speed=torch.tensor([0.010, 0.020]))
    feedback.command(rows, actual + 0.1, actual, 0.02)
    assert feedback.offset[0, :2].norm() <= 0.010 * 0.02 + 1e-8
    torch.testing.assert_close(feedback.offset[0, 2], feedback.offset[1, 2])


@pytest.mark.parametrize("dt", [0.01, 0.02, 0.04])
def test_delayed_bias_tracking_is_bounded_and_recovers_after_motion(dt):
    feedback = CartesianMotionFeedback(2, "cpu")
    rows = torch.arange(2)
    actual = torch.zeros(2, 3)
    feedback.begin(rows, actual)
    queue = [actual.clone() for _ in range(max(1, round(0.06 / dt)))]
    bias = torch.tensor([[0.02, -0.01, 0.035], [-0.01, 0.025, -0.03]])
    tail = []
    for step in range(round(15 / dt)):
        t = min(step * dt, 5.0)
        reference = torch.tensor([0.02 * t, 0.01 * t, -0.015 * t]).expand(2, -1)
        previous = feedback.offset.clone()
        command = feedback.command(rows, reference, actual, dt)
        limit = feedback.config.correction_speed_m_s * dt
        assert (feedback.offset - previous).abs().max() <= limit + 1e-7
        queue.append(command)
        actual += (dt / (0.08 + dt)) * (queue.pop(0) - bias - actual)
        if step * dt > 14:
            tail.append(actual - reference)
    errors = torch.stack(tail)
    assert errors.norm(dim=-1).max() < 0.0015
    assert errors.std(dim=0).max() < 0.0001


def test_saturated_contact_has_bounded_integral_and_releases():
    cfg = CartesianFeedbackConfig(correction_limit_m=0.02)
    feedback = CartesianMotionFeedback(1, "cpu", config=cfg)
    rows = torch.tensor([0])
    actual = torch.zeros(1, 3)
    feedback.begin(rows, actual)
    for _ in range(1000):
        feedback.command(rows, actual + 0.1, actual, 0.02)
    assert feedback.offset.abs().max() <= 0.02 + 1e-8
    bound = cfg.correction_limit_m + cfg.integral_gain * 0.1 * cfg.anti_windup_s
    assert feedback.integral.abs().max() < bound + 1e-6
    # Release with an ideal, unbiased actuator. The old contact must not leave
    # a hidden command pushing for seconds after the physical reference changes.
    reference = actual.clone()
    for _ in range(200):
        actual = feedback.command(rows, reference, actual, 0.02)
    assert actual.norm() < 0.0015


def test_sparse_reset_clears_filter_and_integral_only_for_requested_rows():
    feedback = CartesianMotionFeedback(3, "cpu")
    rows = torch.tensor([0, 2])
    actual = torch.zeros(2, 3)
    feedback.begin(rows, actual)
    for _ in range(20):
        feedback.command(rows, actual + 0.02, actual, 0.02)
    saved = [v[2].clone() for v in (feedback.offset, feedback.integral, feedback.filtered_error)]
    feedback.begin(rows[:1], actual[:1])
    for value, expected in zip((feedback.offset, feedback.integral, feedback.filtered_error), saved):
        assert not value[0].any()
        torch.testing.assert_close(value[2], expected)


@pytest.mark.parametrize(
    "kwargs", [{"integral_gain": -1}, {"error_filter_s": float("nan")}, {"anti_windup_s": 0}]
)
def test_invalid_control_configuration_is_rejected(kwargs):
    with pytest.raises(ValueError):
        CartesianFeedbackConfig(**kwargs)


def test_double_precision_planning_keeps_reference_precision_and_float_control_state():
    feedback = CartesianMotionFeedback(2, "cpu")
    rows = torch.tensor([1])
    actual = torch.tensor([[0.1234567890123, 0.2, 0.3]], dtype=torch.float64)
    feedback.begin(rows, actual)
    reference = actual + 0.01
    original = reference.clone()
    command = feedback.command(rows, reference, actual, 0.02)
    assert command.dtype == torch.float64
    assert feedback.filtered_error.dtype == torch.float32
    torch.testing.assert_close(command - reference, feedback.offset[rows].double(), rtol=0, atol=1e-16)
    torch.testing.assert_close(reference, original, rtol=0, atol=0)


def test_velocity_lead_requires_measured_lag_and_does_not_differentiate_first_reference():
    cfg = CartesianFeedbackConfig(proportional_gain=0, integral_gain=0, velocity_feedforward_s=0.06)
    feedback = CartesianMotionFeedback(2, "cpu", config=cfg)
    rows = torch.arange(2)
    actual = torch.zeros(2, 3)
    feedback.begin(rows, actual)
    # An arbitrary first waypoint is not a velocity estimate.
    reference = actual + 10
    first = feedback.command(rows, reference, actual, 0.02)
    torch.testing.assert_close(first, reference, rtol=0, atol=0)
    assert not feedback.reference_velocity.any()
    # Row 0 tracks perfectly; row 1 lags in X. Both travel the same line.
    feedback.begin(rows, actual)
    for step in range(200):
        reference = torch.tensor([[step * 0.001, 0.0, 0.0]]).expand(2, -1).clone()
        actual = reference.clone()
        actual[1, 0] -= 0.01
        feedback.command(rows, reference, actual, 0.02)
    assert not feedback.offset[0].any()
    assert 0.002 < feedback.offset[1, 0] < 0.004
    assert not feedback.offset[:, 1:].any()



def test_controller_cannot_schedule_or_pause_references():
    # The middle layer has no API/state that can gate the caller's clock.
    feedback = CartesianMotionFeedback(2, "cpu")
    rows = torch.arange(2)
    actual = torch.zeros(2, 3)
    feedback.begin(rows, actual)
    assert not hasattr(feedback, "advancing_rows")
    assert not hasattr(feedback, "reference_paused")
    assert not any(name.startswith("path_") for name in vars(feedback.config))
    for tick in range(100):
        reference = actual + tick * 0.01
        original = reference.clone()
        command = feedback.command(rows, reference, actual, 0.02)
        torch.testing.assert_close(command, reference + feedback.offset)
        torch.testing.assert_close(reference, original, rtol=0, atol=0)


def test_proportional_dead_zone_leaves_small_error_controller_history_exact():
    plain = CartesianMotionFeedback(3, 'cpu')
    quiet = CartesianMotionFeedback(3, 'cpu', config=CartesianFeedbackConfig(
        proportional_gain=.5, proportional_deadband_m=.004))
    rows = torch.arange(3)
    for tick in range(120):
        # Includes moving references, a phase boundary, and a fresh row.
        reference = torch.full((3, 3), tick*.001, dtype=torch.float64)
        error = torch.tensor([[.001, -.001, 0.], [.002, 0., 0.], [0., -.002, .001]])
        actual = reference-error.double()
        if tick in (0, 40):
            for f in (plain, quiet):
                f.begin(rows, actual, preserve_correction=tick > 0)
        if tick == 80:
            for f in (plain, quiet):
                f.begin(rows[1:2], actual[1:2])
        a = plain.command(rows, reference, actual, .02)
        b = quiet.command(rows, reference, actual, .02)
        assert torch.equal(a, b)
        for field in ('offset', 'integral', 'filtered_error'):
            assert torch.equal(getattr(plain, field), getattr(quiet, field))


def test_proportional_dead_zone_is_continuous_rotation_equivariant_and_nonexpansive():
    from gr00t.rl.robot_control.cartesian_motion import proportional_correction
    torch.manual_seed(79)
    error = torch.randn(100, 3, dtype=torch.float64)*.02
    other = torch.randn_like(error)*.02
    rotation = torch.tensor([[0., -1., 0.], [1., 0., 0.], [0., 0., 1.]], dtype=error.dtype)
    p = lambda x: proportional_correction(x, .5, .004)
    torch.testing.assert_close(p(error@rotation), p(error)@rotation, atol=1e-15, rtol=0)
    assert torch.all((p(error)-p(other)).norm(dim=-1) <= .5*(error-other).norm(dim=-1)+1e-15)
    boundary = torch.tensor([[.004-1e-10, 0., 0.], [.004+1e-10, 0., 0.]], dtype=error.dtype)
    assert p(boundary).norm(dim=-1).max() < 1e-9
    assert p(torch.zeros(1, 3, dtype=error.dtype)).count_nonzero() == 0


def test_proportional_dead_zone_rejects_invalid_radius():
    for radius in (-.001, float('nan'), float('inf')):
        with pytest.raises(ValueError):
            CartesianFeedbackConfig(proportional_deadband_m=radius)


def test_error_damping_does_not_correct_exact_common_motion_or_erase_static_bias():
    cfg = CartesianFeedbackConfig(derivative_gain_s=.04)
    feedback = CartesianMotionFeedback(2, 'cpu', config=cfg)
    rows = torch.arange(2)
    reference = torch.zeros(2, 3, dtype=torch.float64)
    feedback.begin(rows, reference)
    # A calibrated, exactly tracking lower may still require a nonzero input.
    feedback.integral.fill_(.005)
    feedback.offset.fill_(.005)
    for tick in range(50):
        reference = torch.full_like(reference, tick*.001)
        command = feedback.command(rows, reference, reference, .02)
        torch.testing.assert_close(command-reference, torch.full_like(reference, .005),
                                   atol=1e-9, rtol=0)
        assert feedback.derivative_requested.count_nonzero() == 0


def test_error_damping_opposes_unplanned_motion_and_obeys_total_correction_rate():
    feedback = CartesianMotionFeedback(1, 'cpu', config=CartesianFeedbackConfig(
        integral_gain=0., derivative_gain_s=.04))
    rows = torch.tensor([0])
    target = torch.zeros(1, 3, dtype=torch.float64)
    feedback.begin(rows, target)
    feedback.command(rows, target, target, .02)
    previous = feedback.offset.clone()
    # A large measured excursion cannot turn D into a raw 10 mm command kick.
    command = feedback.command(rows, target, target+.02, .02)
    assert (command < 0).all()
    assert (feedback.derivative_requested < 0).all()
    assert (feedback.offset-previous).abs().max() <= .000400001
    # The caller's nominal timed reference still advances immediately.
    jumped = target+.1
    command = feedback.command(rows, jumped, target+.02, .02)
    assert (command > .09).all()


def test_error_damping_history_survives_ee_handoff_and_resets_only_selected_fresh_rows():
    feedback = CartesianMotionFeedback(2, 'cpu', config=CartesianFeedbackConfig(
        derivative_gain_s=.04))
    rows = torch.arange(2)
    target = torch.zeros(2, 3, dtype=torch.float64)
    feedback.begin(rows, target)
    feedback.command(rows, target, target, .02)
    feedback.command(rows, target, target+.001, .02)
    previous = feedback.previous_error.clone()
    derivative = feedback.error_derivative.clone()
    feedback.begin(rows, target+.001, preserve_correction=True)
    assert torch.equal(feedback.previous_error, previous)
    assert torch.equal(feedback.error_derivative, derivative)
    assert feedback.derivative_ready.all()
    feedback.begin(rows[:1], target[:1])
    assert not feedback.derivative_ready[0] and feedback.derivative_ready[1]
    assert feedback.error_derivative[0].count_nonzero() == 0
    assert torch.equal(feedback.error_derivative[1], derivative[1])
