import numpy as np
from gr00t.rl.scripts.analyze_cartesian_tracking import metrics, planned_metrics


def test_known_delay_and_lateral_are_separated():
    t = np.arange(300) * 0.02
    ref = np.stack([0.04 * t, 0 * t, 0 * t], axis=-1)
    actual = ref.copy()
    actual[:, 0] -= 0.04 * 0.12
    actual[:, 1] += 0.003
    r = metrics(ref, actual, ref)
    assert abs(r["delay_median_ms"] - 120) < 1e-8
    assert abs(r["along_rmse_mm"] - 4.8) < 1e-8
    assert abs(r["lateral_rmse_mm"] - 3) < 1e-8
    planned = planned_metrics(ref, np.arange(len(ref)), ref, actual)
    assert abs(planned["planned_nominal_delay_median_ms"] - 120) < 1e-8
    assert abs(planned["planned_along_rmse_mm"] - 4.8) < 1e-8
    assert abs(planned["planned_cross_track_rmse_mm"] - 3) < 1e-8
    assert abs(planned["planned_normal_rmse_mm"] - 3) < 1e-8


def test_stationary_reference_has_no_fake_delay():
    ref = np.zeros((300, 3))
    r = metrics(ref, ref + 0.01, ref)
    assert "delay_median_ms" not in r


def test_known_oscillation_is_measured():
    t = np.arange(500) * 0.02
    ref = np.stack([0.04 * t, 0 * t, 0 * t], -1)
    actual = ref.copy()
    actual[:, 1] = 0.003 * np.sin(2 * np.pi * 4 * t)
    r = metrics(ref, actual, ref)
    assert 1.9 < r["ripple_band_1_10hz_rms_mm"] < 2.3
    assert r["ripple_reversal_per_s"] > 7


def test_reference_holds_are_charged_to_original_planner_clock():
    path = np.stack([np.arange(100) * 0.001, np.zeros(100), np.zeros(100)], -1)
    index = np.r_[np.arange(30), np.full(50, 30), np.arange(30, 100)]
    ref = path[index]
    r = planned_metrics(path, index, ref, ref)
    assert r["planned_nominal_delay_median_ms"] > 400
    assert r["planned_cross_track_rmse_mm"] < 1e-8
    assert r["goal_error_mm"] < 1e-8


def test_stopping_before_goal_does_not_count_as_terminal_accuracy():
    path = np.stack([np.arange(100) * 0.001, np.zeros(100), np.zeros(100)], -1)
    index = np.arange(30)
    ref = path[index]
    assert metrics(ref, ref, ref)["end_error_mm"] == 0
    r = planned_metrics(path, index, ref, ref)
    assert r["goal_error_mm"] > 69
    assert r["path_completion_fraction"] < 0.30


def test_planner_owned_dwell_is_not_counted_as_controller_delay():
    moving = np.stack([np.arange(100) * .001, np.zeros(100), np.zeros(100)], -1)
    path = np.r_[moving[:30], np.repeat(moving[30:31], 50, axis=0), moving[30:]]
    r = planned_metrics(path, np.arange(len(path)), path, path)
    assert abs(r["planned_nominal_delay_median_ms"]) < 1e-8
    assert abs(r["planned_nominal_delay_p95_ms"]) < 1e-8


def test_synchronous_error_detects_wrong_timing_even_on_exact_spatial_path():
    t = np.arange(300) * 0.02
    path = np.stack([0.04 * t, np.zeros_like(t), np.zeros_like(t)], -1)
    actual = path.copy()
    actual[:, 0] -= 0.008
    r = planned_metrics(path, np.arange(len(path)), path, actual)
    assert r["planned_cross_track_rmse_mm"] < 1e-8
    assert r["planned_normal_rmse_mm"] < 1e-8
    assert abs(r["nominal_schedule_rmse_mm"] - 8) < 1e-8
    assert abs(r["planned_along_rmse_mm"] - 8) < 1e-8
    assert abs(r["planned_nominal_delay_median_ms"] - 200) < 1e-8
