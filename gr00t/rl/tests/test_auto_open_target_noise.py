import math
import json
from dataclasses import asdict

import numpy as np
import pytest

from gr00t.rl.auto_open.target_noise import (
    EpisodeTargetNoise,
    SemanticTargetNoiseConfig,
)


def test_metadata_preserves_approach_posture_policy():
    noise = EpisodeTargetNoise(seed=1700)
    noise._samples["base:approach"] = {
        "arm_posture_policy": "minimum_retraction_on_fixed_base_route",
        "initial_pose_clear": True,
        "position": np.array([0.1, 0.2]),
        "optional": None,
    }
    sample = json.loads(json.dumps(noise.metadata()))["samples"]["base:approach"]
    assert sample["arm_posture_policy"] == "minimum_retraction_on_fixed_base_route"
    assert sample["initial_pose_clear"] is True
    assert sample["position"] == [0.1, 0.2]
    assert sample["optional"] is None


def test_explicit_zero_semantic_noise_is_exact_and_draw_free():
    noise = EpisodeTargetNoise(seed=1700)
    base_position = np.array([0.25, -0.5], dtype=np.float64)
    perturbed_base, perturbed_yaw = noise.perturb_base(
        "approach",
        base_position,
        0.25,
        [1.0, 0.0],
        normal_m=0.0,
        tangent_m=0.0,
        yaw_rad=0.0,
    )
    np.testing.assert_array_equal(perturbed_base, base_position)
    assert perturbed_base.dtype == base_position.dtype
    assert perturbed_yaw == 0.25
    assert noise.metadata()["samples"] == {}


def test_configuration_is_independent_and_rejects_unknown_variables():
    config = SemanticTargetNoiseConfig.from_assignments(
        ["passage_tangent_m=0.1", "grasp_handle_axis_m=0.02"]
    )
    assert config.passage_tangent_m == 0.1
    assert config.grasp_handle_axis_m == 0.02
    defaults = SemanticTargetNoiseConfig()
    assert config.align_panel_yaw_rad == defaults.align_panel_yaw_rad
    assert config.grasp_closing_m == defaults.grasp_closing_m
    with pytest.raises(ValueError, match="unknown target-noise variable"):
        SemanticTargetNoiseConfig.from_assignments(["ee_position_m=0.01"])
    with pytest.raises(ValueError, match="duplicate"):
        SemanticTargetNoiseConfig.from_assignments(
            ["passage_tangent_m=0.1", "passage_tangent_m=0.2"]
        )


def test_pregrasp_pitch_increment_replaces_old_roll_parameter():
    config = SemanticTargetNoiseConfig.from_assignments(["pregrasp_pitch_increment_rad=0.03"])
    assert config.pregrasp_pitch_increment_rad == 0.03
    assert SemanticTargetNoiseConfig().pregrasp_pitch_increment_rad == math.radians(3.0)
    with pytest.raises(ValueError, match="unknown target-noise variable"):
        SemanticTargetNoiseConfig.from_assignments(["grasp_roll_rad=0.03"])
    with pytest.raises(ValueError, match="non-negative"):
        SemanticTargetNoiseConfig.from_assignments(["pregrasp_pitch_increment_rad=-0.03"])


def test_base_semantic_axes_have_independent_bounds():
    noise = EpisodeTargetNoise(seed=1703)
    position, yaw = noise.perturb_base(
        "approach",
        [0.0, 0.0],
        0.5,
        [1.0, 0.0],
        normal_m=0.1,
        tangent_m=0.0,
        yaw_rad=0.0,
    )
    assert abs(position[0]) <= 0.1
    assert position[1] == 0.0
    assert yaw == 0.5


def test_positive_gap_margin_is_cached_and_never_reduces_nominal_motion():
    noise = EpisodeTargetNoise(seed=1703)
    first = noise.positive_margin("turn_gap_extra_clearance_m", 0.1)
    second = noise.positive_margin("turn_gap_extra_clearance_m", 0.1)
    assert 0.0 <= first <= 0.1
    assert math.isclose(first, second, abs_tol=0.0)


def test_latch_extra_replaces_handle_angle_overtravel():
    config = SemanticTargetNoiseConfig.from_assignments(["press_handle_latch_extra_m=0.001"])
    assert config.press_handle_latch_extra_m == 0.001
    assert SemanticTargetNoiseConfig().press_handle_latch_extra_m == 0.004
    with pytest.raises(ValueError, match="unknown target-noise variable"):
        SemanticTargetNoiseConfig.from_assignments(["turn_handle_overtravel_rad=0.1"])
    with pytest.raises(ValueError, match="non-negative"):
        SemanticTargetNoiseConfig.from_assignments(["press_handle_latch_extra_m=-0.001"])


@pytest.mark.parametrize("parameter", [
    "release_lift_m", "release_retreat_vertical_m", "align_panel_normal_m",
    "panel_depth_m", "panel_tilt_horizontal_rad", "panel_tilt_vertical_rad", "panel_tangent_m",
    "align_panel_tangent_m", "through_tangent_m", "through_yaw_rad",
])
def test_removed_target_noise_parameters_are_rejected(parameter):
    with pytest.raises(ValueError, match="unknown target-noise variable"):
        SemanticTargetNoiseConfig.from_assignments([f"{parameter}=0.001"])


def test_shared_passage_tangent_configuration():
    config = SemanticTargetNoiseConfig.from_assignments(["passage_tangent_m=0.1"])
    assert config.passage_tangent_m == 0.1
    assert SemanticTargetNoiseConfig().passage_tangent_m == 0.05
    with pytest.raises(ValueError, match="non-negative"):
        SemanticTargetNoiseConfig.from_assignments(["passage_tangent_m=-0.1"])


def test_all_defaults_enabled_and_individual_overrides_can_disable_them():
    defaults = SemanticTargetNoiseConfig.from_assignments([])
    assert defaults.enabled
    assert all(value > 0.0 for value in asdict(defaults).values())
    single_disabled = SemanticTargetNoiseConfig.from_assignments(["passage_tangent_m=0"])
    assert single_disabled.passage_tangent_m == 0.0
    assert single_disabled.align_panel_yaw_rad == defaults.align_panel_yaw_rad
    disabled = SemanticTargetNoiseConfig.from_assignments(
        [f"{name}=0" for name in asdict(defaults)]
    )
    assert not disabled.enabled


def test_semantic_labels_have_independent_random_streams():
    kwargs = dict(normal_m=0.002, tangent_m=0.02, yaw_rad=0.01)
    first = EpisodeTargetNoise(seed=1703)
    first.perturb_base("align_panel", [0., 0.], 0., [1., 0.], **kwargs)
    after = first.perturb_base("through", [0., 0.], 0., [1., 0.], **kwargs)
    only = EpisodeTargetNoise(seed=1703)
    direct = only.perturb_base("through", [0., 0.], 0., [1., 0.], **kwargs)
    np.testing.assert_array_equal(after[0], direct[0])
    assert after[1] == direct[1]


@pytest.mark.parametrize('name',['approach_normal_m','approach_tangent_m','approach_yaw_rad'])
def test_removed_independent_approach_bounds_are_rejected(name):
    with pytest.raises(ValueError,match='unknown target-noise variable'):
        SemanticTargetNoiseConfig.from_assignments([f'{name}=0.1'])
