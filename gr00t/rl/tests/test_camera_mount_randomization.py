import copy
import math

import numpy as np
import pytest

from gr00t.rl.data_collection.camera_mount_randomization import (
    randomize_camera_mounts,
)


NOMINAL = {
    "enabled": True,
    "defaults": {
        "projection_type": "opencvFisheye",
        "width": 640,
        "height": 480,
        "horizontal_fov": 45.0,
        "fx": 265.84349,
        "fy": 270.51708,
        "cx": 326.60297,
        "cy": 249.30456,
        "skew": 0.96231,
        "distortion_coefficients": [-0.245617, -0.024594, 0.128775, -0.052686],
    },
    "cameras": [
        {
            "name": "base_0_rgb",
            "enabled": True,
            "body_name": "base_link",
            "position": [0.46, 0.0, 0.01],
            "rotation": [-math.pi / 2.0, 0.0, 0.0],
        },
        {
            "name": "left_wrist_0_rgb",
            "enabled": True,
            "body_name": "link06",
            "position": [0.06, 0.0, 0.11],
            "rotation": [0.0, math.radians(14.0), 0.0],
        },
    ],
}


def test_camera_mount_samples_are_bounded_reproducible_and_non_destructive():
    original = copy.deepcopy(NOMINAL)
    actual, metadata = randomize_camera_mounts(
        NOMINAL,
        seed=1700,
        position_radius_m=0.02,
        rotation_angle_deg=15.0,
        focal_scale_fraction=0.02,
        principal_point_radius_px=1.0,
        distortion_relative_fraction=0.0,
    )
    repeated, repeated_metadata = randomize_camera_mounts(
        NOMINAL,
        seed=1700,
        position_radius_m=0.02,
        rotation_angle_deg=15.0,
        focal_scale_fraction=0.02,
        principal_point_radius_px=1.0,
        distortion_relative_fraction=0.0,
    )
    assert NOMINAL == original
    assert actual == repeated
    assert metadata == repeated_metadata
    assert set(metadata["samples"]) == {"base_0_rgb", "left_wrist_0_rgb"}
    for sample in metadata["samples"].values():
        assert sample["position_delta_norm_m"] <= 0.02
        assert sample["rotation_delta_angle_deg"] <= 15.0
        lens = sample["lens"]
        assert 0.98 <= lens["focal_scale"] <= 1.02
        assert np.linalg.norm(lens["principal_point_delta_px"]) <= 1.0
        assert lens["distortion_relative_scale"] == [1.0] * 4
        assert lens["actual_skew_px"] == 0.0
    assert actual["defaults"]["skew"] == 0.0
    assert actual["defaults"].get("horizontal_fov") == NOMINAL["defaults"].get("horizontal_fov")
    for camera in actual["cameras"]:
        for key in ("fx", "fy", "cx", "cy"):
            assert camera[key] == float(np.float32(camera[key]))
        assert camera["skew"] == 0.0
        assert all(value == float(np.float32(value)) for value in camera["distortion_coefficients"])
    assert metadata["unsupported_parameters"]["skew"]["requested_nominal_px"] == 0.96231


def test_each_camera_owns_an_independent_seeded_stream():
    full, metadata = randomize_camera_mounts(
        NOMINAL,
        seed=1703,
        position_radius_m=0.02,
        rotation_angle_deg=15.0,
        focal_scale_fraction=0.02,
        principal_point_radius_px=1.0,
        distortion_relative_fraction=0.0,
    )
    only_wrist_config = copy.deepcopy(NOMINAL)
    only_wrist_config["cameras"] = [only_wrist_config["cameras"][1]]
    _, only_wrist = randomize_camera_mounts(
        only_wrist_config,
        seed=1703,
        position_radius_m=0.02,
        rotation_angle_deg=15.0,
        focal_scale_fraction=0.02,
        principal_point_radius_px=1.0,
        distortion_relative_fraction=0.0,
    )
    assert full["mount_randomization"] == metadata
    assert metadata["samples"]["left_wrist_0_rgb"] == only_wrist["samples"]["left_wrist_0_rgb"]


def test_diagnostic_camera_is_excluded_from_collection_randomization():
    config = copy.deepcopy(NOMINAL)
    diagnostic = {
        "name": "robot_top_diagnostic",
        "enabled": True,
        "randomize_for_collection": False,
        "body_name": "base_link",
        "position": [0.0, 0.0, 3.0],
        "rotation": [0.0, math.pi / 2.0, 0.0],
        "projection_type": "pinhole",
        "horizontal_fov": 70.0,
    }
    config["cameras"].append(diagnostic)

    actual, metadata = randomize_camera_mounts(
        config,
        seed=1700,
        position_radius_m=0.02,
        rotation_angle_deg=15.0,
        focal_scale_fraction=0.02,
        principal_point_radius_px=1.0,
        distortion_relative_fraction=0.0,
    )

    assert actual["cameras"][-1] == diagnostic
    assert "robot_top_diagnostic" not in metadata["samples"]
    assert metadata["excluded_cameras"] == ["robot_top_diagnostic"]


def test_nominal_mount_selection_is_independent_per_camera_and_preserves_exact_pose():
    config = {"cameras": [
        {"name": name, "position": [.1, .2, .3], "rotation": [.2, -.3, .4]}
        for name in ("base_0_rgb", "external_rgb")
    ]}
    selections = []
    for seed in range(512):
        actual, metadata = randomize_camera_mounts(
            config, seed=seed, position_radius_m=.02, rotation_angle_deg=15.)
        assert metadata["nominal_mount_probability"] == .4
        selected = []
        for nominal, camera in zip(config["cameras"], actual["cameras"]):
            sample = metadata["samples"][camera["name"]]
            keep_nominal = sample["nominal_mount_selected"]
            selected.append(keep_nominal)
            if keep_nominal:
                assert camera["position"] == nominal["position"]
                assert camera["rotation"] == nominal["rotation"]
                assert sample["position_delta_norm_m"] == 0.
                assert sample["rotation_delta_angle_deg"] == 0.
            else:
                assert sample["position_delta_norm_m"] > 0.
                assert sample["rotation_delta_angle_deg"] > 0.
        selections.append(selected)
    selections = np.asarray(selections)
    assert np.all((selections.mean(0) > .3) & (selections.mean(0) < .5))
    assert .08 < selections.all(1).mean() < .25
    assert np.any(selections[:, 0] != selections[:, 1])


def test_zero_bounds_preserve_mount_values_exactly():
    actual, metadata = randomize_camera_mounts(
        NOMINAL, seed=1700, position_radius_m=0.0, rotation_angle_deg=0.0
    )
    for nominal, randomized in zip(NOMINAL["cameras"], actual["cameras"], strict=True):
        np.testing.assert_array_equal(randomized["position"], nominal["position"])
        np.testing.assert_allclose(randomized["rotation"], nominal["rotation"], atol=1e-15)
    assert metadata["enabled"] is False
    assert actual["defaults"]["skew"] == 0.0
    for randomized in actual["cameras"]:
        assert randomized["fx"] == float(np.float32(NOMINAL["defaults"]["fx"]))
        assert randomized["fy"] == float(np.float32(NOMINAL["defaults"]["fy"]))
        assert randomized["cx"] == float(np.float32(NOMINAL["defaults"]["cx"]))
        assert randomized["cy"] == float(np.float32(NOMINAL["defaults"]["cy"]))
        assert randomized["skew"] == 0.0
        np.testing.assert_array_equal(
            randomized["distortion_coefficients"],
            np.asarray(NOMINAL["defaults"]["distortion_coefficients"], dtype=np.float32).astype(
                np.float64
            ),
        )


def test_nominal_camera_branch_preserves_lens_and_random_branch_draws_once():
    nominal_lens = {k: float(np.float32(NOMINAL['defaults'][k]))
                    for k in ('fx', 'fy', 'cx', 'cy')}
    nominal_coefficients = np.asarray(
        NOMINAL['defaults']['distortion_coefficients'], dtype=np.float32).astype(float).tolist()
    counts = {name: 0 for name in ('base_0_rgb', 'left_wrist_0_rgb')}
    for seed in range(512):
        actual, metadata = randomize_camera_mounts(
            NOMINAL, seed=seed, position_radius_m=.005, rotation_angle_deg=3.,
            focal_scale_fraction=.02, principal_point_radius_px=1.)
        assert metadata['nominal_camera_probability'] == .4
        assert metadata['nominal_selection_scope'] == 'mount_and_lens'
        for camera, nominal in zip(actual['cameras'], NOMINAL['cameras'], strict=True):
            sample = metadata['samples'][camera['name']]
            lens = sample['lens']
            assert sample['sampling_attempts'] == 1
            assert sample['resampling_attempts'] == 0
            assert camera['distortion_coefficients'] == nominal_coefficients
            if sample['nominal_camera_selected']:
                counts[camera['name']] += 1
                assert camera['position'] == nominal['position']
                assert camera['rotation'] == nominal['rotation']
                assert all(camera[k] == v for k, v in nominal_lens.items())
                assert lens['focal_scale'] == 1.
                assert lens['principal_point_delta_px'] == [0., 0.]
            else:
                assert .98 <= lens['focal_scale'] <= 1.02
                assert np.linalg.norm(lens['principal_point_delta_px']) <= 1.
                assert sample['position_delta_norm_m'] <= .005
                assert sample['rotation_delta_angle_deg'] <= 3.
    assert all(.3 < count / 512 < .5 for count in counts.values())


@pytest.mark.parametrize('kwargs', [
    {'focal_scale_fraction': .0201},
    {'principal_point_radius_px': 1.001},
    {'distortion_relative_fraction': .001},
])
def test_unsafe_lens_randomization_is_rejected_before_sampling(kwargs):
    with pytest.raises(ValueError):
        randomize_camera_mounts(NOMINAL, seed=11032, position_radius_m=0.,
                               rotation_angle_deg=0., **kwargs)


@pytest.mark.parametrize(
    ("position_radius_m", "rotation_angle_deg"),
    [(-0.01, 0.0), (0.0, -1.0), (0.0, 181.0)],
)
def test_invalid_mount_bounds_are_rejected(position_radius_m, rotation_angle_deg):
    with pytest.raises(ValueError):
        randomize_camera_mounts(
            NOMINAL,
            seed=1700,
            position_radius_m=position_radius_m,
            rotation_angle_deg=rotation_angle_deg,
        )


@pytest.mark.parametrize(
    ("focal", "principal", "distortion"),
    [(-0.01, 0.0, 0.0), (1.0, 0.0, 0.0), (0.0, -1.0, 0.0), (0.0, 0.0, -0.1)],
)
def test_invalid_lens_bounds_are_rejected(focal, principal, distortion):
    with pytest.raises(ValueError):
        randomize_camera_mounts(
            NOMINAL,
            seed=1700,
            position_radius_m=0.0,
            rotation_angle_deg=0.0,
            focal_scale_fraction=focal,
            principal_point_radius_px=principal,
            distortion_relative_fraction=distortion,
        )
