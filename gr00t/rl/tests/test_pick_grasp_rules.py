"""Placement rules, allowed rotations, and hard feasibility of direct grasp poses."""

import pytest
import torch

from gr00t.rl.robot_control.motion_math import _euler_xyz_quat, _quat_multiply
from gr00t.rl.robot_control.planning_geometry import _quat_rotate
from gr00t.rl.pick.grasp_rules import (
    grasp_orientation,
    grasp_orientation_at,
    mode_rules,
    placement_profile,
)

DEVICES = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])


def boxes(sizes, device):
    corners = torch.tensor(
        [[x, y, z] for x in (-0.5, 0.5) for y in (-0.5, 0.5) for z in (-0.5, 0.5)],
        device=device,
    )
    return corners[None] * torch.tensor(sizes, device=device)[:, None]


@pytest.mark.parametrize("device", DEVICES)
def test_width_limit_makes_nearly_square_footprints_direction_sensitive(device):
    sizes = [
        [0.09, 0.06, 0.03],
        [0.07, 0.06, 0.03],
        [0.10, 0.09, 0.03],
        [0.015, 0.010, 0.03],
        [0.011, 0.010, 0.03],
        [0.075, 0.06, 0.03],
        [0.12, 0.04, 0.03],
    ]
    points = boxes(sizes, device)
    rotation = _euler_xyz_quat(points.new_tensor([[0, 0, 0.43]]).expand(len(sizes), -1))
    profile = placement_profile(
        points,
        torch.ones(points.shape[:2], device=device, dtype=torch.bool),
        points.new_zeros(len(sizes), 3),
        rotation,
        points.new_zeros(len(sizes)),
    )
    assert profile["direction_sensitive_by_gripper_width"].tolist() == [
        True,
        False,
        False,
        True,
        False,
        False,
        True,
    ]
    assert profile["direction_sensitive"].tolist() == [True, False, False, True, False, False, True]
    torch.testing.assert_close(
        profile["gripper_capture_width_max_m"], points.new_full((len(sizes),), 0.075)
    )


@pytest.mark.parametrize("device", DEVICES)
def test_direction_lower_bound_tolerance_keeps_upper_and_nominal_limits(device):
    sizes = [
        [0.075, 0.06, 0.03],
        [0.075002, 0.06, 0.03],
        [0.018, 0.012, 0.03],
        [0.018, 0.011998, 0.03],
        [0.018, 0.0115, 0.03],
        [0.018, 0.01149, 0.03],
    ]
    points = boxes(sizes, device)
    q = points.new_tensor([[1, 0, 0, 0]]).expand(len(sizes), -1)
    profile = placement_profile(
        points,
        torch.ones(points.shape[:2], dtype=torch.bool, device=device),
        points.new_zeros(len(sizes), 3),
        q,
        points.new_zeros(len(sizes)),
    )
    assert profile["direction_sensitive"].tolist() == [False, True, False, False, False, True]
    torch.testing.assert_close(
        profile["gripper_capture_width_min_m"], points.new_full((len(sizes),), 0.012)
    )
    torch.testing.assert_close(
        profile["gripper_capture_width_max_m"], points.new_full((len(sizes),), 0.075)
    )


@pytest.mark.parametrize("device", DEVICES)
def test_seed53_projected_short_edge_remains_graspable_and_selects_short_axis(device):
    points = boxes([[.0512303158, .0119723564, .0122058277]], device)
    q = points.new_tensor([[1., 0, 0, 0]])
    profile = placement_profile(points, torch.ones(points.shape[:2], dtype=torch.bool, device=device),
                                points.new_zeros(1, 3), q, points.new_zeros(1))
    assert profile['top_short_axis_graspable_size'].item()
    assert not profile['direction_sensitive_by_gripper_width'].item()
    root = points.new_zeros(1, 13); root[:, 3] = 1
    state = dict(root_states=root, object_state=root.clone(), ee_orn=q)
    orientation, _ = grasp_orientation(state, profile, torch.ones(1, dtype=torch.bool, device=device))
    closing = _quat_rotate(orientation, points.new_tensor([0., 0, 1]))[:, :2]
    closing /= closing.norm(dim=-1, keepdim=True)
    assert (closing * profile['top_short_axis_world_xy']).sum(-1).abs().item() > .9999


@pytest.mark.parametrize("device", DEVICES)
def test_height_boundaries_and_no_allowed_mode(device):
    own = torch.tensor([0.029, 0.03, 0.10, 0.10, 0.10, 0.029], device=device)
    top = torch.tensor([0.50, 0.40, 0.399, 0.60, 0.601, 0.601], device=device)
    result = mode_rules(own, top)
    assert result["side_allowed"].tolist() == [False, True, False, True, True, False]
    assert result["top_allowed"].tolist() == [True, True, True, True, False, False]
    assert result["preferred_mode"].tolist() == [0, 0, 0, 0, 1, -1]


@pytest.mark.parametrize("device", DEVICES)
def test_footprint_uses_current_placement_and_is_rotation_translation_invariant(device):
    points = boxes([[0.12, 0.04, 0.02]] * 3, device)
    rotations = _euler_xyz_quat(
        torch.tensor([[0, 0, 0], [0, 0, torch.pi / 4], [0, torch.pi / 2, 0]], device=device)
    )
    positions = points.new_tensor([[0, 0, 0.5], [20, -10, 5.5], [0, 0, 0.5]])
    profile = placement_profile(
        points,
        torch.ones(3, 8, dtype=torch.bool, device=device),
        positions,
        rotations,
        points.new_tensor([0, 5, 0]),
    )
    assert profile["direction_sensitive"].tolist() == [True, True, True]
    torch.testing.assert_close(profile["top_axis_ratio"], points.new_tensor([3, 3, 2]))
    torch.testing.assert_close(profile["object_height_m"], points.new_tensor([0.02, 0.02, 0.12]))
    assert profile["side_allowed"].tolist() == [False, False, True]
    torch.testing.assert_close(
        profile["object_top_above_ground_m"][:2], points.new_tensor([0.51, 0.51])
    )
    # A rotated square stays direction insensitive, even though its world AABB changes.
    square = boxes([[0.04, 0.04, 0.10]], device)
    p = placement_profile(
        square,
        torch.ones(1, 8, dtype=torch.bool, device=device),
        positions[:1],
        rotations[1:2],
        points.new_zeros(1),
    )
    assert not p["direction_sensitive"].any()


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("target_height", [0.5, 1.05])
def test_only_permitted_rotations_and_short_axis_alignment(device, target_height):
    # square top, square side, elongated top, elongated side
    root = torch.zeros(4, 13, device=device)
    root[:, 2], root[:, 3] = 0.8, 1
    reference = root.new_tensor([[-0.6, 0.3, -0.35]]).expand(4, -1)
    state = {
        "root_states": root,
        "object_state": root.clone(),
        "ee_orn": _euler_xyz_quat(reference),
    }
    state["object_state"][:, :3] = root.new_tensor([0.6, 0, target_height])
    long_axis = root.new_tensor([[3**0.5 / 2, 0.5]])
    long_axis = long_axis.expand(4, -1)
    short = torch.stack((-long_axis[:, 1], long_axis[:, 0]), -1)
    profile = {
        "direction_sensitive": torch.tensor([False, False, True, True], device=device),
        "top_long_axis_world_xy": long_axis,
        "top_short_axis_world_xy": short,
    }
    q, angles = grasp_orientation(
        state, profile, torch.tensor([True, False, True, False], device=device)
    )
    torch.testing.assert_close(angles["ee_yaw_rad"][[0, 2]], reference[[0, 2], 2])
    torch.testing.assert_close(angles["ee_roll_rad"][0], reference[0, 0])
    assert angles["ee_additional_roll_rad"][[0, 1, 3]].abs().max() == 0
    assert angles["ee_additional_yaw_rad"][:3].abs().max() == 0
    assert angles["ee_additional_roll_rad"].abs().max() <= torch.pi / 2
    closing = _quat_rotate(q, root.new_tensor([0, 0, 1]))
    projection = closing[2:, :2] / closing[2:, :2].norm(dim=-1, keepdim=True)
    assert (projection * short[2:]).sum(-1).abs().min() > 0.9999
    axis = _quat_rotate(q, root.new_tensor([1, 0, 0]))
    torch.testing.assert_close(axis[[0, 2], 2], root.new_tensor([-1, -1]))
    torch.testing.assert_close(axis[[1, 3], 2], root.new_zeros(2), atol=1e-6, rtol=0)
    torch.testing.assert_close(angles["ee_pitch_rad"][[1, 3]], root.new_zeros(2), atol=1e-6, rtol=0)
    progress = torch.linspace(0, 1, 101, device=device)[None].expand(4, -1)
    samples = grasp_orientation_at(angles, progress)
    torch.testing.assert_close(samples[:, -1], q)
    torch.testing.assert_close(samples[:, 0], state["ee_orn"])
    # Insensitive top: measured yaw/roll are retained and only pitch changes.
    expected = reference[:1, None].expand(-1, 101, -1).clone()
    expected[..., 1] += progress[:1] * (angles["ee_pitch_rad"][:1, None] - reference[:1, 1:2])
    torch.testing.assert_close(samples[:1], _euler_xyz_quat(expected))
    # Insensitive side: one physical pitch-axis rotation, without added yaw/roll.
    pitch_delta = progress[1:2] * angles["side_pitch_delta_rad"][1:2, None]
    pitch_q = _euler_xyz_quat(torch.stack((pitch_delta * 0, pitch_delta, pitch_delta * 0), -1))
    torch.testing.assert_close(samples[1:2], _quat_multiply(pitch_q, state["ee_orn"][1:2, None]))


def test_scene_generation_filters_high_thin_placement_before_selection(monkeypatch):
    from gr00t.rl.pick import randomization
    from gr00t.rl.tests.test_pick_gpu_preparation import proposal_fixture

    record, geometry = proposal_fixture(monkeypatch, torch.device("cpu"))
    floor_rays = geometry.rays

    def raised_surface(origins, ends):
        hits, normal, distance = floor_rays(origins, ends)
        # Support/edge queries start at 1.35m; the robot's floor query starts at 0.2m.
        raised = origins[..., 2] > 1
        hits[..., 2] = torch.where(raised, 0.65, 0.0)
        geometry.last_hit_types = torch.where(raised, 1, 0).long()
        return hits, normal, distance

    monkeypatch.setattr(geometry, "rays", raised_surface)
    result = randomization.sample_candidates_batch(
        record,
        [{"name": "thin", "size_m": [0.05, 0.05, 0.02]}],
        geometry,
        [1],
        randomization.PickRandomizationConfig(candidates=32),
    )[0]
    assert not result["checks"]["grasp_mode_available"].any()
    assert not result["checks"]["valid"].any()
    assert not result["grasp_side_allowed"].any()
    assert not result["grasp_top_allowed"].any()
