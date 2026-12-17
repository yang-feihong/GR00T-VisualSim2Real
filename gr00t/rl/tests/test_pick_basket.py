"""Basket placement uses the real mounted colliders, not visual-mesh bounds."""

import json
import math
from pathlib import Path

import pytest
import torch

from gr00t.rl.pick.assets import ASSET_ROOT, OBJECTS
from gr00t.rl.pick.basket import (
    BasketConfig,
    BasketGeometry,
    prepare_basket_episode,
)


def one_layout(assets, basket, seed, config=BasketConfig(), *, count=None):
    from gr00t.rl.pick.basket import NoValidBasketLayout
    from gr00t.rl.pick.basket_layout import sample_layouts

    result = sample_layouts([assets], basket, [seed], config, counts=[count])[0]
    if isinstance(result, NoValidBasketLayout):
        raise result
    return result


@pytest.fixture(scope="module")
def basket():
    if not torch.cuda.is_available():
        pytest.skip("Basket placement uses CUDA spatial queries")
    return BasketGeometry.from_robot_usd()


def assets():
    return [json.loads((ASSET_ROOT / name / "asset.json").read_text()) for name in OBJECTS]


def test_deployed_basket_support_is_floor_surface(basket):
    assert len([name for name in basket.names if name.startswith("back_box_")]) == 63
    assert 0.38 < float(basket.floor_upper[0] - basket.floor_lower[0]) < 0.40
    assert 0.24 < float(basket.floor_upper[1] - basket.floor_lower[1]) < 0.26
    assert float(basket.rim_z) == pytest.approx(0.208, abs=0.01)
    xy = ((basket.floor_lower[:2] + basket.floor_upper[:2]) / 2)[None]
    height, normal = basket.support(xy)
    assert height.device.type == "cuda"
    assert float(height[0]) == pytest.approx(0.096012939, abs=1e-5)
    assert float(height[0]) == pytest.approx(float(basket.floor_upper[2]), abs=1e-5)
    assert normal[0] > 0.99


@pytest.mark.parametrize("seed,count", [(1700, 1), (1701, 2), (1702, 3), (1703, 4)])
def test_basket_layout_separates_all_objects_inside_real_floor(basket, seed, count):
    config = BasketConfig()
    items, target, diagnostics = one_layout(assets(), basket, seed, count=count)
    assert len(items) == count and 0 <= target < count
    assert diagnostics["valid_count"] > 0
    assert len({item["asset"]["name"] for item in items}) == count
    positions = basket.boxes.new_tensor([item["basket_local_position"] for item in items])
    yaw = positions.new_tensor([item["basket_local_yaw"] for item in items])
    sizes = positions.new_tensor([item["asset"]["size_m"] for item in items])
    c, s = yaw.cos().abs(), yaw.sin().abs()
    extents = (
        torch.stack((c * sizes[:, 0] + s * sizes[:, 1], s * sizes[:, 0] + c * sizes[:, 1]), -1) / 2
    )
    assert ((positions[:, :2] - extents) >= basket.floor_lower[:2] + config.wall_gap_m - 1e-6).all()
    assert ((positions[:, :2] + extents) <= basket.floor_upper[:2] - config.wall_gap_m + 1e-6).all()
    separated = (
        (positions[:, None, :2] - positions[None, :, :2]).abs()
        >= extents[:, None] + extents[None, :] + config.object_gap_m - 1e-6
    ).any(-1)
    assert (separated | torch.eye(count, device=positions.device, dtype=torch.bool)).all()
    support, normal = basket.support(positions[:, :2])
    assert torch.allclose(positions[:, 2], support + sizes[:, 2] / 2 + 0.003)
    assert (normal > 0.97).all()
    assert all(item["support_type"] == "basket" for item in items)


def test_basket_layout_randomness_is_local_and_target_is_not_always_first(basket):
    source = assets()
    expected = one_layout(source, basket, 1703, count=4)
    torch.manual_seed(197)
    torch.rand(100, device="cuda:0")
    assert one_layout(source, basket, 1703, count=4) == expected
    layouts = [one_layout(source, basket, seed) for seed in range(1710, 1720)]
    assert len({len(items) for items, _, _ in layouts}) > 1
    assert any(target > 0 for _, target, _ in layouts)


def test_basket_excluded_source_can_be_distractor_but_never_target(basket):
    source = [
        {"name": "lightwheel_TurkeySlice004", "size_m": [0.03, 0.04, 0.05]},
        {"name": "012_strawberry", "size_m": [0.03, 0.04, 0.05]},
    ]
    for seed in range(20):
        items, target, _ = one_layout(source, basket, seed, count=2)
        assert {item["asset"]["name"] for item in items} == {a["name"] for a in source}
        assert items[target]["asset"]["name"] == "012_strawberry"


def test_basket_with_only_excluded_target_reports_no_layout(basket):
    from gr00t.rl.pick.basket import NoValidBasketLayout

    with pytest.raises(NoValidBasketLayout, match="no permitted target"):
        one_layout(
            [{"name": "lightwheel_TurkeySlice004", "size_m": [0.03, 0.04, 0.05]}],
            basket, 1700, count=1,
        )


def test_admission_resamples_only_payload_layout_and_preserves_object_identity(basket):
    import copy

    from gr00t.rl.robot_control.planning_geometry import _quat_rotate
    from gr00t.rl.pick.basket_initialization import resample_basket_payloads

    layout, selected, diagnostics = one_layout(assets(), basket, 1701, count=2)
    for item in layout:
        item["support_z"] = 0.55 + item["support_z_local"]
    original = {
        **layout[selected],
        "seed": 1701,
        "base_xy": [1, 2],
        "base_yaw": 0.6,
        "scene_id": "room",
        "distractors": [d for i, d in enumerate(layout) if i != selected],
        "basket_sampling": diagnostics,
    }
    snapshot = copy.deepcopy(original)
    episode = resample_basket_payloads([original], [0], basket, 1)[0]
    assert original == snapshot
    for key in ("asset", "scene_id", "base_xy", "base_yaw"):
        assert episode[key] == original[key]
    assert episode["distractors"][0]["asset"] == original["distractors"][0]["asset"]
    for item in [episode, *episode["distractors"]]:
        rotation = basket.boxes.new_tensor([[math.cos(0.3), 0, 0, math.sin(0.3)]])
        local = basket.boxes.new_tensor([item["basket_local_position"]])
        expected = _quat_rotate(rotation, local)[0] + local.new_tensor([1, 2, 0.55])
        torch.testing.assert_close(expected, expected.new_tensor(item["object_position"]))
    assert episode["basket_sampling"]["resample_attempt"] == 1


def test_basket_rejects_duplicate_categories_and_invalid_counts(basket):
    source = assets()
    with pytest.raises(ValueError, match="unique"):
        one_layout([source[0], source[0]], basket, 1700)
    for count in (0, 5):
        with pytest.raises(ValueError, match="count"):
            one_layout(source, basket, 1700, count=count)


def test_basket_layout_does_not_silently_reduce_count_or_allow_overlap(basket, monkeypatch):
    # Isolate layout geometry: these deliberately oversized fixtures are not real targets.
    monkeypatch.setattr("gr00t.rl.pick.basket_layout.target_asset_eligible", lambda asset: True)
    source = [{"name": str(i), "size_m": [0.6, 0.6, 0.05]} for i in range(4)]
    with pytest.raises(RuntimeError, match="No nonpenetrating"):
        one_layout(source, basket, 1700, count=4)


def test_basket_world_mesh_tracks_measured_root_pose(basket):
    root = basket.boxes.new_tensor([2, 3, 0.51, 2**-0.5, 0, 0, 2**-0.5])
    points, faces = basket.world_mesh(root)
    original = basket.boxes.reshape(-1, 3)
    assert torch.allclose(points[:, 0], 2 - original[:, 1], atol=1e-6)
    assert torch.allclose(points[:, 1], 3 + original[:, 0], atol=1e-6)
    assert torch.allclose(points[:, 2], 0.51 + original[:, 2], atol=1e-6)
    assert torch.equal(faces, basket.faces)


def test_prepare_basket_episode_in_vlnverse_is_stationary_and_semantic(basket, tmp_path, monkeypatch):
    from gr00t.rl.pick import basket_preparation
    original = basket_preparation.materialize_variant
    monkeypatch.setattr(basket_preparation, "materialize_variant",
        lambda *args, **kwargs: original(*args, root=tmp_path / "assets", **kwargs))
    scenes = Path("/datasets/vlnverse_scenes")
    if not scenes.is_dir():
        pytest.skip("Local VLNVerse scenes not installed")
    path = tmp_path / "basket.json"
    from gr00t.rl.pick.scene_selection import PreparationSceneCache
    cache = PreparationSceneCache()
    original_get = cache.get
    cache.get = lambda record, cache_root: original_get(record, tmp_path / "geometry")
    episode = prepare_basket_episode(1700, scenes, path, scene_id="kujiale_0005", count=3, scene_cache=cache)
    assert json.loads(path.read_text()) == episode
    assert episode["task_type"] == "pick_basket"
    assert episode["base_xy"] == episode["station_xy"]
    assert episode["base_yaw"] == episode["station_yaw"]
    assert episode["target_semantics"]["support_category"] == "basket"
    items = [episode, *episode["distractors"]]
    assert len(items) == 3
    assert len({item["asset"]["name"] for item in items}) == 3
    assert episode["initial_admission_required"]
    preset = torch.tensor(episode["arm_preset"])
    initial = torch.tensor(episode["initial_arm_joints"])
    assert episode["arm_joint_noise_rad"] == 0.25
    assert ((initial - preset).abs() <= 0.2501).all()
    root = basket.boxes.new_tensor([*episode["base_xy"], 0.55, 1, 0, 0, 0])
    yaw = root.new_tensor(episode["base_yaw"])
    root[3], root[6] = (yaw / 2).cos(), (yaw / 2).sin()
    from gr00t.rl.robot_control.planning_geometry import _quat_rotate

    for item in items:
        expected = (
            _quat_rotate(root[None, 3:7], root.new_tensor([item["basket_local_position"]]))[0]
            + root[:3]
        )
        assert torch.allclose(expected, root.new_tensor(item["object_position"]))


def test_basket_command_publishes_zero_base_and_shared_ee_path(monkeypatch):
    from gr00t.rl.robot_control.execution import TensorCommandBuffers
    from gr00t.rl.tests.test_pick_workflow import fake_controller, tensor_task

    config, state = fake_controller(monkeypatch)
    config.current_stage = config.Stage.MOVE_TO_GRASP
    controller = tensor_task(config, state)
    controller.basket = object()
    buffers = TensorCommandBuffers.from_env(controller.env)
    calls = []
    controller.arm_trajectory = lambda ids, path, data, **kw: calls.append((path, kw))
    controller.gripper_target = lambda ids, target, data: calls.append(target.clone())
    controller.command(state, buffers)
    assert torch.equal(buffers.base, torch.zeros(1, 3))
    assert calls[0][0] is controller.arm_path
    assert calls[0][1]["advance"] is True
    # Alignment publishes the stored path without Cartesian feedback offsets.
    assert "command_offset_world" not in calls[0][1]
    assert float(calls[1][0]) == 0.0


def test_basket_payload_reaction_is_not_misclassified_as_environment_contact():
    from gr00t.rl.pick.tensor_fsm import TensorPickFSM

    controller = TensorPickFSM.__new__(TensorPickFSM)
    controller.basket = object()
    controller.contact_body_names = ["base_link", "link06", "gripperMover"]
    controller.jaw_contact_ids = [1, 2]
    state = {
        "contact_forces_w": torch.tensor([[[2.0, 0, -43], [1.0, 2, 30], [-1.0, -2, -30]]]),
        "object_finger_forces": torch.tensor([[[1.0, 2, 30], [-1.0, -2, -30]]]),
        "basket_payload_normal_reaction_w": torch.tensor([[0.0, 0, -43]]),
        "basket_payload_friction_reaction_w": torch.tensor([[0.0, 25, 0]]),
    }
    raw = state["contact_forces_w"].clone()
    forces = controller.unexpected_contact_forces(state)
    assert torch.equal(forces, torch.tensor([[[2.0, 0, 0], [0.0, 0, 0], [0.0, 0, 0]]]))
    assert torch.equal(state["contact_forces_w"], raw)
    state["contact_forces_w"][:, 0, 1] = 40
    assert controller.unexpected_contact_forces(state)[:, 0].norm(dim=-1) > 20


def test_supported_pinch_alignment_is_frame_invariant_and_symmetric_between_jaws():
    from gr00t.rl.robot_control.motion_math import _euler_xyz_quat
    from gr00t.rl.robot_control.planning_geometry import _quat_rotate
    from gr00t.rl.pick.grasp_quality import supported_pinch_alignment

    fixed = torch.zeros(1, 4, 3)
    moving = torch.tensor([[[1.0, 0, 0], [1.0, 0, -0.1], [1.0, 0, -0.4], [1.0, 0, 0.1]]])
    q = torch.tensor([[[1.0, 0, 0, 0]]]).expand(1, 4, 4)
    mask, sine = supported_pinch_alignment(q, fixed, moving, torch.tensor([[0.0, 0, 1.0]]))
    assert mask.tolist() == [[True, True, False, True]]
    turn = _euler_xyz_quat(torch.tensor([[0.2, -0.3, 1.4]]))
    rotated_mask, rotated_sine = supported_pinch_alignment(
        turn[:, None].expand_as(q), fixed, moving, _quat_rotate(turn, torch.tensor([[0.0, 0, 1.0]]))
    )
    assert torch.equal(rotated_mask, mask)
    torch.testing.assert_close(rotated_sine, sine, atol=1e-6, rtol=1e-6)
