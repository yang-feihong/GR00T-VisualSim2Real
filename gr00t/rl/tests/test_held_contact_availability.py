"""A clear open hand is insufficient when the contact solver found no jaw surfaces."""

import pytest
import torch


def test_held_offer_requires_real_contact_estimates_from_both_jaws(monkeypatch):
    from gr00t.rl.pick import grasp_quality
    from gr00t.rl.pick.assets import ASSET_ROOT, read_asset_metadata
    from gr00t.rl.pick.held_initialization import sample_object_in_hand

    asset_path = ASSET_ROOT / "photo_base_large_box_camo_07_arctic"
    if not torch.cuda.is_available() or not (asset_path / "object.usda").exists():
        pytest.skip("Downloaded regression asset and GPU contact geometry required")
    original = grasp_quality.convex_grasp_quality
    captured = {}

    def observe(*args, **kwargs):
        result = original(*args, **kwargs)
        captured.update(result)
        return result

    monkeypatch.setattr(grasp_quality, "convex_grasp_quality", observe)
    pose = sample_object_in_hand(
        700129, asset=read_asset_metadata(asset_path), device="cuda:0"
    )
    offer = pose["presentation_adjustment"]
    depth = (captured["depth_fraction"][offer, 0] - pose["depth_fraction"]).abs().argmin()
    # The original candidate had no fixed/moving patch, both defaulted to zero,
    # and an infinite empty-profile gap nevertheless passed the open-hand test.
    # Check the independently returned surface estimates, not a zero-pose rule.
    for jaw in ("fixed", "moving"):
        assert captured[f"{jaw}_contact_normal_local"][offer, 0, depth].norm() > 0.5
    fixed = captured["fixed_contact_local"][offer, 0, depth]
    moving = captured["moving_contact_local"][offer, 0, depth]
    assert (moving - fixed).norm() > 0.001
    assert pose["open_hand_clearance_verified"]
