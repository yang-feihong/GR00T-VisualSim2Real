"""Source admission uses dimensions and measured benchmarks; scene checks remain in preparation."""

import pytest

from gr00t.rl.pick import external_preparation as implementation
from gr00t.rl.pick import prepare
from gr00t.rl.pick.asset_library import installed_assets, target_asset_eligible


def test_excluded_source_and_variants_remain_installed_but_are_not_targets(tmp_path):
    import json

    turkey = {"name": "lightwheel_TurkeySlice004", "size_m": [0.03, 0.05, 0.08]}
    directory = tmp_path / turkey["name"]
    directory.mkdir()
    (directory / "asset.json").write_text(json.dumps(turkey))
    assert installed_assets(tmp_path)[0]["name"] == turkey["name"]
    assert not target_asset_eligible(turkey)
    assert not target_asset_eligible({"name": "baked_variant", "source_instance_id": turkey["name"]})
    assert target_asset_eligible({"name": "012_strawberry"})


def test_external_never_samples_excluded_target(monkeypatch, tmp_path):
    turkey = {"name": "lightwheel_TurkeySlice004"}
    good = {"name": "012_strawberry"}
    monkeypatch.setattr(implementation, "discover_vlnverse_scenes", lambda *a, **kw: [])
    monkeypatch.setattr(implementation, "episode_asset_pool", lambda *a, **kw: [turkey, good])
    chosen = []
    monkeypatch.setattr(
        implementation, "materialize_variant",
        lambda asset, seed: chosen.append(asset["name"]) or asset,
    )
    for seed in range(20):
        with pytest.raises(prepare.NoValidInitialScene):
            prepare.prepare_episode(seed, tmp_path, tmp_path / "episode.json")
    assert chosen == ["012_strawberry"] * 20


def test_explicit_excluded_external_target_is_rejected(monkeypatch, tmp_path):
    turkey = {"name": "lightwheel_TurkeySlice004", "size_m": [0.03,0.05,0.08]}
    monkeypatch.setattr(implementation, "discover_vlnverse_scenes", lambda *a, **kw: [])
    monkeypatch.setattr(implementation, "installed_assets", lambda: [turkey])
    with pytest.raises(ValueError, match="ineligible under"):
        prepare.prepare_episode(12, tmp_path, tmp_path / "episode.json", asset_name=turkey["name"])


def test_explicit_excluded_basket_target_is_rejected(tmp_path):
    from gr00t.rl.pick.basket_preparation import prepare_basket_batch

    with pytest.raises(ValueError, match="ineligible under"):
        prepare_basket_batch(
            [12], tmp_path, None, asset_name="lightwheel_TurkeySlice004"
        )


@pytest.mark.parametrize("support", ["any", "floor", "table", "chair", "furniture"])
def test_legacy_unsupported_plane_targets_are_still_randomly_selected(monkeypatch, tmp_path, support):
    bad = {"name": "014_lemon", "support_plane_admitted": False}
    good = {"name": "012_strawberry", "support_plane_admitted": True}
    monkeypatch.setattr(implementation, "discover_vlnverse_scenes", lambda *a, **kw: [])
    monkeypatch.setattr(implementation, "episode_asset_pool", lambda *a, **kw: [bad, good])
    chosen = []

    def materialize(asset, seed):
        chosen.append(asset["name"])
        return asset

    monkeypatch.setattr(implementation, "materialize_variant", materialize)
    for seed in range(30):
        with pytest.raises(prepare.NoValidInitialScene, match="No valid initial scene"):
            prepare.prepare_episode(seed, tmp_path, tmp_path / "episode.json", support=support)
    assert set(chosen) == {"014_lemon", "012_strawberry"}


def test_explicit_legacy_unsupported_furniture_target_reaches_scene_preparation(monkeypatch, tmp_path):
    bad = {"name": "014_lemon", "size_m": [0.03, 0.04, 0.05], "support_plane_admitted": False}
    good = {"name": "012_strawberry", "support_plane_admitted": True}
    monkeypatch.setattr(implementation, "discover_vlnverse_scenes", lambda *a, **kw: [])
    monkeypatch.setattr(implementation, "episode_asset_pool", lambda *a, **kw: [bad, good])
    monkeypatch.setattr(implementation, "installed_assets", lambda: [bad, good])
    monkeypatch.setattr(implementation, "materialize_variant", lambda asset, seed: asset)
    with pytest.raises(prepare.NoValidInitialScene, match="No valid initial scene"):
        prepare.prepare_episode(
            12, tmp_path, tmp_path / "episode.json", support="table", asset_name="014_lemon"
        )


def test_installed_asset_resampling_does_not_regenerate_unused_variants(monkeypatch, tmp_path):
    monkeypatch.setattr(implementation, "discover_vlnverse_scenes", lambda *a, **kw: [])

    def forbidden(*args, **kwargs):
        raise AssertionError("Installed task assets must not rebuild the random variant pool")

    monkeypatch.setattr(implementation, "episode_asset_pool", forbidden)
    monkeypatch.setattr(implementation, "materialize_variant", forbidden)
    with pytest.raises(prepare.NoValidInitialScene, match="No valid initial scene"):
        prepare.prepare_episode(
            12,
            tmp_path,
            tmp_path / "episode.json",
            fixed_asset={"name": "012_strawberry", "size_m": [0.03, 0.04, 0.05], "support_plane_admitted": True},
            distractor_assets=[],
        )


def test_explicit_external_target_cannot_bypass_the_dimension_rule(monkeypatch, tmp_path):
    monkeypatch.setattr(implementation, "discover_vlnverse_scenes", lambda *a, **kw: [])
    with pytest.raises(ValueError, match="two dimensions"):
        prepare.prepare_episode(
            12, tmp_path, tmp_path / "episode.json",
            fixed_asset={"name": "oversize", "size_m": [0.02, 0.09, 0.12]},
            distractor_assets=[],
        )
