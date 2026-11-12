"""Scene reference repair preserves source assets and valid references."""

import pytest

pytest.importorskip("pxr")
from pxr import Sdf

from gr00t.rl.simulator.isaacsim import scene_assets


@pytest.mark.parametrize("stale", [False, True])
def test_shared_reference_resolution_only_repairs_exact_stale_scene_paths(tmp_path, monkeypatch, stale):
    monkeypatch.setattr(
        scene_assets, "__file__",
        str(tmp_path / "repo/gr00t/rl/simulator/isaacsim/scene_assets.py"),
    )
    directory = tmp_path / "kujiale_0001"
    directory.mkdir()
    local = directory / "chair.usda"
    asset = Sdf.Layer.CreateNew(str(local))
    Sdf.PrimSpec(asset, "Chair", Sdf.SpecifierDef, "Xform")
    asset.defaultPrim = "Chair"
    asset.Save()
    source = directory / "start_result_navigation.usd"
    layer = Sdf.Layer.CreateNew(str(source))
    root = Sdf.PrimSpec(layer, "Root", Sdf.SpecifierDef, "Xform")
    child = Sdf.PrimSpec(root, "Chair", Sdf.SpecifierDef, "Xform")
    child.referenceList.prependedItems = [
        Sdf.Reference("D:/old/kujiale_0001/chair.usda" if stale else str(local))
    ]
    layer.defaultPrim = "Root"
    layer.Save()
    before = source.read_bytes()
    resolved = scene_assets.resolved_vlnverse_scene_path(source)
    assert source.read_bytes() == before
    assert scene_assets.resolved_vlnverse_scene_path(source) == resolved
    if stale:
        assert resolved != source
        repaired = Sdf.Layer.FindOrOpen(str(resolved))
        refs = repaired.GetPrimAtPath("/Root/Chair").referenceList.GetAppliedItems()
        assert [ref.assetPath for ref in refs] == [str(local)]
        assert repaired.subLayerPaths == [str(source)]
    else:
        assert resolved == source
