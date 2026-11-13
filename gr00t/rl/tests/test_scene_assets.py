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


def test_architectural_bounds_keep_remote_geometry_in_source(tmp_path):
    import json
    import numpy as np
    from pxr import Usd, UsdGeom, UsdPhysics

    folder = tmp_path / 'kujiale_0001'
    folder.mkdir()
    source = folder / 'start_result_navigation.usd'
    stage = Usd.Stage.CreateNew(str(source))
    root = UsdGeom.Xform.Define(stage, '/Root')
    stage.SetDefaultPrim(root.GetPrim())
    for path, shift in (('/Root/Meshes/wall/wall_0000', 0.),
                        ('/Root/Meshes/other/prop_0000', 10000.)):
        mesh = UsdGeom.Mesh.Define(stage, path)
        mesh.CreatePointsAttr([(shift-2., -1., 0.), (shift+2., -1., 0.), (shift+2., 2., 0.)])
        mesh.CreateFaceVertexCountsAttr([3])
        mesh.CreateFaceVertexIndicesAttr([0, 1, 2])
        UsdPhysics.CollisionAPI.Apply(mesh.GetPrim())
    stage.GetRootLayer().Save()
    (folder / 'rooms.json').write_text(json.dumps([dict(polygon=[[0., 0.], [5., 0.], [5., 3.]])]))
    before = source.read_bytes()
    lower, upper = scene_assets.vlnverse_map_bounds(source)
    np.testing.assert_array_equal(lower, [-2., -1.])
    np.testing.assert_array_equal(upper, [5., 3.])
    assert source.read_bytes() == before
    assert stage.GetPrimAtPath('/Root/Meshes/other/prop_0000').IsActive()


def test_map_bounds_reuse_native_metadata_without_traversing_scene(tmp_path, monkeypatch):
    import json
    import numpy as np
    from gr00t.rl.simulator.isaacsim.vlnverse_scene import read_occupancy_metadata
    source = tmp_path / 'start_result_navigation.usd'
    source.write_text('no USD parsing needed for original scene identity')
    path = tmp_path / 'occupancy.json'
    path.write_text(json.dumps(dict(scale=.05, lower=[-3., -2., 0.], upper=[4., 5., 1.])))
    def unexpected(*args):
        raise AssertionError('Native map must bypass geometry extent computation')
    monkeypatch.setattr(scene_assets, '_vlnverse_architectural_bounds', unexpected)
    metadata = read_occupancy_metadata(path)
    lower, upper = scene_assets.vlnverse_map_bounds(source)
    np.testing.assert_array_equal(lower, metadata['lower'][:2])
    np.testing.assert_array_equal(upper, metadata['upper'][:2])
