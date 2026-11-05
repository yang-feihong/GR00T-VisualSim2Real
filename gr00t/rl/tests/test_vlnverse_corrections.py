import pytest

pxr = pytest.importorskip("pxr")
from pxr import Gf, Usd, UsdGeom, UsdLux, UsdPhysics

from gr00t.rl.scene_layout import DOOR_ENV_SPACING_M, PICK_ENV_SPACING_M
from gr00t.rl.simulator.isaacsim.vlnverse_corrections import (
    REMOVED_PRIMS, corrected_scene_path, original_scene_path, scope_scene_lights,
)
from gr00t.rl.third_party.visual_wholebody_lowlevel.legged_gym.utils.episode_rng import (
    canonical_env_origins_for_seeds,
)


def make_scene(tmp_path, name):
    directory = tmp_path / name
    directory.mkdir()
    source = directory / "start_result_navigation.usd"
    stage = Usd.Stage.CreateNew(str(source))
    root = UsdGeom.Xform.Define(stage, "/Root")
    stage.SetDefaultPrim(root.GetPrim())
    normal = UsdGeom.Cube.Define(stage, "/Root/Meshes/normal")
    UsdPhysics.CollisionAPI.Apply(normal.GetPrim())
    if name in REMOVED_PRIMS:
        for path in REMOVED_PRIMS[name]:
            cube = UsdGeom.Cube.Define(stage, path)
            cube.AddTranslateOp().Set(Gf.Vec3d(10000, 10000, 0))
            UsdPhysics.CollisionAPI.Apply(cube.GetPrim())
    else:
        for name, width in (("RectLight", 2.), ("RectLight_01", 1.)):
            light = UsdLux.RectLight.Define(stage, "/Root/Rendering/Lights/" + name)
            light.CreateWidthAttr(width)
            light.CreateHeightAttr(1.)
            light.CreateIntensityAttr(1000.)
            light.GetPrim().CreateAttribute("extent", pxr.Sdf.ValueTypeNames.Float3Array).Set([
                Gf.Vec3f(-50, -50, 0), Gf.Vec3f(50, 50, 0),
            ])
    stage.GetRootLayer().Save()
    return source


@pytest.mark.parametrize("name", ["kujiale_0100", "kujiale_0198", "kujiale_0024"])
def test_overlay_preserves_source_and_removes_bad_bounds(tmp_path, name):
    source = make_scene(tmp_path, name)
    original = source.read_bytes()
    corrected = corrected_scene_path(source)
    assert corrected != source
    assert original_scene_path(corrected) == source.resolve()
    assert corrected_scene_path(corrected) == corrected
    assert original_scene_path(source) == source.resolve()
    stage = Usd.Stage.Open(str(corrected))
    assert stage.GetDefaultPrim().GetPath() == "/Root"
    for path in REMOVED_PRIMS.get(name, ()):
        assert not stage.GetPrimAtPath(path).IsActive()
    active = {str(p.GetPath()) for p in stage.Traverse()}
    assert not active.intersection(REMOVED_PRIMS.get(name, ()))
    assert stage.GetPrimAtPath("/Root/Meshes/normal").HasAPI(UsdPhysics.CollisionAPI)
    bounds = UsdGeom.BBoxCache(Usd.TimeCode.Default(), ["default", "render"]).ComputeWorldBound(
        stage.GetPseudoRoot()
    ).ComputeAlignedRange()
    assert max(abs(v) for v in (*bounds.GetMin(), *bounds.GetMax())) <= 1.
    if name == "kujiale_0024":
        light = UsdLux.RectLight(stage.GetPrimAtPath("/Root/Rendering/Lights/RectLight"))
        assert light.GetWidthAttr().Get() == 2.
        assert light.GetIntensityAttr().Get() == 1000.
    stamp = corrected.stat().st_mtime_ns
    assert corrected_scene_path(source) == corrected
    assert corrected.stat().st_mtime_ns == stamp
    assert source.read_bytes() == original


def test_scene_light_and_shadow_links_exclude_neighbor_environment(tmp_path):
    source = corrected_scene_path(make_scene(tmp_path, "kujiale_0024"))
    stage = Usd.Stage.CreateInMemory()
    roots = []
    for i in range(2):
        root = f"/World/envs/env_{i}/VlnverseScene"
        stage.DefinePrim(root, "Xform").GetReferences().AddReference(str(source))
        stage.DefinePrim(f"/World/envs/env_{i}/Robot", "Xform")
        roots.append((root, str(source)))
    scope_scene_lights(stage, roots)
    for i, (root, _) in enumerate(roots):
        light = UsdLux.LightAPI(stage.GetPrimAtPath(root + "/Rendering/Lights/RectLight"))
        for collection in (light.GetLightLinkCollectionAPI(), light.GetShadowLinkCollectionAPI()):
            query = collection.ComputeMembershipQuery()
            assert query.IsPathIncluded(f"/World/envs/env_{i}/Robot")
            assert query.IsPathIncluded(root + "/Meshes/normal")
            assert not query.IsPathIncluded(f"/World/envs/env_{1-i}/Robot")


@pytest.mark.parametrize("spacing", [DOOR_ENV_SPACING_M, PICK_ENV_SPACING_M])
def test_layout_is_two_dimensional_and_batch_independent(spacing):
    seeds = list(range(1700, 1800))
    positions = canonical_env_origins_for_seeds(seeds, spacing)
    assert len(positions[:, 0].unique()) > 1 and len(positions[:, 1].unique()) > 1
    assert positions[:, :2].abs().max() <= 7 * spacing
    import torch

    torch.testing.assert_close(positions[::2], canonical_env_origins_for_seeds(seeds[::2], spacing))
    distance = torch.cdist(positions, positions)
    distance.fill_diagonal_(float("inf"))
    assert distance.min() >= spacing
