import pytest

pxr = pytest.importorskip("pxr")
from pxr import Gf, Usd, UsdGeom, UsdLux, UsdPhysics

from gr00t.rl.simulator.isaacsim.scene_lighting import scope_scene_lights

from gr00t.rl.scene_layout import DOOR_ENV_SPACING_M, PICK_ENV_SPACING_M
from gr00t.rl.simulator.isaacsim.vlnverse_corrections import (
    REMOVED_PRIMS, corrected_scene_path, original_scene_path,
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


@pytest.mark.parametrize("name", ["kujiale_0100", "kujiale_0024"])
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


@pytest.mark.parametrize('name', ['kujiale_0100', 'kujiale_0024'])
def test_provider_corrections_follow_derived_collision_layers(tmp_path, name):
    source = make_scene(tmp_path, name)
    layer = pxr.Sdf.Layer.CreateAnonymous('derived_collision.usda')
    layer.subLayerPaths = [str(source)]
    layer.defaultPrim = 'Root'
    stage = Usd.Stage.Open(layer)
    UsdPhysics.CollisionAPI(stage.GetPrimAtPath('/Root/Meshes/normal')).CreateCollisionEnabledAttr(False)
    derived = tmp_path / 'derived_collision.usda'
    layer.Export(str(derived))
    resolved = corrected_scene_path(derived)
    assert resolved != derived
    assert original_scene_path(resolved) == source.resolve()
    actual = Usd.Stage.Open(str(resolved))
    assert UsdPhysics.CollisionAPI(actual.GetPrimAtPath('/Root/Meshes/normal')).GetCollisionEnabledAttr().Get() is False
    for path in REMOVED_PRIMS.get(name, ()):
        assert not actual.GetPrimAtPath(path).IsActive()
    if name == 'kujiale_0024':
        light = actual.GetPrimAtPath('/Root/Rendering/Lights/RectLight')
        assert light.GetAttribute('extent').Get()[1][0] == 1.


def test_explicit_light_links_preserve_geometry_and_instance_membership(tmp_path):
    source = corrected_scene_path(make_scene(tmp_path, "kujiale_0024"))
    stage = Usd.Stage.CreateInMemory()
    UsdGeom.Cube.Define(stage, "/Prototype/mesh")
    roots = []
    for i in range(2):
        environment = f"/World/envs/env_{i}"
        root = environment + "/VlnverseScene"
        stage.DefinePrim(root, "Xform").GetReferences().AddReference(str(source))
        UsdGeom.Capsule.Define(stage, environment + "/Robot/link06/visual")
        UsdGeom.Sphere.Define(stage, environment + "/PickObject/visual")
        instance = stage.DefinePrim(environment + "/PickDistractor_0", "Xform")
        instance.GetReferences().AddInternalReference("/Prototype")
        instance.SetInstanceable(True)
        roots.append((root, str(source)))
    scope_scene_lights(stage, roots)
    renderables = [
        prim.GetPath()
        for prim in Usd.PrimRange(stage.GetPrimAtPath("/World"), Usd.TraverseInstanceProxies())
        if prim.IsA(UsdGeom.Gprim)
    ]
    expected = {}
    for root, _ in roots:
        for prim in Usd.PrimRange(stage.GetPrimAtPath(root)):
            if prim.HasAPI(UsdLux.LightAPI):
                light = UsdLux.LightAPI(prim)
                expected[str(prim.GetPath())] = [
                    [collection.ComputeMembershipQuery().IsPathIncluded(path) for path in renderables]
                    for collection in (light.GetLightLinkCollectionAPI(), light.GetShadowLinkCollectionAPI())
                ]
    scope_scene_lights(stage, roots, explicit_renderables=True)
    for path, memberships in expected.items():
        light = UsdLux.LightAPI(stage.GetPrimAtPath(path))
        for collection, before in zip(
            (light.GetLightLinkCollectionAPI(), light.GetShadowLinkCollectionAPI()), memberships
        ):
            assert collection.GetExpansionRuleAttr().Get() == Usd.Tokens.explicitOnly
            query = collection.ComputeMembershipQuery()
            assert [query.IsPathIncluded(path) for path in renderables] == before
            assert not query.IsPathIncluded("/Prototype/mesh")
    assert stage.GetPrimAtPath("/World/envs/env_0/PickDistractor_0/mesh").IsInstanceProxy()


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
