"""Native-room rendering must preserve physics and isolate scene lighting."""

import pytest

pytest.importorskip("pxr")
from pxr import Gf, Usd, UsdGeom, UsdLux, UsdPhysics

from gr00t.rl.simulator.isaacsim.scene_rendering import configure_vlnverse_scene_rendering


@pytest.mark.parametrize("explicit", [False, True])
@pytest.mark.parametrize("subject", ["door_left/door_panel/mesh", "PickObject/mesh"])
def test_native_floor_and_lighting_policy_preserves_physics_and_scene(explicit, subject):
    stage = Usd.Stage.CreateInMemory()
    visual = UsdGeom.Mesh.Define(stage, "/World/ground/terrain/Environment/Geometry")
    collider = UsdGeom.Plane.Define(stage, "/World/ground/terrain/GroundPlane/CollisionPlane")
    UsdPhysics.CollisionAPI.Apply(collider.GetPrim()).CreateCollisionEnabledAttr(True)
    physics_before = collider.GetPrim().GetPrimStack()[0].GetAsText()
    UsdGeom.Camera.Define(stage, "/World/RGBCameras/env_0/diagnostic")
    fill = UsdLux.SphereLight.Define(stage, "/World/RGBCameras/env_0/diagnostic/FillLight")
    roots, floor_before, native_settings = [], {}, {}
    for row in range(2):
        environment = f"/World/envs/env_{row}"
        root = environment + "/VlnverseScene"
        floor = UsdGeom.Mesh.Define(stage, root + "/Meshes/floor/floor_0000")
        UsdPhysics.CollisionAPI.Apply(floor.GetPrim()).CreateCollisionEnabledAttr(True)
        floor_before[row] = floor.GetPrim().GetPrimStack()[0].GetAsText()
        UsdGeom.Capsule.Define(stage, environment + "/Robot/link06/visual")
        UsdGeom.Mesh.Define(stage, environment + "/" + subject)
        light = UsdLux.RectLight.Define(stage, root + "/Rendering/Lights/native")
        light.CreateIntensityAttr(1234 + row)
        light.CreateExposureAttr(1.5)
        light.CreateColorAttr(Gf.Vec3f(.7, .8, 1.))
        light.CreateWidthAttr(2.)
        light.CreateHeightAttr(1.)
        native_dome = UsdLux.DomeLight.Define(stage, root + "/Rendering/Lights/native_dome")
        native_dome.CreateIntensityAttr(300 + row)
        UsdGeom.Xformable(light).AddTranslateOp().Set(Gf.Vec3d(1, 2, 3))
        native_settings[row] = {
            attr.GetName(): attr.Get()
            for attr in light.GetPrim().GetAttributes()
            if attr.GetName().startswith(("inputs:", "xformOp"))
        }
        roots.append((root, f"scene_{row}.usd"))

    # Reapplying during scene/replay setup must be harmless.
    for _ in range(2):
        configure_vlnverse_scene_rendering(
            stage, "/World/ground", roots, explicit_renderables=explicit
        )
        assert not stage.GetPrimAtPath("/World/DomeLight")
    assert visual.ComputeVisibility() == UsdGeom.Tokens.invisible
    assert collider.GetPrim().GetPrimStack()[0].GetAsText() == physics_before
    assert collider.GetPrim().IsActive()
    assert not fill.GetPrim().IsActive()
    assert stage.GetPrimAtPath("/World/RGBCameras/env_0/diagnostic").IsActive()
    for row, (root, _) in enumerate(roots):
        floor = stage.GetPrimAtPath(root + "/Meshes/floor/floor_0000")
        assert floor.GetPrimStack()[0].GetAsText() == floor_before[row]
        assert UsdGeom.Imageable(floor).ComputeVisibility() == UsdGeom.Tokens.inherited
        light = UsdLux.LightAPI(stage.GetPrimAtPath(root + "/Rendering/Lights/native"))
        assert light.GetPrim().IsActive()
        assert all(light.GetPrim().GetAttribute(name).Get() == value
                   for name, value in native_settings[row].items())
        native_dome = UsdLux.DomeLight(stage.GetPrimAtPath(root + "/Rendering/Lights/native_dome"))
        assert native_dome.GetPrim().IsActive()
        assert native_dome.GetIntensityAttr().Get() == 300 + row
        dome_query = UsdLux.LightAPI(native_dome.GetPrim()).GetLightLinkCollectionAPI().ComputeMembershipQuery()
        assert dome_query.IsPathIncluded(f"/World/envs/env_{row}/Robot/link06/visual")
        assert not dome_query.IsPathIncluded(f"/World/envs/env_{1-row}/Robot/link06/visual")
        for collection in (light.GetLightLinkCollectionAPI(), light.GetShadowLinkCollectionAPI()):
            query = collection.ComputeMembershipQuery()
            assert query.IsPathIncluded(root + "/Meshes/floor/floor_0000")
            assert query.IsPathIncluded(f"/World/envs/env_{row}/Robot/link06/visual")
            assert query.IsPathIncluded(f"/World/envs/env_{row}/" + subject)
            assert not query.IsPathIncluded(f"/World/envs/env_{1-row}/Robot/link06/visual")


def test_headless_single_mesh_ground_hiding_preserves_collision_attributes():
    from gr00t.rl.simulator.isaacsim.scene_rendering import hide_auxiliary_ground_mesh

    stage = Usd.Stage.CreateInMemory()
    mesh = UsdGeom.Mesh.Define(stage, "/World/ground/terrain/Environment")
    UsdPhysics.CollisionAPI.Apply(mesh.GetPrim()).CreateCollisionEnabledAttr(True)
    physics = mesh.GetPrim().GetAttribute("physics:collisionEnabled")
    before = physics.Get()
    hide_auxiliary_ground_mesh(stage, "/World/ground")
    assert mesh.ComputeVisibility() == UsdGeom.Tokens.invisible
    assert physics.Get() == before
    assert mesh.GetPrim().IsActive()


@pytest.mark.parametrize("explicit", [False, True])
@pytest.mark.parametrize("inactive_row", [0, 1])
def test_same_asset_with_different_active_subtrees_links_all_surviving_lights(
    explicit, inactive_row
):
    from gr00t.rl.simulator.isaacsim.scene_lighting import scope_scene_lights

    asset = Usd.Stage.CreateInMemory()
    room = UsdGeom.Xform.Define(asset, "/Room")
    asset.SetDefaultPrim(room.GetPrim())
    UsdLux.SphereLight.Define(asset, "/Room/Rendering/native")
    UsdLux.SphereLight.Define(asset, "/Room/ReplacedDoor/decorative_light")

    stage = Usd.Stage.CreateInMemory()
    roots = []
    for row in range(2):
        environment = f"/World/envs/env_{row}"
        root = environment + "/VlnverseScene"
        stage.DefinePrim(root).GetReferences().AddReference(
            asset.GetRootLayer().identifier
        )
        UsdGeom.Mesh.Define(stage, environment + "/Robot/visual")
        roots.append((root, asset.GetRootLayer().identifier))
    removed_root = roots[inactive_row][0] + "/ReplacedDoor"
    stage.GetPrimAtPath(removed_root).SetActive(False)

    for _ in range(2):
        scope_scene_lights(stage, roots, explicit_renderables=explicit)

    assert not stage.GetPrimAtPath(removed_root + "/decorative_light")
    for row, (root, _) in enumerate(roots):
        paths = [root + "/Rendering/native"]
        if row != inactive_row:
            paths.append(root + "/ReplacedDoor/decorative_light")
        for path in paths:
            light = UsdLux.LightAPI(stage.GetPrimAtPath(path))
            for collection in (
                light.GetLightLinkCollectionAPI(), light.GetShadowLinkCollectionAPI()
            ):
                query = collection.ComputeMembershipQuery()
                assert query.IsPathIncluded(f"/World/envs/env_{row}/Robot/visual")
                assert not query.IsPathIncluded(
                    f"/World/envs/env_{1-row}/Robot/visual"
                )


def test_explicit_light_links_reuse_one_environment_collection():
    from gr00t.rl.simulator.isaacsim.scene_lighting import scope_scene_lights
    stage = Usd.Stage.CreateInMemory()
    environment = UsdGeom.Xform.Define(stage, '/World/envs/env_0').GetPrim()
    UsdGeom.Mesh.Define(stage, '/World/envs/env_0/Room/mesh')
    UsdGeom.Capsule.Define(stage, '/World/envs/env_0/Robot/visual')
    for i in range(100):
        UsdLux.SphereLight.Define(stage, f'/World/envs/env_0/Room/light{i}')
    scope_scene_lights(stage, [('/World/envs/env_0/Room', 'scene.usd')], explicit_renderables=True)
    members = Usd.CollectionAPI(environment, 'sceneRenderables')
    assert len(members.GetIncludesRel().GetTargets()) == 2
    for i in range(100):
        light = UsdLux.LightAPI(stage.GetPrimAtPath(f'/World/envs/env_0/Room/light{i}'))
        for collection in (light.GetLightLinkCollectionAPI(), light.GetShadowLinkCollectionAPI()):
            assert collection.GetIncludesRel().GetTargets() == [members.GetCollectionPath()]
            query = collection.ComputeMembershipQuery()
            assert query.IsPathIncluded('/World/envs/env_0/Room/mesh')
            assert query.IsPathIncluded('/World/envs/env_0/Robot/visual')
            assert not query.IsPathIncluded('/World/envs/env_1/Robot/visual')
