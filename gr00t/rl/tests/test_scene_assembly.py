"""Scene providers compose with task assets without owning their control flow."""

from pathlib import Path
from types import SimpleNamespace
import ast

import pytest

pytest.importorskip("pxr")
from pxr import Usd, UsdGeom, UsdLux, UsdPhysics

from gr00t.rl.simulator.isaacsim.scene_assembly import SceneAssembly


@pytest.mark.parametrize("provider", ["vlnverse", "doorman"])
@pytest.mark.parametrize("task_asset", ["PickObject/mesh", "door_left/door_panel/mesh"])
def test_scene_and_task_assets_compose_independently(tmp_path, provider, task_asset):
    source = tmp_path / "room.usda"
    room = Usd.Stage.CreateNew(str(source))
    root = UsdGeom.Xform.Define(room, "/Root").GetPrim()
    room.SetDefaultPrim(root)
    floor = UsdGeom.Mesh.Define(room, "/Root/floor")
    UsdPhysics.CollisionAPI.Apply(floor.GetPrim()).CreateCollisionEnabledAttr(True)
    UsdPhysics.Scene.Define(room, "/Root/PhysicsScene")
    light = UsdLux.RectLight.Define(room, "/Root/native_light")
    light.CreateIntensityAttr(1234.)
    light.CreateWidthAttr(2.)
    light.CreateHeightAttr(1.)
    room.GetRootLayer().Save()
    source_before = source.read_bytes()
    stage = Usd.Stage.CreateInMemory()
    visual = UsdGeom.Mesh.Define(stage, "/World/ground/terrain/Environment/Geometry")
    collider = UsdGeom.Plane.Define(stage, "/World/ground/terrain/GroundPlane/CollisionPlane")
    UsdPhysics.CollisionAPI.Apply(collider.GetPrim()).CreateCollisionEnabledAttr(True)
    collider_before = collider.GetPrim().GetPrimStack()[0].GetAsText()
    fill = UsdLux.SphereLight.Define(stage, "/World/RGBCameras/env_0/diagnostic/FillLight")
    spawned = []

    def config(**kwargs):
        def spawn(path, cfg):
            spawned.append(path)
            for row, asset in enumerate(cfg.usd_path):
                prim = stage.DefinePrim(f"/World/envs/env_{row}/Scene", "Xform")
                prim.GetReferences().AddReference(asset)
        return SimpleNamespace(**kwargs, func=spawn)

    assembly = SceneAssembly(
        [(f"/World/envs/env_{row}/Scene", source) for row in range(2)], provider=provider
    )
    with pytest.raises(RuntimeError, match="Spawn scenes"):
        assembly.finalize_rendering(stage, "/World/ground")
    assembly.spawn(SimpleNamespace(MultiUsdFileCfg=config, get_current_stage=lambda: stage))
    assert spawned == ["/World/envs/env_.*/Scene"]
    assert assembly.disabled_physics_scenes == 2
    # Task objects appear after scene import. Final lighting must include them.
    for row in range(2):
        UsdGeom.Mesh.Define(stage, f"/World/envs/env_{row}/{task_asset}")
    assembly.finalize_rendering(stage, "/World/ground", explicit_renderables=True)
    for row in range(2):
        scene = f"/World/envs/env_{row}/Scene"
        assert not stage.GetPrimAtPath(scene + "/PhysicsScene").IsActive()
        light = UsdLux.LightAPI(stage.GetPrimAtPath(scene + "/native_light"))
        assert light.GetIntensityAttr().Get() == 1234.
        for collection in (light.GetLightLinkCollectionAPI(), light.GetShadowLinkCollectionAPI()):
            membership = collection.ComputeMembershipQuery()
            assert membership.IsPathIncluded(f"/World/envs/env_{row}/{task_asset}")
            assert not membership.IsPathIncluded(f"/World/envs/env_{1-row}/{task_asset}")
        assert UsdPhysics.CollisionAPI(stage.GetPrimAtPath(scene + "/floor")).GetCollisionEnabledAttr().Get()
    assert not fill.GetPrim().IsActive()
    assert visual.ComputeVisibility() == ("invisible" if provider == "vlnverse" else "inherited")
    assert collider.GetPrim().GetPrimStack()[0].GetAsText() == collider_before
    assert source.read_bytes() == source_before


def test_common_scene_layer_cannot_import_task_implementations():
    directory = Path(__file__).resolve().parents[1] / "simulator/isaacsim"
    files = list(directory.glob("scene_*.py")) + [directory / "vlnverse_corrections.py"]
    for path in files:
        for node in ast.walk(ast.parse(path.read_text())):
            modules = ([node.module or ""] if isinstance(node, ast.ImportFrom) else
                       [item.name for item in node.names] if isinstance(node, ast.Import) else [])
            assert not any(module.startswith(("gr00t.rl.pick", "gr00t.rl.auto_open",
                                               "gr00t.rl.vlnverse_doors")) for module in modules), path
