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
def test_scene_and_task_assets_compose_independently(tmp_path, monkeypatch, provider, task_asset):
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
            prim = stage.DefinePrim(path, "Xform")
            prim.GetReferences().AddReference(cfg.usd_path)
        return SimpleNamespace(**kwargs, func=spawn)

    assembly = SceneAssembly(
        [(f"/World/envs/env_{row}/Scene", source) for row in range(2)], provider=provider
    )
    with pytest.raises(RuntimeError, match="Spawn scenes"):
        assembly._finalize_rendering(stage, "/World/ground")
    from gr00t.rl.simulator.isaacsim import scene_replication
    events = []
    def register(stage, roots):
        events.append("reuse")
        return None
    monkeypatch.setattr(scene_replication, "register_static_room_replication", register)
    def install_assets():
        events.append("assets")
        for row in range(2):
            assert stage.GetPrimAtPath(f"/World/envs/env_{row}/Scene/floor")
            UsdGeom.Mesh.Define(stage, f"/World/envs/env_{row}/{task_asset}")
    def filter_collisions(**kwargs):
        assert kwargs == {"global_prim_paths": ["/World/ground"]}
        assert stage.GetPrimAtPath(f"/World/envs/env_0/{task_asset}")
        events.append("filter")
    assembly.initialize(
        SimpleNamespace(UsdFileCfg=config, get_current_stage=lambda: stage),
        SimpleNamespace(filter_collisions=filter_collisions), "/World/ground",
        install_task_assets=install_assets, explicit_renderables=True,
    )
    assert events == (["assets", "filter", "reuse"] if provider == "vlnverse" else
                      ["assets", "filter"])
    assert spawned == ["/World/envs/env_0/Scene"]
    assert assembly.disabled_physics_scenes == 2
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


def test_100_room_rows_preserve_asset_mapping_and_independent_overrides(tmp_path):
    assets=[]
    for index in range(5):
        path=tmp_path/f'room{index}.usda'
        source=Usd.Stage.CreateNew(str(path))
        root=UsdGeom.Xform.Define(source,'/Root').GetPrim()
        source.SetDefaultPrim(root)
        UsdGeom.Xformable(root).AddTranslateOp().Set((index,0,0))
        body=UsdGeom.Cube.Define(source,'/Root/body')
        body.CreateSizeAttr(index+1)
        UsdPhysics.CollisionAPI.Apply(body.GetPrim()).CreateCollisionEnabledAttr(True)
        UsdPhysics.Scene.Define(source,'/Root/PhysicsScene')
        source.GetRootLayer().Save()
        assets.append(path)
    stage=Usd.Stage.CreateInMemory()
    spawned=[]
    def config(**kwargs):
        def spawn(path,cfg):
            spawned.append(path)
            stage.DefinePrim(path,'Xform').GetReferences().AddReference(cfg.usd_path)
        return SimpleNamespace(**kwargs,func=spawn)
    roots=[(f'/World/envs/env_{row}/Scene',assets[row//20]) for row in range(100)]
    assembly=SceneAssembly(roots,provider='vlnverse')
    assembly._spawn(SimpleNamespace(UsdFileCfg=config,get_current_stage=lambda:stage))
    assert len(spawned)==5 and assembly.disabled_physics_scenes==100
    assert not stage.GetPrimAtPath('/World/Template')
    for row,(path,_) in enumerate(roots):
        assert UsdGeom.Cube(stage.GetPrimAtPath(path+'/body')).GetSizeAttr().Get()==row//20+1
        assert UsdGeom.Xformable(stage.GetPrimAtPath(path)).GetLocalTransformation().ExtractTranslation()[0]==row//20
        assert not stage.GetPrimAtPath(path+'/PhysicsScene').IsActive()
    stage.GetPrimAtPath(roots[0][0]+'/body').SetActive(False)
    assert stage.GetPrimAtPath(roots[1][0]+'/body').IsActive()


def test_physics_reuse_keeps_door_replacement_variants_separate(monkeypatch):
    from gr00t.rl.simulator.isaacsim import scene_replication
    assembly=SceneAssembly([(f'/Room{i}','same_scene.usda') for i in range(4)],provider='vlnverse')
    assembly.spawned=True;assembly._resolved_assets=('resolved.usda',)*4
    captured=[];closed=[]
    def register(stage,roots):
        captured.extend(roots)
        return SimpleNamespace(groups=[('/Room0',('/Room2',)),('/Room1',('/Room3',))],close=lambda:closed.append(True))
    monkeypatch.setattr(scene_replication,'register_static_room_replication',register)
    assembly._enable_static_replication(None,variants=['D1','D2','D1','D2'])
    assert captured[0][1]==captured[2][1] and captured[1][1]==captured[3][1]
    assert captured[0][1]!=captured[1][1]
    assembly.close();assembly.close();assert closed==[True]


def test_doorman_does_not_enable_vlnverse_physics_strategy(monkeypatch):
    from gr00t.rl.simulator.isaacsim import scene_replication
    assembly=SceneAssembly([('/Room','doorman.usda')],provider='doorman');assembly.spawned=True
    monkeypatch.setattr(scene_replication,'register_static_room_replication',lambda *a:pytest.fail('VLNVerse strategy applied to Doorman'))
    assert assembly._enable_static_replication(None) is None


def test_initialize_derives_physics_variants_from_actual_replacements(tmp_path, monkeypatch):
    from gr00t.rl.simulator.isaacsim import scene_replication
    source = tmp_path / "doors.usda"
    room = Usd.Stage.CreateNew(str(source))
    root = UsdGeom.Xform.Define(room, "/Root").GetPrim()
    room.SetDefaultPrim(root)
    for name in ("D1", "D2"):
        UsdGeom.Cube.Define(room, "/Root/" + name)
    room.GetRootLayer().Save()
    stage = Usd.Stage.CreateInMemory()
    def config(**kwargs):
        def spawn(path, cfg):
            stage.DefinePrim(path, "Xform").GetReferences().AddReference(cfg.usd_path)
        return SimpleNamespace(**kwargs, func=spawn)
    UsdGeom.Mesh.Define(stage, "/World/ground/terrain/Environment/Geometry")
    captured = []
    def register(stage, roots):
        captured.extend(roots)
        for index in range(3):
            assert not stage.GetPrimAtPath(f"/Room{index}/D{2 if index == 1 else 1}").IsActive()
        return None
    monkeypatch.setattr(scene_replication, "register_static_room_replication", register)
    assembly = SceneAssembly([(f"/Room{i}", source) for i in range(3)], provider="vlnverse")
    assembly.initialize(
        SimpleNamespace(UsdFileCfg=config, get_current_stage=lambda: stage),
        SimpleNamespace(filter_collisions=lambda **kwargs: None), "/World/ground",
        replaced_prims=[("/D1",), ("/D2",), ("/D1",)],
    )
    assert captured[0][1] == captured[2][1] != captured[1][1]
    assert stage.GetPrimAtPath("/Room0/D2").IsActive()
    assert stage.GetPrimAtPath("/Room1/D1").IsActive()
    # One lifecycle per assembly; a second call cannot load the rooms again.
    with pytest.raises(RuntimeError, match="already spawned"):
        assembly.initialize(None, None, "/World/ground")
