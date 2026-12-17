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
        episode_seeds=[100, 101],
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
        assert light.GetExposureAttr().Get() == pytest.approx(assembly.brightness[row]['delta_ev'])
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
    files = list(directory.glob("scene_*.py"))
    for path in files:
        for node in ast.walk(ast.parse(path.read_text())):
            modules = ([node.module or ""] if isinstance(node, ast.ImportFrom) else
                       [item.name for item in node.names] if isinstance(node, ast.Import) else [])
            assert not any(module.startswith(("gr00t.rl.pick", "gr00t.rl.auto_open",
                                               "gr00t.rl.vlnverse_doors")) for module in modules), path


def test_common_physics_binding_is_optional_single_owner_and_closed():
    assembly = SceneAssembly([('/Room', 'unused.usda')], provider='vlnverse')
    assembly.apply_physics()
    with pytest.raises(RuntimeError, match='Load scene assets'):
        assembly.bind_door_articulations([])
    assembly.spawned = True
    assembly.bind_door_articulations([])
    assembly.apply_physics()
    assert assembly._door_physics.groups == []
    with pytest.raises(RuntimeError, match='already bound'):
        assembly.bind_door_articulations([])
    assembly.close()
    assert assembly._door_physics is None


def test_shared_scene_physics_runs_in_common_action_path_not_door_override():
    root = Path(__file__).resolve().parents[1]
    base = root / 'third_party/visual_wholebody_lowlevel/legged_gym/envs/base/legged_robot.py'
    tree = ast.parse(base.read_text())
    method = next(node for node in ast.walk(tree) if isinstance(node, ast.FunctionDef) and node.name == '_apply_action')
    source = ast.get_source_segment(base.read_text(), method)
    assert source.index('set_joint_position_target') < source.index('assembly.apply_physics()')
    door = ast.parse((root / 'vlnverse_doors/environment.py').read_text())
    assert not any(isinstance(node, ast.FunctionDef) and node.name == '_apply_action' for node in ast.walk(door))
    assert not (root / 'vlnverse_doors/native_latch.py').exists()
    # ManipLoco replaces the base action path wholesale. Checking only the base
    # let a locked VLNVerse hinge swing free, so every override must drive the
    # shared scene physics too.
    manip = root / 'third_party/visual_wholebody_lowlevel/legged_gym/envs/manip_loco/manip_loco.py'
    text = manip.read_text()
    override = next(node for node in ast.walk(ast.parse(text))
                    if isinstance(node, ast.FunctionDef) and node.name == '_apply_action')
    body = ast.get_source_segment(text, override)
    assert body.index('set_joint_position_target') < body.index('assembly.apply_physics()')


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


def test_scene_layer_selects_physics_before_task_assets_and_reuse(tmp_path, monkeypatch):
    from pxr import Vt
    from gr00t.rl.scene.mechanism_assets import author_mechanism_reference, export_mechanism_definition
    from gr00t.rl.simulator.isaacsim import scene_replication
    definition = Usd.Stage.CreateInMemory()
    UsdGeom.Xform.Define(definition, '/Door')
    panel = UsdGeom.Cube.Define(definition, '/Door/panel').GetPrim()
    UsdPhysics.RigidBodyAPI.Apply(panel)
    UsdPhysics.CollisionAPI.Apply(panel)
    asset = tmp_path / 'door.usdc'
    export_mechanism_definition(definition, '/Door', asset)
    room_path = tmp_path / 'room.usda'
    room = Usd.Stage.CreateNew(str(room_path))
    room.SetDefaultPrim(UsdGeom.Xform.Define(room, '/Root').GetPrim())
    for name in ('A', 'B'):
        author_mechanism_reference(room, '/Root/' + name, asset, asset_id=name, source_prim='/Old/' + name)
    room.GetDefaultPrim().SetCustomDataByKey('compiled_scene_mechanisms', 'v1')
    room.GetDefaultPrim().SetCustomDataByKey('scene_mechanism_paths', Vt.StringArray(['/A', '/B']))
    room.GetRootLayer().Save()
    original = room_path.read_bytes()
    stage = Usd.Stage.CreateInMemory()
    UsdGeom.Mesh.Define(stage, '/World/ground/terrain/Environment/Geometry')
    def config(**kwargs):
        def spawn(path, cfg):
            stage.DefinePrim(path, 'Xform').GetReferences().AddReference(cfg.usd_path)
        return SimpleNamespace(**kwargs, func=spawn)
    captured = []
    monkeypatch.setattr(scene_replication, 'register_static_room_replication',
                        lambda stage, roots: captured.extend(roots))
    checks = []
    def check_modes():
        for i, selected in enumerate(('A', 'B', 'A')):
            for name in ('A', 'B'):
                prim = stage.GetPrimAtPath(f'/Room{i}/{name}/panel')
                assert prim.HasAPI(UsdPhysics.RigidBodyAPI) == (name == selected)
                assert prim.HasAPI(UsdPhysics.CollisionAPI)
        checks.append(True)
    assembly = SceneAssembly([(f'/Room{i}', room_path) for i in range(3)], provider='vlnverse')
    assembly.initialize(SimpleNamespace(UsdFileCfg=config, get_current_stage=lambda: stage),
        SimpleNamespace(filter_collisions=lambda **kwargs: check_modes()), '/World/ground',
        install_task_assets=check_modes,
        dynamic_mechanisms=[['/A'], ['/B'], ['/A']])
    assert len(checks) == 2
    assert captured[0][1] == captured[2][1] != captured[1][1]
    assert assembly.initialization_summary['selected_scene_mechanisms'] == 3
    assert room_path.read_bytes() == original


@pytest.mark.parametrize('selections', [[], [['/A', '/A']], [['../A']]])
def test_invalid_scene_physics_selection_fails_before_loading(selections):
    assembly = SceneAssembly([('/Room', 'not_loaded.usda')], provider='vlnverse')
    with pytest.raises(ValueError):
        assembly.initialize(None, None, '/Ground', dynamic_mechanisms=selections)
    assert not assembly.spawned
