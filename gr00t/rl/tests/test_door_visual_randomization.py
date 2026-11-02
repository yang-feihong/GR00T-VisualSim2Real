"""Exercise production visual authoring without starting the simulator."""

import ast
import json
import os
import re
from typing import Any
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from pxr import Gf, Sdf, Usd, UsdGeom, UsdLux, Vt

from gr00t.rl.auto_open.io import door_asset_stage_snapshot, usd_json_value

SOURCE = Path(__file__).parents[1] / "isaac_utils/playground/env_rand/door.py"
TREE = ast.parse(SOURCE.read_text())


def light_fixture(seed=17, env_index=0):
    stage = Usd.Stage.CreateInMemory()
    parent = f"/World/envs/env_{env_index}/door"
    root = parent + "/root_left"
    UsdGeom.Xform.Define(stage, root)
    spawn = next(n for n in TREE.body if isinstance(n, ast.FunctionDef) and n.name == "spawn_door")
    block = next(n for n in spawn.body if isinstance(n, ast.If) and ast.unparse(n.test) == "cfg.add_lights")

    def rectangle(stage, path, size, temperature, intensity):
        light = UsdLux.RectLight.Define(stage, path)
        light.CreateWidthAttr(size[0])
        light.CreateHeightAttr(size[1])
        light.CreateEnableColorTemperatureAttr(True)
        light.CreateColorTemperatureAttr(temperature)
        light.CreateIntensityAttr(intensity)

    def transform(stage, path, translation, rotation, scale):
        prim = UsdGeom.Xformable(stage.GetPrimAtPath(path))
        prim.AddTranslateOp().Set(Gf.Vec3d(*translation))
        prim.AddRotateXYZOp().Set(Gf.Vec3f(*rotation))

    namespace = dict(np=np, os=os, stage=stage, prim_path=parent, root_prim_path=root,
                     cfg=SimpleNamespace(add_lights=True, add_walls=False, visual_random_seed=seed,
                                         wall_minimum_clearance_fblr=[3.] * 4,
                                         wall_maximum_clearance_fblr=[6.] * 4),
                     visual_rng=np.random.RandomState(seed + 1), total_wall_height=2.8,
                     visual_metadata={"lights": {}}, create_rect_light=rectangle, set_prim_transform=transform)
    before = np.random.get_state()
    exec(compile(ast.Module(body=[block], type_ignores=[]), str(SOURCE), "exec"), namespace)
    after = np.random.get_state()
    np.testing.assert_array_equal(before[1], after[1])
    stage.GetPrimAtPath(parent).SetCustomData({"visual": namespace["visual_metadata"]})
    return stage, parent, namespace["visual_metadata"]["lights"]


def test_lights_are_per_seed_constant_and_environment_scoped():
    stage, parent, metadata = light_fixture()
    duplicate, _, repeated = light_fixture()
    _, _, changed = light_fixture(18)
    assert metadata == repeated and metadata != changed
    assert set(metadata) == {"ambient", "front", "rear"}
    for prim in stage.Traverse():
        if not prim.HasAPI(UsdLux.LightAPI):
            continue
        light = UsdLux.LightAPI(prim)
        for collection in (light.GetLightLinkCollectionAPI(), light.GetShadowLinkCollectionAPI()):
            assert not collection.GetIncludeRootAttr().Get()
            assert [str(p) for p in collection.GetIncludesRel().GetTargets()] == [parent.rsplit("/", 1)[0]]
        intensity = light.GetIntensityAttr()
        assert intensity.GetNumTimeSamples() == 0
        assert 300 <= intensity.Get() <= 5000
        assert 3000 <= light.GetColorTemperatureAttr().Get() <= 7500


def test_usd_nested_light_metadata_is_json_serializable_without_losing_keys():
    stage, parent, metadata = light_fixture()
    prim = stage.GetPrimAtPath(parent)
    prim.SetCustomData({"visual": {"lights": metadata}})
    converted = usd_json_value(dict(prim.GetCustomData()))
    assert json.loads(json.dumps(converted)) == {"visual": {"lights": metadata}}


def test_light_snapshot_replays_under_a_different_environment_index():
    stage, parent, _ = light_fixture()
    snapshot = json.loads(json.dumps(door_asset_stage_snapshot(stage, stage.GetPrimAtPath(parent))))
    replay, destination, _ = light_fixture(18, 7)
    helpers = [n for n in TREE.body if isinstance(n, ast.FunctionDef)
               and n.name in {"_source_usd_type", "_source_usd_attribute_value", "_restore_source_asset_snapshot"}]
    namespace = dict(Gf=Gf, Sdf=Sdf, Vt=Vt, Usd=Usd)
    exec(compile(ast.Module(body=helpers, type_ignores=[]), str(SOURCE), "exec"), namespace)
    namespace["_restore_source_asset_snapshot"](replay, destination, snapshot)
    replay_source = SOURCE.parents[3] / "auto_open/replay.py"
    replay_helpers = [n for n in ast.parse(replay_source.read_text()).body
                      if isinstance(n, ast.FunctionDef) and n.name in {
                          "_plain", "_normalize_scene_paths", "_metadata_contains",
                          "_first_scene_mismatch", "_assert_source_scene"}]
    check = dict(Any=Any, np=np, re=re, door_asset_stage_snapshot=door_asset_stage_snapshot,
                 _resolved_door_prim_path=lambda env, env_id: destination)
    exec(compile(ast.Module(body=replay_helpers, type_ignores=[]), str(replay_source), "exec"), check)
    check["_assert_source_scene"](
        SimpleNamespace(sim=SimpleNamespace(stage=replay)), 7,
        {"provenance": {"door_randomization": usd_json_value(stage.GetPrimAtPath(parent).GetCustomData()),
                        "door_asset": snapshot}}, 17,
    )
    for name in ("ambient_light", "front_light", "rear_light"):
        original = UsdLux.LightAPI(stage.GetPrimAtPath(f"{parent}/root_left/{name}"))
        restored = UsdLux.LightAPI(replay.GetPrimAtPath(f"{destination}/root_left/{name}"))
        assert original.GetIntensityAttr().Get() == restored.GetIntensityAttr().Get()
        assert [str(p) for p in restored.GetLightLinkCollectionAPI().GetIncludesRel().GetTargets()] == ["/World/envs/env_7"]


def test_panel_pool_has_resolvable_textures_and_keeps_plain_paints():
    calls = {}

    def preload(stage, materials, root, **kwargs):
        calls[root] = (materials, kwargs)
        return materials

    function = next(n for n in TREE.body if isinstance(n, ast.FunctionDef) and n.name == "preload_door_materials")
    namespace = dict(Usd=Usd, LOCAL_MATERIALS_ROOT=SOURCE.parents[5] / "materials", preload_materials=preload)
    exec(compile(ast.Module(body=[function], type_ignores=[]), str(SOURCE), "exec"), namespace)
    namespace["preload_door_materials"](None, 20, 100)
    materials, kwargs = calls["/World/Looks/DoorPanelMaterials"]
    assert len(materials) == 8
    assert kwargs["random_color_material_list"]
    assert kwargs["random_color_each_num"] == 100
    for material in materials:
        path = Path(material)
        textures = re.findall(r'texture_2d\("([^\"]+)"', path.read_text())
        assert textures, path
        assert all((path.parent / tex).is_file() for tex in textures), path
