"""Verify visual window infill without starting simulation or changing physics."""

import ast
import json
import os
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics, UsdShade, Vt

from gr00t.rl.auto_open.io import door_asset_stage_snapshot


def build_fixture():
    stage = Usd.Stage.CreateInMemory()
    panel = UsdGeom.Xform.Define(stage, "/Door/Panel").GetPrim()
    UsdPhysics.RigidBodyAPI.Apply(panel)
    geom = UsdGeom.Cube.Define(stage, "/Door/Panel/panel")
    geom.AddTranslateOp().Set(Gf.Vec3d(0, 0, 1))
    geom.AddScaleOp().Set(Gf.Vec3d(.02, .49, .99))
    UsdPhysics.CollisionAPI.Apply(geom.GetPrim())
    UsdPhysics.MassAPI.Apply(geom.GetPrim()).CreateMassAttr(100.)
    material = UsdShade.Material.Define(stage, "/Looks/Panel")
    UsdShade.MaterialBindingAPI.Apply(panel).Bind(material)

    def create_prim(path, type_name):
        return stage.DefinePrim(path, type_name)

    def transform(stage, path, translation, rotation, scale):
        xform = UsdGeom.Xformable(stage.GetPrimAtPath(path))
        xform.AddTranslateOp().Set(Gf.Vec3d(*translation))
        xform.AddScaleOp().Set(Gf.Vec3d(*scale))

    source = Path(__file__).parents[1] / "isaac_utils/playground/env_rand/door.py"
    function = next(n for n in ast.parse(source.read_text()).body
                    if isinstance(n, ast.FunctionDef) and n.name == "build_frame")
    namespace = dict(os=os, np=np, Usd=Usd, UsdGeom=UsdGeom,
                     create_prim=create_prim, set_prim_transform=transform)
    exec(compile(ast.Module(body=[function], type_ignores=[]), str(source), "exec"), namespace)
    return stage, namespace["build_frame"]


@pytest.mark.parametrize("count", range(5))
def test_each_rectangular_region_has_its_own_visible_or_hidden_infill(count):
    stage, build = build_fixture()
    original = stage.GetPrimAtPath("/Door/Panel/panel")
    before = {str(a.GetName()): a.Get() for a in original.GetAttributes()}
    visual_seed = 7
    expected = np.random.RandomState(visual_seed).random_sample(count) < .5
    with patch.object(np.random, "randint", return_value=count):
        metadata = build(stage, "/Door/Panel", str(original.GetPath()), 1., 2., .02, .01,
                         visual_rng=np.random.RandomState(visual_seed))
    assert metadata == dict(count=count, opaque={f"panel_{i}": bool(v) for i,v in enumerate(expected)})
    for name, value in before.items():
        if name != "purpose":
            assert original.GetAttribute(name).Get() == value
    assert UsdGeom.Imageable(original).ComputePurpose() == ("guide" if count else "default")
    for i in range(count):
        infill = stage.GetPrimAtPath(f"/Door/Panel/subpanel_{i}_infill")
        imageable = UsdGeom.Imageable(infill)
        assert imageable.ComputePurpose() == "default"
        assert (imageable.ComputeVisibility() != "invisible") == bool(expected[i])
        assert not infill.HasAPI(UsdPhysics.CollisionAPI)
        assert not infill.HasAPI(UsdPhysics.MassAPI)
        assert not infill.HasAPI(UsdPhysics.RigidBodyAPI)
        bound, _ = UsdShade.MaterialBindingAPI(infill).ComputeBoundMaterial()
        assert str(bound.GetPath()) == "/Looks/Panel"
        bound_box = UsdGeom.BBoxCache(Usd.TimeCode.Default(), ["default"]).ComputeLocalBound(infill)
        extent = bound_box.ComputeAlignedRange()
        assert extent.GetMin()[0] == pytest.approx(-.01)
        assert extent.GetMax()[0] == pytest.approx(.01)
        assert extent.GetMin()[1] > -.49
        assert extent.GetMax()[1] < .49
        assert extent.GetMin()[2] >= .01
        assert extent.GetMax()[2] <= 1.99
    stage.GetPrimAtPath("/Door").SetCustomData({"visual": {"subpanels": metadata}})
    restored = Usd.Stage.Open(stage.GetRootLayer().identifier)
    assert restored.GetPrimAtPath("/Door").GetCustomData()["visual"]["subpanels"] == metadata


@pytest.mark.parametrize("seed", range(20))
def test_visual_coin_flips_do_not_advance_physical_random_stream(seed):
    stage, build = build_fixture()
    reference = np.random.RandomState(seed)
    reference.uniform(.04, .08)
    count = reference.randint(0, 5)
    if count <= 2:
        reference.uniform(.1, .15)
    reference.uniform(0., .15)
    previous = np.random.get_state()
    try:
        np.random.seed(seed)
        build(stage, "/Door/Panel", "/Door/Panel/panel", 1., 2., .02, .01,
              visual_rng=np.random.RandomState(seed + 123))
        np.testing.assert_array_equal(np.random.random_sample(32), reference.random_sample(32))
    finally:
        np.random.set_state(previous)


def test_visual_regions_are_repeatable_and_can_be_mixed():
    masks = []
    for repeat in range(2):
        stage, build = build_fixture()
        with patch.object(np.random, "randint", return_value=4):
            metadata = build(stage, "/Door/Panel", "/Door/Panel/panel", 1., 2., .02, .01,
                             visual_rng=np.random.RandomState(7))
        masks.append(metadata["opaque"])
    assert masks[0] == masks[1]
    assert set(masks[0].values()) == {False, True}


@pytest.mark.parametrize("count,replay_count", [(0, 4), (4, 0), (4, 2), (2, 4), (0, 0)])
def test_official_snapshot_restores_the_original_region_visibility(count, replay_count):
    source_stage, build = build_fixture()
    with patch.object(np.random, "randint", return_value=count):
        build(source_stage, "/Door/Panel", "/Door/Panel/panel", 1., 2., .02, .01,
              visual_rng=np.random.RandomState(7))
    snapshot = json.loads(json.dumps(door_asset_stage_snapshot(
        source_stage, source_stage.GetPrimAtPath("/Door")
    )))
    replay_stage, build = build_fixture()
    with patch.object(np.random, "randint", return_value=replay_count):
        build(replay_stage, "/Door/Panel", "/Door/Panel/panel", 1., 2., .02, .01,
              visual_rng=np.random.RandomState(17))
    source = Path(__file__).parents[1] / "isaac_utils/playground/env_rand/door.py"
    helpers = [n for n in ast.parse(source.read_text()).body if isinstance(n, ast.FunctionDef)
               and n.name in {"_source_usd_attribute_value", "_source_usd_type",
                              "_restore_source_asset_snapshot"}]
    namespace = dict(Gf=Gf, Sdf=Sdf, Usd=Usd, UsdGeom=UsdGeom, Vt=Vt)
    exec(compile(ast.Module(body=helpers, type_ignores=[]), str(source), "exec"), namespace)
    namespace["_restore_source_asset_snapshot"](replay_stage, "/Door", snapshot)
    for prim in Usd.PrimRange(source_stage.GetPrimAtPath("/Door")):
        if prim.IsA(UsdGeom.Imageable):
            expected = UsdGeom.Imageable(prim)
            actual = UsdGeom.Imageable(replay_stage.GetPrimAtPath(prim.GetPath()))
            assert actual.ComputePurpose() == expected.ComputePurpose()
            assert actual.ComputeVisibility() == expected.ComputeVisibility()
    expected_paths = {str(p.GetPath()) for p in Usd.PrimRange(source_stage.GetPrimAtPath("/Door"))}
    actual_paths = {str(p.GetPath()) for p in Usd.PrimRange(replay_stage.GetPrimAtPath("/Door"))}
    assert actual_paths == expected_paths
