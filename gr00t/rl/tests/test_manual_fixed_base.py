"""Loaded manual doors must become fixed-base without changing source assets."""
import copy
from types import SimpleNamespace

import pytest
from pxr import Gf, Usd, UsdGeom, UsdPhysics

from gr00t.rl.manual_doors.articulation import ARTICULATION_ROOT, configure_fixed_base
from gr00t.rl.simulator.isaacsim.asset_snapshot_restore import restore_asset_snapshot


@pytest.fixture(autouse=True)
def installed_physx_schema(physx_schema):
    global PhysxSchema
    PhysxSchema = physx_schema


def door(stage, target='/Door'):
    UsdGeom.Xform.Define(stage, target)
    frame = UsdGeom.Xform.Define(stage, target + '/source_frame').GetPrim()
    UsdPhysics.RigidBodyAPI.Apply(frame)
    UsdPhysics.ArticulationRootAPI.Apply(frame)
    api = PhysxSchema.PhysxArticulationAPI.Apply(frame)
    api.CreateSolverPositionIterationCountAttr(7)
    api.CreateEnabledSelfCollisionsAttr(False)
    fixed = UsdPhysics.FixedJoint.Define(stage, target + ARTICULATION_ROOT)
    fixed.CreateBody1Rel().SetTargets([frame.GetPath()])
    fixed.CreateLocalPos0Attr(Gf.Vec3f(1., 2., 0.))
    panel = UsdGeom.Cube.Define(stage, target + '/door_panel')
    panel.CreateSizeAttr(1.2)
    UsdPhysics.RigidBodyAPI.Apply(panel.GetPrim())
    UsdPhysics.MassAPI.Apply(panel.GetPrim()).CreateMassAttr(5.368)
    hinge = UsdPhysics.RevoluteJoint.Define(stage, target + '/source_frame/hinge_joint')
    hinge.CreateBody0Rel().SetTargets([frame.GetPath()])
    hinge.CreateBody1Rel().SetTargets([panel.GetPath()])
    hinge.CreateUpperLimitAttr(150.)
    PhysxSchema.PhysxJointAPI.Apply(hinge.GetPrim()).CreateJointFrictionAttr(.003)
    return frame, fixed


def test_loaded_reference_becomes_fixed_base_without_asset_edits(tmp_path):
    source = Usd.Stage.CreateNew(str(tmp_path / 'door.usda'))
    door(source)
    source.GetRootLayer().Save()
    original = (tmp_path / 'door.usda').read_bytes()
    original_layer = source.GetRootLayer().ExportToString()
    live = Usd.Stage.CreateInMemory()
    live.DefinePrim('/Loaded').GetReferences().AddReference(str(tmp_path / 'door.usda'), '/Door')
    before = {p: live.GetPrimAtPath('/Loaded' + p).GetAttributes() for p in
              ('/door_panel', '/source_frame/hinge_joint')}
    values = {p: {a.GetName(): a.Get() for a in attributes} for p, attributes in before.items()}
    configure_fixed_base(live, '/Loaded')
    frame = live.GetPrimAtPath('/Loaded/source_frame')
    anchor = live.GetPrimAtPath('/Loaded' + ARTICULATION_ROOT)
    assert not frame.HasAPI(UsdPhysics.ArticulationRootAPI)
    assert not frame.HasAPI(PhysxSchema.PhysxArticulationAPI)
    assert anchor.HasAPI(UsdPhysics.ArticulationRootAPI)
    assert PhysxSchema.PhysxArticulationAPI(anchor).GetSolverPositionIterationCountAttr().Get() == 7
    assert PhysxSchema.PhysxArticulationAPI(anchor).GetEnabledSelfCollisionsAttr().Get() is False
    for path, expected in values.items():
        assert {a.GetName(): a.Get() for a in live.GetPrimAtPath('/Loaded' + path).GetAttributes()} == expected
    once = live.GetRootLayer().ExportToString()
    configure_fixed_base(live, '/Loaded')
    assert live.GetRootLayer().ExportToString() == once
    assert source.GetRootLayer().ExportToString() == original_layer
    assert (tmp_path / 'door.usda').read_bytes() == original


def test_restored_old_snapshot_is_normalized_again_without_changing_snapshot():
    from gr00t.rl.auto_open.io import door_asset_stage_snapshot
    stage = Usd.Stage.CreateInMemory()
    door(stage)
    snapshot = door_asset_stage_snapshot(stage, stage.GetPrimAtPath('/Door'))
    expected = copy.deepcopy(snapshot)
    configure_fixed_base(stage, '/Door')
    restore_asset_snapshot(stage, '/Door', snapshot)
    assert stage.GetPrimAtPath('/Door/source_frame').HasAPI(UsdPhysics.ArticulationRootAPI)
    configure_fixed_base(stage, '/Door')
    assert stage.GetPrimAtPath('/Door' + ARTICULATION_ROOT).HasAPI(UsdPhysics.ArticulationRootAPI)
    assert not stage.GetPrimAtPath('/Door/source_frame').HasAPI(UsdPhysics.ArticulationRootAPI)
    assert snapshot == expected


@pytest.mark.parametrize('invalid', ['missing', 'body0', 'other_body1', 'disabled'])
def test_invalid_anchor_is_rejected_before_schema_changes(invalid):
    stage = Usd.Stage.CreateInMemory()
    frame, fixed = door(stage)
    if invalid == 'missing':
        stage.RemovePrim(fixed.GetPath())
    elif invalid == 'body0':
        fixed.CreateBody0Rel().SetTargets(['/AnotherBody'])
    elif invalid == 'other_body1':
        fixed.GetBody1Rel().SetTargets(['/Door/door_panel'])
    else:
        fixed.CreateJointEnabledAttr(False)
    before = stage.GetRootLayer().ExportToString()
    with pytest.raises(ValueError, match='world-to-frame'):
        configure_fixed_base(stage, '/Door')
    assert stage.GetRootLayer().ExportToString() == before


def test_runtime_selects_live_joint_root_without_mutating_cached_record(monkeypatch):
    import sys
    from gr00t.rl.manual_doors import asset, runtime
    monkeypatch.setitem(sys.modules, 'isaaclab.assets', SimpleNamespace(
        ArticulationCfg=type('Cfg', (), {'__init__': lambda self, **kw: self.__dict__.update(kw),
                                       'InitialStateCfg': lambda **kw: SimpleNamespace(**kw)})))
    monkeypatch.setitem(sys.modules, 'isaaclab.actuators', SimpleNamespace(
        ImplicitActuatorCfg=lambda **kw: SimpleNamespace(**kw)))
    record = dict(center=[1., 2., 0.], root_quat=[1., 0., 0., 0.], scene_articulation_root='source_frame')
    expected = copy.deepcopy(record)
    monkeypatch.setattr(asset, 'prepare_scene', lambda _: record)
    cfg = SimpleNamespace(scene=SimpleNamespace(env_spacing=250.))
    args = SimpleNamespace(num_envs=1, seed=0, door_motion='push')
    runtime.configure_scene(cfg, args)
    assert cfg.doorman_door_groups[0][0].articulation_root_prim_path == ARTICULATION_ROOT
    assert cfg.vlnverse_doorways[0]['scene_articulation_root'] == ARTICULATION_ROOT.lstrip('/')
    assert record == expected


@pytest.mark.parametrize('changed', [None, 'friction', 'geometry', 'anchor', 'extra_schema'])
def test_replay_allows_only_root_migration_and_keeps_source_checks(changed):
    import ast
    import re
    from pathlib import Path
    from typing import Any
    import numpy as np
    import torch
    from gr00t.rl.auto_open.io import door_asset_stage_snapshot

    stage = Usd.Stage.CreateInMemory()
    door(stage)
    snapshot = door_asset_stage_snapshot(stage, stage.GetPrimAtPath('/Door'))
    expected = copy.deepcopy(snapshot)
    configure_fixed_base(stage, '/Door')
    if changed == 'friction':
        stage.GetPrimAtPath('/Door/source_frame/hinge_joint').GetAttribute('physxJoint:jointFriction').Set(.1)
    elif changed == 'geometry':
        UsdGeom.Cube(stage.GetPrimAtPath('/Door/door_panel')).GetSizeAttr().Set(2.)
    elif changed == 'anchor':
        UsdPhysics.FixedJoint(stage.GetPrimAtPath('/Door' + ARTICULATION_ROOT)).GetLocalPos0Attr().Set(Gf.Vec3f(9.))
    elif changed == 'extra_schema':
        UsdPhysics.MassAPI.Apply(stage.GetPrimAtPath('/Door' + ARTICULATION_ROOT))

    source = Path(__file__).parents[1] / 'auto_open/replay.py'
    helpers = [node for node in ast.parse(source.read_text()).body
               if isinstance(node, ast.FunctionDef) and node.name in {
                   '_plain', '_normalize_scene_paths', '_metadata_contains',
                   '_first_scene_mismatch', '_assert_source_scene'}]
    namespace = dict(Any=Any, np=np, re=re, door_asset_stage_snapshot=door_asset_stage_snapshot,
                     _resolved_door_prim_path=lambda env, row: '/Door')
    exec(compile(ast.Module(body=helpers, type_ignores=[]), str(source), 'exec'), namespace)
    env = SimpleNamespace(sim=SimpleNamespace(stage=stage), cfg=SimpleNamespace(manual_door232=True),
                          scene=SimpleNamespace(env_origins=torch.zeros(1, 3)))
    episode = dict(provenance=dict(door_randomization={}, door_asset=snapshot,
                                  batch_scene_origin_m=[0., 0., 0.]))
    if changed is None:
        namespace['_assert_source_scene'](env, 0, episode, 0)
    else:
        with pytest.raises(RuntimeError):
            namespace['_assert_source_scene'](env, 0, episode, 0)
    assert snapshot == expected
