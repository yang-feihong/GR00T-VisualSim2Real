"""Shared arm paint must preserve physical properties and replay fidelity."""
from types import SimpleNamespace
from pathlib import Path
import copy
import numpy as np
import pytest
from gr00t.rl.robot_control.appearance import ARM_BODIES, apply_arm_appearance, prepare_arm_appearance, sample_arm_appearance
from gr00t.rl.auto_open.robot_appearance import configure_door_arm_appearances
from gr00t.rl.robot_control.basket_appearance import prepare_appearance, apply_appearance


def test_independent_seed_streams_and_original_branch():
    np.random.seed(35)
    state = np.random.get_state()
    original_arm, original_basket = [], []
    for seed in range(1000):
        a = sample_arm_appearance(seed)
        e = {'seed': seed}
        prepare_appearance(e)
        assert a == sample_arm_appearance(seed)
        original_arm.append(a['original'])
        original_basket.append(e['basket_appearance']['original'])
        assert sample_arm_appearance(seed, False)['original']
    assert all(np.array_equal(a, b) for a, b in zip(state, np.random.get_state()))
    assert 140 < sum(original_arm) < 260
    assert 140 < sum(original_basket) < 260
    assert abs(np.corrcoef(original_arm, original_basket)[0, 1]) < .1


def test_replay_preserves_recorded_and_legacy():
    episode = {'seed': 10}
    prepare_arm_appearance(episode)
    saved = copy.deepcopy(episode)
    prepare_arm_appearance(episode, enabled=False, replay=True)
    assert episode == saved
    legacy = {'seed': 10}
    prepare_arm_appearance(legacy, replay=True)
    assert 'arm_appearance' not in legacy
    args = SimpleNamespace(arm_color_randomization='off')
    configure_door_arm_appearances(args, [10, 20], [episode['arm_appearance'], None])
    assert args.arm_appearances == {10: episode['arm_appearance']}
    configure_door_arm_appearances(args, [10])
    assert args.arm_appearances[10]['original']


def test_door_basket_appearance_sampling_and_replay(monkeypatch):
    from gr00t.rl.auto_open.robot_appearance import apply_door_arm_appearances
    args = SimpleNamespace(arm_color_randomization='off', basket_appearance_randomization='on',
                           collection_camera_mode='dual')
    configure_door_arm_appearances(args, [10, 20])
    saved = copy.deepcopy(args.basket_appearances)
    for seed in (10, 20):
        episode = {'seed': seed}
        prepare_appearance(episode)
        assert saved[seed] == episode['basket_appearance']
    calls = []
    monkeypatch.setattr('gr00t.rl.robot_control.basket_appearance.apply_appearance',
                        lambda stage, root, descriptor: calls.append((root, descriptor)))
    runner = SimpleNamespace(env=SimpleNamespace(sim=SimpleNamespace(stage=None)))
    apply_door_arm_appearances(args, runner, [10, 20])
    assert calls == [(f'/World/envs/env_{row}/Robot', saved[seed])
                     for row, seed in enumerate((10, 20))]
    args.basket_appearance_randomization = 'off'
    configure_door_arm_appearances(args, [10, 20], [None, None], [saved[10], None])
    assert args.basket_appearances == {10: saved[10]}
    configure_door_arm_appearances(args, [10], [None])
    assert args.basket_appearances == {}
    configure_door_arm_appearances(args, [10])
    assert args.basket_appearances[10]['original']


def test_actual_robot_arm_meshes_including_gripper_and_original(tmp_path):
    pytest.importorskip('pxr')
    from pxr import Usd, UsdGeom, UsdShade
    asset = Path(__file__).resolve().parents[1] / 'data/robots/b2z1_lab30/b2z1.usd'
    stage = Usd.Stage.Open(str(asset))
    stage.SetEditTarget(stage.GetSessionLayer())
    original_layer = stage.GetSessionLayer().ExportToString()
    apply_arm_appearance(stage, '/b2_description', sample_arm_appearance(10, False))
    assert stage.GetSessionLayer().ExportToString() == original_layer
    basket_original = next({'seed': seed} for seed in range(1000)
                           if _basket_original(seed))
    prepare_appearance(basket_original)
    apply_appearance(stage, '/b2_description', basket_original['basket_appearance'], tmp_path)
    assert stage.GetSessionLayer().ExportToString() == original_layer
    attrs = {str(a.GetPath()): str(a.Get()) for p in Usd.PrimRange.Stage(stage, Usd.TraverseInstanceProxies()) for a in p.GetAttributes()}
    relationships = {str(r.GetPath()): list(r.GetTargets()) for p in stage.Traverse() for r in p.GetRelationships()}
    apply_arm_appearance(stage, '/b2_description', sample_arm_appearance(10))
    meshes = []
    for name in ARM_BODIES:
        visual = stage.GetPrimAtPath(f'/b2_description/{name}/visuals')
        if not visual:
            continue
        for prim in Usd.PrimRange(visual, Usd.TraverseInstanceProxies()):
            if prim.IsA(UsdGeom.Mesh):
                material, _ = UsdShade.MaterialBindingAPI(prim).ComputeBoundMaterial()
                assert str(material.GetPath()) == '/b2_description/ArmAppearance/Paint'
                meshes.append(str(prim.GetPath()))
    assert any('GripperStator' in m for m in meshes)
    assert any('GripperMover' in m for m in meshes)
    assert len(meshes) >= 9
    for path, value in attrs.items():
        assert str(stage.GetAttributeAtPath(path).Get()) == value
    for path, targets in relationships.items():
        assert stage.GetRelationshipAtPath(path).GetTargets() == targets


def _basket_original(seed):
    episode = {'seed': seed}
    prepare_appearance(episode)
    return episode['basket_appearance']['original']


def test_inherited_clone_keeps_original_when_source_is_repainted():
    pytest.importorskip('pxr')
    from pxr import Usd, UsdGeom, UsdShade
    from gr00t.rl.robot_control.appearance import isolate_arm_material_bindings
    asset = Path(__file__).resolve().parents[1] / 'data/robots/b2z1_lab30/b2z1.usd'
    stage = Usd.Stage.CreateInMemory()
    first = '/World/envs/env_0/Robot'
    second = '/World/envs/env_1/Robot'
    UsdGeom.Xform.Define(stage, first).GetPrim().GetReferences().AddReference(str(asset))
    UsdGeom.Xform.Define(stage, second).GetPrim().GetInherits().AddInherit(first)
    mesh = second + '/gripperMover/visuals/z1_GripperMover/Scene/mesh'
    original, _ = UsdShade.MaterialBindingAPI(stage.GetPrimAtPath(mesh)).ComputeBoundMaterial()
    originalpath = str(original.GetPath())
    isolate_arm_material_bindings(stage, [first, second])
    apply_arm_appearance(stage, first, sample_arm_appearance(10))
    actual, _ = UsdShade.MaterialBindingAPI(stage.GetPrimAtPath(mesh)).ComputeBoundMaterial()
    assert str(actual.GetPath()) == originalpath
