"""Retention requires physical isolation and a stable measured EE."""
import math
from types import SimpleNamespace

import pytest
import torch
from gr00t.rl.pick.retention import HOLD_FRAMES, loaded_contact_pairs
from gr00t.rl.tests.test_pick_tensor_fsm import batch
from gr00t.rl.pick.tensor_fsm import TensorPickFSM
from gr00t.rl.pick.controller import PickStage


def retention_task(monkeypatch, basket):
    env, controllers, state = batch(monkeypatch, count=1)
    if basket:
        for control in controllers:
            control.basket = SimpleNamespace(boxes=torch.zeros(1, 8, 3))
            control.object_support_points = torch.zeros(8, 3)
    fsm = TensorPickFSM(env, controllers)
    fsm.stage.fill_(int(PickStage.LIFT_OBJECT))
    return state, fsm


@pytest.mark.parametrize('device', ['cpu', 'cuda'])
def test_contact_points_do_not_cancel_and_zero_impulse_is_not_contact(device):
    if device == 'cuda' and not torch.cuda.is_available():
        pytest.skip('CUDA required')
    forces = torch.tensor([[2.], [-2.], [0.], [0.], [.000001]], device=device)
    counts = torch.tensor([[2, 2, 1, 0]], device=device)
    starts = torch.tensor([[0, 2, 4, 0]], device=device)
    assert loaded_contact_pairs(forces, counts, starts).tolist() == [[2, 0, 1, 0]]


@pytest.mark.parametrize('interruption', ['object_gripper_contact', 'object_support_contact'])
@pytest.mark.parametrize('basket', [False, True], ids=['external', 'basket'])
def test_any_contact_interruption_requires_a_new_full_second(monkeypatch, interruption, basket):
    state, fsm = retention_task(monkeypatch, basket)
    state['object_gripper_contact'].fill_(True)
    # Keep one jaw touching, without the bilateral 1N qualification.
    state['object_finger_forces'][0,0,0] = .01
    state['object_state'][:,2] = .02
    for _ in range(49):
        fsm.advance(state)
    assert fsm.stage.item() == int(PickStage.LIFT_OBJECT)
    state[interruption].logical_not_()
    fsm.advance(state)
    assert fsm.settled.item() == 0
    state[interruption].logical_not_()
    for _ in range(49):
        fsm.advance(state)
    assert fsm.stage.item() == int(PickStage.LIFT_OBJECT)
    fsm.advance(state)
    assert fsm.stage.item() == int(PickStage.SUCCESS)


@pytest.mark.parametrize('basket', [False, True], ids=['external', 'basket'])
@pytest.mark.parametrize('motion', ['position', 'orientation'])
def test_retention_second_starts_only_after_ee_stability(monkeypatch, basket, motion):
    state, fsm = retention_task(monkeypatch, basket)
    state['object_gripper_contact'].fill_(True)
    state['object_finger_forces'][0, 0, 0] = .01
    # Both original contact predicates hold for longer than a second, but the
    # EE is still moving. Neither translation nor rotation may earn hold time.
    for step in range(HOLD_FRAMES + 20):
        if motion == 'position':
            state['ee_pos'][:, 0] += .01
        else:
            angle = (step + 1) * .05
            state['ee_orn'][0] = torch.tensor([math.cos(angle / 2), 0, 0, math.sin(angle / 2)])
        fsm.advance(state)
        assert fsm.settled.item() == 0
        assert fsm.stage.item() == int(PickStage.LIFT_OBJECT)

    # Fill the existing stability window before the first retention tick.
    for _ in range(fsm.arm_stability.window_size - 2):
        fsm.advance(state)
        assert fsm.settled.item() == 0
    fsm.advance(state)
    assert fsm.settled.item() == 1
    for _ in range(HOLD_FRAMES - 2):
        fsm.advance(state)
    assert fsm.settled.item() == HOLD_FRAMES - 1
    assert fsm.stage.item() == int(PickStage.LIFT_OBJECT)
    fsm.advance(state)
    assert fsm.stage.item() == int(PickStage.SUCCESS)


@pytest.mark.parametrize('basket', [False, True], ids=['external', 'basket'])
def test_losing_ee_stability_requires_a_new_full_second(monkeypatch, basket):
    state, fsm = retention_task(monkeypatch, basket)
    state['object_gripper_contact'].fill_(True)
    state['object_finger_forces'][0, 0, 0] = .01
    for _ in range(fsm.arm_stability.window_size + HOLD_FRAMES - 2):
        fsm.advance(state)
    assert fsm.settled.item() == HOLD_FRAMES - 1
    state['ee_pos'][:, 0] += .02
    fsm.advance(state)
    assert fsm.settled.item() == 0
    assert fsm.stage.item() == int(PickStage.LIFT_OBJECT)
    for _ in range(fsm.arm_stability.window_size - 2):
        fsm.advance(state)
        assert fsm.settled.item() == 0
    fsm.advance(state)
    assert fsm.settled.item() == 1
    for _ in range(HOLD_FRAMES - 2):
        fsm.advance(state)
    assert fsm.stage.item() == int(PickStage.LIFT_OBJECT)
    assert fsm.settled.item() == HOLD_FRAMES - 1
    fsm.advance(state)
    assert fsm.stage.item() == int(PickStage.SUCCESS)


def test_basket_filters_only_jaws_and_original_basket_body():
    from gr00t.rl.pick.retention import support_contact_filters
    filters = support_contact_filters(None, [{'task_type': 'pick_basket'}] * 2, 'cpu')
    for row, paths in filters.items():
        assert paths == [f'/World/envs/env_{row}/Robot/link06',
                         f'/World/envs/env_{row}/Robot/gripperMover',
                         f'/World/envs/env_{row}/Robot/base_link']


def test_external_filters_resolve_original_furniture_and_exclude_other_furniture(tmp_path):
    from pxr import Usd, UsdGeom, UsdPhysics
    from gr00t.rl.pick.retention import support_contact_filters
    source = tmp_path / 'room.usda'
    room = Usd.Stage.CreateNew(str(source))
    root = UsdGeom.Xform.Define(room, '/Room').GetPrim()
    room.SetDefaultPrim(root)
    for name, x in [('table_0001', 0), ('chair_0002', 3)]:
        mesh = UsdGeom.Mesh.Define(room, '/Room/'+name+'/top')
        mesh.CreatePointsAttr([(x-1,-1,0),(x+1,-1,0),(x+1,1,0),(x-1,1,0)])
        mesh.CreateFaceVertexCountsAttr([3,3])
        mesh.CreateFaceVertexIndicesAttr([0,1,2,0,2,3])
        UsdPhysics.CollisionAPI.Apply(mesh.GetPrim())
    room.GetRootLayer().Save()
    stage = Usd.Stage.CreateInMemory()
    for row in range(2):
        UsdGeom.Xform.Define(stage, f'/World/envs/env_{row}/VlnverseScene').GetPrim().GetReferences().AddReference(str(source))
    episode = dict(scene_usd_path=str(source), geometry_cache_root=str(tmp_path/'cache'),
                   object_position=[0,0,.1], support_type='table')
    filters = support_contact_filters(stage, [episode, episode], 'cpu')
    for row, paths in filters.items():
        assert paths[2:] == [f'/World/envs/env_{row}/VlnverseScene/table_0001/top']


def test_penetration_uses_only_valid_contact_slots_even_without_impulse():
    from gr00t.rl.pick.retention import contact_pair_penetration
    depths = contact_pair_penetration(torch.tensor([[-.9], [.002], [-.012], [-.004], [-.8]]),
        torch.tensor([[2, 0], [1, 0]]), torch.tensor([[1, 0], [3, 0]]))
    torch.testing.assert_close(depths, torch.tensor([[.012, 0.], [.004, 0.]]))
