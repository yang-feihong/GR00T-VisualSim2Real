"""Retention is sustained physical isolation from the original support."""
import pytest
import torch
from gr00t.rl.pick.retention import loaded_contact_pairs
from gr00t.rl.tests.test_pick_tensor_fsm import batch
from gr00t.rl.pick.tensor_fsm import TensorPickFSM
from gr00t.rl.pick.controller import PickStage


@pytest.mark.parametrize('device', ['cpu', 'cuda'])
def test_contact_points_do_not_cancel_and_zero_impulse_is_not_contact(device):
    if device == 'cuda' and not torch.cuda.is_available():
        pytest.skip('CUDA required')
    forces = torch.tensor([[2.], [-2.], [0.], [0.], [.000001]], device=device)
    counts = torch.tensor([[2, 2, 1, 0]], device=device)
    starts = torch.tensor([[0, 2, 4, 0]], device=device)
    assert loaded_contact_pairs(forces, counts, starts).tolist() == [[2, 0, 1, 0]]


@pytest.mark.parametrize('interruption', ['object_gripper_contact', 'object_support_contact'])
def test_any_contact_interruption_requires_a_new_full_second(monkeypatch, interruption):
    env, controllers, state = batch(monkeypatch, count=1)
    fsm = TensorPickFSM(env, controllers)
    fsm.stage.fill_(int(PickStage.LIFT_OBJECT))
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
