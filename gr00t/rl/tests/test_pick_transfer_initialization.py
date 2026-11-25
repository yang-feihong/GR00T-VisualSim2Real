"""Imported transfers use the external-target spawn predicates and relocate payloads."""
from copy import deepcopy
from types import SimpleNamespace
import json
import math

import pytest
import torch

from gr00t.rl.pick import randomization as random
from gr00t.rl.pick import transfer_preparation as transfer
from gr00t.rl.pick.prepare import NoValidInitialScene
from gr00t.rl.pick.task_config import BACK_PRESET, MIDDLE_PRESET
from gr00t.rl.robot_control.planning_geometry import _quat_rotate


@pytest.fixture
def room(monkeypatch):
    class Occupancy:
        def free(self, points, **kwargs):
            return torch.ones(points.shape[:-1], dtype=torch.bool)
        contains = free
    geometry = SimpleNamespace(device='cpu', visible=lambda start, end: torch.ones(start.shape[:-1], dtype=torch.bool))
    record = SimpleNamespace(scene_id='room', usd_path='room.usd')
    monkeypatch.setattr(random, '_proposal_inputs', lambda *a: (Occupancy(), None))
    def rays(geo, start, end):
        point = start.clone(); point[..., 2] = 0
        normal = torch.zeros_like(point); normal[..., 2] = 1
        return point, normal, torch.zeros(point.shape[:-1])
    monkeypatch.setattr(random, 'support_rays', rays)
    monkeypatch.setattr('gr00t.rl.simulator.isaacsim.vlnverse_scene.discover_vlnverse_scenes', lambda *a: [record])
    monkeypatch.setattr('gr00t.rl.scene.occupancy.prepare_scene_occupancies', lambda rows: [None for row in rows])
    calls = []
    class Spawn:
        def __init__(self, geometry, seeds, config):
            pass
        def filter_candidates(self, rows, assets, *, include_target=True):
            calls.append(include_target)
            assert not include_target
            for row in rows:
                row['checks']['spawn_whole_robot_clear'] = torch.ones_like(row['checks']['valid'])
    monkeypatch.setattr('gr00t.rl.pick.spawn_collision.SpawnCollision', Spawn)
    return geometry, record, SimpleNamespace(get=lambda *a: geometry), calls


def episode(seed=3009999):
    return dict(seed=seed, scene_id='room', scene_usd_path='room.usd',
                pick_operation='pick_place', task_type='pick_basket', asset={'size_m': [.05]*3},
                base_xy=[5., 5.], base_yaw=math.pi, station_xy=[5., 5.], station_yaw=math.pi,
                initial_arm_joints=list(BACK_PRESET), arm_preset=list(BACK_PRESET), arm_joint_noise_rad=.05,
                object_position=[4.9, 5., .7], object_yaw=math.pi, support_z=.65,
                basket_local_position=[.1, 0., .15], basket_local_yaw=0., support_z_local=.1,
                external_support=dict(object_position=[0., 0., .5], support_z=0., support_type='floor'),
                distractors=[dict(object_position=[5., 4.8, .7], object_yaw=math.pi+.3, support_z=.65,
                                 basket_local_position=[0., .2, .15], basket_local_yaw=.3, support_z_local=.1)])


def test_fixed_target_and_external_sampler_share_start_predicates(room):
    geo, record, _, _ = room
    config = random.PickRandomizationConfig(candidates=64)
    target = dict(object_position=[0., 0., .5], support_z=0.)
    rows = random.sample_fixed_approach_batch(record, geo, [3009999], [target], config)
    row = rows[0]
    distances = row['base_xy'].norm(dim=-1)
    assert bool(((distances >= 1.5) & (distances <= 3.2)).all())
    heading = torch.atan2(-row['base_xy'][:, 1], -row['base_xy'][:, 0])
    error = heading-row['base_yaw']
    error = torch.atan2(error.sin(), error.cos())
    assert error.abs().max() <= math.radians(18)+1e-6
    assert row['checks']['valid'].any()
    # The same geometric predicates reject occluded targets in either caller.
    geo.visible = lambda start, end: torch.zeros(start.shape[:-1], dtype=torch.bool)
    assert not random.sample_fixed_approach_batch(record, geo, [3009999], [target], config)[0]['checks']['valid'].any()


def test_reinitialization_preserves_target_and_basket_local_layout(room):
    geo, _, cache, calls = room
    original = episode(); snapshot = deepcopy(original)
    actual = transfer.reinitialize_basket_transfer_batch([original], '.', cache)[original['seed']]
    assert original == snapshot
    assert actual['external_support'] == original['external_support']
    assert actual['base_xy'] != original['base_xy']
    assert actual['arm_preset'] == list(MIDDLE_PRESET)
    assert actual['arm_joint_noise_rad'] == .25
    expected = random.initial_arm_joints([original['seed']], 'cpu', random.PickRandomizationConfig())[0]
    torch.testing.assert_close(torch.tensor(actual['initial_arm_joints']), expected, atol=0, rtol=0)
    assert calls == [False]
    yaw = torch.tensor(actual['base_yaw'])
    inverse = torch.stack(((yaw/2).cos(), yaw*0, yaw*0, -(yaw/2).sin()))[None]
    root = torch.tensor([*actual['base_xy'], .55])
    for item in [actual, *actual['distractors']]:
        local = _quat_rotate(inverse, (torch.tensor(item['object_position'])-root)[None])[0]
        torch.testing.assert_close(local, torch.tensor(item['basket_local_position']), atol=1e-6, rtol=0)
        assert item['object_yaw'] == item['basket_local_yaw']+actual['base_yaw']
        assert item['support_z'] == .55+item['support_z_local']
    # No candidate is accepted when the fixed destination is occluded.
    geo.visible = lambda start, end: torch.zeros(start.shape[:-1], dtype=torch.bool)
    rejected = transfer.reinitialize_basket_transfer_batch([original], '.', cache)[original['seed']]
    assert isinstance(rejected, NoValidInitialScene)


@pytest.mark.parametrize('operation,replay', [('pick_place', False), ('pick_place', True), ('pick_only', False)])
@pytest.mark.parametrize('pose_seed', [None, 4009999])
def test_manifest_import_applies_shared_start_and_preserves_replays(tmp_path, monkeypatch, room, operation, replay, pose_seed):
    from gr00t.rl.pick import prepare_batch
    _, _, cache, calls = room
    monkeypatch.setattr(prepare_batch, 'PreparationSceneCache', lambda: cache)
    original = episode(); original['pick_operation'] = operation
    if pose_seed is not None:
        original['randomization_attempt_seed'] = pose_seed
    source = tmp_path/'source.json'; source.write_text(json.dumps(original))
    manifest = tmp_path/'manifest.json'; manifest.write_text(json.dumps({str(original['seed']): str(source)}))
    output = tmp_path/'prepared.json'
    argv = ['prepare_batch', '--seeds', str(original['seed']), '--task', 'basket', '--operation', operation,
            '--output', str(output), '--episodes-manifest', str(manifest), '--arm-color', 'off', '--basket-appearance', 'off']
    if replay:
        argv.append('--replay')
    monkeypatch.setattr('sys.argv', argv)
    prepare_batch.main()
    actual = json.loads(output.read_text())[0]['episode']
    if operation == 'pick_place' and not replay:
        assert calls == [False]
        assert actual['base_xy'] != original['base_xy']
        assert actual['external_support'] == original['external_support']
        assert actual['arm_preset'] == list(MIDDLE_PRESET)
        expected = random.initial_arm_joints([pose_seed or original['seed']], 'cpu', random.PickRandomizationConfig())[0].tolist()
        assert actual['initial_arm_joints'] == expected
    else:
        assert not calls
        for key, value in original.items():
            assert actual[key] == value
    assert json.loads(source.read_text()) == original
    assert json.loads((tmp_path/f"seed_{original['seed']}/scene.json").read_text()) == actual
