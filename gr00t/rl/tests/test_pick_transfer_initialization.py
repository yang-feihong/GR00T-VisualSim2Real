"""Imported transfers use the external-target spawn predicates and relocate payloads."""
from copy import deepcopy
from types import SimpleNamespace
import json
import math

import pytest
import torch
import numpy as np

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
        def segment_clear(self, start, end):
            return self.free(start)
    geometry = SimpleNamespace(device='cpu', visible=lambda start, end: torch.ones(start.shape[:-1], dtype=torch.bool))
    record = SimpleNamespace(scene_id='room', usd_path='room.usd')
    monkeypatch.setattr(random, '_proposal_inputs', lambda *a: (Occupancy(), None))
    from gr00t.rl.pick import room_spawn_sampling as room_spawn
    sampler = room_spawn.RoomSpawnSampler([torch.tensor([[-1.5, 0.], [-2., 0.], [-3., 0.]])], torch.tensor([0]))
    monkeypatch.setattr(room_spawn, 'room_spawn_sampler', lambda *a: sampler)
    from gr00t.rl.pick.semantic_sampling import SemanticRegionCatalog
    catalog = SemanticRegionCatalog(dict(shape=[3,3], x0=-.1, y0=-.1, step_m=.1),
        [dict(id='floor',relation='beside_wall_floor',room_id='room',anchor_id='wall')],
        [np.array([4])],np.zeros((3,3)),'cpu')
    monkeypatch.setattr(random, 'scene_semantic_catalog', lambda *a: catalog)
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
    target = dict(object_position=[0., 0., .5], support_z=0.,
                  support_semantic={'region_id': 'floor', 'room_id': 'room'})
    rows = random.sample_fixed_approach_batch(record, geo, [3009999], [target], config)
    row = rows[0]
    distances = row['base_xy'].norm(dim=-1)
    assert bool(((distances >= 1.0) & (distances <= 3.2)).all())
    heading = torch.atan2(-row['base_xy'][:, 1], -row['base_xy'][:, 0])
    error = heading-row['base_yaw']
    error = torch.atan2(error.sin(), error.cos())
    assert error.abs().max() <= math.radians(18)+1e-6
    assert row['checks']['valid'].any()
    # The same geometric predicates reject occluded targets in either caller.
    geo.visible = lambda start, end: torch.zeros(start.shape[:-1], dtype=torch.bool)
    assert not random.sample_fixed_approach_batch(record, geo, [3009999], [target], config)[0]['checks']['valid'].any()


def test_fixed_target_retry_rejects_a_removed_position_in_an_existing_region(room):
    geo, record, _, _ = room
    config = random.PickRandomizationConfig(candidates=32)
    target = dict(object_position=[.2,0.,.5], support_z=0.,
        support_semantic={'region_id':'floor','room_id':'room'})
    row = random.sample_fixed_approach_batch(record,geo,[3009999],[target],config)[0]
    assert not row['checks']['semantic_region_membership'].any()
    assert not row['checks']['valid'].any()


@pytest.mark.parametrize('task', ['basket', 'external'])
@pytest.mark.parametrize('replay,bound', [(False, False), (False, True), (True, False)])
def test_complete_manifest_requires_own_target_binding_and_replay_is_exact(tmp_path, monkeypatch, task, replay, bound):
    from gr00t.rl.pick import prepare_batch
    from gr00t.rl.pick.transfer_inputs import support_binding
    original = episode(7)
    original['task_type'] = 'pick_'+task
    if bound:
        original['external_support']['input_binding'] = support_binding(original)
    source = tmp_path/'source.json'; source.write_text(json.dumps(original))
    manifest = tmp_path/'manifest.json'; manifest.write_text(json.dumps({'7':str(source)}))
    output = tmp_path/'prepared.json'
    def forbidden(*args, **kwargs):
        raise AssertionError('Explicit complete inputs must not borrow or regenerate another episode')
    monkeypatch.setattr(transfer, 'prepare_transfer_batch', forbidden)
    monkeypatch.setattr(prepare_batch, 'PreparationSceneCache', lambda: None)
    argv=['prepare_batch','--seeds','7','--task',task,'--operation','pick_place',
          '--output',str(output),'--episodes-manifest',str(manifest),
          '--arm-color','off','--basket-appearance','off']
    if replay:argv.append('--replay')
    monkeypatch.setattr('sys.argv',argv)
    prepare_batch.main()
    actual=json.loads(output.read_text())[0]
    if replay:
        assert actual['episode']==original
    elif bound:
        for key,value in original.items():assert actual['episode'][key]==value
    else:
        assert actual['rejection']['reason']=='unbound_transfer_input'
    assert json.loads(source.read_text())==original


def test_pick_only_flag_cannot_bypass_an_imported_transfer_check(tmp_path, monkeypatch):
    from gr00t.rl.pick import prepare_batch
    source=tmp_path/'source.json';source.write_text(json.dumps(episode(7)))
    manifest=tmp_path/'manifest.json';manifest.write_text(json.dumps({'7':str(source)}))
    output=tmp_path/'prepared.json'
    monkeypatch.setattr(prepare_batch,'PreparationSceneCache',lambda:None)
    monkeypatch.setattr('sys.argv',['prepare_batch','--seeds','7','--task','basket',
        '--operation','pick_only','--episodes-manifest',str(manifest),'--output',str(output)])
    prepare_batch.main()
    actual=json.loads(output.read_text())[0]
    assert actual['rejection']['reason']=='complete_transfer_input_operation_mismatch'
