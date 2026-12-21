"""Pull-only filtering and room overlays must preserve source scenes."""
import hashlib
import json

import numpy as np
import pytest

from gr00t.rl.vlnverse_doors import pull_sampling, runtime, room_geometry
from gr00t.rl.vlnverse_doors.exclusions import EXCLUDED_DOORS


@pytest.fixture
def policy(tmp_path, monkeypatch):
    payload = json.loads(pull_sampling.POLICY_PATH.read_text())
    path = tmp_path / 'policy.json'
    path.write_text(json.dumps(payload))
    monkeypatch.setattr(pull_sampling, 'POLICY_PATH', path)
    pull_sampling.door_sampling_policy.cache_clear()
    yield path, payload
    pull_sampling.door_sampling_policy.cache_clear()


def test_direction_pools_are_exact_and_catalog_is_not_mutated(policy):
    _, payload = policy
    ids = sorted(set(payload['motions']['push']) | set(payload['motions']['pull'])) + ['blocked_wall']
    rows = [dict(id=k, asset_id=k, scene_id='room', source_prim='/Root/Door',
                 task_environment=dict(classification='interior')) for k in ids]
    data = dict(selection_contract='user_final_1187_v1', doorways=rows)
    before = json.dumps(data)
    for motion, count in [('push', 560), ('pull', 474)]:
        selected = runtime.catalog_candidates(data, motion)
        assert len(selected) == count
        assert {r['asset_id'] for r in selected} == set(payload['motions'][motion]) - set(EXCLUDED_DOORS)
        assert runtime.catalog_candidates(data, motion, doorway_id='blocked_wall') == []
        for record in selected:
            paths = payload['motions'][motion][record['asset_id']]
            assert record['runtime_removed_prims'] == paths
            assert runtime.scene_door_exclusions(record) == ('/Root/Door', *paths)
            assert runtime.catalog_candidates(data, motion, doorway_id=record['id']) == [record]
    assert json.dumps(data) == before


def test_policy_never_allows_wall_or_partial_mesh_removal(policy):
    path, payload = policy
    asset = next(iter(payload['motions']['pull']))
    for invalid in ('/Root/Meshes/wall/wall_0', '/Root/Meshes/room/cabinet_0/Meshes',
                    '/Root/Meshes/room/../cabinet_0', '/Root/Meshes/room/door_0001',
                    '/Root/Meshes/room/floor_0000'):
        payload['motions']['pull'][asset] = [invalid]
        path.write_text(json.dumps(payload))
        pull_sampling.door_sampling_policy.cache_clear()
        with pytest.raises(ValueError, match='Invalid furniture'):
            pull_sampling.door_sampling_policy('pull')


def test_policy_rejects_different_roster_even_with_the_same_count(policy):
    path, payload = policy
    pool = payload['motions']['push']
    pool['unapproved_door'] = pool.pop(next(iter(pool)))
    path.write_text(json.dumps(payload))
    with pytest.raises(ValueError, match='identity mismatch'):
        pull_sampling.door_sampling_policy('push')


def test_runtime_grid_removes_only_episode_objects_and_never_writes_assets(tmp_path, monkeypatch):
    from pxr import Usd, UsdGeom, UsdPhysics
    from gr00t.rl.scene.collision_grid import CollisionGrid
    # A closed source mesh, matching real room collision mesh semantics.
    source = tmp_path / 'room.usda'
    stage = Usd.Stage.CreateNew(str(source))
    stage.SetDefaultPrim(UsdGeom.Xform.Define(stage, '/Root').GetPrim())
    points = np.array([[x,y,z] for x in (-.2,.2) for y in (-.2,.2) for z in (.1,.9)])
    triangles = [[0,1,3],[0,3,2],[4,6,7],[4,7,5],[0,4,5],[0,5,1],
                 [2,3,7],[2,7,6],[0,2,6],[0,6,4],[1,5,7],[1,7,3]]
    for name, offset in [('cabinet_0', 0.), ('cabinet_1', 1.)]:
        mesh = UsdGeom.Mesh.Define(stage, '/Root/Meshes/room/' + name + '/mesh')
        mesh.CreatePointsAttr((points + [offset,0,0]).tolist())
        mesh.CreateFaceVertexCountsAttr([3]*12)
        mesh.CreateFaceVertexIndicesAttr(np.array(triangles).ravel().tolist())
        UsdPhysics.CollisionAPI.Apply(mesh.GetPrim())
    UsdGeom.Xform.Define(stage, '/Root/Door')
    stage.GetRootLayer().Save()
    grid_path = tmp_path / 'grid.npz'
    grid = CollisionGrid([-2,-2], [2,2], .02)
    grid.occupied.fill(1)
    grid.save(grid_path)
    before = {p: hashlib.sha256(p.read_bytes()).hexdigest() for p in (source,grid_path)}
    record = dict(source_usd=str(source), source_prim='/Root/Door', center=[0,0,0],
                  collision_grid=str(grid_path), runtime_removed_prims=['/Root/Meshes/room/cabinet_0'])
    overlay = room_geometry.load_room_grid(record)
    def occupied_at(x):
        col,row = overlay.pixels([[x,0]])[0]
        if not (0 <= row < overlay.occupied.shape[0] and 0 <= col < overlay.occupied.shape[1]):
            return 0
        return overlay.occupied[row,col]
    assert occupied_at(0.) == 0
    assert occupied_at(1.) == 1
    assert room_geometry.load_room_grid(record) is overlay
    assert all(hashlib.sha256(p.read_bytes()).hexdigest() == digest for p,digest in before.items())
    reloaded = Usd.Stage.Open(str(source))
    assert reloaded.GetPrimAtPath('/Root/Meshes/room/cabinet_0').IsActive()


def test_runtime_cleanup_expands_contents_recursively_and_preserves_replay(tmp_path):
    from pxr import Usd, UsdGeom, UsdPhysics
    from gr00t.rl.vlnverse_doors.furniture_contents import expand_furniture_removals
    source = tmp_path / 'contents.usda'
    stage = Usd.Stage.CreateNew(str(source))
    stage.SetDefaultPrim(UsdGeom.Xform.Define(stage, '/Root').GetPrim())
    faces = [[0,1,3],[0,3,2],[4,6,7],[4,7,5],[0,4,5],[0,5,1],
             [2,3,7],[2,7,6],[0,2,6],[0,6,4],[1,5,7],[1,7,3]]
    def box(name, low, high, collision=True):
        mesh = UsdGeom.Mesh.Define(stage, '/Root/Meshes/room/' + name + '/mesh')
        mesh.CreatePointsAttr([[x,y,z] for x in (low[0],high[0])
                              for y in (low[1],high[1]) for z in (low[2],high[2])])
        mesh.CreateFaceVertexCountsAttr([3]*12)
        mesh.CreateFaceVertexIndicesAttr(np.array(faces).ravel().tolist())
        if collision:
            UsdPhysics.CollisionAPI.Apply(mesh.GetPrim())
    box('cabinet_0', [-1,-1,0], [1,1,1])
    box('vase_0', [-.2,-.2,1], [.2,.2,1.3])
    box('flower_0', [-.1,-.1,1.3], [.1,.1,1.5], collision=False)
    box('cabinet_1', [2,-1,0], [3,1,1])
    box('vase_1', [2.3,-.2,1], [2.6,.2,1.3])
    box('ceiling_0', [-.5,-.5,1], [.5,.5,1.1])
    box('wall_0', [-.05,-.05,1], [.05,.05,2])
    # Near in XY but not resting on either shelf or contents.
    box('ornament_0', [.5,.5,1.2], [.6,.6,1.3])
    stage.GetRootLayer().Save()
    digest = hashlib.sha256(source.read_bytes()).hexdigest()
    grid = tmp_path / 'grid.npz'
    grid.write_bytes(b'existing-cache')
    record = dict(id='contents', source_usd=str(source), native_candidate_result='unused.json',
                  collision_grid=str(grid), runtime_removed_prims=['/Root/Meshes/room/cabinet_0'])
    historical = json.loads(json.dumps(record))
    runtime.resolve_records([record])
    expected = ['/Root/Meshes/room/' + x for x in ['cabinet_0','flower_0','vase_0']]
    assert record['runtime_removed_prims'] == expected
    assert set(runtime.scene_door_exclusions(dict(record, source_prim='/Root/Door'))) == set(expected + ['/Root/Door'])
    assert expand_furniture_removals(source, expected) == tuple(expected)
    runtime.resolve_records([historical], expand_furniture_contents=False)
    assert historical['runtime_removed_prims'] == ['/Root/Meshes/room/cabinet_0']
    assert hashlib.sha256(source.read_bytes()).hexdigest() == digest
    assert all(stage.GetPrimAtPath(p).IsActive() for p in expected)
