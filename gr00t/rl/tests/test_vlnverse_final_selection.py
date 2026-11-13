"""Live task selection cannot silently fall back to intermediate candidates."""
import hashlib
import json
import pytest
from gr00t.rl.vlnverse_doors import final_selection


@pytest.fixture
def final_catalog(tmp_path, monkeypatch):
    rows = [dict(id=str(i), asset_id=str(i), native_candidate_result='candidate.json',
                 initial_clearance=dict(rule=final_selection.INITIAL_CLEARANCE_RULE, geometric_verification_passed=True),
                 task_environment={'classification': 'interior'}) for i in range(1187)]
    data = dict(schema='vlnverse_doorways_v1', selection_contract='user_final_1187_v1',
                initial_clearance_rule=final_selection.INITIAL_CLEARANCE_RULE, doorways=rows)
    path = tmp_path / 'final.json'
    path.write_text(json.dumps(data))
    monkeypatch.setattr(final_selection, 'FINAL_CATALOG_PATH', path)
    monkeypatch.setattr(final_selection, 'FINAL_SELECTION_SHA256',
                        hashlib.sha256('\n'.join(sorted(r['id'] for r in rows)).encode()).hexdigest())
    return path, data


def test_live_selection_accepts_only_the_frozen_identity(final_catalog):
    path, data = final_catalog
    assert final_selection.load_final_catalog()['doorways'] == data['doorways']
    data['doorways'][0].update(id='excluded-door', asset_id='excluded-door')
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError, match='identity mismatch'):
        final_selection.load_final_catalog()


def test_alternate_live_entry_is_rejected_even_with_copied_contents(final_catalog):
    path, _ = final_catalog
    alternate = path.with_name('intermediate.json')
    alternate.write_bytes(path.read_bytes())
    with pytest.raises(ValueError, match='only the final'):
        final_selection.load_final_catalog(alternate)


def test_missing_candidate_binding_is_not_a_procedural_fallback(final_catalog):
    path, data = final_catalog
    data['doorways'][0].pop('native_candidate_result')
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError, match='identity mismatch'):
        final_selection.load_final_catalog()


@pytest.mark.parametrize('clearance', [None, {'rule': final_selection.INITIAL_CLEARANCE_RULE, 'geometric_verification_passed': False}])
def test_any_uncleared_door_prevents_live_catalog_admission(final_catalog, clearance):
    path, data = final_catalog
    if clearance is None:
        data['doorways'][0].pop('initial_clearance')
    else:
        data['doorways'][0]['initial_clearance'] = clearance
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError, match='identity mismatch'):
        final_selection.load_final_catalog()


def test_chunked_room_projection_keeps_identical_occupancy_pixels():
    import cv2
    import numpy as np
    from gr00t.rl.vlnverse_doors.catalog import CollisionGrid, clip_height
    rng = np.random.default_rng(7)
    center = rng.uniform([-1.8, -1.8, -.1], [1.8, 1.8, 1.8], (43000, 1, 3))
    triangles = center + rng.uniform(-.008, .008, (43000, 3, 3))
    grid = CollisionGrid([-2, -2], [2, 2], .005)
    expected = grid.occupied.copy()
    selected = triangles[(triangles[:, :, 2].max(1) >= .08)
                         & (triangles[:, :, 2].min(1) <= 1.60)]
    p, c = clip_height(selected, np.full(len(selected), 3), .08, True)
    p, c = clip_height(p, c, 1.60, False)
    for polygon, count in zip(grid.pixels(p[:, :, :2]), c):
        if count >= 3:
            cv2.fillConvexPoly(expected, polygon[:count], 1)
    grid.paint(triangles)
    np.testing.assert_array_equal(grid.occupied, expected)


def test_preferred_pool_default_and_explicit_door_diagnostic(final_catalog,monkeypatch):
    from gr00t.rl.vlnverse_doors.runtime import catalog_candidates
    path,data=final_catalog
    for row in data['doorways']:row['scene_id']='room'
    ids=sorted(r['asset_id'] for r in data['doorways'])[:540]
    preferred=path.with_name('preferred.json')
    payload=dict(doors=[{'asset_id':i} for i in ids],formal_roster_sha256=final_selection.FINAL_SELECTION_SHA256)
    preferred.write_text(json.dumps(payload))
    monkeypatch.setattr(final_selection,'PREFERRED_APPROACH_PATH',preferred)
    monkeypatch.setattr(final_selection,'PREFERRED_APPROACH_SHA256',hashlib.sha256('\n'.join(ids).encode()).hexdigest())
    for motion in ('push','pull'):
        assert {r['asset_id'] for r in catalog_candidates(data,motion)}==set(ids)
        outside=next(r for r in data['doorways'] if r['asset_id'] not in ids)
        assert catalog_candidates(data,motion,doorway_id=outside['id'])==[outside]
    payload['doors'][0]['asset_id']='not-in-formal-bank';preferred.write_text(json.dumps(payload))
    with pytest.raises(ValueError,match='identity mismatch'):
        catalog_candidates(data,'push')
