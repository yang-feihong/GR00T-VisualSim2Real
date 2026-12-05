"""Object gate boundaries, immutable reference evidence and reusable protocol checks."""
import csv
import json
from pathlib import Path
import numpy as np
import pytest
from gr00t.rl.pick.object_admission import BASELINE_ROOT, benchmark_registry, result_eligible, target_admission
from gr00t.rl.pick.object_benchmark.protocol import frames_for_seconds, select_pose_indices


def result(success=55, attempts=64, poses=4):
    return dict(measurement_complete=True, selected_pose_count=poses,
                planned_trials=poses*16, completed_trials=poses*16,
                comfortable_attempts=attempts, complete_successes=success,
                native_size_m=[.03,.04,.1])


def test_exact_closed_85_percent_and_complete_grid_required():
    assert result_eligible(result(17,20))
    assert not result_eligible(result(16,20))
    assert result_eligible(result(48,48,3))  # Benchmark grid count is not a physical class count.
    assert not result_eligible(result(0,0))
    assert not result_eligible({**result(), 'completed_trials':63})
    assert not result_eligible({**result(), 'measurement_complete':False})
    assert not result_eligible(result(65,64))


def test_missing_assets_dimensions_and_no_turkey_name_exception(monkeypatch):
    from gr00t.rl.pick.settled_poses import catalog
    monkeypatch.setattr(catalog,"reviewed_entry",lambda name:{"classes":[{}]*4,"source_fingerprint":None,"catalog_id":"fixture"})
    name='lightwheel_TurkeySlice004'
    registry={name:result()}
    assert target_admission({'name':name},registry=registry)['eligible']
    assert not target_admission({'name':name,'size_m':[.01,.090001,.1]},registry=registry)['eligible']
    assert not target_admission({'name':'new','size_m':[.03,.04,.05]},registry={})['eligible']


def test_every_published_baseline_has_verifiable_counts():
    registry=benchmark_registry()
    originals=json.loads((BASELINE_ROOT/"pose_samples_20261109.json").read_text())["assets"]
    assert set(originals) | {"lightwheel_TurkeySlice004"} <= set(registry)
    for name,r in registry.items():
        with (BASELINE_ROOT/r['reference_cases']).open() as stream:
            rows=[row for row in csv.DictReader(stream) if row['asset']==name]
        assert len(rows)==r['completed_trials']
        valid=[row for row in rows if row['comfortable_capture_setup']=='True']
        assert len(valid)==r['comfortable_attempts']
        assert sum(row['physical_endpoint_verified']=='True' for row in valid)==r['complete_successes']
    turkey=registry['lightwheel_TurkeySlice004']
    assert (turkey['selected_pose_count'],turkey['complete_successes'],turkey['comfortable_attempts'])==(3,0,48)


def test_orientation_algorithm_and_timing_match_reference():
    data=BASELINE_ROOT.parents[4]/'datasets/pick/analysis/pick147_controlled_20261109/natural_pose_census.json'
    if not data.exists():
        pytest.skip('Full ignored physical-study catalog is not installed')
    for row in json.loads(data.read_text()):
        assert select_pose_indices(row['rotations'],row['probabilities'])==row['systematic_representative_indices']
    assert frames_for_seconds(2,.02-1e-12)==100
    assert frames_for_seconds(2,.01)==200
    with pytest.raises(ValueError):frames_for_seconds(2,0)


def test_changed_native_geometry_invalidates_reference(tmp_path,monkeypatch):
    from gr00t.rl.pick.object_benchmark.protocol import source_fingerprint
    for filename in ['object.usda','collision_support.npy','collision_faces.npy']:
        (tmp_path/filename).write_bytes(b'original')
    asset={'name':'fixture','size_m':[.03,.04,.1],'mass_kg':.1,'usd_path':str(tmp_path/'object.usda')}
    measured={**result(),'source_fingerprint':source_fingerprint(asset)}
    from gr00t.rl.pick.settled_poses import catalog
    monkeypatch.setattr(catalog,'reviewed_entry',lambda name:{'classes':[{}]*4,'source_fingerprint':measured['source_fingerprint'],'catalog_id':'fixture'})
    assert target_admission(asset,registry={'fixture':measured})['eligible']
    (tmp_path/'collision_support.npy').write_bytes(b'changed geometry')
    assert target_admission(asset,registry={'fixture':measured})['reason']=='native_source_changed_requires_benchmark'
