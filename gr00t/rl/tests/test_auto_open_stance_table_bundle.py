"""Publication integrity and reproducible population accounting for stance priors."""
import json
from pathlib import Path
import numpy as np
import pytest
from zipfile import ZipFile
from gr00t.rl.auto_open.stance_table.validation import validate_bundle
from gr00t.rl.auto_open.stance_table.result_storage import load_result, read_result
from gr00t.rl.auto_open.stance_table.input_storage import read_input

HERE=Path(__file__).resolve().parents[1]/'auto_open'


def test_bundle_integrity_and_embedded_build_provenance():
    manifest=validate_bundle()
    with np.load(HERE/'stance_distribution.npz') as data:
        assert json.loads(str(data['provenance']))['fingerprint']==manifest['fingerprint']
        assert data['population'].tolist()==[25,25]
        assert data['rates'].shape==(9,2,14,16,11)
        assert np.isfinite(data['rates']).all()
        np.testing.assert_array_equal(data['rates'],data['passed']/25)


def test_all_published_counts_reconstruct_from_individual_doors():
    cases=json.loads(read_input('cases.json'))
    with np.load(HERE/'stance_distribution.npz') as table:
        count=np.zeros_like(table['passed'])
        seen=set()
        for ci,case in enumerate(cases):
            key=(case['asset_id'],case['motion'])
            assert key not in seen;seen.add(key)
            mode=table['motions'].tolist().index(case['motion'])
            for hi in range(9):
                with load_result(f'case_{ci:02d}_h{hi:02d}.npz') as shard:
                    assert int(shard['case'])==ci
                    assert float(shard['height'])==table['heights'][hi]
                    count[hi,mode]+=shard['planning_ok'].reshape(14,16,11)
        np.testing.assert_array_equal(count,table['passed'])


def test_corrupted_table_is_rejected(tmp_path):
    table=tmp_path/'stance_distribution.npz'
    table.write_bytes(b'corrupt')
    table.with_suffix('.manifest.json').write_bytes((HERE/'stance_distribution.manifest.json').read_bytes())
    with pytest.raises(RuntimeError,match='integrity check failed'):
        validate_bundle(table)


def test_source_changes_do_not_invalidate_or_rewrite_published_table(tmp_path):
    table=tmp_path/'stance_distribution.npz'
    table.write_bytes((HERE/'stance_distribution.npz').read_bytes())
    manifest=json.loads((HERE/'stance_distribution.manifest.json').read_text())
    manifest['hashes']['gr00t/rl/auto_open/lifecycle.py']='0'*64
    table.with_suffix('.manifest.json').write_text(json.dumps(manifest))
    original_table = table.read_bytes()
    original_manifest = table.with_suffix('.manifest.json').read_bytes()
    assert validate_bundle(table) == manifest
    assert table.read_bytes() == original_table
    assert table.with_suffix('.manifest.json').read_bytes() == original_manifest


def test_archive_contains_every_shard_and_interpolation_record():
    folder = HERE / 'stance_table'
    with ZipFile(folder / 'results.zip') as archive:
        expected = {f'case_{case:02d}_h{height:02d}.npz'
                    for case in range(50) for height in range(9)}
        expected |= {f'interpolation/case_{case:02d}.json' for case in range(50)}
        expected.add('interpolation/summary.json')
        assert set(archive.namelist()) == expected
    manifest = validate_bundle()
    summary = json.loads(read_result('interpolation/summary.json'))
    assert summary['fingerprint'] == manifest['fingerprint']
    passed, total = 0, 0
    for case in range(50):
        record = json.loads(read_result(f'interpolation/case_{case:02d}.json'))
        assert record['case'] == case
        assert record['fingerprint'] == manifest['fingerprint']
        total += len(record['passed'])
        passed += sum(record['passed'])
    assert total == summary['total_door_queries']
    assert passed == summary['passed_door_queries']


def test_input_archive_contains_complete_population_without_scattered_copies():
    folder = HERE/'stance_table'
    expected = {f'case_{i:02d}.npz' for i in range(50)}
    expected |= {'gripper_model.npz', 'jaw_template.npz', 'sources.json',
                 'cases.json', 'preparation.json'}
    with ZipFile(folder/'inputs.zip') as archive:
        assert set(archive.namelist()) == expected
    assert not (folder/'data').exists()
