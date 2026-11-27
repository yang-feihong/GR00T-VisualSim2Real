"""Small, portable records must restore the complete reproducibility inputs."""
import json
import os
import stat
import shutil
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest

from gr00t.rl.data_collection.provenance import (
    ProvenanceStore, copy_provenance_files, provenance_files, resolve_provenance,
)
from gr00t.rl.data_collection.episode import EpisodeReader, EpisodeWriter
from gr00t.rl.tests.test_unified_episode import episode


@pytest.mark.parametrize('mask',[0o022,0o077])
def test_published_and_copied_assets_are_readable_across_container_users(tmp_path,mask):
    root=tmp_path/'original/shards/episode-seed0'
    value={'asset':{'stage_prim_path':'/object','sha256':'test',
                   'prims':[{'points':list(range(1000))}]}}
    previous=os.umask(mask)
    try:
        packed=ProvenanceStore(root).pack(value)
        files=provenance_files(root,packed)
        assert {p.suffix for p in files}=={'.json','.npy'}
        assert all(stat.S_IMODE(p.stat().st_mode)==0o644 for p in files)
        # The importer may receive private assets from an older collector.
        for path in files:path.chmod(0o600)
        destination=tmp_path/'copy/shards/episode-seed0'
        copy_provenance_files(root,destination,packed)
        assert resolve_provenance(destination,packed)==value
        assert all(stat.S_IMODE(p.stat().st_mode)==0o644
                   for p in provenance_files(destination,packed))
    finally:
        os.umask(previous)


@pytest.mark.parametrize('kind', ['door_open', 'object_pick'])
def test_shared_geometry_and_episode_overrides_round_trip(tmp_path, kind):
    points = (np.arange(12000, dtype=np.float64).reshape(-1, 3) / 7).tolist()
    roots = [tmp_path / 'shards' / ('episode-seed%d' % row) for row in range(2)]
    originals = []
    for row, root in enumerate(roots):
        data = episode(kind)
        data.provenance = {'seed': row, 'randomization': {'height': .9 + row / 10},
            'door_asset': {'stage_prim_path': '/env%d/door' % row, 'sha256': 'source%d' % row,
                'prims': [{'path': '/env%d/door/mesh' % row,
                    'attributes': {'points': points, 'normals': points, 'offset': [0, row, 0]}}]}}
        originals.append(data.provenance)
        EpisodeWriter(root).write(data)
        reader = EpisodeReader(root)
        assert reader.provenance() == originals[-1]
        assert len(json.dumps(reader.manifest)) < 10000
        assert reader.execution()['action'].shape == (3, 25)
    assert len(list((tmp_path / 'assets').glob('*.npy'))) == 1
    assert len(list((tmp_path / 'assets').glob('*.json'))) == 2
    assert originals[0]['randomization'] != originals[1]['randomization']


def test_copy_is_portable_and_detects_corrupted_shared_inputs(tmp_path):
    root = tmp_path / 'original/shards/episode-seed0'
    value = {'asset': {'stage_prim_path': '/object', 'sha256': 'original',
                      'prims': [{'points': list(range(1000))}]}}
    packed = ProvenanceStore(root).pack(value)
    destination = tmp_path / 'copy/shards/episode-seed0'
    copy_provenance_files(root, destination, packed)
    shutil.rmtree(tmp_path / 'original')
    assert resolve_provenance(destination, packed) == value
    array_file = next(p for p in provenance_files(destination, packed) if p.suffix == '.npy')
    array = np.load(array_file, allow_pickle=False)
    array[0] = 999
    np.save(array_file, array, allow_pickle=False)
    with pytest.raises(ValueError, match='integrity mismatch'):
        resolve_provenance(destination, packed)


def test_concurrent_ranks_publish_once_and_keep_large_integer_values(tmp_path):
    values = list(range(10000))
    def write(rank):
        root = tmp_path / 'shards' / ('episode-seed%d' % rank)
        packed = ProvenanceStore(root).pack({'values': values})
        assert resolve_provenance(root, packed)['values'] == values
    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(write, range(8)))
    assert len(list((tmp_path / 'assets').iterdir())) == 1
    root = tmp_path / 'integer'
    value = [2**63 + 1, 1.] * 200
    assert resolve_provenance(root, ProvenanceStore(root).pack(value)) == value
    mixed = [1, 1.5, True] * 100
    restored = resolve_provenance(root, ProvenanceStore(root).pack(mixed))
    assert [type(x) for x in restored] == [type(x) for x in mixed]


def test_legacy_pointer_and_small_scalar_inputs(tmp_path):
    value = {'stage_prim_path': '/door', 'prims': [], 'sha256': 'legacy'}
    (tmp_path / 'legacy.json').write_text(json.dumps({'episodes': {'0': {'asset': value}}}))
    ref = {'snapshot_reference': {'path': 'legacy.json', 'json_pointer': '/episodes/0/asset'}}
    assert resolve_provenance(tmp_path, ref) == value
    assert ProvenanceStore(tmp_path).pack(np.asarray(3)) == 3


def test_dataset_indexes_and_batch_report_references_stay_small(tmp_path):
    from gr00t.rl.data_collection.dataset import DatasetWriter
    from gr00t.rl.simulator.isaacsim.asset_provenance import reference_asset_snapshots
    root = tmp_path / 'shards/episode-seed12'
    data = episode('object_pick')
    original = {'scene': {'points': np.arange(30000).reshape(-1, 3).tolist()},
                'asset': {'stage_prim_path': '/object', 'sha256': 'original',
                          'prims': [{'points': list(range(1000))}]}}
    data.provenance = original
    writer = DatasetWriter(root, simulation_provenance={'camera_mode': 'none'})
    writer.write_episode(data)
    writer.finalize()
    for path in (root / 'meta').glob('*.json*'):
        assert path.stat().st_size < 20000
    restored = EpisodeReader(root).provenance()
    assert restored['scene'] == original['scene']
    assert restored['asset'] == original['asset']
    row = {'provenance': EpisodeReader(root).manifest['provenance']}
    batch = reference_asset_snapshots(row, path='unused', pointer_prefix='unused',
                                     reference_prefix='shards/episode-seed12')
    assert resolve_provenance(tmp_path, batch['provenance']['asset']) == original['asset']
    assert resolve_provenance(tmp_path, batch['provenance']['scene']) == original['scene']


def test_storage_encoding_does_not_change_acceptance_inputs(tmp_path):
    from gr00t.rl.data_collection.dataset import DatasetWriter
    data = episode('door_open')
    values = list(range(1000))
    data.provenance = {'calibration_samples': values}
    seen = []
    def acceptance(episode, **kwargs):
        assert episode.provenance['calibration_samples'] is values
        seen.append(True)
        return [], None, {}
    writer = DatasetWriter(tmp_path, acceptance=acceptance,
                           simulation_provenance={'camera_mode': 'none'})
    writer.write_episode(data)
    writer.finalize()
    assert seen == [True]
    assert EpisodeReader(tmp_path).provenance()['calibration_samples'] == values


def test_official_source_fingerprint_covers_shared_inputs(tmp_path):
    from gr00t.rl.data_collection.dataset import DatasetWriter
    from gr00t.rl.pick.official import validate_canonical_source
    root = tmp_path / 'dataset'
    data = episode('object_pick')
    data.provenance = {'points': list(range(1000))}
    writer = DatasetWriter(root, simulation_provenance={'camera_mode': 'none'})
    writer.write_episode(data)
    writer.finalize()
    (tmp_path / 'summary.json').write_text(json.dumps({'mode': 'canonical', 'success': True}))
    (tmp_path / 'scene.json').write_text(json.dumps({'seed': 12}))
    before = validate_canonical_source(tmp_path)
    name = next(name for name in before if name.endswith('.npy'))
    path = root / name.removeprefix('dataset/')
    values = np.load(path, allow_pickle=False)
    values[0] = 42
    np.save(path, values, allow_pickle=False)
    assert validate_canonical_source(tmp_path)[name] != before[name]


def test_copy_shared_provenance_through_dataset_symlink(tmp_path):
    from gr00t.rl.data_collection.provenance import copy_provenance_files
    data = episode('object_pick')
    expected = np.arange(900).reshape(300,3)
    data.provenance = {'scene_points': expected.copy()}
    physical = tmp_path/'physical'
    source = physical/'canonical/shards/episode-seed12'
    EpisodeWriter(source).write(data)
    alias = tmp_path/'release_source/datasets'
    alias.parent.mkdir()
    alias.symlink_to(physical, target_is_directory=True)
    logical_source = alias/'canonical/shards/episode-seed12'
    target = alias/'replay/shards/episode-seed12'
    shutil.copytree(logical_source, target)
    original = EpisodeReader(logical_source)
    copy_provenance_files(logical_source, target, original.manifest['provenance'])
    np.testing.assert_array_equal(EpisodeReader(target).provenance()['scene_points'], expected)
    assert not (alias.parent/'source').exists()
