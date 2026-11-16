"""Result packaging preserves every original byte and numerical field."""
from io import BytesIO
from zipfile import ZipFile
import numpy as np
import pytest
from gr00t.rl.auto_open.stance_table import result_storage as storage


def setup_store(monkeypatch, tmp_path):
    pending = tmp_path / '.pending'
    pending.mkdir()
    archive = tmp_path / 'results.zip'
    monkeypatch.setattr(storage, 'PENDING', pending)
    monkeypatch.setattr(storage, 'ARCHIVE', archive)
    return pending, archive


def test_archive_retains_original_member_bytes_and_numpy_types(monkeypatch, tmp_path):
    pending, archive = setup_store(monkeypatch, tmp_path)
    stream = BytesIO()
    np.savez_compressed(stream, case=np.array(23), planning_ok=np.array([True, False]),
                        selected_pitch=np.array([0, -1], dtype=np.int8), fingerprint='abc')
    members = {'case_23_h00.npz': stream.getvalue(),
               'interpolation/case_23.json': b'{"case":23,"passed":[true,false]}\n'}
    for name, data in members.items():
        path = pending / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
    storage.publish_results()
    assert not pending.exists()
    with ZipFile(archive) as saved:
        assert set(saved.namelist()) == set(members)
        assert all(saved.read(name) == data for name, data in members.items())
    with storage.load_result('case_23_h00.npz') as result:
        assert result['selected_pitch'].dtype == np.int8
        np.testing.assert_array_equal(result['planning_ok'], [True, False])
    assert storage.result_exists('case_23_h00.npz')
    assert not storage.result_exists('missing.npz')


def test_pending_override_preserves_other_archive_members(monkeypatch, tmp_path):
    pending, archive = setup_store(monkeypatch, tmp_path)
    with ZipFile(archive, 'w') as saved:
        saved.writestr('existing.json', b'old')
        saved.writestr('unchanged.json', b'keep')
    (pending / 'existing.json').write_bytes(b'new')
    assert storage.read_result('existing.json') == b'new'
    storage.publish_results()
    assert storage.read_result('existing.json') == b'new'
    assert storage.read_result('unchanged.json') == b'keep'
    assert storage.result_exists('existing.json')


def test_incomplete_pending_file_does_not_replace_archive(monkeypatch, tmp_path):
    pending, archive = setup_store(monkeypatch, tmp_path)
    with ZipFile(archive, 'w') as saved:
        saved.writestr('existing.json', b'valid')
    original = archive.read_bytes()
    (pending / 'case_00_h00.tmp.npz').write_bytes(b'partial')
    with pytest.raises(ValueError, match='Unfinished'):
        storage.publish_results()
    assert archive.read_bytes() == original
    assert (pending / 'case_00_h00.tmp.npz').exists()
