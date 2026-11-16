"""Input publication retains source bytes and leaves the prior archive on failure."""
from io import BytesIO
from zipfile import ZipFile
import numpy as np
import pytest
from gr00t.rl.auto_open.stance_table import input_storage as storage


def test_publish_and_read_preserve_member_bytes_and_array_types(tmp_path, monkeypatch):
    archive = tmp_path/'inputs.zip'
    monkeypatch.setattr(storage, 'ARCHIVE', archive)
    inputs = tmp_path/'prepared'
    inputs.mkdir()
    stream = BytesIO()
    np.savez_compressed(stream, vertices=np.array([[1., 2., 3.]], dtype=np.float32))
    members = {'case_00.npz': stream.getvalue(), 'sources.json': b'[{"id":0}]\n'}
    for name, data in members.items():
        (inputs/name).write_bytes(data)
    storage.publish_inputs(inputs)
    with ZipFile(archive) as saved:
        assert set(saved.namelist()) == set(members)
        assert all(saved.read(name) == data for name, data in members.items())
    assert storage.read_input('sources.json') == members['sources.json']
    with storage.load_input('case_00.npz') as data:
        assert data['vertices'].dtype == np.float32
        np.testing.assert_array_equal(data['vertices'], [[1., 2., 3.]])
    assert not archive.with_suffix('.tmp.zip').exists()


def test_failed_publication_keeps_previous_inputs(tmp_path, monkeypatch):
    archive = tmp_path/'inputs.zip'
    monkeypatch.setattr(storage, 'ARCHIVE', archive)
    with ZipFile(archive, 'w') as saved:
        saved.writestr('sources.json', b'original')
    original = archive.read_bytes()
    inputs = tmp_path/'prepared'
    inputs.mkdir()
    (inputs/'sources.json').write_bytes(b'changed')
    def fail(*args, **kwargs):
        raise OSError('write interrupted')
    monkeypatch.setattr(ZipFile, 'write', fail)
    with pytest.raises(OSError, match='interrupted'):
        storage.publish_inputs(inputs)
    assert archive.read_bytes() == original
    assert not archive.with_suffix('.tmp.zip').exists()
