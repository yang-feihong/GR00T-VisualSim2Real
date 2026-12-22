import json
from pathlib import Path

import numpy as np
import pytest

from gr00t.rl.data_collection.live_journal import LiveJournal, read_live_journal


def drain(journal):
    for future in journal.pending:
        future.result()


def test_incremental_snapshot_and_live_read(tmp_path):
    journal = LiveJournal(tmp_path, frames=2, seconds=100)
    original = np.array([1., 2.])
    buffers = dict(state=[original], contacts=[dict(frame_index=0, force=601.)])
    journal.checkpoint(buffers, 1)
    assert not read_live_journal(journal.root)[0]['chunks']
    buffers['state'].append(np.array([3., 4.]))
    journal.checkpoint(buffers, 2)
    original[:] = 99  # Queued chunk owns a snapshot, not this mutable array.
    drain(journal)
    index, values = read_live_journal(journal.root)
    assert not index['closed']
    np.testing.assert_array_equal(values['state'], [[1, 2], [3, 4]])
    assert values['contacts'][0]['force'] == 601
    buffers['state'].append(np.array([5., 6.]))
    journal.close(buffers, 3)
    index, values = read_live_journal(journal.root)
    assert index['closed']
    assert len(values['state']) == 3
    assert len(values['contacts']) == 1
    assert index['chunks'][1]['ranges']['state'] == [2, 3]
    journal.close(buffers, 3)


def test_failure_metadata_without_new_frames_and_partial_files(tmp_path):
    journal = LiveJournal(tmp_path)
    journal.checkpoint({'stage': ['STOW']}, 1, force=True)
    journal.checkpoint({'stage': ['STOW']}, 1, force=True,
                       metadata={'stage_after': 'FAILURE', 'failure_code': 2})
    drain(journal)
    (journal.root/'broken.pending').write_bytes(b'not a chunk')
    index, values = read_live_journal(journal.root)
    assert index['chunks'][-1]['metadata']['failure_code'] == 2
    assert values['stage'] == ['STOW']
    journal.close({'stage': ['STOW']}, 1)


def test_disabled_creates_nothing(tmp_path, monkeypatch):
    monkeypatch.setenv('COLLECTION_LIVE_JOURNAL', '0')
    journal = LiveJournal(tmp_path/'disabled')
    journal.checkpoint({'state': [object()]}, 1, force=True)
    journal.close({}, 1)
    assert not (tmp_path/'disabled').exists()


def test_wall_time_checkpoint_and_restart_isolation(tmp_path, monkeypatch):
    journal = LiveJournal(tmp_path, frames=50, seconds=5)
    monkeypatch.setattr('gr00t.rl.data_collection.live_journal.time.monotonic', lambda: journal.last_time+6)
    journal.checkpoint({'value': [1]}, 1)
    drain(journal)
    assert len(read_live_journal(journal.root)[1]['value']) == 1
    second = LiveJournal(tmp_path)
    assert second.root != journal.root
    journal.close({'value': [1]}, 1)
    second.close({}, 0)


def test_write_errors_are_propagated(tmp_path, monkeypatch):
    journal = LiveJournal(tmp_path)
    def broken(*args, **kwargs):
        raise OSError('disk full')
    monkeypatch.setattr(np, 'savez', broken)
    journal.checkpoint({'state': [1]}, 1, force=True)
    with pytest.raises(OSError, match='disk full'):
        journal.close({'state': [1]}, 1)
    assert not read_live_journal(journal.root)[0]['closed']
    assert not read_live_journal(journal.root)[0]['chunks']


def test_tensor_batch_columns_and_sparse_diagnostics(tmp_path):
    import torch
    journal = LiveJournal(tmp_path, frames=1)
    buffers = {'pre/dof': [torch.arange(6).reshape(2, 3)], 'optional': []}
    journal.checkpoint(buffers, 1)
    buffers['pre/dof'].append(torch.ones(2, 3))
    buffers['optional'].append('present')
    journal.close(buffers, 2)
    _, data = read_live_journal(journal.root)
    assert np.asarray(data['pre/dof']).shape == (2, 2, 3)
    assert data['optional'] == ['present']


def test_door_collector_shared_checkpoint_and_close(tmp_path):
    from gr00t.rl.data_collection.auto_open_collector import AutoOpenStandardEpisodeCollector
    collector = object.__new__(AutoOpenStandardEpisodeCollector)
    collector.live_journal = LiveJournal(tmp_path)
    collector.states = [np.zeros(58)]
    collector.actions = [np.ones(25)]
    collector.audit = {'frame_index': [0], 'finger_contact_forces_world': [np.array([[0, 0, 601], [0, 0, 0]])]}
    collector.contacts = [dict(frame_index=0, body_a_path='finger', body_b_path='handle', max_contact_force=601)]
    collector._owns_contact_audit = False
    collector.video_encoders = {}
    collector.checkpoint_diagnostics(force=True, metadata={'stage_after': 'FAILURE', 'failure_code': 2})
    drain(collector.live_journal)
    index, values = read_live_journal(collector.live_journal.root)
    assert index['chunks'][0]['metadata']['failure_code'] == 2
    assert values['contacts'][0]['body_b_path'] == 'handle'
    np.testing.assert_array_equal(values['action'], collector.actions)
    collector.close()
    assert read_live_journal(collector.live_journal.root)[0]['closed']
