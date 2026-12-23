import threading
from types import SimpleNamespace
import pytest
from gr00t.rl.data_collection.terminal_writer import TerminalEpisodeWriter


def test_serial_publication_does_not_wait_for_writer_or_active_peer(tmp_path, monkeypatch):
    gate = threading.Event()
    started = threading.Event()
    written = []
    class Writer:
        def __init__(self, path, **kwargs):
            self.seed = int(path)
        def write_episode(self, episode):
            started.set()
            assert gate.wait(5)
            written.append(self.seed)
        def finalize(self):
            return {'accepted_episodes': 0, 'quarantined_episodes': 1}
    monkeypatch.setattr('gr00t.rl.data_collection.dataset.DatasetWriter', Writer)
    writer = TerminalEpisodeWriter(tmp_path)
    episode = SimpleNamespace(action=[1])
    writer.submit(3, episode, dataset_dir=3)
    assert started.wait(5)
    writer.submit(8, episode, dataset_dir=8)  # Returns while seed3 is blocked writing.
    assert not written
    gate.set()
    writer.close()
    assert written == [3, 8]
    assert [__import__('json').loads(line)['event'] for line in
            (tmp_path/'terminal_publications.jsonl').read_text().splitlines()].count('published') == 2
    with pytest.raises(RuntimeError, match='closed'):
        writer.submit(9, episode, dataset_dir=9)


def test_writer_errors_are_reported(tmp_path, monkeypatch):
    class Writer:
        def __init__(self, *a, **k):
            raise OSError('disk error')
    monkeypatch.setattr('gr00t.rl.data_collection.dataset.DatasetWriter', Writer)
    writer = TerminalEpisodeWriter(tmp_path)
    writer.submit(0, SimpleNamespace(action=[]), dataset_dir=tmp_path)
    with pytest.raises(OSError, match='disk error'):
        writer.close()
