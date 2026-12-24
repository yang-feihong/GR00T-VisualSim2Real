import os

import pytest

from gr00t.rl.filesystem_lease import FileHeartbeat


@pytest.mark.parametrize('server_skew', [-376, 376, -86400, 86400])
def test_changing_nfs_heartbeat_survives_clock_skew_and_stops_after_local_timeout(
        tmp_path, monkeypatch, server_skew):
    now = [100.]
    monkeypatch.setattr('gr00t.rl.filesystem_lease.time.monotonic', lambda: now[0])
    path = tmp_path/'lease'
    path.touch()
    def beat(index):
        # The NFS server may even adjust its clock backwards while the client lives.
        stamp = 1000000+server_skew-index
        os.utime(path, (stamp, stamp))
    heartbeat = FileHeartbeat()
    for step in range(20):
        beat(step)
        assert heartbeat.age(path) == 0
        now[0] += 60
        assert heartbeat.age(path) == 60
    now[0] += 61
    assert heartbeat.age(path) == 121


def test_missing_heartbeat_is_not_granted_a_new_timeout(tmp_path):
    path = tmp_path/'lease'; path.touch()
    heartbeat = FileHeartbeat()
    assert heartbeat.age(path) == 0
    path.unlink()
    with pytest.raises(FileNotFoundError):heartbeat.age(path)


def test_new_job_and_replaced_lease_reset_only_their_own_observation(tmp_path, monkeypatch):
    now = [0.]
    monkeypatch.setattr('gr00t.rl.filesystem_lease.time.monotonic', lambda: now[0])
    first = tmp_path/'first'; first.touch()
    second = tmp_path/'second'; second.touch()
    heartbeat = FileHeartbeat()
    assert heartbeat.age(first) == 0
    now[0] = 121
    assert heartbeat.age(first) == 121
    assert heartbeat.age(second) == 0
    replacement = tmp_path/'replacement'; replacement.touch(); replacement.replace(second)
    now[0] = 242
    assert heartbeat.age(second) == 0
