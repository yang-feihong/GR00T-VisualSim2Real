import pytest

from gr00t.rl.pick.replay import completed_render_frames
from gr00t.rl.rank_health import RankHealth, RankTimeouts
from gr00t.rl.data_collection.cancellation import CollectionCancelled, collection_stop_signals


def test_manual_stop_retains_completed_progress_without_starting_next_frame(tmp_path):
    with collection_stop_signals() as stop:
        frames = completed_render_frames([3], 1, tmp_path)
        assert next(frames) == (0, [0])
        stop.request('manual_test')
        with pytest.raises(CollectionCancelled):
            next(frames)
        assert 'frame=0/3' in (tmp_path/'progress.txt').read_text()


def test_first_render_uses_initialization_budget_until_readback_completes(tmp_path):
    health = RankHealth(tmp_path, 0, RankTimeouts(1800, 600, 300))
    frames = completed_render_frames([2], 8, tmp_path)
    assert next(frames) == (0, [0])
    # A slow initial shader/render warmup has not completed any camera frame.
    state = health.observe(1200)
    assert state['phase'] == 'initialization' and not state['timed_out']
    assert next(frames) == (1, [0])
    assert health.observe(1200)['phase'] == 'execution'
    assert not health.observe(1799)['timed_out']
    assert health.observe(1800)['timed_out']
    with pytest.raises(StopIteration):
        next(frames)
    assert health.observe(1801)['progress_token'] == ('camera', (1, 1))


def test_failed_first_render_does_not_claim_a_completed_frame(tmp_path):
    frames = completed_render_frames([1], 8, tmp_path)
    with pytest.raises(RuntimeError):
        for _frame, _rows in frames:
            raise RuntimeError('readback failed')
    assert not (tmp_path / 'progress.txt').exists()


def test_completed_frame_progress_preserves_cohort_and_last_frame(tmp_path):
    assert list(completed_render_frames([2, 1, 3], 2, tmp_path)) == [
        (0, [0, 1]), (1, [0]), (0, [2]), (1, [2]), (2, [2]),
    ]
    assert (tmp_path / 'progress.txt').read_text() == (
        'stage=CAMERA_REPLAY cohort=2/2 frame=2/3\n'
    )
