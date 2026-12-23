from gr00t.rl.data_collection.progress import CompletedProgress
from gr00t.rl.rank_health import RankHealth, RankTimeouts


def test_slow_completed_frames_keep_watchdog_alive_without_a_frame_interval(tmp_path):
    now = [0.]
    progress = CompletedProgress(tmp_path, clock=lambda: now[0])
    health = RankHealth(tmp_path, 0, RankTimeouts(1800,600,300))
    assert health.observe(500)['phase'] == 'initialization'
    for frame in range(40):
        now[0] = 500 + frame*20
        assert progress.completed(frame, f'stage=CAMERA_REPLAY queue_tick={frame}\n')
        state = health.observe(now[0])
        assert state['phase']=='execution' and not state['timed_out']
    assert health.observe(now[0]+600)['timed_out']  # A real hang is still caught.


def test_fast_frames_are_throttled_and_duplicate_work_cannot_fake_progress(tmp_path):
    now=[0.]
    progress=CompletedProgress(tmp_path,clock=lambda:now[0])
    assert progress.completed(0,'queue_tick=0\n')
    for frame in range(1,100):
        now[0]=frame*.01
        assert not progress.completed(frame,f'queue_tick={frame}\n')
    assert (tmp_path/'progress.txt').read_text()=='queue_tick=0\n'
    now[0]=20
    assert not progress.completed(99,'queue_tick=99\n')
    assert progress.completed(100,'queue_tick=100\n')
    assert (tmp_path/'progress.txt').read_text()=='queue_tick=100\n'
    assert progress.completed(101,'queue_tick=101\n',force=True)
