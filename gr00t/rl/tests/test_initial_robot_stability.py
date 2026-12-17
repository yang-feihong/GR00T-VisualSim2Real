import torch

from gr00t.rl.robot_control.initial_stability import InitialRobotStability


def state(count=2):
    root = torch.zeros(count, 13)
    root[:, 3] = 1
    return dict(root_states=root, ee_pos=torch.zeros(count, 3), ee_orn=root[:, 3:7].clone())


def test_both_tasks_use_the_same_initialization_gate(monkeypatch):
    from gr00t.rl.auto_open import startup_settling
    from gr00t.rl.pick import task_initialization
    from gr00t.rl.robot_control import initial_stability
    calls = []
    sentinel = object()
    def shared(runner, **kwargs):
        calls.append(kwargs)
        return sentinel
    monkeypatch.setattr(initial_stability, 'settle_robot_initialization', shared)
    assert startup_settling.settle_initial_robot(object()) is sentinel
    assert calls[0]['collision_check'] is startup_settling.supported_reset_clearance
    assert task_initialization.InitialRobotStability is InitialRobotStability


def test_full_pose_window_then_ten_consecutive_frames_and_speed_reset():
    gate = InitialRobotStability(2, 'cpu')
    current = state()
    assert gate.pose_window.window_size == 10
    assert gate.pose_window.max_position_span_m == .005
    assert gate.pose_window.max_orientation_span_rad == .01
    for _ in range(18):
        ready, _, _ = gate.update(current)
        assert not ready.any()
    assert gate.update(current)[0].all()
    current['root_states'][0, 7] = 0.05
    ready, streak, _ = gate.update(current)
    assert ready.tolist() == [False, True]
    assert streak[0] == 0
    current['root_states'][0, 7] = 0
    for _ in range(9):
        assert not gate.update(current)[0][0]
    assert gate.update(current)[0].all()


def test_robot_reset_discards_only_its_pose_history():
    gate = InitialRobotStability(2, 'cpu')
    current = state()
    for _ in range(19):
        gate.update(current)
    gate.clear(torch.tensor([0]))
    for _ in range(18):
        ready, _, _ = gate.update(current)
        assert ready.tolist() == [False, True]
    assert gate.update(current)[0].all()


def test_quiet_payload_cannot_hide_robot_ee_motion():
    from gr00t.rl.pick.task_initialization import update_pick_pose_stability
    from gr00t.rl.robot_control.acceptance import TensorStabilityWindow
    gate = InitialRobotStability(2, 'cpu')
    payload = TensorStabilityWindow(2, 'cpu', max_position_span_m=0.01)
    current = state()
    current['object_state'] = current['root_states'].clone()
    current['distractor_states'] = torch.zeros(2, 0, 13)
    for tick in range(40):
        current['ee_pos'][0, 0] = .012 * (tick % 2)
        ready, _, objects, _, _, _ = update_pick_pose_stability(
            current, gate, torch.zeros(2, 0, dtype=torch.bool), payload,
        )
    assert (objects == payload.window_size).all()
    assert ready.tolist() == [False, True]
