from types import SimpleNamespace
import torch

from gr00t.rl.auto_open.startup_settling import settle_initial_robot


class Runner:
    def __init__(self, falling_until=(2, 30), wobble=False, wobble_m=0.01):
        self.steps = 0
        self.falling_until = falling_until
        self.wobble = wobble
        self.wobble_m = wobble_m
        self.mode_calls = []
        self.joint = False
        self.env = SimpleNamespace(num_envs=2, device='cpu',
                                   _set_teleop_arm_control_mode=self.mode)

    def mode(self, value):
        self.mode_calls.append(value)
        self.joint = value == 'joint'

    def get_control_state(self):
        root = torch.zeros(2, 13)
        root[:, 3] = 1.
        for row, until in enumerate(self.falling_until):
            root[row, 2] = .54 - .001 * min(self.steps, until)
            root[row, 9] = -.18 if self.steps < until else 0.
        position = root[:, :3].clone()
        if self.wobble:
            position[:, 0] = self.wobble_m * (self.steps % 2)
        return dict(root_states=root, ee_pos=position,
                    ee_orn=root[:, 3:7].clone(),
                    ee_goal_cart_world=torch.full((2, 3), 9.),
                    arm_joint_control_mask=torch.full((2,), self.joint))

    def step_once(self, *, sleep):
        assert sleep is False and self.joint
        self.steps += 1


def test_startup_waits_for_all_rows_and_observes_settled_height():
    runner = Runner()
    state, report = settle_initial_robot(runner)
    assert report['ready'] and runner.steps > 30
    assert runner.mode_calls == ['joint']
    assert report['unresolved_env_ids'] == []
    assert report['initial_root_states'][1][9] < -.17
    torch.testing.assert_close(state['root_states'][:, 2], torch.tensor([.538, .510]))
    # Settling issues no measured-state EE reanchor before the legitimate
    # initial joint-to-EE transition; the incoming EE buffer remains untouched.
    assert (state['ee_goal_cart_world'] == 9.).all()
    assert state['arm_joint_control_mask'].all()


def test_unsupported_reset_does_not_silently_proceed_after_budget():
    runner = Runner(falling_until=(1000, 1000))
    _, report = settle_initial_robot(runner, max_steps=40)
    assert not report['ready'] and runner.steps == 40
    assert report['unresolved_env_ids'] == [0, 1]


def test_quiet_base_cannot_hide_unsettled_arm():
    runner = Runner(falling_until=(0, 0), wobble=True)
    _, report = settle_initial_robot(runner, max_steps=40)
    assert not report['ready']
    assert report['linear_speed_max_m_s'] == 0.
    assert report['EE_position_span_max_m'] > .005


def test_initialization_accepts_position_window_between_one_and_five_mm():
    runner = Runner(falling_until=(0, 0), wobble=True, wobble_m=0.008)
    _, report = settle_initial_robot(runner, max_steps=40)
    assert report['ready']
    assert .001 < report['EE_position_span_max_m'] < .005
    assert report['EE_position_span_limit_m'] == .005


def test_supported_reset_uses_actual_tilt_and_environment_origin():
    from gr00t.rl.auto_open.startup_settling import supported_reset_clearance
    seen = {}
    class Geometry:
        def local_boxes(self, joints):
            assert joints.dtype == torch.float64
            return (joints.new_tensor([0., 1., 0.]).expand(2, 1, 3),
                    torch.eye(3, dtype=joints.dtype).expand(2, 1, 3, 3))
        def collision_free(self, roots, yaw, rows, boxes, obstacles):
            seen.update(roots=roots, yaw=yaw, boxes=boxes)
            # An elevated collider reaches an overhead fixture only with tilt.
            return boxes[0][:, 0, 2] < .2
    origins = torch.tensor([[5., 8., 1.], [15., 25., 2.]])
    roots = torch.zeros(2, 13)
    roots[:, :3] = origins + torch.tensor([.4, .2, .51])
    roots[:, 3] = 1.
    angle = torch.tensor(.4)
    roots[0, 3], roots[0, 4] = (angle / 2).cos(), (angle / 2).sin()
    env = SimpleNamespace(cfg=SimpleNamespace(enable_doorman_scene=True,
                          doorman_randomize_robot_init=True),
                          _door_robot_reset_geometry=Geometry(),
                          _door_reset_obstacles=object(),
                          scene=SimpleNamespace(env_origins=origins))
    clear = supported_reset_clearance(env, dict(root_states=roots, dof_pos=torch.zeros(2, 19)))
    assert clear.tolist() == [False, True]
    torch.testing.assert_close(seen['roots'], torch.tensor([[.4, .2, .51]]).double().expand(2, -1),
                               atol=2e-6, rtol=0.)
    assert abs(float(seen['boxes'][0][0, 0, 2]) - float(angle.sin())) < 1e-7


def test_bad_supported_draw_is_retried_before_any_task_ee_command(monkeypatch):
    import gr00t.rl.auto_open.startup_settling as startup
    runner = Runner(falling_until=(0, 0))
    env = runner.env
    env._doorman_reset_sample = torch.tensor([[1., 2., .545, 0.], [3., 4., .545, .2]])
    resets, refreshes, mode_rows = [], [], []
    def reset(rows):
        resets.append(rows.tolist())
        torch.testing.assert_close(env._doorman_rejected_reset_poses[1, 0], env._doorman_reset_sample[1])
        env._doorman_reset_sample[rows, 0] += 1.
    def mode(value, env_ids=None):
        mode_rows.append(None if env_ids is None else env_ids.tolist())
        runner.mode(value)
    env._reset_idx = reset
    env._set_teleop_arm_control_mode = mode
    env.scene = SimpleNamespace(write_data_to_sim=lambda: refreshes.append('write'))
    env.sim = SimpleNamespace(forward=lambda: refreshes.append('forward'))
    env._sync_teleop_arm_joint_targets_to_current_pose = lambda rows: refreshes.append('joint_sync')
    env.get_observations = lambda: torch.tensor([[17.], [19.]])
    monkeypatch.setattr(startup, 'supported_reset_clearance', lambda env, state:
                        torch.tensor([True, bool(resets)]))
    state, report = startup.settle_initial_robot(runner)
    assert report['ready'] and resets == [[1]]
    assert mode_rows == [None, [1]] and refreshes == ['write', 'forward', 'joint_sync']
    assert report['initialization_attempts'][0]['collision_rejected_env_ids'] == [1]
    assert len(report['initialization_attempts']) == 2
    assert (state['ee_goal_cart_world'] == 9.).all()
    assert runner.obs.tolist() == [[17.], [19.]]


def test_collision_exhaustion_does_not_silently_accept_supported_robot(monkeypatch):
    import gr00t.rl.auto_open.startup_settling as startup
    runner = Runner(falling_until=(0, 0))
    runner.env._doorman_reset_sample = torch.zeros(2, 4)
    monkeypatch.setattr(startup, 'supported_reset_clearance', lambda env, state:
                        torch.tensor([True, False]))
    _, report = startup.settle_initial_robot(runner, max_reinitializations=0)
    assert not report['ready'] and report['unresolved_env_ids'] == [1]
