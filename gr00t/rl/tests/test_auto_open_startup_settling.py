from types import SimpleNamespace
import torch
import pytest

from gr00t.rl.auto_open.startup_settling import settle_initial_robot


@pytest.fixture(autouse=True)
def explicit_mock_scene_certificate(request,monkeypatch):
    if request.node.name=='test_supported_reset_uses_actual_tilt_and_environment_origin':
        return
    monkeypatch.setattr('gr00t.rl.auto_open.startup_settling.supported_reset_clearance',
        lambda env,state:torch.ones(len(state['root_states']),dtype=torch.bool))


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
    _, report = settle_initial_robot(runner, max_steps=40,max_reinitializations=0)
    assert not report['ready'] and runner.steps == 40
    assert report['unresolved_env_ids'] == [0, 1]


def test_quiet_base_cannot_hide_unsettled_arm():
    # Use 2cm peak-to-peak motion: its window deviation exceeds the shared 5mm limit.
    runner = Runner(falling_until=(0, 0), wobble=True, wobble_m=.02)
    _, report = settle_initial_robot(runner, max_steps=40,max_reinitializations=0)
    assert not report['ready']
    assert report['linear_speed_max_m_s'] == 0.
    assert report['EE_position_span_max_m'] > report['EE_position_span_limit_m']


def test_initialization_accepts_position_window_between_one_and_five_mm():
    runner = Runner(falling_until=(0, 0), wobble=True, wobble_m=0.008)
    _, report = settle_initial_robot(runner, max_steps=40,max_reinitializations=0)
    assert report['ready']
    assert .001 < report['EE_position_span_max_m'] < .005
    assert report['EE_position_span_limit_m'] == .005


def test_supported_reset_uses_actual_tilt_and_environment_origin():
    from gr00t.rl.auto_open.startup_settling import supported_reset_clearance
    class Geometry:
        half=torch.full((1,3),.1,dtype=torch.float64)
        nonfoot=torch.tensor([True])
        def local_boxes(self,joints):
            return (torch.tensor([0.,1.,0.],dtype=torch.float64).expand(2,1,3),
                torch.eye(3,dtype=torch.float64).expand(2,1,3,3))
    origins=torch.tensor([[5.,8.,1.],[15.,25.,2.]])
    roots=torch.zeros(2,13);roots[:,:3]=origins+torch.tensor([.4,.2,.51]);roots[:,3]=1.
    angle=torch.tensor(.4);roots[0,3],roots[0,4]=(angle/2).cos(),(angle/2).sin()
    centers=torch.tensor([.4,1.12,.9]).expand(2,1,3)
    axes=torch.eye(3).expand(2,1,3,3);half=torch.tensor([.15,.15,.1]).expand(2,1,3)
    env=SimpleNamespace(_door_robot_reset_geometry=Geometry(),
        _door_reset_obstacles=(centers,axes,half),scene=SimpleNamespace(env_origins=origins),
        contact_sensor=SimpleNamespace(body_names=['base_link']))
    clear=supported_reset_clearance(env,dict(root_states=roots,dof_pos=torch.zeros(2,19),
        contact_forces_w=torch.zeros(2,1,3)))
    assert clear.tolist()==[False,True]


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
