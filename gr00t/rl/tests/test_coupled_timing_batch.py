"""Offline GPU retiming contracts: label costs, environment ownership and clocks."""
from types import SimpleNamespace
import itertools
import pytest
import torch
from gr00t.rl.auto_open import coupled_timing as timing


DEVICES = ['cpu', pytest.param('cuda:0', marks=pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA unavailable'))]


@pytest.mark.parametrize('device', DEVICES)
def test_label_update_matches_exhaustive_reference(device):
    torch.manual_seed(32)
    width, multiplier = 4, 100000
    costs = torch.full((3, 61, width, 4), timing.INFINITY, dtype=torch.int64)
    durations = torch.zeros(3, 61, 9, dtype=torch.int32)
    for env, src, used, run in itertools.product(range(3), range(5), range(width), range(4)):
        costs[env, src, used, run] = int(torch.randint(0, 3, ())) * multiplier + int(torch.randint(0, 100, ()))
    durations[:, :6] = torch.randint(0, 21, (3, 6, 9), dtype=torch.int32)
    steps = torch.tensor([5, 3, 0], dtype=torch.int32)
    budgets = torch.tensor([10, 8, 10], dtype=torch.int32)
    expected = torch.full_like(costs, timing.INFINITY)
    expected[2] = costs[2]
    for env, target, used, run in itertools.product(range(2), range(61), range(width), range(4)):
        for edge in range(9):
            src = target + edge - 4
            dd = int(durations[env, target, edge]); step = int(steps[env])
            if src < 0 or src >= 61 or dd < step:
                continue
            if dd == step and run == 0 and used * 5 <= budgets[env]:
                candidate = costs[env, src, used].min() + target * dd
                expected[env, target, used, run] = min(expected[env, target, used, run], candidate)
            if dd > step and used > 0 and run > 0 and (used - 1) * 5 + step <= budgets[env]:
                candidate = costs[env, src, used - 1, run - 1] + (dd - step) * multiplier + target * dd
                expected[env, target, used, run] = min(expected[env, target, used, run], candidate)
    actual, parents = timing.advance_labels(costs.to(device), durations.to(device),
                                            steps.to(device), budgets.to(device), multiplier)
    torch.testing.assert_close(actual.cpu(), expected)
    assert parents.device == actual.device


class ArmModel:
    def __init__(self, device):
        self.half = torch.tensor([[.02, .02, .02]], device=device)
        self.joint_motion_radii = torch.ones(6, device=device)
        self.joints = [(0, 0, None, None, None)]
        self.body_indices = torch.tensor([1], device=device)

    def affected_colliders(self, changed):
        return changed[:, :1]

    def local_boxes(self, joints):
        center = joints.new_zeros(len(joints), 1, 3)
        center[:, 0, 0] = .7 + joints[:, 0]
        center[:, 0, 2] = .3
        return center, torch.eye(3, device=joints.device).expand(len(joints), 1, 3, 3)


def setup(monkeypatch, device):
    def fk(p, quat, joints):
        return p + p.new_tensor([.7, 0, .3]), torch.eye(3, device=p.device, dtype=p.dtype).expand(len(p), 3, 3), None
    def ik(p, quat, **kwargs):
        joints = p.new_zeros(len(p), 6)
        joints[:, 0] = p[:, 0] - kwargs['base_position_world'][:, 0] - .7
        return SimpleNamespace(arm_joint_positions=joints, exact=torch.ones(len(p), device=p.device, dtype=torch.bool))
    monkeypatch.setattr(timing, 'b2z1_gripper_pose_and_jacobian', fk)
    monkeypatch.setattr(timing, 'solve_pose_targets', ik)
    roots = torch.zeros(4, 13, device=device); roots[:, 2] = .5; roots[:, 3] = 1
    roots[:, 0] = torch.arange(4, device=device) * 2
    state = dict(root_states=roots, dof_pos=torch.zeros(4, 6, device=device))
    env = SimpleNamespace(device=device, dof_names=list(range(6)), arm_joint_ids=list(range(6)), dt=.02,
                          dof_pos_limits=torch.tensor([[-3, 3]] * 6, device=device), _shared_robot_collision_model=ArmModel(device))
    class Obstacles:
        def clear(self, rows, corners, margin):
            # Different scene per original owner; row 2 starts obstructed.
            limit = roots[rows, 0] + torch.where(rows == 2, .70, .96)
            return corners[..., 0].amax(-1) + margin[0] <= limit[:, None]
    lengths = torch.tensor([51, 26, 51, 44], device=device)
    base = torch.zeros(4, 96, 3, device=device)
    base[:, :, 0] = roots[:, 0, None] + torch.minimum(torch.arange(96, device=device)[None], lengths[:, None] - 1) * .005
    return env, state, base, lengths, Obstacles()


@pytest.mark.parametrize('device', DEVICES)
def test_batch_subset_permutation_and_singleton_preserve_paths(monkeypatch, device):
    env, state, base, lengths, obstacles = setup(monkeypatch, device)
    rows = torch.tensor([3, 2, 0, 1], device=device)
    batch = timing.plan_local_timing(env, state, rows, base[rows], lengths[rows], obstacles)
    assert batch.valid.tolist() == [True, False, True, True]
    for index, row in enumerate(rows):
        single = timing.plan_local_timing(env, state, row[None], base[row[None]], lengths[row[None]], obstacles)
        assert single.valid[0] == batch.valid[index]
        if single.valid[0]:
            torch.testing.assert_close(single.poses[0], batch.poses[index])
            torch.testing.assert_close(single.joints[0], batch.joints[index])
            assert single.lengths[0] == batch.lengths[index]
    assert (batch.slow_nominal_fraction[batch.valid] <= .25).all()
    assert (batch.max_joint_speed_rad_s[batch.valid] <= 1.0001).all()
    torch.testing.assert_close(batch.poses[batch.valid, 0], base[rows[batch.valid], 0])
    torch.testing.assert_close(batch.joints[batch.valid, 0], state['dof_pos'][rows[batch.valid]])
    ends = lengths[rows[batch.valid]] - 1
    torch.testing.assert_close(batch.poses[batch.valid, -1], base[rows[batch.valid], ends])
