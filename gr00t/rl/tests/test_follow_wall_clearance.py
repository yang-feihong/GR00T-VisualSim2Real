"""Analytic-wall demand, maximal bounded offsets and published timing."""
from types import SimpleNamespace
import math

import pytest
import torch

from gr00t.rl.auto_open.follow_wall_clearance import wall_offset_curve, install_follow_wall_trajectory
from gr00t.rl.auto_open.pull_station import PullStationConfig
from gr00t.rl.robot_control.base_trajectory import BasePoseTrajectory, BaseTrajectoryConfig


@pytest.mark.parametrize('device', ['cpu', 'cuda'])
def test_cumulative_demand_and_maximal_rate_limited_offset(device):
    if device == 'cuda' and not torch.cuda.is_available():
        pytest.skip('CUDA unavailable')
    # The first route needs .2, .1, .4, .0, .0m: demand stays at .2/.4,
    # while the second route becomes deficient only late in the path.
    poses = torch.zeros(2, 5, 3, device=device, dtype=torch.float64)
    poses[:, :, 1] = poses.new_tensor([[.35, .45, .15, .55, .55], [.8, .8, .8, .2, .8]])
    bounds = poses.new_tensor([[[-.3, -.5], [.3, .5]]]).expand(2, -1, -1)
    lengths = torch.tensor([5, 4], device=device)
    fixed, offsets, target = wall_offset_curve(poses, lengths, bounds,
        poses.new_zeros(2, 3), poses.new_tensor([[0., 1.]]).expand(2, -1),
        poses.new_zeros(2), clearance=.05, max_speed=.1, dt=1.)
    torch.testing.assert_close(target[0], poses.new_tensor([.2, .2, .4, .4, .4]))
    torch.testing.assert_close(offsets[0], poses.new_tensor([0., .1, .2, .3, .4]))
    torch.testing.assert_close(offsets[1], poses.new_tensor([0., 0., 0., .1, .1]))
    # Independent scalar oracle defines the largest feasible next offset.
    for env in range(2):
        value = 0.
        for tick in range(1, int(lengths[env])):
            value = min(float(target[env, tick]), value + .1)
            assert float(offsets[env, tick]) == pytest.approx(value)
    torch.testing.assert_close(fixed[:, 0], poses[:, 0])
    torch.testing.assert_close(fixed[..., [0, 2]], poses[..., [0, 2]])


def test_rotated_asymmetric_outer_frame_and_offset_wall_plane():
    poses = torch.tensor([[[1., 2., 0.], [1., 2., math.pi/2]]], dtype=torch.float64)
    bounds = poses.new_tensor([[[-.2, -.1], [.8, .3]]])
    _, _, target = wall_offset_curve(poses, torch.tensor([2]), bounds,
        poses.new_tensor([[0., 1., 0.]]), poses.new_tensor([[0., 1.]]),
        poses.new_tensor([.75]), clearance=.2, max_speed=.1, dt=.1)
    # First closest point y=1.9: gap=.15; rotated rear reaches y=1.8:gap=.05.
    torch.testing.assert_close(target, poses.new_tensor([[.05, .15]]))


def test_clear_path_has_exactly_zero_offset():
    poses = torch.tensor([[[0., 1., 0.], [1., 1., .4], [2., 1., .8]]])
    fixed, offsets, target = wall_offset_curve(poses, torch.tensor([3]),
        torch.tensor([[[-.3, -.2], [.3, .2]]]), torch.zeros(1, 3),
        torch.tensor([[0., 1.]]), torch.zeros(1), clearance=.05, max_speed=.05, dt=.02)
    torch.testing.assert_close(fixed, poses.double(), rtol=0, atol=0)
    assert not offsets.any() and not target.any()


@pytest.mark.parametrize('device', ['cpu', 'cuda'])
def test_installed_path_keeps_start_bounds_speed_and_does_not_query_scene(device):
    if device == 'cuda' and not torch.cuda.is_available():
        pytest.skip('CUDA unavailable')
    bank = BasePoseTrajectory(3, device, capacity=512,
        config=BaseTrajectoryConfig(linear_speed_m_s=.25, angular_speed_rad_s=.4))
    root = torch.zeros(3, 13, device=device); root[:, 1] = .15; root[:, 3] = 1
    body = root[:, None].clone()
    points = root.new_tensor([[[-.3, -.2, 0.], [.3, .2, 0.]]])
    fsm = SimpleNamespace(pull_base_trajectory=bank, dt=.02,
        pull_motion_points=points, pull_motion_body_indices=torch.tensor([0], device=device),
        hinge_world=root.new_zeros(3, 3), door_normal=root.new_tensor([[0., 1., 0.]]).expand(3, -1),
        pull_wall_front=root.new_zeros(3), pull_station_config=PullStationConfig(),
        fail=lambda r, c: pytest.fail('unexpected capacity rejection') if len(r) else None)
    # Deliberately no env, room, scene or model: none may be queried.
    state = dict(root_states=root, robot_body_state_w=body)
    rows = torch.tensor([2, 0], device=device)
    start = root.new_tensor([[0., .15, 0.], [0., .15, 0.]])
    route = root.new_tensor([[[.2, .15, .4]], [[.1, .15, -.3]]])
    original = BasePoseTrajectory(3, device, capacity=512, config=bank.config)
    original.install(rows, start, route, fsm.dt)
    bank.poses[1] = 7
    install_follow_wall_trajectory(fsm, state, rows, start, route)
    torch.testing.assert_close(bank.poses[rows, 0], start, rtol=0, atol=0)
    assert torch.equal(bank.length[rows], original.length[rows])
    torch.testing.assert_close(bank.poses[rows][..., [0, 2]], original.poses[rows][..., [0, 2]], rtol=0, atol=0)
    assert (bank.poses[1] == 7).all() and bank.length[1] == 0
    for row in rows.tolist():
        n = int(bank.length[row])
        path = bank.poses[row, :n]
        offset = path[:, 1] - .15
        assert (offset[1:] - offset[:-1] >= -1e-7).all()
        assert (offset[1:] - offset[:-1] <= .05 * .02 + 1e-7).all()
        assert (bank.velocities[row, :n, :2].norm(dim=-1) <= .30 + 2e-6).all()
        assert (bank.velocities[row, :n, 2].abs() <= .4 + 2e-6).all()
        assert offset[-1] > 0  # Initial deficit is allowed, without a new exit leg.
    assert bank.poses[2, int(bank.length[2])-1, 2].item() == pytest.approx(.4)


def test_invalid_offset_speed_is_rejected():
    for value in [0., -1., float('nan'), float('inf')]:
        with pytest.raises(ValueError):
            PullStationConfig(follow_wall_offset_speed_m_s=value)


@pytest.mark.parametrize('device', ['cpu', 'cuda'])
def test_batch_scan_matches_sequential_maximum_for_varied_lengths(device):
    if device == 'cuda' and not torch.cuda.is_available():
        pytest.skip('CUDA unavailable')
    rng = torch.Generator().manual_seed(24)
    required = torch.rand(17, 93, generator=rng, dtype=torch.float64).to(device) * .4
    poses = torch.zeros(17, 93, 3, dtype=torch.float64, device=device)
    poses[..., 1] = .25 - required
    lengths = torch.arange(17, device=device) * 4 + 1
    _, offsets, target = wall_offset_curve(poses, lengths,
        poses.new_tensor([[[-.2, -.2], [.2, .2]]]).expand(17, -1, -1),
        poses.new_zeros(17, 3), poses.new_tensor([[0., 1.]]).expand(17, -1),
        poses.new_zeros(17), clearance=.05, max_speed=.07, dt=.02)
    expected = torch.zeros_like(offsets)
    for tick in range(1, 93):
        value = torch.minimum(target[:, tick], expected[:, tick-1] + .07 * .02)
        expected[:, tick] = torch.where(tick < lengths, value, expected[:, tick-1])
    torch.testing.assert_close(offsets, expected, rtol=0, atol=2e-16)


@pytest.mark.parametrize('device', ['cpu', 'cuda'])
def test_monotone_base_path_holds_normal_peak_and_preserves_tangent_and_yaw(device):
    if device == 'cuda' and not torch.cuda.is_available():
        pytest.skip('CUDA unavailable')
    from gr00t.rl.auto_open.follow_wall_clearance import monotone_wall_path
    normal = torch.tensor([[.6, .8], [-.8, .6]], device=device, dtype=torch.float64)
    tangent = torch.stack((-normal[:, 1], normal[:, 0]), -1)
    distances = normal.new_tensor([[.5, .4, .45, .7, .6], [-.2, -.3, -.1, -.15, .1]])
    along = torch.arange(5, device=device, dtype=torch.float64)[None].expand(2, -1)
    xy = distances[..., None] * normal[:, None] + along[..., None] * tangent[:, None]
    poses = torch.cat((xy, along[..., None] / 10), -1)
    fixed = monotone_wall_path(poses, normal)
    torch.testing.assert_close((fixed[..., :2] * normal[:, None]).sum(-1), distances.cummax(1).values)
    torch.testing.assert_close((fixed[..., :2] * tangent[:, None]).sum(-1), along)
    torch.testing.assert_close(fixed[:, 0], poses[:, 0], rtol=0, atol=0)
    torch.testing.assert_close(fixed[..., 2], poses[..., 2], rtol=0, atol=0)
    # Removing the inward component never increases base translation speed.
    assert (fixed[:, 1:, :2].sub(fixed[:, :-1, :2]).norm(dim=-1)
            <= poses[:, 1:, :2].sub(poses[:, :-1, :2]).norm(dim=-1) + 1e-14).all()


@pytest.mark.parametrize('device', ['cpu', 'cuda'])
def test_clear_path_still_removes_inward_base_motion_before_extra_offset(device):
    if device == 'cuda' and not torch.cuda.is_available():
        pytest.skip('CUDA unavailable')
    bank = BasePoseTrajectory(1, device, capacity=256)
    root = torch.zeros(1, 13, device=device); root[:, 1] = 1.; root[:, 3] = 1.
    rows = torch.tensor([0], device=device)
    start = root.new_tensor([[0., 1., 0.]])
    route = root.new_tensor([[[.05, .9, .1], [.1, 1.05, .2], [.15, .95, .3]]])
    original = BasePoseTrajectory(1, device, capacity=256)
    original.install(rows, start, route, .02)
    fsm = SimpleNamespace(pull_base_trajectory=bank, dt=.02,
        pull_motion_points=root.new_tensor([[[-.2, -.2, 0.], [.2, .2, 0.]]]),
        pull_motion_body_indices=rows, hinge_world=root.new_zeros(1, 3),
        door_normal=root.new_tensor([[0., 1., 0.]]), pull_wall_front=root.new_zeros(1),
        pull_station_config=PullStationConfig())
    install_follow_wall_trajectory(fsm, dict(root_states=root, robot_body_state_w=root[:, None]),
        rows, start, route)
    torch.testing.assert_close(bank.poses[0, :, 1], original.poses[0, :, 1].cummax(0).values)
    torch.testing.assert_close(bank.poses[..., [0, 2]], original.poses[..., [0, 2]], rtol=0, atol=0)
    assert torch.equal(bank.length, original.length) and not fsm.pull_follow_wall_offset_max.any()
    n = int(bank.length[0])
    assert (bank.velocities[0, :n, 1] >= -1e-7).all()
