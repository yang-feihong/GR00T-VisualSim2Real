"""Camera aiming, collision priority and single-solve approach contracts."""

import copy
from types import SimpleNamespace as NS

import pytest
import torch

from gr00t.rl.auto_open import approach_gaze as gaze
from gr00t.rl.auto_open import joint_trajectory as joint


@pytest.fixture
def gaze_request():
    roots = torch.zeros(1, 13, dtype=torch.float64)
    roots[:, 2] = .6
    roots[:, 3] = 1.
    target = roots.new_tensor([[1., .2, 1.]])
    env = NS(arm_joint_ids=torch.arange(6), dt=.02,
             dof_pos_limits=roots.new_tensor([[-torch.pi, torch.pi]] * 6))
    return NS(state={'root_states': roots}, env=env, start=roots.new_zeros(1, 3),
              task=gaze.approach_gaze_task(env, target, roots))


def path(gaze_request):
    base = gaze_request.start[:, None].expand(-1, 13, -1).clone()
    joints = base.new_tensor([[-1.5, 1.8, -.4, -1.1, .17, 0.]])[:, None].expand(-1, 13, -1).clone()
    return base, joints, torch.tensor([0]), base.new_zeros(1, 2)


def test_aim_has_finite_base_and_arm_gradients(gaze_request):
    base, joints, owners, anchor = path(gaze_request)
    base.requires_grad_()
    joints.requires_grad_()
    cost = gaze.gaze_cost(gaze_request, owners, base, joints, anchor).sum()
    gradients = torch.autograd.grad(cost, (base, joints))
    assert all(torch.isfinite(g).all() and g.abs().sum() > 0 for g in gradients)


def test_aim_is_invariant_to_world_origin_shift(gaze_request):
    base, joints, owners, anchor = path(gaze_request)
    expected = gaze.gaze_cost(gaze_request, owners, base, joints, anchor)
    shift = base.new_tensor([100., -70.])
    gaze_request.task['gaze_target_world'][:, :2] += shift
    actual = gaze.gaze_cost(gaze_request, owners, base, joints, anchor + shift)
    torch.testing.assert_close(actual, expected)


def test_aim_cone_releases_orientation_inside_tolerance(gaze_request):
    base, joints, owners, anchor = path(gaze_request)
    camera, axis = gaze.camera_path(gaze_request, owners, base, joints, anchor)
    gaze_request.task['gaze_target_world'] = camera[:, 0] + axis[:, 0]
    assert gaze.gaze_cost(gaze_request, owners, base, joints, anchor).max() < 1e-8
    gaze_request.task['gaze_target_world'] = camera[:, 0] - axis[:, 0]
    assert gaze.gaze_cost(gaze_request, owners, base, joints, anchor).min() > 1


def test_closed_form_seed_keeps_start_and_joint_limits(gaze_request):
    base, joints, owners, anchor = path(gaze_request)
    aimed = gaze.seed_gaze(gaze_request, owners, base, joints, anchor)
    torch.testing.assert_close(aimed[:, 0], joints[:, 0])
    limits = gaze_request.env.dof_pos_limits
    assert ((aimed >= limits[:, 0]) & (aimed <= limits[:, 1])).all()


def test_effective_mount_and_missing_row_use_correct_extrinsics(gaze_request):
    config = copy.deepcopy(gaze._nominal_camera_config())
    wrist = next(c for c in config['cameras'] if c['name'] == 'left_wrist_0_rgb')
    wrist['position'][0] += .02
    roots = gaze_request.state['root_states'].expand(2, -1)
    env = NS(approach_camera_configs={0: config})
    task = gaze.approach_gaze_task(env, torch.ones(2, 3), roots)
    offset, axis = gaze.camera_extrinsics(config, roots)
    torch.testing.assert_close(task['camera_offset_in_ee'][0], offset)
    torch.testing.assert_close(task['camera_optical_axis_in_ee'][0], axis)
    torch.testing.assert_close(task['camera_offset_in_ee'][1], gaze_request.task['camera_offset_in_ee'][0])
    assert not torch.equal(task['camera_offset_in_ee'][0], task['camera_offset_in_ee'][1])


def test_camera_transform_matches_pick_frame_convention(gaze_request):
    from gr00t.rl.pick.gaze import camera_mount_in_ee, wrist_mount
    reference = gaze_request.start
    offset, axis = gaze.camera_extrinsics({'cameras': [wrist_mount()]}, reference)
    expected_offset, expected_rotation = camera_mount_in_ee(reference)
    torch.testing.assert_close(offset, expected_offset)
    torch.testing.assert_close(axis, expected_rotation[:, 0])


def test_collision_priority_preserves_safe_progress_on_blocked_paths():
    primary = [torch.tensor([[[.1, .2]], [[.3, .4]]])]
    secondary = [torch.tensor([[[-1., 1.]], [[-1., 1.]]])]
    collision = [torch.tensor([[[1., 0.]], [[1., 0.]]])]
    result = gaze.collision_prioritized_gradients(primary, secondary, collision)[0]
    extra = result - primary[0]
    assert (extra[0] * collision[0][0]).sum() >= 0
    assert extra[0, 0, 1] > 0
    assert extra[0].norm() <= gaze.GAZE_GRADIENT_LIMIT + 1e-6
    assert extra[1, 0, 1] > 0
    assert (extra[1] * collision[0][1]).sum() >= 0


@pytest.mark.parametrize('accepted', [[False, True, True, True], [False] * 4])
def test_certified_selection_rejects_unsafe_but_keeps_slow_aimed_paths(monkeypatch, accepted):
    request = NS(start=torch.zeros(2, 3), env=NS(dt=.1, arm_joint_ids=torch.arange(6),
        dof_pos_limits=torch.tensor([[-3.,3.]]*6)))
    output = dict(length=torch.tensor([10, 15, 10, 50]),
                  poses=torch.zeros(4, 50, 3), commands=torch.zeros(4, 50, 6))
    monkeypatch.setattr(gaze, 'gaze_cost', lambda *args: torch.tensor([0., 1., 2., 0.]))
    diagnostics = {}
    certified = torch.tensor(accepted)
    chosen = gaze.select_certified_gaze(request, torch.zeros(4, dtype=torch.long),
                                        certified, output, diagnostics=diagnostics)
    assert diagnostics['certified'] == accepted == certified.tolist()
    assert diagnostics['selected'] == chosen.tolist()
    assert chosen.tolist() == ([False, False, False, True] if any(accepted) else [False] * 4)


@pytest.mark.parametrize('batch_size', [1, 4])
def test_approach_solves_each_environment_once(monkeypatch, batch_size):
    from gr00t.rl.auto_open import joint_trajectory_acceptance
    request = joint.JointRequest(NS(dt=.02), {}, None, NS(departure_start=torch.zeros(2, 3)),
        torch.ones(2, 1, 3), torch.ones(2, 1, dtype=torch.bool), 'approach',
        torch.zeros(2), torch.zeros(2, 6), torch.zeros(2, 6), capacity=16)
    calls = []

    def prepare(request):
        request.bank_mask = request.goal_mask.clone()

    def solve(request, active, *, iterations, recovery):
        calls.extend(active.tolist())
        assert iterations == 60 and not recovery
        n = len(active)
        poses, commands = torch.zeros(n, 1, 3, 3), torch.zeros(n, 1, 3, 6)
        return (poses, commands, torch.full((n, 1), 3),
                torch.ones(n, 1, dtype=torch.bool), torch.zeros(n, 1), {'iterations': iterations})

    def certify(request, poses, commands, length, owners):
        accepted = torch.ones(len(owners), dtype=torch.bool)
        return accepted, {'stages': [{'stage': 'body', 'valid': accepted}]}, dict(
            length=length, poses=poses, raw_commands=commands)

    monkeypatch.setattr(joint, 'prepare', prepare)
    monkeypatch.setattr(joint, 'optimize_joint', solve)
    monkeypatch.setattr(joint_trajectory_acceptance, 'certify', certify)
    result = joint.plan_joint_routes(request, environment_batch_size=batch_size)
    assert sorted(calls) == [0, 1]
    assert result.valid.all()


def test_heading_formula_matches_fk():
    from gr00t.rl.robot_control.kinematics import b2z1_gripper_pose_and_jacobian
    from gr00t.rl.utils.b2z1_asset import read_arm_mount

    generator = torch.Generator().manual_seed(17)
    q = torch.rand(64, 6, dtype=torch.float64, generator=generator) * 2 - 1
    roots = torch.zeros(64, 3, dtype=torch.float64)
    quat = torch.zeros(64, 4, dtype=torch.float64)
    quat[:, 3] = 1
    _, rotation, _ = b2z1_gripper_pose_and_jacobian(roots, quat, q)
    phi = read_arm_mount()[1] + q[:, 0]
    axis = rotation[:, :, 0]
    forward = axis[:, 0] * phi.cos() + axis[:, 1] * phi.sin()
    lateral = -axis[:, 0] * phi.sin() + axis[:, 1] * phi.cos()
    torch.testing.assert_close(forward, q[:, 1:4].sum(-1).cos() * q[:, 4].cos(),
                               atol=1e-7, rtol=1e-7)
    torch.testing.assert_close(lateral, q[:, 4].sin(), atol=1e-7, rtol=1e-7)


def test_posture_cost_and_vertical_gradients():
    import math

    request = NS(env=NS(dof_pos_limits=torch.tensor([[-3., 3.]] * 6, dtype=torch.float64),
                        arm_joint_ids=torch.arange(6)))
    natural = torch.zeros(1, 13, 6, dtype=torch.float64)
    twisted = natural.clone()
    twisted[..., 4] = 1.14
    assert gaze.posture_cost(request, natural).item() < gaze.posture_cost(request, twisted).item()
    near_limit = natural.clone()
    near_limit[..., 5] = 2.95  # Roll preserves forward direction but consumes joint reserve.
    assert gaze.posture_cost(request, near_limit).item() > gaze.posture_cost(request, natural).item()
    vertical = natural.clone()
    vertical[..., 1] = math.pi / 2
    vertical.requires_grad_()
    gradient = torch.autograd.grad(gaze.posture_cost(request, vertical).sum(), vertical)[0]
    assert torch.isfinite(gradient).all()
