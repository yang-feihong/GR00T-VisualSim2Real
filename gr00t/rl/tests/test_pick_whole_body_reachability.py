"""Whole-body hypotheses cannot relax pose gates or switch bodies per sample."""

import torch

from gr00t.rl.robot_control.precision import planning_tensor, command_tensor
from gr00t.rl.robot_control import pose_planning
from gr00t.rl.pick.whole_body_reachability import descent_root_paths, validate_pick_pose_path
from gr00t.rl.tests.test_pick_batched_grasp_inverse import fake_inverse


def scene():
    p = torch.tensor([[[.5, 0, .36], [.5, 0, .31], [.5, 0, .11]]])
    q = p.new_tensor([1, 0, 0, 0]).expand(1, 3, 4)
    root = p.new_zeros(1, 13)
    root[:, 2:4] = p.new_tensor([.50, 1.])
    return p, q, torch.tensor([3]), root, p.new_zeros(1, 6), p.new_tensor([[-3, 3]] * 6)


def test_forecasts_start_at_measured_body_and_are_bounded_and_continuous():
    p, _, _, root, _, _ = scene()
    p = p[:, :1] + torch.linspace(0, 1, 101)[None, :, None] * (p[:, -1:] - p[:, :1])
    forecast = descent_root_paths(p, root, p.new_zeros(1))
    torch.testing.assert_close(forecast[:, :, 0], planning_tensor(root[:, None].expand(-1, 12, -1)))
    assert (forecast[..., :2] == root[:, None, None, :2]).all()
    assert forecast[..., 2].min() >= .4 - 1e-6
    assert forecast[..., 2].diff(dim=-1).abs().max() < .003
    assert torch.acos(forecast[..., 3].clamp(-1, 1)).max() * 2 <= .17001


def test_crouch_rescues_descent_with_unchanged_high_pose_precision(monkeypatch):
    args = scene()

    def solve(p, q, **kw):
        result = fake_inverse(p, q, **kw)
        blocked = (p[:, 2] < .32) & (kw['base_position_world'][:, 2] > .48)
        result.position_error[blocked, 2] = .02
        return result

    monkeypatch.setattr(pose_planning, 'solve_pose_targets', solve)
    assert not pose_planning.validate_pose_path(*args, feedback_ground_z=torch.zeros(1))[0].any()
    ok, d = validate_pick_pose_path(*args, feedback_ground_z=torch.zeros(1))
    assert ok.all() and not d['fixed_body_reachable'].any()
    assert d['descent_body_forecast_index'][0] >= 0
    assert d['max_position_error_m'][0] == 0
    assert not validate_pick_pose_path(*args)[0].any()


def test_samples_cannot_choose_incompatible_body_responses(monkeypatch):
    args = scene()
    # Both test points remain above the feedback threshold.
    args[0][0, -1, 2] = .301
    def solve(p, q, **kw):
        r = fake_inverse(p, q, **kw)
        z = kw['base_position_world'][:, 2]
        # Middle needs a deep crouch; endpoint instead needs an almost fixed body.
        bad = ((p[:, 2] < .32) & (p[:, 2] > .305) & (z > .455)) | ((p[:, 2] <= .305) & (z < .485))
        r.position_error[bad, 0] = .02
        return r

    monkeypatch.setattr(pose_planning, 'solve_pose_targets', solve)
    assert not validate_pick_pose_path(*args, feedback_ground_z=torch.zeros(1),
                                       descent_target_z=torch.tensor([.1]))[0].any()


def test_forecast_cannot_waive_high_pose_or_joint_failure(monkeypatch):
    args = scene()
    def solve(p, q, **kw):
        r = fake_inverse(p, q, **kw)
        r.position_error[p[:, 2] > .3, 0] = .00401
        r.arm_joint_positions[:, 0] = 4
        return r

    monkeypatch.setattr(pose_planning, 'solve_pose_targets', solve)
    assert not validate_pick_pose_path(*args, feedback_ground_z=torch.zeros(1))[0].any()


def test_low_lift_checks_physical_path_without_snapping_published_commands(monkeypatch):
    p, q, lengths, root, joints, limits = scene()
    physical = p.flip(1).clone()
    command = physical.clone()
    command[0, 0, 2] -= .03
    before = command.clone()
    seen = []

    def solve(p, q, **kw):
        seen.append(p.clone())
        r = fake_inverse(p, q, **kw)
        # The calibrated command is outside the static workspace; the physical
        # reference can be tracked and must remain the object-lift reference.
        r.position_error[p[:, 2] < .10, 2] = .08
        return r

    monkeypatch.setattr(pose_planning, 'solve_pose_targets', solve)
    ok, d = validate_pick_pose_path(command, q, lengths, root, joints, limits,
                                   inherited_until_z=torch.tensor([.3]),
                                   physical_positions=physical)
    assert ok.all() and d['validates_physical_reference'].all()
    assert torch.cat(seen)[:, 2].min() >= .11 - 1e-6
    torch.testing.assert_close(command, before)
    command[0, 0, 0] = torch.nan
    assert not validate_pick_pose_path(command, q, lengths, root, joints, limits,
                                       inherited_until_z=torch.tensor([.3]),
                                       physical_positions=physical)[0].any()


def test_inherited_rotation_must_decrease_and_disappear_by_30cm(monkeypatch):
    p = torch.tensor([[[0, 0, .1], [0, 0, .2], [0, 0, .3]]]).repeat(3, 1, 1)
    q = p.new_tensor([1, 0, 0, 0]).expand(3, 3, 4)
    root = p.new_zeros(3, 13)
    root[:, 3] = 1
    def solve(p, q, **kw):
        r = fake_inverse(p, q, **kw)
        r.orientation_error[:, 0] = p.new_tensor([.01, .004, 0, .01, .008, 0, .01, .004, .001])
        return r
    monkeypatch.setattr(pose_planning, 'solve_pose_targets', solve)
    ok, _ = pose_planning.validate_pose_path(
        p, q, torch.tensor([3, 3, 3]), root, p.new_zeros(3, 6), p.new_tensor([[-3, 3]] * 6),
        inherited_until_z=p.new_full((3,), .3),
    )
    assert ok.tolist() == [True, False, False]
