"""Precomputed command paths cannot bypass the shared door inverse gate."""

from types import SimpleNamespace

import pytest
import torch

from gr00t.rl.auto_open import pose_planning
from gr00t.rl.auto_open.motion_targets import PaddedPathBank
from gr00t.rl.pick.stages import PickStage
from gr00t.rl.pick.tensor_planning import TensorPickPlanningCoordinator
from gr00t.rl.tests.test_pick_batched_grasp_inverse import fake_inverse

DEVICES = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])


def inputs(device):
    p = torch.zeros(3, 4, 3, device=device)
    p[..., 0] = torch.arange(4, device=device)
    q = p.new_tensor([1, 0, 0, 0]).expand(3, 4, 4).clone()
    roots = p.new_zeros(3, 4, 13)
    roots[..., 3] = 1
    roots[..., 0] = torch.arange(4, device=device)
    return p, q, torch.tensor([4, 3, 2], device=device), roots, p.new_zeros(3, 6), p.new_tensor([[-3, 3]] * 6)


@pytest.mark.parametrize("device", DEVICES)
def test_checks_interior_samples_and_ignores_padding(monkeypatch, device):
    args = inputs(device)
    seen = []

    def solve(p, q, **kw):
        seen.append(kw["base_position_world"].clone())
        r = fake_inverse(p, q, **kw)
        # All endpoints are reachable; an interior point of the first path is not.
        r.position_error[1, 2] = 0.014
        # Orientation failure alone must also prevent installation.
        r.orientation_error[5, 0] = 0.001
        return r

    monkeypatch.setattr(pose_planning, "solve_pose_targets", solve)
    args[0][2, 2:] = torch.nan
    valid, diag = pose_planning.validate_pose_path(*args)
    assert valid.tolist() == [False, False, True]
    assert diag["first_unreachable_sample"].tolist() == [1, 1, -1]
    assert diag["checked_samples"].tolist() == [4, 3, 2]
    assert torch.cat(seen)[:, 0].tolist() == [0, 1, 2, 3, 0, 1, 2, 0, 1]


@pytest.mark.parametrize("device", DEVICES)
def test_invalid_lengths_nonfinite_and_outside_limits_reject(monkeypatch, device):
    args = inputs(device)

    def solve(p, q, **kw):
        r = fake_inverse(p, q, **kw)
        r.arm_joint_positions[0, 0] = 4
        return r

    monkeypatch.setattr(pose_planning, "solve_pose_targets", solve)
    args[2][1] = 0
    args[1][2, 0] = torch.nan
    valid, diag = pose_planning.validate_pose_path(*args)
    assert not valid.any()
    assert diag["minimum_joint_margin_rad"][0] == -1
    assert diag["first_unreachable_sample"][0] == 0


@pytest.mark.parametrize("label", ["approach_gaze", "pregrasp", "open_hold", "axial_alignment",
                                    "axial_extension", "lift", "drop_recovery", "retry_approach_gaze"])
def test_failed_path_never_replaces_installed_commands(monkeypatch, label):
    p, q, lengths, roots, joints, limits = inputs("cpu")

    def solve(p, q, **kw):
        r = fake_inverse(p, q, **kw)
        r.position_error[1, 0] = 0.02
        return r

    monkeypatch.setattr(pose_planning, "solve_pose_targets", solve)
    fsm = SimpleNamespace(
        basket=object(),
        stage=torch.full((3,), int(PickStage.MOVE_TO_GRASP)),
        env=SimpleNamespace(arm_joint_ids=torch.arange(6), dof_pos_limits=limits),
        arm_path=PaddedPathBank(3, 4, "cpu"),
    )
    fsm.arm_path.positions.fill_(-99)
    failures = []

    def fail(rows, code):
        failures.append((rows.clone(), code))
        fsm.stage[rows] = int(PickStage.FAILURE)

    fsm.fail = fail
    planner = TensorPickPlanningCoordinator.__new__(TensorPickPlanningCoordinator)
    planner.carry_diagnostics = []
    before = p.clone()
    valid = planner._install_arm_path(
        fsm, {"root_states": roots[:, 0], "dof_pos": joints}, torch.arange(3), p, q,
        lengths, label=label, roots=roots,
    )
    assert valid.tolist() == [False, True, True]
    assert failures[0][0].tolist() == [0] and failures[0][1] == 17
    assert (fsm.arm_path.positions[0] == -99).all()
    torch.testing.assert_close(fsm.arm_path.positions[1:], p[1:])
    torch.testing.assert_close(p, before)  # Do not snap a continuous command to achieved FK.


@pytest.mark.parametrize("device", DEVICES)
def test_pregrasp_search_moves_unreachable_nominal_before_route_planning(monkeypatch, device):
    from gr00t.rl.pick.reachable_pregrasp import reachable_pregrasp_position

    p = torch.tensor([[.5, 0, .3]], device=device)
    q = p.new_tensor([[1, 0, 0, 0]])
    root = p.new_zeros(1, 13)
    root[:, 3] = 1
    limits = p.new_tensor([[-3, 3]] * 6)

    def solve(p, q, **kw):
        r = fake_inverse(p, q, **kw)
        r.position_error[:, 2] = torch.where(p[:, 2] < .329, .015, 0.)
        return r

    monkeypatch.setattr(pose_planning, "solve_pose_targets", solve)
    collision = SimpleNamespace(gripper_clearance=lambda scene,p,q,**kw:p.new_ones(p.shape[:-1]))
    target, diag = reachable_pregrasp_position(
        dict(root_states=root, arm_joint_positions=p.new_zeros(1, 6)), p, q,
        limits, collision, None,
    )
    torch.testing.assert_close(target, p + p.new_tensor([0, 0, .03]))
    assert diag["pregrasp_position_search_found"].all()
    assert not diag["pregrasp_candidate_reachable"][0, 0]


def test_low_lift_preserves_inherited_offset_but_rejects_growing_error(monkeypatch):
    p = torch.tensor([[[.5, 0, .1], [.5, 0, .2], [.5, 0, .3]]]).repeat(2, 1, 1)
    q = p.new_tensor([1, 0, 0, 0]).expand(2, 3, 4)
    root = p.new_zeros(2, 13)
    root[:, 3] = 1

    def solve(p, q, **kw):
        r = fake_inverse(p, q, **kw)
        r.position_error[:, 2] = p.new_tensor([.02, .01, 0, .02, .025, 0])
        return r

    monkeypatch.setattr(pose_planning, "solve_pose_targets", solve)
    valid, report = pose_planning.validate_pose_path(
        p, q, torch.tensor([3, 3]), root, p.new_zeros(2, 6), p.new_tensor([[-3, 3]] * 6),
        inherited_until_z=p.new_full((2,), .3),
    )
    assert valid.tolist() == [True, False]
    assert report["inherits_low_command_offset"].all()
    assert report["first_unreachable_sample"].tolist() == [-1, 1]


@pytest.mark.parametrize("device", DEVICES)
def test_low_insertion_feedback_defers_static_residual_without_waiving_high_points(monkeypatch, device):
    p, q, lengths, roots, joints, limits = inputs(device)
    p[..., 2] = .1
    p[1, 1, 2] = .3
    # Identical physical heights after shifting the world origin must behave identically.
    p += p.new_tensor([0, 0, 12])

    def solve(p, q, **kw):
        r = fake_inverse(p, q, **kw)
        r.position_error[:] = .05
        r.orientation_error[:] = .1
        return r

    monkeypatch.setattr(pose_planning, "solve_pose_targets", solve)
    valid, report = pose_planning.validate_pose_path(
        p, q, lengths, roots, joints, limits, feedback_ground_z=p.new_full((3,), 12),
    )
    assert valid.tolist() == [True, False, True]
    assert not report["static_reachable"].any()
    assert report["low_target_feedback_samples"].tolist() == [4, 2, 2]
    assert not pose_planning.validate_pose_path(p, q, lengths, roots, joints, limits)[0].any()


@pytest.mark.parametrize("label", ["axial_alignment", "axial_extension", "pregrasp"])
@pytest.mark.parametrize("basket", [False, True])
def test_feedback_policy_reaches_publication_only_for_external_insertion(monkeypatch, label, basket):
    p, q, lengths, roots, joints, limits = inputs("cpu")
    p[..., 2] = .1

    def solve(p, q, **kw):
        r = fake_inverse(p, q, **kw)
        r.position_error[:, 2] = .04
        return r

    monkeypatch.setattr(pose_planning, "solve_pose_targets", solve)
    fsm = SimpleNamespace(
        stage=torch.full((3,), int(PickStage.AXIAL_INSERT)),
        basket=object() if basket else None,
        command_compensation=SimpleNamespace(ground_z=torch.zeros(3)),
        env=SimpleNamespace(arm_joint_ids=torch.arange(6), dof_pos_limits=limits),
        arm_path=PaddedPathBank(3, 4, "cpu"),
    )
    fsm.fail = lambda rows, code: fsm.stage.__setitem__(rows, int(PickStage.FAILURE))
    planner = TensorPickPlanningCoordinator.__new__(TensorPickPlanningCoordinator)
    planner.carry_diagnostics = []
    valid = planner._install_arm_path(
        fsm, {"root_states": roots[:, 0], "dof_pos": joints}, torch.arange(3), p, q,
        lengths, label=label,
    )
    assert valid.tolist() == [not basket and label != "pregrasp"] * 3


def test_feedback_does_not_admit_nonfinite_inverse_or_joint_limit_violation(monkeypatch):
    p, q, lengths, roots, joints, limits = inputs("cpu")

    def solve(p, q, **kw):
        r = fake_inverse(p, q, **kw)
        r.position_error[0] = torch.nan
        r.arm_joint_positions[4, 0] = 4
        return r

    monkeypatch.setattr(pose_planning, "solve_pose_targets", solve)
    valid, _ = pose_planning.validate_pose_path(
        p, q, lengths, roots, joints, limits, feedback_ground_z=torch.zeros(3),
    )
    assert valid.tolist() == [False, False, True]


def test_descent_inherits_measured_start_residual_without_growing_it(monkeypatch):
    p = torch.tensor([[[.5, 0, .305], [.5, 0, .3025], [.5, 0, .29]]]).repeat(2, 1, 1)
    q = p.new_tensor([1, 0, 0, 0]).expand(2, 3, 4)
    root = p.new_zeros(2, 13)
    root[:, 3] = 1

    def solve(p, q, **kw):
        r = fake_inverse(p, q, **kw)
        r.position_error[:, 2] = p.new_tensor([.003, .001, .1, .003, .004, .1])
        r.orientation_error[:, 0] = p.new_tensor([.002, .0008, .2, .002, .003, .2])
        return r

    monkeypatch.setattr(pose_planning, "solve_pose_targets", solve)
    valid, report = pose_planning.validate_pose_path(
        p, q, torch.tensor([3, 3]), root, p.new_zeros(2, 6), p.new_tensor([[-3, 3]] * 6),
        feedback_ground_z=p.new_zeros(2),
    )
    assert valid.tolist() == [True, False]
    assert report["first_unreachable_sample"].tolist() == [-1, 1]


@pytest.mark.parametrize("device", DEVICES)
def test_four_mm_position_standard_applies_to_candidates_paths_and_pregrasp(monkeypatch, device):
    from gr00t.rl.pick.reachable_pregrasp import reachable_pregrasp_position

    p, q, lengths, roots, joints, limits = inputs(device)
    errors = p.new_tensor([.0016, .0039, .0041])
    residual = p.new_zeros(3, 4, 3)
    residual[..., 0] = errors[:, None]
    admissible = pose_planning.pose_target_admissible(residual, torch.zeros_like(residual), p)
    assert admissible[:, 0].tolist() == [True, True, False]

    def solve(p, q, **kw):
        r = fake_inverse(p, q, **kw)
        # Constant per-row errors, including padding-free path requests.
        r.position_error[:, 0] = torch.repeat_interleave(errors.double(), lengths.long())
        return r

    monkeypatch.setattr(pose_planning, "solve_pose_targets", solve)
    valid, diag = pose_planning.validate_pose_path(p, q, lengths, roots, joints, limits)
    assert valid.tolist() == [True, True, False]
    assert diag["static_reachable"].tolist() == [True, True, False]

    def staging_solve(p, q, **kw):
        r = fake_inverse(p, q, **kw)
        r.position_error[:, 0] = .0039
        return r

    monkeypatch.setattr(pose_planning, "solve_pose_targets", staging_solve)
    collision = SimpleNamespace(gripper_clearance=lambda scene,p,q,**kw:p.new_ones(p.shape[:-1]))
    nominal = p.new_tensor([[.5, 0, .4]])
    target, diag = reachable_pregrasp_position(
        dict(root_states=roots[:1, 0], arm_joint_positions=joints[:1]),
        nominal, q[:1, 0], limits, collision, None,
    )
    assert diag["pregrasp_position_search_found"].all()
    torch.testing.assert_close(target, nominal)
