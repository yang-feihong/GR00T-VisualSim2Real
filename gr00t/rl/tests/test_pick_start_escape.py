"""An inherited start may escape; new errors and unsafe endpoints may not."""
import pytest
import torch
from gr00t.rl.auto_open import pose_planning
from gr00t.rl.pick.grasp_clearance import path_clearance_with_escape
from gr00t.rl.tests.test_pick_batched_grasp_inverse import fake_inverse


@pytest.mark.parametrize("label", ["pregrasp", "lift", "drop_recovery", "axial_alignment", "axial_extension"])
def test_pick_stage_publication_preserves_continuous_start_rule(monkeypatch, label):
    from types import SimpleNamespace
    from gr00t.rl.pick import tensor_planning

    p = torch.tensor([[[.5, 0., .5], [.5, 0., .6]]])
    q = p.new_tensor([1., 0., 0., 0.]).expand(1, 2, 4)
    seen = {}
    def validate(*args, **options):
        seen.update(options)
        return torch.tensor([True]), {}
    monkeypatch.setattr(tensor_planning, "validate_pick_pose_path", validate)
    installed = []
    fsm = SimpleNamespace(
        stage=torch.zeros(1, dtype=torch.long), basket=None,
        env=SimpleNamespace(arm_joint_ids=list(range(6)), dof_pos_limits=p.new_tensor([[-3., 3.]]*6)),
        command_compensation=SimpleNamespace(ground_z=p.new_zeros(1)),
        arm_path=SimpleNamespace(install_tensor=lambda *args: installed.append(args)),
        fail=lambda rows, code: None,
    )
    planner = object.__new__(tensor_planning.TensorPickPlanningCoordinator)
    planner.carry_diagnostics = []
    planner._install_arm_path(fsm, {"root_states": p.new_zeros(1, 13), "dof_pos": p.new_zeros(1, 6)},
                              torch.tensor([0]), p, q, torch.tensor([2]), label=label)
    assert seen["start_residual_fade_m"] == .05
    assert len(installed) == 1
    assert ("feedback_ground_z" in seen) == label.startswith("axial_")


def test_start_angular_residual_retains_normal_inverse_precision(monkeypatch):
    p = torch.tensor([[[.5, 0., .5], [.5, 0., .50005], [.5, 0., .55]]])
    q = p.new_tensor([1., 0., 0., 0.]).expand(1, 3, 4)
    root = p.new_zeros(1, 13); root[:, 3] = 1
    def solve(position, orientation, **kw):
        result = fake_inverse(position, orientation, **kw)
        z = position[:, 2]
        result.orientation_error[:, 0] = torch.where(z < .50001, .00027,
                                                    torch.where(z < .501, .00032, 0.))
        return result
    monkeypatch.setattr(pose_planning, 'solve_pose_targets', solve)
    args = (p, q, torch.tensor([3]), root, p.new_zeros(1, 6), p.new_tensor([[-3., 3.]]*6))
    assert not pose_planning.validate_pose_path(*args)[0].all()
    assert pose_planning.validate_pose_path(*args, start_residual_fade_m=.05)[0].all()
    p[0, -1, 2] = .50005
    assert not pose_planning.validate_pose_path(*args, start_residual_fade_m=.05)[0].any()


@pytest.mark.parametrize("fault", [None, "growth", "late", "large", "joint"])
def test_start_inverse_residual_must_fade_and_endpoint_stays_strict(monkeypatch, fault):
    p = torch.tensor([[[.5, 0, .5], [.5, 0, .525], [.5, 0, .55], [.5, 0, .6]]])
    q = p.new_tensor([1, 0, 0, 0]).expand(1, 4, 4)
    root = p.new_zeros(1, 13);root[:, 3] = 1
    def solve(position, orientation, **kw):
        result = fake_inverse(position, orientation, **kw)
        distance = position[:, 2] - .5
        residual = (1-distance/.05).clamp(0,1)
        result.position_error[:, 0] = .005 * residual
        result.orientation_error[:, 0] = .01 * residual
        if fault == "growth":result.position_error[(distance > .02) & (distance < .03), 0] = .006
        if fault == "late":result.orientation_error[distance > .09, 0] = .001
        if fault == "large":result.position_error[distance < .001, 0] = .02
        if fault == "joint":result.arm_joint_positions[:, 0] = 4
        return result
    monkeypatch.setattr(pose_planning, "solve_pose_targets", solve)
    args=(p,q,torch.tensor([4]),root,p.new_zeros(1,6),p.new_tensor([[-3,3]]*6))
    assert not pose_planning.validate_pose_path(*args)[0].all()
    valid,_=pose_planning.validate_pose_path(*args,start_residual_fade_m=.05)
    assert bool(valid[0]) == (fault is None)


@pytest.mark.parametrize("gaps, allowed, expected", [
    ([.001,.003,.005,.0061], True, True),
    ([.001,.0005,.005,.0061], True, False),
    ([.001,.003,.005,.0059], True, False),
    ([.001,.0055,.0045,.0061], True, False),
    ([-.001,.003,.005,.0061], True, False),
    ([.001,.003,.005,.0061], False, False),
    ([.0061,.0061,.001,.0061], True, False),
])
def test_close_start_can_leave_but_cannot_enter_or_finish_close(gaps, allowed, expected):
    p=torch.zeros(1,4,3);p[0,:,2]=torch.tensor([0,.01,.02,.03])
    valid=path_clearance_with_escape(torch.tensor([gaps]),p,torch.ones(1,4,dtype=torch.bool),
                                     allow_escape=torch.tensor([allowed]))
    assert bool(valid[0]) == expected
