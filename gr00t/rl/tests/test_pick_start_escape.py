"""An inherited start may escape; new errors and unsafe endpoints may not."""
import pytest
import torch
from gr00t.rl.robot_control import pose_planning
from gr00t.rl.pick.grasp_clearance import path_clearance_with_escape
from gr00t.rl.tests.test_pick_batched_grasp_inverse import fake_inverse


@pytest.mark.parametrize("label", ["pregrasp", "lift", "approach_gaze", "axial_extension"])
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
        hold_physical_ready=torch.zeros(1, dtype=torch.bool),
        restart_motion_observation=lambda rows: None,
        fail=lambda rows, code: None,
    )
    planner = object.__new__(tensor_planning.TensorPickPlanningCoordinator)
    planner.carry_diagnostics = []
    planner._install_arm_path(fsm, {"root_states": p.new_zeros(1, 13), "dof_pos": p.new_zeros(1, 6)},
                              torch.tensor([0]), p, q, torch.tensor([2]), label=label)
    assert len(installed) == 1
    if label == "axial_extension":
        assert not seen  # insertion references bypass the publication IK gate
    else:
        assert seen["start_residual_fade_m"] == .05
        assert "feedback_ground_z" not in seen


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
    assert pose_planning.validate_pose_path(*args, start_residual_fade_m=.05)[0].all()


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
    assert bool(valid[0]) == (fault in (None, "large"))


@pytest.mark.parametrize("gaps, allowed, expected", [
    ([.001,.003,.005,.0061], True, True),
    ([.001,.0005,.005,.0061], True, True),
    ([.001,.003,.005,.0059], True, False),
    ([.001,.0055,.0045,.0061], True, True),
    ([-.001,.003,.005,.0061], True, True),
    ([.001,.003,.005,.0061], False, True),
    ([.0061,.0061,.001,.0061], True, True),
])
def test_close_start_can_leave_but_cannot_enter_or_finish_close(gaps, allowed, expected):
    p=torch.zeros(1,4,3);p[0,:,2]=torch.tensor([0,.01,.02,.03])
    valid=path_clearance_with_escape(torch.tensor([gaps]),p,torch.ones(1,4,dtype=torch.bool),
                                     allow_escape=torch.tensor([allowed]))
    assert bool(valid[0]) == expected


def test_external164_single_measured_hold_does_not_requalify_inverse(monkeypatch):
    # Extracted from external164's AXIAL_INSERT open_hold (first_bad_sample=0).
    p = torch.tensor([[[.5, 0., .5]]])
    q = p.new_tensor([[[1., 0., 0., 0.]]])
    root = p.new_zeros(1, 13); root[:, 3] = 1
    def solve(position, orientation, **kw):
        result = fake_inverse(position, orientation, **kw)
        result.position_error[:, 0] = .000179340897
        result.orientation_error[:, 0] = .000310220702
        return result
    monkeypatch.setattr(pose_planning, 'solve_pose_targets', solve)
    args = (p, q, torch.tensor([1]), root, p.new_zeros(1, 6), p.new_tensor([[-3., 3.]]*6))
    assert not pose_planning.validate_pose_path(*args)[0].all()
    valid, report = pose_planning.validate_pose_path(*args, start_residual_fade_m=.05)
    assert valid.all() and report['first_unreachable_sample'].item() == -1
    assert not report['static_reachable'].any()


def test_contact_allowance_expires_in_time_including_a_stationary_hold():
    from gr00t.rl.robot_control.path_acceptance import contact_departure
    gaps=torch.tensor([[-.001, -.003, -.002, .0061]])
    active=torch.ones_like(gaps,dtype=torch.bool)
    assert contact_departure(gaps,active,.3,endpoint_clearance_m=.006).all()
    # Same samples, slower control rate: overlap at t=1s is no longer allowed.
    assert not contact_departure(gaps,active,.5,endpoint_clearance_m=.006).any()
    assert not contact_departure(torch.full((1,51),-.001),torch.ones(1,51,dtype=torch.bool),.02).any()
    assert not contact_departure(torch.zeros(1,51),torch.ones(1,51,dtype=torch.bool),.02).any()
    for gaps in ([0., .001, 0., .0061], [.001, 0., .0061, .0061]):
        assert not contact_departure(torch.tensor([gaps]),active,.02).any()


def test_packed_contact_paths_use_original_time_and_cannot_inherit_virtual_starts():
    from gr00t.rl.robot_control.path_acceptance import packed_contact_departure
    p=torch.zeros(3,60,3)
    owner=torch.tensor([0,0,0,1,1,2,2,2])
    sample=torch.tensor([0,49,51,1,2,0,2,3])
    gaps=torch.tensor([-.001,-.003,.0061,-.001,.0061,-.001,.001,-.001])
    okay=packed_contact_departure(gaps,p,owner,sample,.02,endpoint_clearance_m=.006)
    assert okay[:3].all() and not okay[3] and not okay[-1]
    slowed_times=torch.arange(60)[None].expand(3,-1)*.04
    assert not packed_contact_departure(gaps,p,owner,sample,.02,sample_times_s=slowed_times)[1]
    sample[1]=50
    assert not packed_contact_departure(gaps,p,owner,sample,.02)[1]


@pytest.mark.parametrize('lower', [False, True])
def test_packed_paths_do_not_inherit_from_unqueried_virtual_start(lower):
    from gr00t.rl.robot_control.path_acceptance import packed_prefix_allowance
    p = torch.zeros(2, 3, 3); p[:, :, 0] = torch.tensor([0., .025, .1])
    q = torch.tensor([1., 0., 0., 0.]).expand(2, 3, 4)
    owner, sample = torch.tensor([0, 0, 0, 1, 1]), torch.tensor([0, 1, 2, 1, 2])
    values = torch.full((5,), -.02 if lower else .02)
    allowance = packed_prefix_allowance(values, .004, p, q, owner, sample, lower=lower)
    assert allowance[0] > allowance[1] > allowance[2] == 0
    assert (allowance[3:] == 0).all()


@pytest.mark.parametrize('bad', ['nan', 'new_collision'])
def test_inherited_contact_does_not_allow_new_path_faults(bad):
    p = torch.zeros(1, 4, 3); p[0, :, 0] = torch.tensor([0., .01, .02, .04])
    gap = torch.tensor([[-.001, .002, .004, .0061]])
    if bad == 'nan': gap[0, 0] = float('nan')
    if bad == 'new_collision': gap[0, -1] = -.001
    assert not path_clearance_with_escape(gap, p, torch.ones_like(gap, dtype=torch.bool)).any()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="GPU preset planner")
def test_deployed_preset_rejects_basket132_out_of_urdf_start_without_clipping():
    from types import SimpleNamespace
    from gr00t.rl.robot_control.arm_model import read_arm_joint_limits
    from gr00t.rl.robot_control.path_acceptance import physical_arm_margin, PHYSICAL_JOINT_TOLERANCE_RAD
    from gr00t.rl.pick.transfer import plan_preset_batch
    from gr00t.rl.utils.b2z1_asset import ROBOT_URDF
    bounds = torch.tensor(read_arm_joint_limits(ROBOT_URDF, margin_rad=0).copy(), dtype=torch.float32, device="cuda")
    planning = bounds + bounds.new_tensor([.001, -.001])
    start = bounds.mean(-1)[None]
    start[0, 3] = 1.5184592008590698  # Actual last post-step joint4, basket132.
    root = bounds.new_zeros(1, 13); root[:, 2] = .55; root[:, 3] = 1
    state = dict(root_states=root, arm_joint_positions=start)
    collision = SimpleNamespace(
        clearance=lambda geometry, roots, joints, **kw: torch.ones(roots.shape[:-1]),
        gripper_pose_clearance=lambda geometry, p, q, aperture, **kw: torch.ones(p.shape[:-1]))
    scene = SimpleNamespace(select=lambda rows: scene)
    goal = bounds.mean(-1)[None]
    commands, path, valid, _ = plan_preset_batch(
        state, goal, planning, collision, scene, .02,
        points=torch.zeros(1, 1, 3), mask=torch.ones(1, 1, dtype=torch.bool),
        aperture=bounds.new_zeros(1), carrying=False, capacity=4096, physical_limits=bounds)
    # The imported planner rejects endpoints beyond URDF +/-1e-6. Do not
    # silently keep the older collector's larger physical-stop allowance.
    assert not valid.any()
    torch.testing.assert_close(commands[:, 0], start.double(), rtol=0, atol=0)
    # The simulator's terminal stop tolerance remains a separate condition.
    env = SimpleNamespace(arm_joint_ids=torch.arange(6), hard_dof_pos_limits=bounds)
    margin = physical_arm_margin(env, {'dof_pos': start}, torch.tensor([0]))
    assert -PHYSICAL_JOINT_TOLERANCE_RAD < margin < 0
