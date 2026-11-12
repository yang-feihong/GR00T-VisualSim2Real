"""Continuous commanded lift, full drop recovery, and a single workflow retry."""

from types import SimpleNamespace

import pytest
import torch

from gr00t.rl.robot_control.execution import TensorCommandBuffers
from gr00t.rl.robot_control.motion_math import _euler_xyz_quat
from gr00t.rl.pick.lift import plan_continuous_lift
from gr00t.rl.pick.stages import PickStage, stage_definitions
from gr00t.rl.pick.tensor_fsm import TensorPickFSM
from gr00t.rl.pick.tensor_planning import TensorPickPlanningCoordinator
from gr00t.rl.tests.test_pick_grasp_rules import boxes
from gr00t.rl.tests.test_pick_tensor_fsm import batch


@pytest.mark.parametrize("device", ["cpu"] + (["cuda"] if torch.cuda.is_available() else []))
def test_basket_lift_first_rises_then_smoothly_moves_toward_mount(device):
    from gr00t.rl.pick.lift import vertical_command_path

    start = torch.tensor([[0.2, -0.2, 0.75]], device=device)
    q = torch.tensor([[1.0, 0.0, 0.0, 0.0]], device=device)
    end_xy = start[:, :2] + start.new_tensor([0.03, 0.04])
    (p, rotations, length), reference, _ = vertical_command_path(
        start, start, q, start[:, 2] + 0.112, 0.02, end_xy=end_xy
    )
    n = int(length[0])
    torch.testing.assert_close(p[:, 0], start)
    torch.testing.assert_close(p[:, n - 1, :2], end_xy)
    early = reference[0, :, 2] <= start[0, 2] + 0.04
    torch.testing.assert_close(p[0, early, :2], start[0, :2].expand(int(early.sum()), -1))
    assert torch.diff(p[0, :n, 2]).min() >= 0
    assert (torch.diff(p[0, :n], dim=0).norm(dim=-1) / 0.02).max() <= 0.05001
    torch.testing.assert_close(rotations, q[:, None].expand_as(rotations))


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_lift_starts_at_published_target_and_releases_bias_by_30cm(device):
    actual = torch.tensor([[0.6, 0, 0.108], [0.7, 0.2, 1.05], [0.6, 0, 3.108]], device=device)
    physical = actual.clone()
    physical[:, 2] -= 0.001
    command = physical.clone()
    command[:, 2] -= command.new_tensor([0.024, 0, 0.024])
    q = command.new_tensor([[1, 0, 0, 0]]).expand(3, -1)
    obj = command.new_zeros(3, 13)
    obj[:, :3] = actual - command.new_tensor([0, 0, 0.1])
    obj[:, 3] = 1
    ground = command.new_tensor([0, 0, 3.0])
    path, reference, d = plan_continuous_lift(
        dict(ee_pos=actual, object_state=obj), command, physical, q, ground, 0.02
    )
    p, orn, lengths = path
    torch.testing.assert_close(p[:, 0], command)
    assert not torch.allclose(p[0, 0], actual[0])
    for row in range(3):
        n = int(lengths[row])
        points = p[row, :n]
        assert (points[1:, 2] >= points[:-1, 2]).all()
        assert (points[1:] - points[:-1]).norm(dim=-1).max() <= 0.001001
        torch.testing.assert_close(points[:, :2], command[row, :2].expand(n, -1))
        above = reference[row, :n, 2] >= ground[row] + 0.30
        torch.testing.assert_close(points[above], reference[row, :n][above])
        assert d["end_ee_world"][row, 2] - ground[row] >= 0.30
        assert d["target_object_height_world_m"][row] - ground[row] >= 0.30
        assert d["target_object_height_world_m"][row] - obj[row, 2] >= 0.10
        torch.testing.assert_close(orn[row, :n], q[row].expand(n, -1))


def setup_lift(monkeypatch, count=1, basket=False):
    env, controls, state = batch(monkeypatch, count=count)
    if basket:
        state["distractor_states"] = torch.empty(count, 0, 13)
        for control in controls:
            control.basket = SimpleNamespace(
                boxes=torch.tensor([[[0.0, 0, 0.2]] * 8]),
                floor_lower=torch.tensor([-2.0, -2.0, 0.0]),
                floor_upper=torch.tensor([2.0, 2.0, 0.2]),
            )
            control.object_support_points = boxes([[0.12, 0.06, 0.04]], "cpu")[0]
    fsm = TensorPickFSM(env, controls)
    planner = TensorPickPlanningCoordinator(controls)
    fsm.stage.fill_(int(PickStage.LIFT_OBJECT))
    fsm.command_compensation.intended[:] = state["ee_pos"]
    fsm.last_ee_command_world[:] = state["ee_pos"] - state["ee_pos"].new_tensor([0, 0, 0.025])
    planner.plan_lift(fsm, state, fsm.rows)
    return env, controls, state, fsm, planner


def mock_retreat_scene(monkeypatch, planner):
    from gr00t.rl.pick import drop_recovery

    scene = SimpleNamespace(select=lambda rows: scene)
    factory = SimpleNamespace(update=lambda live: scene, with_target=lambda live: (scene, None))
    planner.external_geometry = planner.basket_geometry = factory
    monkeypatch.setattr(planner, '_external_scene_geometry', lambda *a: scene)
    monkeypatch.setattr(planner.controllers[0].collision, 'gripper_clearance',
                        lambda geometry, p, q, **kw: p.new_full(p.shape[:-1], .02), raising=False)
    monkeypatch.setattr(drop_recovery, 'validate_pick_pose_path',
                        lambda p, q, n, *a, **kw: (torch.ones_like(n, dtype=torch.bool), {}))


def test_lift_does_not_apply_height_feedback_or_jump_to_measured_state(monkeypatch):
    env, _, state, fsm, _ = setup_lift(monkeypatch)
    command = fsm.last_ee_command_world.clone()

    def forbidden(*a, **k):
        pytest.fail("Lift must execute the precomputed command without feedback")

    monkeypatch.setattr(fsm.command_compensation, "apply", forbidden)
    buffers = TensorCommandBuffers.from_env(env)
    fsm.command(state, buffers)
    torch.testing.assert_close(fsm.last_ee_command_world, command)
    assert not buffers.arm_joint_mode.any()


@pytest.mark.parametrize("basket", [False, True])
def test_first_drop_recovers_and_second_drop_fails_without_another_retry(monkeypatch, basket):
    _, _, state, fsm, planner = setup_lift(monkeypatch, basket=basket)
    state["object_state"][:, 0] += 0.05
    for _ in range(10):
        events = fsm.advance(state)
    assert fsm.stage.tolist() == [int(PickStage.RECOVER_DROPPED_OBJECT)]
    assert fsm.workflow_retries.tolist() == [1] and fsm.failure_code.tolist() == [0]
    assert events["recover_dropped_object_plan"].tolist() == [0]
    previous = fsm.last_ee_command_world.clone()
    mock_retreat_scene(monkeypatch, planner)
    planner.plan_events(fsm, state, events)
    torch.testing.assert_close(fsm.arm_path.positions[:, 0], previous)
    # A subsequent full attempt gets no second workflow restart.
    fsm.stage.fill_(int(PickStage.LIFT_OBJECT))
    fsm.drop_steps.zero_()
    for _ in range(10):
        fsm.advance(state)
    assert fsm.stage.tolist() == [int(PickStage.FAILURE)]
    assert fsm.failure_code.tolist() == [3] and fsm.workflow_retries.tolist() == [1]


@pytest.mark.parametrize("basket", [False, True])
def test_recovery_waits_for_actual_arm_height_and_object_stability(monkeypatch, basket):
    _, _, state, fsm, planner = setup_lift(monkeypatch, basket=basket)
    fsm.workflow_retries[:] = 1
    fsm.transition(fsm.rows, PickStage.RECOVER_DROPPED_OBJECT)
    mock_retreat_scene(monkeypatch, planner)
    planner.plan_drop_recovery(fsm, state, fsm.rows)
    fsm.arm_path.index[:] = fsm.arm_path.length - 1
    state["ee_pos"] = fsm.arm_path.positions[fsm.rows, fsm.arm_path.index].clone()
    state["dof_pos"][:, fsm.env.gripper_joint_ids] = -fsm.axial_open_angle[:, None]
    # The object continues moving: completed arm commands are insufficient.
    for i in range(40):
        state["object_state"][:, 0] += 0.006
        events = fsm.advance(state)
    assert fsm.stage.tolist() == [int(PickStage.RECOVER_DROPPED_OBJECT)]
    next_event = "move_to_grasp_plan" if basket else "approach_object_plan"
    for _ in range(65):
        events = fsm.advance(state)
        if len(events.get(next_event, [])):
            break
    expected = PickStage.MOVE_TO_GRASP if basket else PickStage.APPROACH_OBJECT
    assert fsm.stage.tolist() == [int(expected)]
    assert events[next_event].tolist() == [0]


def test_retry_reclassifies_current_pose_and_recomputes_station_and_gaze(monkeypatch):
    from gr00t.rl.pick import tensor_planning

    env, controls, state = batch(monkeypatch, count=1)
    controls[0].object_support_points = boxes([[0.12, 0.06, 0.04]], "cpu")[0]
    controls[0].collision.base_outline_points = torch.tensor([[0.4, 0.2, 0], [0.4, -0.2, 0]])
    fsm = TensorPickFSM(env, controls)
    planner = TensorPickPlanningCoordinator(controls)
    fsm.workflow_retries[:] = 1
    state["object_state"][:, :3] = torch.tensor([[1.0, 0.2, 0.06]])
    state["object_state"][:, 3:7] = _euler_xyz_quat(torch.tensor([[0.0, torch.pi / 2, 0.0]]))
    scene = SimpleNamespace(select=lambda rows: scene)
    planner.carry_geometry = scene
    monkeypatch.setattr(planner, "_external_scene_geometry", lambda *a: scene)
    observed = []

    def gaze(roots, joints, target, *a, **k):
        observed.append(target.clone())
        p = state["ee_pos"][:, None].expand(-1, roots.shape[1], -1)
        q = state["ee_orn"][:, None].expand(-1, roots.shape[1], -1)
        return p, q, {"valid": torch.ones(1, dtype=torch.bool)}

    monkeypatch.setattr(tensor_planning, "plan_approach_gaze_batch", gaze)
    planner.plan_retry_approach(fsm, state, fsm.rows)
    torch.testing.assert_close(observed[0], state["object_state"][:, :3])
    torch.testing.assert_close(fsm.target, state["object_state"][:, :3])
    planner.finish_diagnostics()
    d = controls[0].planning_diagnostics["retry_approach"]
    assert not d["direction_sensitive"] and d["top_allowed"]
    assert d["workflow_retry"] == 1
    assert abs(float(fsm.support_z[0])) < 1e-6
    assert fsm.base_path.length[0] > 0


def test_successful_lift_goes_directly_to_retention_then_success_without_side_move(monkeypatch):
    _, _, state, fsm, _ = setup_lift(monkeypatch)
    before = state["ee_pos"].clone()
    fsm.arm_path.index[:] = fsm.arm_path.length - 1
    state["ee_pos"] = fsm.arm_path.positions[fsm.rows, fsm.arm_path.index].clone()
    state["object_state"][:, 2] += state["ee_pos"][:, 2] - before[:, 2]
    state["object_finger_forces"].fill_(2.0)
    state["object_finger_contact_points"] = (
        state["object_state"][:, None, :3].expand(-1, 2, -1).clone()
    )
    state["object_finger_contact_points"][:, 0, 2] -= 0.02
    state["object_finger_contact_points"][:, 1, 2] += 0.02
    for _ in range(110):
        fsm.advance(state)
        if fsm.stage[0] == int(PickStage.SUCCESS):
            break
    assert fsm.stage.tolist() == [int(PickStage.SUCCESS)]
    assert not hasattr(PickStage, "WITHDRAW_WITH_OBJECT")
    assert (
        stage_definitions(basket=False)[1][PickStage.LIFT_OBJECT].successors[0]
        == PickStage.VERIFY_RETENTION
    )


def test_dataset_counts_success_after_retry_from_the_new_grasp_height():
    from gr00t.rl.pick.dataset import pick_acceptance_reasons
    from gr00t.rl.tests.test_pick_collection import dataset_record

    record = dataset_record(frames=70)
    record["stages"] = (
        ["LIFT_OBJECT"] * 3
        + ["RECOVER_DROPPED_OBJECT"] * 3
        + ["APPROACH_OBJECT"] * 3
        + ["LIFT_OBJECT"] * 11
        + ["VERIFY_RETENTION"] * 50
    )
    record["pre"]["object_state"][:, 2] = 1.02
    record["pre"]["object_state"][9:, 2] = 0.01
    record["post"]["object_state"][:, 2] = 0.32
    record["post"]["ee_pos"][:, 2] = 0.43
    summary = {"success": True, "workflow_retries": 1}
    assert not pick_acceptance_reasons(record, summary, {"accepted": True})
    record["post"]["object_state"][-1, 2] = 0.08
    assert "actual_object_net_lift_below_0.09m" in pick_acceptance_reasons(
        record, summary, {"accepted": True}
    )


def test_low_drop_recovery_raises_to_30cm_from_command_and_waits_for_actual_pose(monkeypatch):
    _, _, state, fsm, planner = setup_lift(monkeypatch)
    fsm.workflow_retries[:] = 1
    fsm.last_ee_command_world[:, 2] = 0.08
    state["ee_pos"][:, 2] = 0.11
    fsm.transition(fsm.rows, PickStage.RECOVER_DROPPED_OBJECT)
    mock_retreat_scene(monkeypatch, planner)
    planner.plan_drop_recovery(fsm, state, fsm.rows)
    assert fsm.arm_path.positions[0, 0, 2] == pytest.approx(0.08)
    end = int(fsm.arm_path.length[0]) - 1
    assert fsm.arm_path.positions[0, end, 2] >= 0.315 - 1e-6
    fsm.arm_path.index[:] = end
    for _ in range(60):
        fsm.advance(state)
    assert fsm.stage.tolist() == [int(PickStage.RECOVER_DROPPED_OBJECT)]


@pytest.mark.parametrize("basket", [False, True])
@pytest.mark.parametrize("height,clearance,expected_retry", [(.329, .01, True), (.299, .01, False), (.329, .005, False)])
def test_safe_recovery_does_not_require_arbitrary_endpoint_precision(monkeypatch, basket, height, clearance, expected_retry):
    _, _, state, fsm, planner = setup_lift(monkeypatch, basket=basket)
    fsm.workflow_retries[:] = 1
    fsm.transition(fsm.rows, PickStage.RECOVER_DROPPED_OBJECT)
    mock_retreat_scene(monkeypatch, planner)
    planner.plan_drop_recovery(fsm, state, fsm.rows)
    fsm.arm_path.index[:] = fsm.arm_path.length - 1
    state['ee_pos'] = fsm.arm_path.positions[fsm.rows, fsm.arm_path.index].clone()
    # A low recovery endpoint is nominally 315mm; safe measured overshoot is
    # common after releasing the inherited low command compensation.
    fsm.arm_path.positions[:, :, 2] = .315
    state['ee_pos'][:, 2] = height
    state['dof_pos'][:, fsm.env.gripper_joint_ids] = -fsm.axial_open_angle[:, None]
    fsm.recovery_clearance_query = lambda fsm, state, rows: state['ee_pos'].new_full((len(rows),), clearance)
    for _ in range(80):
        fsm.advance(state)
        if fsm.stage[0] != int(PickStage.RECOVER_DROPPED_OBJECT):
            break
    expected = (PickStage.MOVE_TO_GRASP if basket else PickStage.APPROACH_OBJECT) if expected_retry else PickStage.RECOVER_DROPPED_OBJECT
    assert fsm.stage.tolist() == [int(expected)]


def test_basket_retry_replans_current_pose_without_base_approach(monkeypatch):
    from gr00t.rl.pick import tensor_planning
    from gr00t.rl.pick.grasp_rules import placement_profile

    env, controls, state, fsm, planner = setup_lift(monkeypatch, basket=True)
    fsm.workflow_retries[:] = 1
    fsm.stage.fill_(int(PickStage.MOVE_TO_GRASP))
    fsm.stage_entry_from.fill_(int(PickStage.RECOVER_DROPPED_OBJECT))
    fsm.grasp_retries[:] = 2
    fsm.axial_phase[:] = 2
    fsm.axial_motion_started[:] = True
    state["object_state"][:, :3] = torch.tensor([[0.1, 0.02, 0.8]])
    state["object_state"][:, 3:7] = _euler_xyz_quat(torch.tensor([[0.0, torch.pi / 2, 0.0]]))
    scene = SimpleNamespace(select=lambda rows: scene)
    planner.basket_geometry = SimpleNamespace(
        update=lambda live: scene, with_target=lambda live: (scene, None)
    )
    observed = []

    def replan(local, points, mask, ground, *a, **kw):
        assert kw["force_top_down"]
        profile = placement_profile(
            points, mask, local["object_state"][:, :3], local["object_state"][:, 3:7], ground
        )
        observed.append(profile)
        return (
            local["ee_pos"][:, None],
            local["ee_orn"][:, None],
            torch.ones(1, dtype=torch.long),
        ), {"selected": torch.zeros(1), "pregrasp_orientation_world_wxyz": local["ee_orn"]}

    def forbidden(*a, **kw):
        pytest.fail("Basket retry must not calculate a walking approach")

    monkeypatch.setattr(tensor_planning, "plan_rule_grasp", replan)
    monkeypatch.setattr(tensor_planning, "approach_station", forbidden)
    planner.plan_move_to_grasp(fsm, state, fsm.rows)
    assert not observed[0]["direction_sensitive"].item()
    torch.testing.assert_close(fsm.target, state["object_state"][:, :3])
    assert fsm.grasp_retries.tolist() == [0] and fsm.workflow_retries.tolist() == [1]
    assert not fsm.axial_motion_started.any() and not fsm.axial_phase.any()
    fsm.command(state, TensorCommandBuffers.from_env(env))


@pytest.mark.parametrize("retry", [0, 1])
def test_lift_meets_initial_and_seated_height_without_reusing_old_retry_origin(monkeypatch, retry):
    _, _, state, fsm, planner = setup_lift(monkeypatch)
    seated = state["object_state"][:, 2].clone()
    fsm.initial_object_z[:] = seated + 0.04
    fsm.workflow_retries.fill_(retry)
    planner.plan_lift(fsm, state, fsm.rows)
    expected_origin = seated if retry else seated + 0.04
    torch.testing.assert_close(fsm.initial_object_z, expected_origin)
    diagnostics = planner.carry_diagnostics[-1][-1]
    torch.testing.assert_close(diagnostics["acceptance_lift_origin_world_z_m"], expected_origin)
    assert (diagnostics["target_object_height_world_m"] >= expected_origin + 0.10).all()
    torch.testing.assert_close(fsm.arm_path.positions[:, 0], fsm.last_ee_command_world)


def test_recovery_does_not_retry_until_measured_gripper_is_clear(monkeypatch):
    _, _, state, fsm, planner = setup_lift(monkeypatch, basket=True)
    mock_retreat_scene(monkeypatch, planner)
    fsm.workflow_retries[:] = 1
    fsm.transition(fsm.rows, PickStage.RECOVER_DROPPED_OBJECT)
    planner.plan_drop_recovery(fsm, state, fsm.rows)
    fsm.arm_path.index[:] = fsm.arm_path.length - 1
    state['ee_pos'] = fsm.arm_path.positions[fsm.rows, fsm.arm_path.index].clone()
    state['dof_pos'][:, fsm.env.gripper_joint_ids] = -fsm.axial_open_angle[:, None]
    fsm.recovery_clearance_query = lambda fsm, state, rows: state['ee_pos'].new_zeros(len(rows))
    retreat_events = []
    for _ in range(60):
        events = fsm.advance(state)
        retreat_events.extend(events.get('recover_dropped_object_plan', []).tolist())
    assert retreat_events and set(retreat_events) == {0}
    assert fsm.workflow_retries.tolist() == [1]
    assert fsm.stage.tolist() == [int(PickStage.RECOVER_DROPPED_OBJECT)]
    fsm.recovery_clearance_query = (
        lambda fsm, state, rows: state['ee_pos'].new_full((len(rows),), .01)
    )
    for _ in range(30):
        fsm.advance(state)
        if fsm.stage[0] != int(PickStage.RECOVER_DROPPED_OBJECT):
            break
    assert fsm.stage.tolist() == [int(PickStage.MOVE_TO_GRASP)]


def test_external_insertion_refreshes_support_height_after_target_falls(monkeypatch):
    from gr00t.rl.pick import tensor_planning
    from gr00t.rl.tests.test_pick_tensor_fsm import mock_insertion_geometry

    env, controls, state = batch(monkeypatch, count=1)
    controls[0].object_support_points = boxes([[.06, .06, .04]], 'cpu')[0]
    fsm = TensorPickFSM(env, controls)
    planner = TensorPickPlanningCoordinator(controls)
    mock_insertion_geometry(monkeypatch, planner)
    original = tensor_planning.plan_straight_insertion
    captured = []

    def insertion(local, *args, **kw):
        captured.append(local['support_z'].clone())
        return original(local, *args, **kw)

    monkeypatch.setattr(tensor_planning, 'plan_straight_insertion', insertion)
    fsm.support_z[:] = .52
    state['object_state'][:, 2] = .02
    state['object_state'][:, 3:7] = torch.tensor([[1., 0., 0., 0.]])
    fsm.stage.fill_(int(PickStage.AXIAL_INSERT))
    planner.plan_axial_insert(fsm, state, fsm.rows)
    torch.testing.assert_close(captured[0], torch.zeros(1), atol=1e-7, rtol=0)


@pytest.mark.parametrize("rise, accepted", [(0.095, True), (0.085, False)])
def test_online_lift_acceptance_has_10mm_margin_from_planned_rise(monkeypatch, rise, accepted):
    _, _, state, fsm, _ = setup_lift(monkeypatch)
    before = state["ee_pos"].clone()
    fsm.arm_path.index[:] = fsm.arm_path.length - 1
    state["ee_pos"] = fsm.arm_path.positions[fsm.rows, fsm.arm_path.index].clone()
    state["object_state"][:, 2] += state["ee_pos"][:, 2] - before[:, 2]
    fsm.initial_object_z[:] = state["object_state"][:, 2] - rise
    for _ in range(40):
        fsm.advance(state)
        if fsm.stage[0] != int(PickStage.LIFT_OBJECT):
            break
    assert (fsm.stage[0] == int(PickStage.VERIFY_RETENTION)).item() == accepted
    assert (fsm.min_lift_m >= 0.10).all()


@pytest.mark.parametrize("rise, accepted", [(0.095, True), (0.085, False)])
def test_dataset_net_lift_uses_same_90mm_acceptance(rise, accepted):
    from gr00t.rl.pick.dataset import pick_acceptance_reasons
    from gr00t.rl.tests.test_pick_collection import dataset_record

    record = dataset_record(frames=70)
    record["pre"]["object_state"][:, 2] = 0.4
    record["post"]["object_state"][:, 2] = 0.4 + rise
    record["post"]["ee_pos"][:, 2] = 0.6
    reasons = pick_acceptance_reasons(record, {"success": True}, {"accepted": True})
    assert ("actual_object_net_lift_below_0.09m" not in reasons) == accepted


@pytest.mark.parametrize("height, accepted", [(0.295, True), (0.285, False)])
def test_online_lift_ground_height_has_10mm_acceptance_margin(monkeypatch, height, accepted):
    _, _, state, fsm, _ = setup_lift(monkeypatch)
    before = state["ee_pos"].clone()
    fsm.arm_path.index[:] = fsm.arm_path.length - 1
    state["ee_pos"] = fsm.arm_path.positions[fsm.rows, fsm.arm_path.index].clone()
    state["object_state"][:, 2] += state["ee_pos"][:, 2] - before[:, 2]
    fsm.command_compensation.ground_z[:] = state["object_state"][:, 2] - height
    for _ in range(40):
        fsm.advance(state)
        if fsm.stage[0] != int(PickStage.LIFT_OBJECT):
            break
    assert (fsm.stage[0] == int(PickStage.VERIFY_RETENTION)).item() == accepted


@pytest.mark.parametrize("key", ["object_state", "ee_pos"])
@pytest.mark.parametrize("height, accepted", [(0.295, True), (0.285, False)])
def test_dataset_ground_height_uses_290mm_acceptance(key, height, accepted):
    from gr00t.rl.pick.dataset import pick_acceptance_reasons
    from gr00t.rl.tests.test_pick_collection import dataset_record

    record = dataset_record(frames=70)
    record["pre"]["object_state"][:, 2] = 0.1
    record["post"]["object_state"][:, 2] = 0.4
    record["post"]["ee_pos"][:, 2] = 0.5
    record["post"][key][:, 2] = height
    reasons = pick_acceptance_reasons(record, {"success": True}, {"accepted": True})
    label = "object" if key == "object_state" else "ee"
    assert (f"actual_{label}_final_height_below_0.29m" not in reasons) == accepted


def test_retry_inside_high_threshold_keeps_body_and_arm_without_gaze_replan(monkeypatch):
    from gr00t.rl.pick import tensor_planning

    env, controls, state = batch(monkeypatch, count=1)
    controls[0].object_support_points = boxes([[0.04, 0.03, 0.04]], "cpu")[0]
    fsm = TensorPickFSM(env, controls)
    planner = TensorPickPlanningCoordinator(controls)
    fsm.workflow_retries[:] = 1
    root = state["root_states"][:, :2]
    destination = torch.cat((root + torch.tensor([[0.03374, 0]]), torch.tensor([[0.04204]])), -1)
    state["root_states"][:, 3:7] = torch.tensor([[1.0, 0, 0, 0]])
    old_ee, old_q = fsm.last_ee_command_world.clone(), fsm.last_ee_command_orientation.clone()
    monkeypatch.setattr(tensor_planning, "approach_station", lambda *a, **k: (destination, {}))

    def forbidden(*a, **k):
        pytest.fail("Small retry error must hold, without a new gaze trajectory")

    monkeypatch.setattr(tensor_planning, "plan_approach_gaze_batch", forbidden)
    planner.plan_retry_approach(fsm, state, fsm.rows)
    buffers = TensorCommandBuffers.from_env(env)
    fsm.command(state, buffers)
    assert buffers.base.eq(0).all()
    assert not fsm.approach_adjusting.any()
    torch.testing.assert_close(fsm.last_ee_command_world, old_ee)
    torch.testing.assert_close(fsm.last_ee_command_orientation, old_q)


@pytest.mark.parametrize("height", [.299, .29999, .30001])
def test_compensation_near_30cm_has_finite_smooth_release(height):
    from gr00t.rl.pick.lift import vertical_command_path
    physical=torch.tensor([[.6,0,height]])
    command=physical-torch.tensor([[0,0,.025]])
    q=torch.tensor([[1.,0,0,0]])
    (positions,_,lengths),reference,report=vertical_command_path(
        command,physical,q,physical[:,2]+.112,.02,release_height=torch.tensor([.3])
    )
    assert not report["trajectory_capacity_exceeded"].any()
    n=int(lengths[0]);assert n<1000
    torch.testing.assert_close(positions[:,0],command)
    assert (positions[:,1:n]-positions[:,:n-1]).norm(dim=-1).max() <= .001001
    torch.testing.assert_close(positions[:,n-1],reference[:,n-1])


def test_oversized_lift_fails_one_row_without_cuda_assert_or_speed_compression(monkeypatch):
    _,_,state,fsm,planner=setup_lift(monkeypatch,count=2)
    fsm.initial_object_z[0]=100
    planner.plan_lift(fsm,state,fsm.rows)
    assert fsm.failure_code.tolist()==[20,0]
    assert fsm.stage[0]==int(PickStage.FAILURE)
    assert fsm.stage[1]==int(PickStage.LIFT_OBJECT)
    assert fsm.arm_path.length[1]>1
