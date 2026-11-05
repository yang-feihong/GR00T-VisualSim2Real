"""Continuous commanded lift, full drop recovery, and a single workflow retry."""

from types import SimpleNamespace

import pytest
import torch

from gr00t.rl.auto_open.execution import TensorCommandBuffers
from gr00t.rl.auto_open.motion_math import _euler_xyz_quat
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
            control.lift_margin = 0.006
            control.object_support_points = boxes([[0.12, 0.06, 0.04]], "cpu")[0]
    fsm = TensorPickFSM(env, controls)
    planner = TensorPickPlanningCoordinator(controls)
    fsm.stage.fill_(int(PickStage.LIFT_OBJECT))
    fsm.command_compensation.intended[:] = state["ee_pos"]
    fsm.last_ee_command_world[:] = state["ee_pos"] - state["ee_pos"].new_tensor([0, 0, 0.025])
    planner.plan_lift(fsm, state, fsm.rows)
    return env, controls, state, fsm, planner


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
    planner.plan_drop_recovery(fsm, state, fsm.rows)
    fsm.arm_path.index[:] = fsm.arm_path.length - 1
    state["ee_pos"] = fsm.arm_path.positions[fsm.rows, fsm.arm_path.index].clone()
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
    assert "actual_object_net_lift_below_0.10m" in pick_acceptance_reasons(
        record, summary, {"accepted": True}
    )


def test_low_drop_recovery_raises_to_30cm_from_command_and_waits_for_actual_pose(monkeypatch):
    _, _, state, fsm, planner = setup_lift(monkeypatch)
    fsm.workflow_retries[:] = 1
    fsm.last_ee_command_world[:, 2] = 0.08
    state["ee_pos"][:, 2] = 0.11
    fsm.transition(fsm.rows, PickStage.RECOVER_DROPPED_OBJECT)
    planner.plan_drop_recovery(fsm, state, fsm.rows)
    assert fsm.arm_path.positions[0, 0, 2] == pytest.approx(0.08)
    end = int(fsm.arm_path.length[0]) - 1
    assert fsm.arm_path.positions[0, end, 2] >= 0.315 - 1e-6
    fsm.arm_path.index[:] = end
    for _ in range(60):
        fsm.advance(state)
    assert fsm.stage.tolist() == [int(PickStage.RECOVER_DROPPED_OBJECT)]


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
        ), {"selected": torch.zeros(1)}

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
