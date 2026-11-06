"""Pick stages use the door tensor lifecycle and sparse planning events."""

from types import SimpleNamespace

import pytest
import torch

from gr00t.rl.auto_open.execution import TensorCommandBuffers
from gr00t.rl.pick.controller import PickStage
from gr00t.rl.pick.tensor_fsm import TensorPickFSM
from gr00t.rl.pick.tensor_planning import TensorPickPlanningCoordinator
from gr00t.rl.tests.test_pick_workflow import fake_controller


def batch(monkeypatch, count=2, **options):
    pairs = [fake_controller(monkeypatch, **options) for _ in range(count)]
    controllers = [pair[0] for pair in pairs]
    env = SimpleNamespace(**vars(controllers[0].env))
    env.num_envs = count
    env.dof_pos_limits = torch.tensor([[-3.0, 3.0]] * 6)
    for name, value in vars(env).copy().items():
        if (
            name not in ("arm_joint_ids", "gripper_joint_ids")
            and torch.is_tensor(value)
            and value.ndim
            and value.shape[0] == 1
        ):
            setattr(env, name, value.expand(count, *value.shape[1:]).clone())
    env.get_goal_reference_origin = lambda: torch.zeros(count, 3)
    env.get_goal_reference_quat = lambda: torch.tensor([[1.0, 0, 0, 0]]).expand(count, -1)
    env.get_goal_center_offset_local = lambda: torch.tensor([[0.22, 0, 0.7]]).expand(count, -1)
    state = {key: torch.cat([pair[1][key] for pair in pairs]) for key in pairs[0][1]}
    state["contact_forces_w"] = torch.zeros(count, 0, 3)
    state["object_finger_contact_points"] = torch.zeros(count, 2, 3)
    return env, controllers, state


def mock_insertion_geometry(monkeypatch, planner):
    from gr00t.rl.pick import closing, tensor_planning

    scene = SimpleNamespace(select=lambda rows: scene)
    planner.carry_geometry = scene
    monkeypatch.setattr(planner, "_external_scene_geometry", lambda *a: scene)

    def plan(local, *args, **kwargs):
        start = local["ee_pos"]
        alignment = start + start.new_tensor([0, 0.01, 0])
        goal = alignment + start.new_tensor([0.17, 0, 0])
        q = local["ee_orn"]
        path = (
            torch.stack((start, alignment), 1),
            q[:, None].expand(-1, 2, -1),
            torch.full((len(q),), 2, dtype=torch.long),
        )
        return path, {
            "depth_search_found": torch.ones(len(q), dtype=torch.bool),
            "grasp_goal_world_m": goal,
            "grasp_orientation_world_wxyz": q,
        }

    monkeypatch.setattr(tensor_planning, "plan_axial_insertion", plan)
    monkeypatch.setattr(
        closing,
        "jaw_gaps",
        lambda local, *a: local["ee_pos"].new_full((len(local["ee_pos"]), 2), 0.01),
    )


def test_batch_approach_publishes_same_references_as_single_task_configuration(monkeypatch):
    env, controllers, state = batch(monkeypatch)
    fsm = TensorPickFSM(env, controllers)
    buffers = TensorCommandBuffers.from_env(env)
    fsm.command(state, buffers)
    for row, controller in enumerate(controllers):
        local = {key: value[row : row + 1] for key, value in state.items()}
        single_fsm = TensorPickFSM(controller.env, [controller])
        single = TensorCommandBuffers.from_env(controller.env)
        single_fsm.command(local, single)
        for name in ("base", "ee_cart", "ee_quat", "gripper", "arm_joint_mode"):
            torch.testing.assert_close(getattr(buffers, name)[row : row + 1], getattr(single, name))


def test_retry_keeps_jaws_open_and_updates_aperture_without_reclosing(monkeypatch):
    env, controllers, state = batch(monkeypatch, count=2)
    fsm = TensorPickFSM(env, controllers)
    buffers = TensorCommandBuffers.from_env(env)
    # Mixed first-attempt/retry batch must preserve each row's own jaw command.
    fsm.workflow_retries[:] = torch.tensor([0, 1])
    fsm.axial_open_angle[:] = 0.8
    fsm.arm_path.install_tensor(
        fsm.rows, state["ee_pos"][:, None], state["ee_orn"][:, None],
        torch.ones(2, dtype=torch.long),
    )
    for stage in (PickStage.APPROACH_OBJECT, PickStage.MOVE_TO_GRASP):
        fsm.stage.fill_(int(stage))
        fsm.command(state, buffers)
        torch.testing.assert_close(buffers.gripper.flatten(), torch.tensor([0.0, -0.8]))
    # A newly computed opening may increase or decrease; apply it directly.
    for aperture in (1.0, 0.6):
        fsm.axial_open_angle[1] = aperture
        fsm.command(state, buffers)
        torch.testing.assert_close(
            buffers.gripper.flatten(), torch.tensor([0.0, -aperture])
        )
    fsm.stage.fill_(int(PickStage.AXIAL_INSERT))
    fsm.command(state, buffers)
    torch.testing.assert_close(buffers.gripper.flatten(), torch.tensor([-0.8, -0.6]))
    fsm.stage.fill_(int(PickStage.LIFT_OBJECT))
    fsm.command(state, buffers)
    assert buffers.gripper.eq(0).all()


def test_one_rows_collision_does_not_fail_other_rows(monkeypatch):
    env, controllers, state = batch(monkeypatch)
    for controller in controllers:
        controller.nonfoot_contact_ids = torch.tensor([0])
    fsm = TensorPickFSM(env, controllers)
    state["contact_forces_w"] = torch.tensor([[[21.0, 0, 0]], [[0.0, 0, 0]]])
    for _ in range(3):
        fsm.advance(state)
    assert fsm.stage.tolist() == [int(PickStage.FAILURE), int(PickStage.APPROACH_OBJECT)]
    assert fsm.failure_code.tolist() == [1, 0]


def test_low_command_correction_does_not_redefine_path_or_arrival_acceptance(monkeypatch):
    env, controllers, state = batch(monkeypatch)
    fsm = TensorPickFSM(env, controllers)
    buffers = TensorCommandBuffers.from_env(env)
    physical_goal = torch.tensor([[0.65, 0, 0.105], [0.65, 0, 0.105]])
    orientation = torch.tensor([[1.0, 0, 0, 0]]).expand(2, -1)
    fsm.arm_path.install_tensor(
        fsm.rows, physical_goal[:, None], orientation[:, None], torch.ones(2, dtype=torch.long)
    )
    fsm.stage.fill_(int(PickStage.AXIAL_INSERT))
    fsm.axial_motion_started.fill_(True)
    fsm.axial_phase.fill_(2)
    fsm.stage_steps.fill_(10)
    state["ee_pos"] = physical_goal + torch.tensor([0, 0, 0.023])
    state["ee_orn"] = orientation.clone()
    for _ in range(30):
        fsm.command(state, buffers)
    torch.testing.assert_close(fsm.arm_path.positions[:, 0], physical_goal)
    published = buffers.ee_cart + env.get_goal_center_offset_local()
    assert (published[:, 2] < physical_goal[:, 2] - 0.019).all()
    assert (published[:, 2] >= physical_goal[:, 2] - 0.200001).all()
    for _ in range(30):
        fsm.advance(state)
    assert (fsm.stage == int(PickStage.AXIAL_INSERT)).all()


def test_grasp_acceptance_uses_recent_1N_contacts_and_control_rate_speed(monkeypatch):
    env, controllers, state = batch(monkeypatch)
    for controller in controllers:
        controller.current_stage = PickStage.GRASP_OBJECT
    fsm = TensorPickFSM(env, controllers)
    state["object_finger_contact_points"] = state["object_state"][:, None, :3].expand(-1, 2, -1).clone()
    state["object_finger_contact_points"][:, 0, 2] -= 0.02
    state["object_finger_contact_points"][:, 1, 2] += 0.02
    state["object_finger_forces"].zero_()
    # Alternate exact 1N touches: neither side needs uninterrupted instantaneous force.
    for step in range(11):
        state["object_finger_forces"].zero_()
        state["object_finger_forces"][:, step % 2, 2] = 1.0
        # 0.07rad/s is accepted even though its 15-frame span would exceed 0.002rad.
        state["dof_pos"][:, env.gripper_joint_ids] += 0.07 * env.dt
        fsm.advance(state)
        if step < 10:
            assert (fsm.stage == int(PickStage.GRASP_OBJECT)).all()
    assert (fsm.stage == int(PickStage.LIFT_OBJECT)).all()


@pytest.mark.parametrize("blocker", ["weak_contact", "same_side", "fast_jaw", "overforce", "expired_contact"])
def test_grasp_acceptance_rejects_invalid_bilateral_contact(monkeypatch, blocker):
    env, controllers, state = batch(monkeypatch)
    for controller in controllers:
        controller.current_stage = PickStage.GRASP_OBJECT
    fsm = TensorPickFSM(env, controllers)
    state["object_finger_contact_points"] = state["object_state"][:, None, :3].expand(-1, 2, -1).clone()
    state["object_finger_contact_points"][:, 0, 2] -= 0.02
    state["object_finger_contact_points"][:, 1, 2] += 0.02
    state["object_finger_forces"].zero_()
    state["object_finger_forces"][..., 2] = 1.0
    if blocker == "weak_contact":
        state["object_finger_forces"][..., 2] = 0.99
    if blocker == "same_side":
        state["object_finger_contact_points"][:, 0, 2] += 0.04
    if blocker == "overforce":
        state["object_finger_forces"][:, 0, 2] = 50.01
    for step in range(20):
        if blocker == "fast_jaw":
            state["dof_pos"][:, env.gripper_joint_ids] += 0.09 * env.dt
        if blocker == "expired_contact" and step >= 1:
            state["object_finger_forces"].zero_()
        fsm.advance(state)
    assert (fsm.stage == int(PickStage.GRASP_OBJECT)).all()


def test_nonplanning_stage_entries_reset_gpu_windows_without_row_dispatch(monkeypatch):
    env, controllers, state = batch(monkeypatch)
    fsm = TensorPickFSM(env, controllers)
    planner = TensorPickPlanningCoordinator(controllers)
    monkeypatch.setattr(
        planner,
        "plan_stage",
        lambda *a: (_ for _ in ()).throw(AssertionError("serial dispatch")),
        raising=False,
    )
    fsm.stage.fill_(int(PickStage.AXIAL_INSERT))
    fsm.settled.fill_(11)
    fsm.transition(fsm.rows, PickStage.GRASP_OBJECT)
    planner.plan_events(fsm, state, {"grasp_object_plan": fsm.rows})
    assert (fsm.settled == 0).all()
    assert (fsm.stage_entry_from == int(PickStage.AXIAL_INSERT)).all()
    fsm.stage.fill_(int(PickStage.LIFT_OBJECT))
    fsm.object_stability.count.fill_(12)
    fsm.transition(fsm.rows, PickStage.VERIFY_RETENTION)
    planner.plan_events(fsm, state, {"verify_retention_plan": fsm.rows})
    assert (fsm.object_stability.count == 0).all()
    assert (fsm.stage_entry_from == int(PickStage.LIFT_OBJECT)).all()


def test_missing_grasp_support_fails_only_requested_rows_without_serial_fallback(monkeypatch):
    env, controllers, state = batch(monkeypatch, count=3)
    assert all(controller.object_support_points is None for controller in controllers)
    fsm = TensorPickFSM(env, controllers)
    planner = TensorPickPlanningCoordinator(controllers)
    rows = torch.tensor([2, 0])
    fsm.transition(rows, PickStage.MOVE_TO_GRASP)

    def forbidden(*args, **kwargs):
        raise AssertionError(
            "Missing grasp metadata must not invoke another planner or read host tensors"
        )

    planner._cache_grasp_metadata(fsm)
    with monkeypatch.context() as scope:
        for name in ("item", "cpu", "tolist"):
            scope.setattr(torch.Tensor, name, forbidden)
        planner.plan_events(fsm, state, {"move_to_grasp_plan": rows})
    assert fsm.failure_code.tolist() == [13, 0, 13]
    assert fsm.stage[1] == int(PickStage.APPROACH_OBJECT)
    assert not hasattr(planner, "plan_stage")


@pytest.mark.parametrize("destination", [PickStage.GRASP_OBJECT, PickStage.VERIFY_RETENTION])
def test_hold_plan_install_keeps_executed_endpoint_and_other_rows_untouched(
    monkeypatch, destination
):
    env, controllers, state = batch(monkeypatch)
    fsm = TensorPickFSM(env, controllers)
    positions = torch.tensor([[[0.1, 0, 0.4], [0.2, 0, 0.5], [0.3, 0, 0.6]]])
    orientations = torch.tensor([[[1.0, 0, 0, 0]]]).expand(1, 3, 4)
    fsm.arm_path.install_tensor(fsm.rows[:1], positions, orientations, torch.tensor([3]))
    fsm.arm_path.index[0] = 2
    other_position = fsm.arm_path.positions[1].clone()
    other_cursor = fsm.arm_path.index[1].clone()
    controllers[0].install_arm_path(positions, orientations)
    controllers[0].current_stage = destination
    fsm.stage[0] = int(destination)
    fsm.install_plans(fsm.rows[:1], controllers[:1])
    p, q = fsm.arm_path.current(fsm.rows[:1], advance=False)
    torch.testing.assert_close(p, positions[:, -1])
    torch.testing.assert_close(q, orientations[:, -1])
    assert fsm.arm_path.index[0] == 2
    torch.testing.assert_close(fsm.arm_path.positions[1], other_position)
    torch.testing.assert_close(fsm.arm_path.index[1], other_cursor)


def test_external_lift_is_open_loop_batch_and_deferred_diagnostics(monkeypatch):
    env, controllers, state = batch(monkeypatch)
    fsm = TensorPickFSM(env, controllers)
    planner = TensorPickPlanningCoordinator(controllers)
    fsm.command_compensation.intended[:] = state["ee_pos"]
    fsm.last_ee_command_world[:] = state["ee_pos"] - state["ee_pos"].new_tensor([0, 0, 0.02])
    before = fsm.last_ee_command_world.clone()
    fsm.stage.fill_(int(PickStage.LIFT_OBJECT))
    planner.plan_events(fsm, state, {"lift_object_plan": fsm.rows})
    torch.testing.assert_close(fsm.arm_path.positions[:, 0], before)
    assert (fsm.failure_code == 0).all()
    assert "lift" not in controllers[0].planning_diagnostics
    planner.finish_diagnostics()
    assert controllers[0].planning_diagnostics["lift"]["open_loop"]


def test_basket_dispatch_uses_shared_stages_without_legacy_search_or_reposition(monkeypatch):
    env, controllers, state = batch(monkeypatch)
    for control in controllers:
        control.basket = SimpleNamespace(boxes=torch.zeros(1, 8, 3))
        control.object_support_points = torch.zeros(8, 3)
    fsm = TensorPickFSM(env, controllers)
    planner = TensorPickPlanningCoordinator(controllers)
    assert planner.planning_events["move_to_grasp_plan"] == "plan_move_to_grasp"
    assert planner.planning_events["grasp_object_plan"] == "begin_external_close"
    assert planner.planning_events["lift_object_plan"] == "plan_lift"
    assert "reposition_object_plan" not in planner.planning_events
    assert fsm.stage_specs[fsm.Stage.MOVE_TO_GRASP].successors[0] == fsm.Stage.AXIAL_INSERT
    calls = []
    planner.plan_move_to_grasp = lambda fsm, live, rows: calls.append(rows.clone())
    fsm.stage.fill_(int(PickStage.MOVE_TO_GRASP))
    planner.install_initial_basket_plans(fsm, state)
    torch.testing.assert_close(calls[0], fsm.rows)


def test_basket_pregrasp_uses_one_shared_batch_and_current_target_geometry(monkeypatch):
    from gr00t.rl.pick import tensor_planning

    env, controls, state = batch(monkeypatch)
    for control in controls:
        control.basket = SimpleNamespace(boxes=torch.zeros(1, 8, 3))
        control.object_support_points = torch.zeros(8, 3)
    fsm = TensorPickFSM(env, controls)
    planner = TensorPickPlanningCoordinator(controls)
    geometry = SimpleNamespace(select=lambda rows: rows)
    target = SimpleNamespace(select=lambda rows: rows + 10)
    planner.basket_geometry = SimpleNamespace(
        update=lambda live: geometry, with_target=lambda live: (target, None)
    )
    calls = []

    def plan(local, points, mask, ground, limits, collision, scene, dt, **options):
        assert options["force_top_down"]
        torch.testing.assert_close(options["transit_geometry"], scene + 10)
        calls.append(scene.clone())
        return (
            (
                local["ee_pos"][:, None],
                local["ee_orn"][:, None],
                torch.ones(len(scene), dtype=torch.long),
            ),
            {"selected": torch.zeros(len(scene))},
        )

    monkeypatch.setattr(tensor_planning, "plan_rule_grasp", plan)
    fsm.stage.fill_(int(PickStage.MOVE_TO_GRASP))
    planner.install_initial_basket_plans(fsm, state)
    assert len(calls) == 1
    torch.testing.assert_close(calls[0], fsm.rows)


def test_basket_closure_uses_shared_lateral_feedback_and_no_low_target_bias(monkeypatch):
    env, controls, state = batch(monkeypatch)
    for control in controls:
        control.basket = SimpleNamespace(boxes=torch.zeros(1, 8, 3))
        control.object_support_points = torch.zeros(8, 3)
    fsm = TensorPickFSM(env, controls)
    fsm.stage.fill_(int(PickStage.GRASP_OBJECT))
    fsm.arm_path.positions[..., 2] = 0.10
    state["ee_pos"][:, 2] = 0.15
    fsm.closing_hulls = torch.zeros(env.num_envs, 8, 3)
    fsm.closing_hull_mask = torch.ones(env.num_envs, 8, dtype=torch.bool)
    fsm.closing_feedback.aperture[:] = 0.5
    delta = state["ee_pos"].new_tensor([[0.002, 0, 0]]).expand(env.num_envs, -1)
    monkeypatch.setattr(fsm.closing_feedback, "update", lambda *a, **kw: (delta, {}))
    buffers = TensorCommandBuffers.from_env(env)
    fsm.command(state, buffers)
    torch.testing.assert_close(fsm.last_ee_command_world, fsm.arm_path.positions[:, 0] + delta)
    assert not fsm.command_compensation.bias.any()
    torch.testing.assert_close(fsm.command_compensation.intended, fsm.last_ee_command_world)
    torch.testing.assert_close(buffers.gripper, torch.full_like(buffers.gripper, -0.5))


def test_external_rule_entry_is_batched(monkeypatch):
    from gr00t.rl.pick import tensor_planning

    env, controllers, state = batch(monkeypatch)
    for row, controller in enumerate(controllers):
        controller.object_support_points = torch.zeros(8 + row, 3)
    fsm = TensorPickFSM(env, controllers)
    planner = TensorPickPlanningCoordinator(controllers)
    planner.carry_geometry = SimpleNamespace(select=lambda rows: rows)
    calls = []
    accepted = torch.ones(2, dtype=torch.bool)
    target_scene = SimpleNamespace(select=lambda rows: rows + 10)
    planner.external_geometry = SimpleNamespace(
        update=lambda live: planner.carry_geometry,
        with_target=lambda live: (target_scene, None),
    )

    def direct(local, points, mask, ground, limits, collision, geometry, dt, **options):
        calls.append((geometry.clone(), mask.clone()))
        torch.testing.assert_close(options["transit_geometry"], geometry + 10)
        p = local["ee_pos"][:, None].clone()
        p[:, :, 1] = torch.arange(len(p))[:, None] * 0.1
        q = local["ee_orn"][:, None]
        return (
            (p, q, torch.ones(2, dtype=torch.long)),
            {
                "selected": torch.where(accepted, 0, -1),
                "selection_policy": "placement_rules_top_first_no_direction_search_or_score",
            },
        )

    monkeypatch.setattr(tensor_planning, "plan_rule_grasp", direct)
    fsm.transition(fsm.rows, PickStage.MOVE_TO_GRASP)
    planner._cache_grasp_metadata(fsm)

    def forbidden(*args, **kwargs):
        raise AssertionError(
            "Rule grasp entry must not read device scalars or dispatch scalar stages"
        )

    monkeypatch.setattr(planner, "plan_stage", forbidden, raising=False)
    with monkeypatch.context() as scope:
        for name in ("item", "cpu", "tolist"):
            scope.setattr(torch.Tensor, name, forbidden)
        planner.plan_events(fsm, state, {"move_to_grasp_plan": fsm.rows})
    assert len(calls) == 1
    assert calls[0][0].tolist() == [0, 1]
    assert calls[0][1].sum(-1).tolist() == [8, 9]
    torch.testing.assert_close(fsm.arm_path.positions[:, 0, 1], torch.tensor([0.0, 0.1]))
    accepted[1] = False
    fsm.transition(fsm.rows, PickStage.MOVE_TO_GRASP)
    planner.plan_events(fsm, state, {"move_to_grasp_plan": fsm.rows})
    assert fsm.failure_code.tolist() == [0, 0]
    assert fsm.grasp_retries.tolist() == [1, 1]
    planner.finish_diagnostics()
    assert len(controllers[0].planning_diagnostics["grasp_attempts"]) == 2
    assert "execution_rejection" in controllers[0].planning_diagnostics["grasp_attempts"][0]
    assert controllers[1].planning_diagnostics["grasp"]["selection_policy"] == (
        "placement_rules_top_first_no_direction_search_or_score"
    )
    assert fsm.stage.tolist() == [int(PickStage.MOVE_TO_GRASP)] * 2


def test_debug_stops_at_accepted_pregrasp_without_ever_opening(monkeypatch):
    from gr00t.rl.pick.stages import configure_debug_terminal

    env, controls, state = batch(monkeypatch, count=1)
    fsm = TensorPickFSM(env, controls)
    assert configure_debug_terminal(fsm, "MOVE_TO_GRASP", debug=True) == "MOVE_TO_GRASP"
    fsm.transition(fsm.rows, PickStage.MOVE_TO_GRASP)
    fsm.arm_path.install_tensor(
        fsm.rows,
        state["ee_pos"][:, None],
        state["ee_orn"][:, None],
        torch.ones(1, dtype=torch.long),
    )
    buffers = TensorCommandBuffers.from_env(env)
    for _ in range(40):
        fsm.command(state, buffers)
        assert buffers.gripper.eq(0).all()
        events = fsm.advance(state)
        assert "grasp_object_plan" not in events
        if fsm.stage[0] == PickStage.SUCCESS:
            break
    assert fsm.stage.tolist() == [int(PickStage.SUCCESS)]
    assert fsm.stage_visit[0, int(PickStage.GRASP_OBJECT)] == 0
    assert fsm.stage_visit[0, int(PickStage.AXIAL_INSERT)] == 0
    assert fsm.stage_visit[0, int(PickStage.LIFT_OBJECT)] == 0
    with pytest.raises(ValueError, match="debug"):
        configure_debug_terminal(fsm, "MOVE_TO_GRASP", debug=False)


def test_external_pregrasp_acceptance_precedes_insertion_planning_and_closure(monkeypatch):
    from gr00t.rl.pick import rule_grasp, tensor_planning
    from gr00t.rl.tests.test_pick_grasp_rules import boxes

    env, controls, state = batch(monkeypatch, count=1)
    controls[0].object_support_points = boxes([[0.06, 0.06, 0.06]], "cpu")[0]
    fsm = TensorPickFSM(env, controls)
    planner = TensorPickPlanningCoordinator(controls)
    mock_insertion_geometry(monkeypatch, planner)
    pocket = {
        "front_x": torch.tensor(0.10),
        "back_x": torch.tensor(0.0),
        "fixed_plane_z": torch.tensor(-0.02),
    }
    monkeypatch.setattr(rule_grasp, "gripper_pocket_geometry", lambda *a: pocket)
    calls = []
    actual = tensor_planning.plan_axial_insertion

    def insertion(local, *args, **kwargs):
        calls.append((local["ee_pos"].clone(), local["object_state"].clone()))
        return actual(local, *args, **kwargs)

    monkeypatch.setattr(tensor_planning, "plan_axial_insertion", insertion)
    fsm.transition(fsm.rows, PickStage.MOVE_TO_GRASP)
    # The arm has reached the pregrasp point, but acceptance still needs a stable window.
    fsm.arm_path.install_tensor(
        fsm.rows,
        state["ee_pos"][:, None],
        state["ee_orn"][:, None],
        torch.ones(1, dtype=torch.long),
    )
    buffers = TensorCommandBuffers.from_env(env)
    events = fsm.advance(state)
    assert not calls and not len(events.get("axial_insert_plan", []))
    # Move the target after the pregrasp trajectory was generated.
    state["object_state"][:, :3] = state["ee_pos"] + torch.tensor([0.20, 0, 0])
    for _ in range(40):
        fsm.command(state, buffers)
        assert buffers.gripper.eq(0).all()
        events = fsm.advance(state)
        if len(events.get("axial_insert_plan", [])):
            break
    assert fsm.stage.tolist() == [int(PickStage.AXIAL_INSERT)]
    assert not calls
    planner.plan_events(fsm, state, events)
    assert not calls
    # During opening, the arm stays at the accepted measured pose.
    for _ in range(8):
        fsm.command(state, buffers)
        assert buffers.gripper[0] < -1
        assert fsm.arm_path.index.tolist() == [0]
        planner.plan_events(fsm, state, fsm.advance(state))
        assert not calls and fsm.stage.tolist() == [int(PickStage.AXIAL_INSERT)]
    # Recompute from the latest target only after the actual jaws have opened.
    state["object_state"][:, 0] += 0.02
    state["dof_pos"][:, env.gripper_joint_ids] = -torch.pi / 3
    events = fsm.advance(state)
    assert events["axial_insert_motion_plan"].tolist() == [0]
    planner.plan_events(fsm, state, events)
    assert len(calls) == 1
    torch.testing.assert_close(calls[0][0], state["ee_pos"])
    torch.testing.assert_close(calls[0][1], state["object_state"])
    end = (fsm.arm_path.length - 1).long()
    goal = fsm.arm_path.positions[fsm.rows, end]
    torch.testing.assert_close(goal, state["ee_pos"] + torch.tensor([0, 0.01, 0]))
    # Completing commands alone cannot pass insertion acceptance while actual EE is behind.
    for _ in range(10):
        fsm.command(state, buffers)
        assert buffers.gripper[0] < -1
        fsm.advance(state)
    assert fsm.stage.tolist() == [int(PickStage.AXIAL_INSERT)]
    state["ee_pos"] = goal.clone()
    fsm.arm_path.index[:] = fsm.arm_path.length - 1
    for _ in range(40):
        events = fsm.advance(state)
        if len(events.get("axial_extend_plan", [])):
            planner.plan_events(fsm, state, events)
            state["ee_pos"] = fsm.axial_goal.clone()
            fsm.arm_path.index[:] = fsm.arm_path.length - 1
        if len(events.get("grasp_object_plan", [])):
            break
    assert fsm.stage.tolist() == [int(PickStage.GRASP_OBJECT)]
    planner.plan_events(fsm, state, events)
    fsm.command(state, buffers)
    assert buffers.gripper[0] < -1.0


def test_each_row_waits_for_its_actual_jaws_to_open_before_insertion(monkeypatch):
    from gr00t.rl.pick import rule_grasp
    from gr00t.rl.tests.test_pick_grasp_rules import boxes

    env, controls, state = batch(monkeypatch)
    for control in controls:
        control.object_support_points = boxes([[0.06] * 3], "cpu")[0]
    monkeypatch.setattr(
        rule_grasp,
        "gripper_pocket_geometry",
        lambda *a: {
            "front_x": torch.tensor(0.10),
            "back_x": torch.tensor(0.0),
            "fixed_plane_z": torch.tensor(-0.02),
        },
    )
    fsm = TensorPickFSM(env, controls)
    planner = TensorPickPlanningCoordinator(controls)
    mock_insertion_geometry(monkeypatch, planner)
    fsm.transition(fsm.rows, PickStage.MOVE_TO_GRASP)
    fsm.transition(fsm.rows, PickStage.AXIAL_INSERT)
    planner.plan_events(fsm, state, {"axial_insert_plan": fsm.rows})
    state["object_state"][:, :3] = state["ee_pos"] + torch.tensor([0.20, 0, 0])
    state["dof_pos"][0, env.gripper_joint_ids] = -torch.pi / 3
    events = fsm.advance(state)
    assert events["axial_insert_motion_plan"].tolist() == [0]
    planner.plan_events(fsm, state, events)
    buffers = TensorCommandBuffers.from_env(env)
    fsm.command(state, buffers)
    assert fsm.axial_motion_started.tolist() == [False, False]
    assert fsm.axial_phase.tolist() == [1, 0]
    assert fsm.arm_path.index.tolist() == [1, 0]
    assert fsm.stage.tolist() == [int(PickStage.AXIAL_INSERT)] * 2
    assert (buffers.gripper < -1).all()


def test_pregrasp_budget_covers_generated_path_before_arrival_timeout(monkeypatch):
    env, controls, state = batch(monkeypatch, count=1)
    fsm = TensorPickFSM(env, controls)
    fsm.transition(fsm.rows, PickStage.MOVE_TO_GRASP)
    fsm.arm_path.install_tensor(
        fsm.rows, state['ee_pos'][:, None].expand(-1, 901, -1),
        state['ee_orn'][:, None].expand(-1, 901, -1), torch.tensor([901]),
    )
    fsm.stage_steps[:] = 701
    fsm.advance(state)
    assert fsm.stage.tolist() == [int(PickStage.MOVE_TO_GRASP)]
    fsm.stage_steps[:] = 1052
    fsm.advance(state)
    assert fsm.failure_code.tolist() == [4]


def test_extension_continues_aligned_reference_without_diagonal_reconnection(monkeypatch):
    env, controllers, state = batch(monkeypatch, count=1)
    fsm = TensorPickFSM(env, controllers)
    planner = TensorPickPlanningCoordinator(controllers)
    fsm.stage.fill_(int(PickStage.AXIAL_INSERT))
    alignment = state["ee_pos"].clone()
    fsm.arm_path.install_tensor(
        fsm.rows, alignment[:, None], state["ee_orn"][:, None],
        torch.ones(1, dtype=torch.long),
    )
    fsm.axial_goal[:] = alignment + torch.tensor([[0, 0, -0.05]])
    fsm.axial_orientation[:] = state["ee_orn"]
    # Accepted measured pose still has small lateral tracking error.
    state["ee_pos"] = alignment + torch.tensor([[0.002, -0.001, 0]])
    captured = []
    monkeypatch.setattr(
        planner, "_install_arm_path",
        lambda fsm, live, rows, p, q, n, **kw: captured.append((p, n)),
    )
    planner.plan_axial_extend(fsm, state, fsm.rows)
    positions, lengths = captured[0]
    live = positions[:, :int(lengths[0])]
    torch.testing.assert_close(live[:, 0], alignment)
    torch.testing.assert_close(live[:, -1], fsm.axial_goal)
    torch.testing.assert_close(live[..., :2], alignment[:, None, :2].expand_as(live[..., :2]))


@pytest.mark.parametrize("dimension", ["position", "yaw"])
def test_approach_high_threshold_starts_and_low_threshold_finishes_correction(monkeypatch, dimension):
    from gr00t.rl.auto_open.motion_math import _euler_xyz_quat

    env, controls, state = batch(monkeypatch, count=1)
    fsm = TensorPickFSM(env, controls)
    fsm.hold_xy[:] = 0
    fsm.hold_yaw[:] = 0
    state["root_states"][:, :2] = 0
    state["root_states"][:, 3:7] = torch.tensor([[1.0, 0, 0, 0]])
    state["root_states"][:, 7:13] = 0
    fsm.base_path.install(fsm.rows, torch.zeros(1, 3), torch.zeros(1, 1, 3), env.dt)
    buffers = TensorCommandBuffers.from_env(env)
    saved_ee = fsm.last_ee_command_world.clone()
    saved_q = fsm.last_ee_command_orientation.clone()
    low, band, high = (0.019, 0.04, 0.101) if dimension == "position" else (0.049, 0.08, 0.151)

    def command(error):
        if dimension == "position":
            state["root_states"][:, 0] = error
        else:
            state["root_states"][:, 3:7] = _euler_xyz_quat(torch.tensor([[0.0, 0.0, error]]))
        fsm.command(state, buffers)

    command(band)
    assert not fsm.approach_adjusting.any()
    assert buffers.base.eq(0).all()
    torch.testing.assert_close(fsm.last_ee_command_world, saved_ee)
    torch.testing.assert_close(fsm.last_ee_command_orientation, saved_q)
    assert not fsm.base_stability_confirmed.any()
    command(high)
    assert fsm.approach_adjusting.all() and buffers.base.abs().sum() > 0
    command(band)
    assert fsm.approach_adjusting.all() and buffers.base.abs().sum() > 0
    command(low)
    assert buffers.base.eq(0).all() and not fsm.approach_adjusting.any()
    assert fsm.base_path.index[0] == fsm.base_path.length[0] - 1
    # After reaching low, normal braking drift within high must NOT restart
    # motion. Physical speed/upright stability is still required for arrival.
    command(band)
    assert buffers.base.eq(0).all() and not fsm.approach_adjusting.any()
    for _ in range(30):
        command(band)
    assert fsm.base_stability_confirmed.all()
    assert not fsm.approach_adjusting.any()
    command(band)
    assert buffers.base.eq(0).all() and not fsm.approach_adjusting.any()
    command(high)
    assert fsm.approach_adjusting.all()


def test_approach_stop_overrides_previous_reversal_lock(monkeypatch):
    env, controls, state = batch(monkeypatch, count=1)
    fsm = TensorPickFSM(env, controls)
    fsm.hold_xy[:] = state["root_states"][:, :2]
    fsm.hold_yaw[:] = 0
    state["root_states"][:, 3:7] = torch.tensor([[1.0, 0, 0, 0]])
    fsm.base_command_previous[:] = 0.3
    fsm.base_reversal_lock_steps[:] = 3
    buffers = TensorCommandBuffers.from_env(env)
    fsm.command(state, buffers)
    assert buffers.base.eq(0).all()
    assert fsm.base_command_previous.eq(0).all()
    assert fsm.base_reversal_lock_steps.eq(0).all()
