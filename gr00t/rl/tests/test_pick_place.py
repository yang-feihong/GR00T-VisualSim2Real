"""Pick/place graph, device-owned randomness and carried-preset planning contracts."""

import pytest
import torch

from gr00t.rl.robot_control.precision import planning_tensor, command_tensor

from gr00t.rl.pick.prepare_batch import local_episode_descriptor
from gr00t.rl.pick.stages import PickStage as S
from gr00t.rl.pick.stages import stage_definitions
from gr00t.rl.pick.task_config import (
    BACK_PRESET,
    INITIAL_ARM_NOISE_RAD,
    MIDDLE_PRESET,
    initial_middle_joints,
    places_object,
)
from gr00t.rl.pick.tensor_planning import episode_in_world


@pytest.mark.parametrize("basket", [False, True])
def test_pick_only_and_pick_place_have_distinct_complete_graphs(basket):
    _, specs, _ = stage_definitions(basket=basket, place=True)
    assert specs[S.APPROACH_OBJECT].successors[0] == (
        S.PREPARE_BASKET if basket else S.MOVE_TO_GRASP
    )
    path = [S.LIFT_OBJECT]
    while path[-1] != S.SUCCESS:
        path.append(specs[path[-1]].successors[0])
    assert path == [
        S.LIFT_OBJECT,
        S.TRANSFER_PRESET,
        S.MOVE_TO_PLACE,
        S.RELEASE_OBJECT,
        S.RETRACT_AFTER_PLACE,
        S.CLOSE_AFTER_PLACE,
        S.CLEAR_FOR_RESET,
        S.RETURN_MIDDLE,
        S.SUCCESS,
    ]
    _, old, _ = stage_definitions(basket=basket)
    assert old[S.LIFT_OBJECT].successors[0] == S.SUCCESS
    assert not places_object({})


def test_external_destination_translates_and_roundtrips_with_recorded_scene():
    episode = {
        "object_position": [1, 2, 3],
        "support_z": 2.9,
        "base_xy": [0, 0],
        "station_xy": [1, 0],
        "external_support": {
            "object_position": [4, 5, 0.7],
            "support_z": 0.65,
        },
    }
    translated = episode_in_world(episode, [100, 200, 0])
    assert translated["external_support"]["object_position"] == [104, 205, 0.7]
    assert local_episode_descriptor(translated) == episode


def test_pick_place_export_checks_lift_before_release_and_final_middle_return():
    from gr00t.rl.pick.dataset import pick_acceptance_reasons
    from gr00t.rl.tests.test_pick_collection import dataset_record

    stages = ["APPROACH_OBJECT", "MOVE_TO_GRASP", "AXIAL_INSERT", "GRASP_OBJECT"]
    stages += ["LIFT_OBJECT"] * 50
    stages += [
        "TRANSFER_PRESET",
        "MOVE_TO_PLACE",
        "RELEASE_OBJECT",
        "RETRACT_AFTER_PLACE",
        "CLOSE_AFTER_PLACE",
        "CLEAR_FOR_RESET",
    ]
    stages += ["RETURN_MIDDLE"] * 10
    record = dataset_record(len(stages))
    record["stages"] = stages.copy()
    record["observation_state"][:, :6] = torch.tensor(MIDDLE_PRESET)
    # The object is supposed to finish on the floor, below lift acceptance.
    record["post"]["object_state"][-10:, 2] = 0.02
    episode = {"pick_operation": "pick_place", "task_type": "pick_external"}
    summary = {
        "success": True,
        "acceptance_diagnostics": {
            "RETURN_MIDDLE": {
                "placed_on_intended_support": {"current": True, "current_streak": 10},
            }
        },
    }
    assert pick_acceptance_reasons(record, summary, {"accepted": True}, episode=episode) == []
    record["stages"][-1] = "RELEASE_OBJECT"
    assert "missing_terminal_middle_return_window" in pick_acceptance_reasons(
        record, summary, {"accepted": True}, episode=episode
    )
    record["stages"] = stages.copy()
    record["post"]["object_support_contact"][5:54] = True
    assert "object_contacted_original_support_during_hold" in pick_acceptance_reasons(
        record, summary, {"accepted": True}, episode=episode
    )


def test_place_publication_uses_release_height_instead_of_previous_grasp(monkeypatch):
    from gr00t.rl.pick import tensor_planning
    from gr00t.rl.pick.tensor_fsm import TensorPickFSM
    from gr00t.rl.tests.test_pick_tensor_fsm import batch

    env, controllers, state = batch(monkeypatch)
    fsm = TensorPickFSM(env, controllers)
    fsm.stage.fill_(int(S.MOVE_TO_PLACE))
    fsm.axial_goal[:, 2] = 0.7
    p = state["ee_pos"][:, None].expand(-1, 2, -1).clone()
    p[:, -1, 2] = 0.15
    q = state["ee_orn"][:, None].expand(-1, 2, -1)
    lengths = torch.full((env.num_envs,), 2, dtype=torch.long)
    captured = {}

    def validate(*args, **kwargs):
        captured.update(kwargs)
        return torch.ones(env.num_envs, dtype=torch.bool), {}

    monkeypatch.setattr(tensor_planning, "validate_pick_pose_path", validate)
    planner = tensor_planning.TensorPickPlanningCoordinator(controllers)
    assert planner._install_arm_path(fsm, state, fsm.rows, p, q, lengths, label="place").all()
    torch.testing.assert_close(captured["descent_target_z"], p[:, -1, 2])


@pytest.mark.skipif(not torch.cuda.is_available(), reason="GPU batch planning")
def test_large_middle_randomization_is_batch_invariant_and_in_limits():
    limits = torch.tensor([[-3, 3]] * 6, device="cuda", dtype=torch.float32)
    seeds = [17, 300000, 2**40 + 1, 2**62 + 3]
    result = initial_middle_joints(seeds, limits)
    assert INITIAL_ARM_NOISE_RAD >= 0.20
    assert (result - result.new_tensor(MIDDLE_PRESET)).abs().max() <= INITIAL_ARM_NOISE_RAD
    assert (result - result.new_tensor(MIDDLE_PRESET)).abs().max() > 0.15
    permutation = [2, 0, 3, 1]
    torch.testing.assert_close(
        initial_middle_joints([seeds[i] for i in permutation], limits),
        result[permutation],
        rtol=0,
        atol=0,
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="GPU batch planning")
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_preset_routes_are_joint_reachable_and_preserve_endpoints(dtype):
    from gr00t.rl.pick.transfer import plan_preset_batch
    from gr00t.rl.robot_control.precision import PLANNING_DTYPE, COMMAND_DTYPE

    class Scene:
        def select(self, rows):
            return self

    class Collision:
        def clearance(self, geometry, roots, joints, **options):
            return roots.new_full(roots.shape[:-1], 0.02)

        def gripper_pose_clearance(self, geometry, p, q, aperture, **options):
            return p.new_full(p.shape[:-1], 0.02)

    roots = torch.zeros(2, 13, device="cuda", dtype=dtype)
    roots[:, 2], roots[:, 3] = 0.55, 1
    start = roots.new_tensor(MIDDLE_PRESET).expand(2, -1).clone()
    start[1] += 0.03
    goal = roots.new_tensor(BACK_PRESET).expand_as(start)
    state = {"root_states": roots, "arm_joint_positions": start}
    from gr00t.rl.tests.test_preset_batch import deployment_preset_planner
    model = deployment_preset_planner().geometry
    limits = torch.tensor(list(zip(model.lower, model.upper)), device=roots.device, dtype=dtype)
    commands, path, valid, report = plan_preset_batch(
        state,
        goal,
        limits,
        Collision(),
        Scene(),
        0.02,
        points=roots.new_zeros(2, 1, 3),
        mask=torch.ones(2, 1, device="cuda", dtype=torch.bool),
        aperture=roots.new_zeros(2),
        carrying=False,
        capacity=4096,
    )
    assert valid.all() and report["candidate_feasible"].all()
    assert commands.dtype == PLANNING_DTYPE
    assert command_tensor(commands).dtype == COMMAND_DTYPE
    torch.testing.assert_close(commands[:, 0], planning_tensor(command_tensor(start)), rtol=0, atol=0)
    owner = torch.arange(2, device="cuda")
    torch.testing.assert_close(
        commands[owner, path[2] - 1], planning_tensor(command_tensor(goal)), rtol=0, atol=0,
    )
    assert (commands[:, 1:] - commands[:, :-1]).abs().max() <= 1.6 * 0.02 + 1e-5
    assert path[0].device.type == "cuda" and (path[2] > 1).all()
    # Physical-limit starts can move back inside the planner's inward margin.
    physical = limits.clone()
    planning = physical + physical.new_tensor([0.001, -0.001])
    state["arm_joint_positions"][0, 1] = physical[1, 1]
    _, _, valid, report = plan_preset_batch(
        state,
        goal,
        planning,
        Collision(),
        Scene(),
        0.02,
        points=roots.new_zeros(2, 1, 3),
        mask=torch.ones(2, 1, device="cuda", dtype=torch.bool),
        aperture=roots.new_zeros(2),
        carrying=False,
        capacity=4096,
        physical_limits=physical,
    )
    assert valid.all() and report["initial_joint_margin_rad"][0] < 0
    state["arm_joint_positions"][0, 1] += 0.01
    _, _, valid, _ = plan_preset_batch(
        state,
        goal,
        planning,
        Collision(),
        Scene(),
        0.02,
        points=roots.new_zeros(2, 1, 3),
        mask=torch.ones(2, 1, device="cuda", dtype=torch.bool),
        aperture=roots.new_zeros(2),
        carrying=False,
        capacity=4096,
        physical_limits=physical,
    )
    assert not valid[0]


def test_release_height_accounts_for_both_object_and_open_finger_bottom():
    from gr00t.rl.pick.transfer import release_ee_height

    surface = torch.tensor([0.0, 0.5])
    bottom = torch.tensor([-0.08, -0.02])
    q = torch.tensor([[1.0, 0, 0, 0]]).expand(2, -1)
    jaw = torch.tensor([[0, 0, -0.10], [0, 0, 0.05]])
    height = release_ee_height(surface, bottom, q, jaw, surface.new_tensor([0.12, 0.06]))
    assert ((height + bottom - surface) >= 0.04 - 1e-6).all()
    assert ((height - 0.10 - surface) >= torch.tensor([0.12, 0.06]) + 0.006).all()


@pytest.mark.parametrize("to_basket", [False, True])
def test_reset_prediction_moves_only_robot_owned_geometry(to_basket):
    from types import SimpleNamespace

    from gr00t.rl.pick.placement_exit import reset_scene

    class View:
        device = torch.device("cpu")

        def __init__(self, origins):
            self.origins = origins
            self.orientations = torch.tensor([[1.0, 0, 0, 0]]).expand(len(origins), -1)

        def select(self, rows):
            return View(self.origins[rows].clone())

    origins = torch.tensor([[1.0, 0, 0], [2.0, 0, 0]], dtype=torch.float64)
    room, prop, target, basket = (View(origins.clone()) for _ in range(4))
    factory = SimpleNamespace(
        rooms=room,
        props=[prop],
        update=lambda state: None,
        with_target=lambda state: (None, target),
    )
    runtime = SimpleNamespace(to_basket=to_basket, basket_view=basket)
    coordinator = SimpleNamespace(external_geometry=factory, basket_geometry=factory)
    state = {"root_states": torch.tensor([[0.0, 0, 0, 1, 0, 0, 0], [0, 0, 0, 1, 0, 0, 0]])}
    owners = torch.tensor([1, 0, 1])
    roots = state["root_states"][owners].clone()
    roots[:, 0] -= torch.tensor([0.1, 0.2, 0.3])
    scene = reset_scene(runtime, coordinator, state, owners, roots)
    expected = origins[owners]
    shift = roots[:, :3]
    torch.testing.assert_close(scene.components[0].origins, expected)
    torch.testing.assert_close(scene.components[1].origins, planning_tensor(expected + (0 if to_basket else shift)))
    torch.testing.assert_close(scene.components[2].origins, planning_tensor(expected + (shift if to_basket else 0)))
    torch.testing.assert_close(scene.components[3].origins, roots[:, :3].double())
    torch.testing.assert_close(prop.origins, origins)
    torch.testing.assert_close(target.origins, origins)


def test_base_retreat_checks_a_safe_translation_and_yaw_path(monkeypatch):
    from types import SimpleNamespace
    from gr00t.rl.pick import placement_exit
    from gr00t.rl.robot_control.base_trajectory import BasePoseTrajectory

    roots = torch.tensor([[0., 0, .5, 1, 0, 0, 0]])
    destination = roots.clone()
    destination[:, 0] = -.2
    destination[:, 3] = torch.cos(torch.tensor(.1))
    destination[:, 6] = torch.sin(torch.tensor(.1))
    clear = lambda scene, position, *args, **kwargs: position.new_full(position.shape[:2], .1)
    scene = SimpleNamespace(rigid_surface_clearance=lambda position, *args, **kwargs:
                            position.new_full(position.shape[:2], .1))
    model = SimpleNamespace(clearance=clear, gripper_pose_clearance=clear,
                            base_outline_points=torch.zeros(4, 3))
    fsm = SimpleNamespace(device=roots.device, base_path=BasePoseTrajectory(1, roots.device),
                          env=SimpleNamespace(dt=.02, arm_joint_ids=torch.arange(6)))
    runtime = SimpleNamespace(fsm=fsm)
    coordinator = SimpleNamespace(controllers=[SimpleNamespace(collision=model)])
    monkeypatch.setattr(placement_exit, 'reset_scene', lambda *args, **kwargs: scene)
    monkeypatch.setattr(placement_exit, 'b2z1_gripper_pose_and_jacobian',
                        lambda position, quaternion, joints:
                        (position, torch.eye(3).expand(len(position), -1, -1), None))
    valid = placement_exit.base_retreat_clear(runtime, coordinator,
        dict(root_states=roots, dof_pos=torch.zeros(1, 6)), torch.tensor([0]), destination)
    assert valid.tolist() == [True]


def test_reset_retreat_is_optional_shortest_safe_and_checked_in_one_batch(monkeypatch):
    from types import SimpleNamespace

    from gr00t.rl.robot_control.base_trajectory import BasePoseTrajectory
    from gr00t.rl.pick import placement_exit

    roots = torch.zeros(3, 13)
    roots[:, 2], roots[:, 3] = 0.5, 1
    state = {"root_states": roots, "dof_pos": torch.zeros(3, 6)}
    rows = torch.arange(3)
    calls, failed = [], []
    fsm = SimpleNamespace(
        device=roots.device,
        env=SimpleNamespace(dt=0.02, arm_joint_ids=torch.arange(6)),
        base_path=BasePoseTrajectory(3, roots.device),
        hold_xy=torch.zeros(3, 2),
        hold_yaw=torch.zeros(3),
        fail=lambda ids, code: failed.append(ids.clone()),
        reset_base_arrival=lambda ids, profile: None,
    )
    runtime = SimpleNamespace(fsm=fsm, reset_joints=torch.zeros(3, 6))
    coordinator = SimpleNamespace(carry_diagnostics=[])

    def routes(runtime, coordinator, state, owners, candidate):
        calls.append(owners.clone())
        if len(calls) == 1:
            feasible = torch.tensor([True, False, False])
        else:
            feasible = (owners == 1) & (candidate[:, 0] <= -0.2 + 1e-6)
        return None, None, feasible, {"candidate_feasible": feasible[:, None]}

    monkeypatch.setattr(placement_exit, "reset_routes", routes)
    monkeypatch.setattr(
        placement_exit,
        "base_retreat_clear",
        lambda runtime, coordinator, state, owners, candidate: candidate[:, 0] < -0.25,
    )
    placement_exit.install_reset_clearance(runtime, coordinator, state, rows)
    assert len(calls) == 2 and len(calls[1]) == 8
    torch.testing.assert_close(fsm.hold_xy[:2], torch.tensor([[0.0, 0], [-0.3, 0]]))
    assert failed[-1].tolist() == [2]
    assert coordinator.carry_diagnostics[-1][-1]["retreat_distance_m"].tolist() == pytest.approx(
        [0, 0.3, 0]
    )


def test_clear_for_reset_commands_base_trajectory_and_holds_arm_in_joint_mode(monkeypatch):
    from types import SimpleNamespace

    from gr00t.rl.robot_control.execution import TensorCommandBuffers
    from gr00t.rl.pick.tensor_fsm import TensorPickFSM
    from gr00t.rl.tests.test_pick_tensor_fsm import batch

    env, controllers, state = batch(monkeypatch)
    fsm = TensorPickFSM(env, controllers)
    fsm.stage.fill_(int(S.CLEAR_FOR_RESET))
    joints = state["dof_pos"][:, env.arm_joint_ids].clone()
    fsm.transfer = SimpleNamespace(reset_joints=joints)
    start = torch.cat((state["root_states"][:, :2], torch.zeros(2, 1)), -1)
    end = start.clone()
    end[0, 0] -= 0.1
    fsm.base_path.install(fsm.rows, start, end[:, None], env.dt)
    fsm.hold_xy[:] = end[:, :2]
    fsm.hold_yaw[:] = end[:, 2]
    buffers = TensorCommandBuffers.from_env(env)
    fsm.command(state, buffers)
    assert buffers.arm_joint_mode.all()
    assert int(fsm.base_path.index[0]) == 1
    assert int(fsm.base_path.index[1]) == 0
    assert torch.isfinite(buffers.base).all()
    assert (buffers.gripper == 0).all()
    before = fsm.last_ee_command_world.clone()
    state["root_states"][:, 0] += 0.02
    fsm.command(state, buffers)
    torch.testing.assert_close(
        fsm.last_ee_command_world - before, torch.tensor([[0.02, 0, 0]]).expand(2, -1)
    )


def test_release_dispatches_top_and_side_rows_without_an_idle_ik_stage(monkeypatch):
    from types import SimpleNamespace

    from gr00t.rl.pick.tensor_fsm import TensorPickFSM
    from gr00t.rl.tests.test_pick_tensor_fsm import batch

    env, controllers, state = batch(monkeypatch)
    fsm = TensorPickFSM(env, controllers)
    _, fsm.stage_specs, fsm.stage_interfaces = stage_definitions(basket=True, place=True)
    fsm.place_enabled = True
    fsm.transfer = SimpleNamespace(
        to_basket=False,
        external_top=torch.tensor([True, False]),
        placement_supported=lambda state: torch.ones(2, dtype=torch.bool),
    )
    fsm.stage.fill_(int(S.RELEASE_OBJECT))
    fsm.settled.fill_(29)
    monkeypatch.setattr(
        fsm,
        "record_acceptance",
        lambda stage, rows, conditions, **kwargs: torch.ones(len(rows), dtype=torch.bool),
    )
    monkeypatch.setattr(fsm, "unexpected_contact_forces", lambda state: state["contact_forces_w"])
    events = fsm.advance(state)
    assert fsm.stage.tolist() == [int(S.CLOSE_AFTER_PLACE), int(S.RETRACT_AFTER_PLACE)]
    assert events["close_after_place_plan"].tolist() == [0]
    assert events["retract_after_place_plan"].tolist() == [1]


def test_floor_support_identity_does_not_alias_furniture_or_missing_hits():
    from gr00t.rl.pick.admission_policy import same_support_instance

    actual = torch.tensor([514, 0, 12, 12, -1, 514, 0])
    expected = torch.tensor([0, 514, 13, 12, 0, 0, 514])
    labels = torch.tensor([0, 0, 2, 2, 0, 0, 0])
    hits = torch.zeros(7, 3)
    intended = hits.clone()
    intended[5, 2] = .04
    normal = torch.tensor([[0., 0., 1.]]).expand(7, -1).clone()
    normal[6, 2] = -1
    result = same_support_instance(actual, expected, labels, labels, hits, intended,
                                   normal, torch.tensor([[0., 0., 1.]]).expand(7, -1))
    assert result.tolist() == [True, True, False, True, False, False, False]


def test_carry_and_place_loss_use_one_shared_retry_budget(monkeypatch):
    from gr00t.rl.robot_control.planning_geometry import _quat_rotate
    from gr00t.rl.pick.tensor_fsm import TensorPickFSM
    from gr00t.rl.tests.test_pick_tensor_fsm import batch

    env, controllers, state = batch(monkeypatch, count=2)
    for controller in controllers:
        controller.episode.update(pick_operation="pick_place", external_support={
            "object_position": [0.5, 0, 0.5], "support_z": 0.45,
        })
    fsm = TensorPickFSM(env, controllers)
    fsm.stage[:] = torch.tensor([int(S.TRANSFER_PRESET), int(S.MOVE_TO_PLACE)])
    fsm.workflow_retries[1] = 1
    inverse = state["ee_orn"].clone()
    inverse[:, 1:] *= -1
    fsm.grasp_object_relative[:] = _quat_rotate(
        inverse, state["object_state"][:, :3] - state["ee_pos"]
    )
    state["object_state"][:, 0] += .05
    for _ in range(10):
        events = fsm.advance(state)
    assert fsm.stage.tolist() == [int(S.LIFT_OBJECT), int(S.LIFT_OBJECT)]
    assert fsm.workflow_retries.tolist() == [0, 1]
    assert events["lift_object_plan"].tolist() == [0, 1]
    assert fsm.failure_code.tolist() == [0, 0]


def test_reset_arrival_restarts_after_braking_drift_outside_25mm():
    from gr00t.rl.robot_control.arrival import update_base_target_arrival
    from gr00t.rl.pick.task_config import RESET_ARRIVAL

    assert RESET_ARRIVAL.inner_distance_m == .015
    assert RESET_ARRIVAL.outer_distance_m == .025
    confirmed, steps, zero = update_base_target_arrival(
        torch.tensor([True]), torch.tensor([25]),
        torch.tensor([.032 < RESET_ARRIVAL.inner_distance_m]),
        torch.tensor([.032 < RESET_ARRIVAL.outer_distance_m]),
        required_settle_frames=RESET_ARRIVAL.settle_frames,
    )
    assert not confirmed.any() and not zero.any() and not steps.any()
