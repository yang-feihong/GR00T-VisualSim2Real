"""Continuous commanded lift, full drop recovery, and a single workflow retry."""

from types import SimpleNamespace

import pytest
import torch

from gr00t.rl.robot_control.precision import planning_tensor

from gr00t.rl.robot_control.execution import TensorCommandBuffers
from gr00t.rl.robot_control.motion_math import _euler_xyz_quat, _quat_rotate
from gr00t.rl.pick.lift import plan_continuous_lift
from gr00t.rl.pick.stages import PickStage, stage_definitions
from gr00t.rl.pick.tensor_fsm import TensorPickFSM
from gr00t.rl.pick.tensor_planning import TensorPickPlanningCoordinator
from gr00t.rl.tests.test_pick_grasp_rules import boxes
from gr00t.rl.tests.test_pick_tensor_fsm import batch


@pytest.mark.parametrize("device", ["cpu"] + (["cuda"] if torch.cuda.is_available() else []))
def test_basket_lift_translates_uniformly_toward_mount(device):
    from gr00t.rl.pick.lift import vertical_command_path

    start = torch.tensor([[0.2, -0.2, 0.75]], device=device)
    q = torch.tensor([[1.0, 0.0, 0.0, 0.0]], device=device)
    end_xy = start[:, :2] + start.new_tensor([0.03, 0.04])
    (p, rotations, length), reference, _ = vertical_command_path(
        start, start, q, start[:, 2] + 0.112, 0.02, end_xy=end_xy
    )
    n = int(length[0])
    torch.testing.assert_close(p[:, 0], planning_tensor(start))
    torch.testing.assert_close(p[:, n - 1, :2], planning_tensor(end_xy))
    velocity = torch.diff(p[0, :n], dim=0) / 0.02
    torch.testing.assert_close(velocity, velocity[:1].expand_as(velocity), atol=5e-6, rtol=1e-4)
    assert velocity[0, :2].norm() > 0
    assert torch.diff(p[0, :n, 2]).min() >= 0
    assert (torch.diff(p[0, :n], dim=0).norm(dim=-1) / 0.02).max() <= 0.05001
    torch.testing.assert_close(rotations, planning_tensor(q[:, None].expand_as(rotations)))


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_lift_starts_at_published_target_and_releases_bias_uniformly(device):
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
    torch.testing.assert_close(p[:, 0], planning_tensor(command))
    assert not torch.allclose(p[0, 0], actual[0].double())
    for row in range(3):
        n = int(lengths[row])
        points = p[row, :n]
        assert (points[1:, 2] >= points[:-1, 2]).all()
        assert (points[1:] - points[:-1]).norm(dim=-1).max() <= 0.001001
        torch.testing.assert_close(points[:, :2], planning_tensor(command[row, :2].expand(n, -1)))
        velocity = points.diff(dim=0)
        torch.testing.assert_close(velocity, velocity[:1].expand_as(velocity), atol=5e-7, rtol=1e-4)
        torch.testing.assert_close(points[-1], reference[row, n - 1])
        assert d["end_ee_world"][row, 2] - ground[row] >= 0.30
        assert d["target_object_height_world_m"][row] - ground[row] >= 0.30
        assert d["target_object_height_world_m"][row] - obj[row, 2] >= 0.10
        torch.testing.assert_close(orn[row, :n], planning_tensor(q[row].expand(n, -1)))


def set_bilateral_grasp(state):
    state["object_gripper_contact"].fill_(True)
    state["object_finger_forces"].fill_(2.0)
    closing = _quat_rotate(state["ee_orn"], state["ee_pos"].new_tensor([0, 0, 1]).expand_as(state["ee_pos"]))
    state["object_finger_contact_points"] = state["object_state"][:, None, :3] + (
        state["ee_pos"].new_tensor([-.02, .02])[None, :, None] * closing[:, None])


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
    # These fixtures model an empty room; lift candidates now always query it.
    scene = SimpleNamespace(rigid_surface_clearance=lambda p,q,points,**kw:
                            p.new_full(p.shape[:-1], .1))
    scene.select = lambda rows: scene
    monkeypatch.setattr(planner, "_external_scene_geometry", lambda *a: scene)
    monkeypatch.setattr(controls[0].collision, "gripper_pose_clearance",
                        lambda scene,p,q,aperture,**kw:p.new_full(p.shape[:-1], .1), raising=False)
    fsm.stage.fill_(int(PickStage.LIFT_OBJECT))
    fsm.command_compensation.intended[:] = state["ee_pos"]
    fsm.last_ee_command_world[:] = state["ee_pos"] - state["ee_pos"].new_tensor([0, 0, 0.025])
    fsm.remember_world_command(fsm.rows,fsm.last_ee_command_world.clone(),state["ee_orn"])
    planner.plan_lift(fsm, state, fsm.rows)
    return env, controls, state, fsm, planner




def test_lift_keeps_planned_reference_and_clock_despite_tracking_error(monkeypatch):
    env, _, state, fsm, _ = setup_lift(monkeypatch)
    reference = fsm.lift_physical_path.positions.clone()
    command_path = fsm.arm_path.positions.clone()
    index = fsm.arm_path.index.clone()
    command = fsm.last_ee_command_world.clone()
    # The shared Cartesian executor may compensate tracking error; the lift
    # planner must retain its timed reference rather than jump to measurement.
    buffers = TensorCommandBuffers.from_env(env)
    fsm.command(state, buffers)
    torch.testing.assert_close(fsm.lift_physical_path.positions, reference)
    torch.testing.assert_close(fsm.arm_path.positions, command_path)
    torch.testing.assert_close(fsm.arm_path.index, torch.minimum(index + 1, fsm.arm_path.length - 1))
    assert (fsm.last_ee_command_world-command).norm(dim=-1).max() <= (3**.5)*.02*env.dt+1e-6
    assert (fsm.last_ee_command_world-state["ee_pos"]).norm(dim=-1).min() > .02
    assert not buffers.arm_joint_mode.any()


@pytest.mark.parametrize("basket", [False, True])
def test_lost_object_finishes_lift_then_retries_only_once(monkeypatch, basket):
    env, _, state, fsm, planner = setup_lift(monkeypatch, basket=basket)
    state['object_gripper_contact'].fill_(False)
    for _ in range(20):
        events = fsm.advance(state)
    assert fsm.stage.item() == int(PickStage.LIFT_OBJECT)
    assert fsm.workflow_retries.item() == 0
    assert not len(events.get('retry_pick_plan', []))
    # Reaching the actual endpoint, not just losing contact, permits retry.
    fsm.arm_path.index[:] = fsm.arm_path.length - 1
    state['ee_pos'] = fsm.arm_path.positions[fsm.rows, fsm.arm_path.index].clone()
    state['ee_orn'] = fsm.arm_path.orientations[fsm.rows, fsm.arm_path.index].clone()
    for _ in range(40):
        events = fsm.advance(state)
        if len(events.get('retry_pick_plan', [])): break
    assert events['retry_pick_plan'].tolist() == [0]
    assert fsm.workflow_retries.item() == 1
    # The next attempt cannot restart again.
    events = fsm.advance(state)
    assert fsm.stage.item() == int(PickStage.FAILURE)
    assert fsm.failure_code.item() == 3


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
    route_targets = []

    def approach(env, live, geometry, ground, rows, start, initial_xy,
                 target_xy, height, seeds, base_points):
        route_targets.append(target_xy.clone())
        torch.testing.assert_close(target_xy, live['object_state'][rows, :2])
        destination = start + start.new_tensor([.4, 0, 0])
        return destination, destination[:, None], torch.ones(len(rows), dtype=torch.bool), {}

    monkeypatch.setattr(tensor_planning, "plan_pick_approach", approach)

    def gaze(roots, joints, target, *a, **k):
        observed.append(target.clone())
        p = state["ee_pos"][:, None].expand(-1, roots.shape[1], -1)
        q = state["ee_orn"][:, None].expand(-1, roots.shape[1], -1)
        return p, q, {"valid": torch.ones(1, dtype=torch.bool)}

    monkeypatch.setattr(tensor_planning, "plan_approach_gaze_batch", gaze)
    planner.plan_approach(fsm, state, fsm.rows)
    assert len(route_targets) == 1 and len(observed) == 1
    torch.testing.assert_close(observed[0], state["object_state"][:, :3])
    torch.testing.assert_close(fsm.target, state["object_state"][:, :3])
    planner.finish_diagnostics()
    d = controls[0].planning_diagnostics["approach"]
    assert not d["direction_sensitive"] and d["top_allowed"]
    assert d["workflow_retry"] == 1
    assert abs(float(fsm.support_z[0])) < 1e-6
    assert fsm.base_path.length[0] > 0


@pytest.mark.parametrize("place", [False, True])
def test_successful_lift_holds_grasp_then_advances_without_an_extra_stage(monkeypatch, place):
    _, _, state, fsm, _ = setup_lift(monkeypatch)
    fsm.place_enabled = place
    fsm.stage_specs = stage_definitions(basket=False, place=place)[1]
    before = state["ee_pos"].clone()
    fsm.arm_path.index[:] = fsm.arm_path.length - 1
    state["ee_pos"] = fsm.arm_path.positions[fsm.rows, fsm.arm_path.index].clone()
    state["object_state"][:, 2] += state["ee_pos"][:, 2] - before[:, 2]
    set_bilateral_grasp(state)
    # Count only contact retention; path progress must not reset this window.
    for _ in range(60):
        fsm.advance(state)
        if fsm.settled[0] == 1:
            break
    assert fsm.settled.tolist() == [1]
    for _ in range(20):
        fsm.advance(state)
    fsm.arm_path.index[:] = fsm.arm_path.length - 2
    state["object_support_contact"].fill_(True)
    fsm.advance(state)
    assert fsm.stage.tolist() == [int(PickStage.LIFT_OBJECT)]
    assert fsm.settled.tolist() == [0]
    state["object_support_contact"].fill_(False)
    fsm.arm_path.index[:] = fsm.arm_path.length - 1
    for _ in range(49):
        fsm.advance(state)
    assert fsm.stage.tolist() == [int(PickStage.LIFT_OBJECT)]
    assert fsm.settled.tolist() == [49]
    events = fsm.advance(state)
    destination = PickStage.TRANSFER_PRESET if place else PickStage.SUCCESS
    assert fsm.stage.tolist() == [int(destination)]
    assert stage_definitions(basket=False, place=place)[1][PickStage.LIFT_OBJECT].successors[0] == destination
    assert {key for key, rows in events.items() if len(rows)} == ({"transfer_preset_plan"} if place else {"success"})


def test_dataset_counts_success_after_retry_from_the_new_grasp_height():
    from gr00t.rl.pick.dataset import pick_acceptance_reasons
    from gr00t.rl.tests.test_pick_collection import dataset_record

    record = dataset_record(frames=70)
    record["stages"] = (
        ["LIFT_OBJECT"] * 3
        + ["LIFT_OBJECT"] * 3
        + ["APPROACH_OBJECT"] * 3
        + ["LIFT_OBJECT"] * 11
        + ["LIFT_OBJECT"] * 50
    )
    record["pre"]["object_state"][:, 2] = 1.02
    record["pre"]["object_state"][6:, 2] = 0.01
    record["post"]["object_state"][:, 2] = 0.32
    record["post"]["ee_pos"][:, 2] = 0.43
    summary = {"success": True, "workflow_retries": 1}
    assert not pick_acceptance_reasons(record, summary, {"accepted": True})
    record["post"]["object_state"][-1, 2] = 0.08
    assert not pick_acceptance_reasons(
        record, summary, {"accepted": True}
    )






def test_basket_retry_replans_current_pose_without_base_approach(monkeypatch):
    from gr00t.rl.pick import tensor_planning
    from gr00t.rl.pick.grasp_rules import placement_profile

    env, controls, state, fsm, planner = setup_lift(monkeypatch, basket=True)
    fsm.workflow_retries[:] = 1
    fsm.stage.fill_(int(PickStage.MOVE_TO_GRASP))
    fsm.stage_entry_from.fill_(int(PickStage.LIFT_OBJECT))
    fsm.grasp_retries[:] = 2
    fsm.axial_phase[:] = 2
    fsm.axial_motion_started[:] = True
    state["object_state"][:, :3] = torch.tensor([[0.1, 0.02, 0.8]])
    state["object_state"][:, 3:7] = _euler_xyz_quat(torch.tensor([[0.0, torch.pi / 2, 0.0]]))
    scene = SimpleNamespace(select=lambda rows: scene)
    planner.carry_geometry = scene
    planner.basket_geometry = SimpleNamespace(
        update=lambda live: scene, with_target=lambda live: (scene, scene)
    )
    observed = []

    def replan(local, points, mask, ground, *a, **kw):
        assert kw["force_top_down"]
        assert kw["target_geometry"] is scene and kw["transit_geometry"] is scene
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
    monkeypatch.setattr(tensor_planning, "plan_pick_approach", forbidden)
    planner.plan_move_to_grasp(fsm, state, fsm.rows)
    assert not observed[0]["direction_sensitive"].item()
    torch.testing.assert_close(fsm.target, state["object_state"][:, :3])
    assert fsm.grasp_retries.tolist() == [0] and fsm.workflow_retries.tolist() == [1]
    assert not fsm.axial_motion_started.any() and not fsm.axial_phase.any()
    fsm.command(state, TensorCommandBuffers.from_env(env))


@pytest.mark.parametrize("retry", [0, 1])
def test_lift_uses_same_height_reference_for_every_attempt(monkeypatch, retry):
    _, _, state, fsm, planner = setup_lift(monkeypatch)
    seated = state["object_state"][:, 2].clone()
    fsm.initial_object_z[:] = seated + 0.04
    fsm.workflow_retries.fill_(retry)
    planner.plan_lift(fsm, state, fsm.rows)
    expected_origin = seated + 0.04
    torch.testing.assert_close(fsm.initial_object_z, expected_origin)
    diagnostics = planner.carry_diagnostics[-1][-1]
    torch.testing.assert_close(diagnostics["acceptance_lift_origin_world_z_m"], expected_origin)
    assert (diagnostics["target_object_height_world_m"] >= expected_origin + 0.10).all()
    torch.testing.assert_close(fsm.arm_path.positions[:, 0], fsm.last_ee_command_world)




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


@pytest.mark.parametrize("rise, accepted", [(0.085, True), (0.075, True), (0.0, True)])
def test_online_retention_does_not_require_net_rise(monkeypatch, rise, accepted):
    _, _, state, fsm, _ = setup_lift(monkeypatch)
    before = state["ee_pos"].clone()
    fsm.arm_path.index[:] = fsm.arm_path.length - 1
    state["ee_pos"] = fsm.arm_path.positions[fsm.rows, fsm.arm_path.index].clone()
    state["object_state"][:, 2] += state["ee_pos"][:, 2] - before[:, 2]
    set_bilateral_grasp(state)
    fsm.initial_object_z[:] = state["object_state"][:, 2] - rise
    # Reseating while retained must not block an otherwise valid lift.
    fsm.grasp_object_relative.add_(0.03)
    for _ in range(100):
        fsm.advance(state)
        if fsm.stage[0] != int(PickStage.LIFT_OBJECT):
            break
    assert (fsm.stage[0] == int(PickStage.SUCCESS)).item() == accepted
    assert (fsm.min_lift_m >= 0.10).all()


@pytest.mark.parametrize("rise, accepted", [(0.085, True), (0.075, True), (0.0, True)])
def test_dataset_retention_does_not_require_net_rise(rise, accepted):
    from gr00t.rl.pick.dataset import pick_acceptance_reasons
    from gr00t.rl.tests.test_pick_collection import dataset_record

    record = dataset_record(frames=70)
    record["pre"]["object_state"][:, 2] = 0.4
    record["post"]["object_state"][:, 2] = 0.4 + rise
    record["post"]["ee_pos"][:, 2] = 0.6
    reasons = pick_acceptance_reasons(record, {"success": True}, {"accepted": True})
    assert (not reasons) == accepted


@pytest.mark.parametrize("height, accepted", [(0.285, True), (0.275, True), (0.1, True)])
def test_online_retention_does_not_require_ground_height(monkeypatch, height, accepted):
    _, _, state, fsm, _ = setup_lift(monkeypatch)
    before = state["ee_pos"].clone()
    fsm.arm_path.index[:] = fsm.arm_path.length - 1
    state["ee_pos"] = fsm.arm_path.positions[fsm.rows, fsm.arm_path.index].clone()
    state["object_state"][:, 2] += state["ee_pos"][:, 2] - before[:, 2]
    set_bilateral_grasp(state)
    fsm.command_compensation.ground_z[:] = state["object_state"][:, 2] - height
    for _ in range(100):
        fsm.advance(state)
        if fsm.stage[0] != int(PickStage.LIFT_OBJECT):
            break
    assert (fsm.stage[0] == int(PickStage.SUCCESS)).item() == accepted


@pytest.mark.parametrize("key", ["object_state", "ee_pos"])
@pytest.mark.parametrize("height, accepted", [(0.285, True), (0.275, True), (0.1, True)])
def test_dataset_retention_does_not_require_ground_height(key, height, accepted):
    from gr00t.rl.pick.dataset import pick_acceptance_reasons
    from gr00t.rl.tests.test_pick_collection import dataset_record

    record = dataset_record(frames=70)
    record["pre"]["object_state"][:, 2] = 0.1
    record["post"]["object_state"][:, 2] = 0.4
    record["post"]["ee_pos"][:, 2] = 0.5
    record["post"][key][:, 2] = height
    reasons = pick_acceptance_reasons(record, {"success": True}, {"accepted": True})
    assert (not reasons) == accepted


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
    scene = SimpleNamespace(select=lambda rows: scene)
    monkeypatch.setattr(planner, "_external_scene_geometry", lambda *a: scene)
    planned = []

    def approach(env, live, geometry, ground, rows, start, *args):
        planned.append(rows.clone())
        return destination, destination[:, None], torch.ones(len(rows), dtype=torch.bool), {}

    monkeypatch.setattr(tensor_planning, "plan_pick_approach", approach)

    def forbidden(*a, **k):
        pytest.fail("Small retry error must hold, without a new gaze trajectory")

    monkeypatch.setattr(tensor_planning, "plan_approach_gaze_batch", forbidden)
    planner.plan_approach(fsm, state, fsm.rows)
    buffers = TensorCommandBuffers.from_env(env)
    fsm.command(state, buffers)
    assert len(planned) == 1
    assert buffers.base.eq(0).all()
    assert not fsm.approach_adjusting.any()
    torch.testing.assert_close(fsm.last_ee_command_world, old_ee)
    torch.testing.assert_close(fsm.last_ee_command_orientation, old_q)


@pytest.mark.parametrize("height", [.299, .29999, .30001])
def test_compensation_near_30cm_has_finite_uniform_release(height):
    from gr00t.rl.pick.lift import vertical_command_path
    physical=torch.tensor([[.6,0,height]])
    command=physical-torch.tensor([[0,0,.025]])
    q=torch.tensor([[1.,0,0,0]])
    (positions,_,lengths),reference,report=vertical_command_path(
        command,physical,q,physical[:,2]+.112,.02
    )
    assert not report["trajectory_capacity_exceeded"].any()
    n=int(lengths[0]);assert n<1000
    torch.testing.assert_close(positions[:,0],planning_tensor(command))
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


def test_lift_without_any_collision_free_candidate_fails_before_publication(monkeypatch):
    _, controls, state, fsm, planner = setup_lift(monkeypatch)
    before = fsm.arm_path.positions.clone()
    monkeypatch.setattr(controls[0].collision, "gripper_pose_clearance",
                        lambda scene,p,q,aperture,**kw:p.new_full(p.shape[:-1], -.001))
    planner.plan_lift(fsm, state, fsm.rows)
    assert fsm.failure_code.tolist() == [24]
    assert fsm.stage.tolist() == [int(PickStage.FAILURE)]
    torch.testing.assert_close(fsm.arm_path.positions, before)
    assert not planner.carry_diagnostics[-1][-1]["lift_route_search_found"].any()


def test_lift_retry_does_not_require_actual_closed_jaws_or_20n_clearance(monkeypatch):
    env, _, state, fsm, _ = setup_lift(monkeypatch)
    state['object_gripper_contact'].fill_(False)
    state['object_finger_forces'].zero_()
    state['dof_pos'][:,env.gripper_joint_ids] = -.6
    state['contact_forces_w'].fill_(100.)
    buffers = TensorCommandBuffers.from_env(env)
    fsm.command(state,buffers)
    assert buffers.gripper.eq(0).all()
    assert not buffers.arm_joint_mode.any()
    fsm.arm_path.index[:] = fsm.arm_path.length - 1
    state['ee_pos'] = fsm.arm_path.positions[fsm.rows,fsm.arm_path.index].clone()
    state['ee_orn'] = fsm.arm_path.orientations[fsm.rows,fsm.arm_path.index].clone()
    for _ in range(40):
        events = fsm.advance(state)
        if len(events.get('retry_pick_plan',[])):break
    assert events['retry_pick_plan'].tolist() == [0]
    assert fsm.failure_code.item() == 0
    assert fsm.workflow_retries.item() == 1
