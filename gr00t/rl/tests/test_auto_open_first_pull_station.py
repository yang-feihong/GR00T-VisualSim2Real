import ast
import math
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from gr00t.rl.auto_open.first_pull_station import station_candidates, station_clearances
from gr00t.rl.auto_open.pull_station import PullStationConfig
from gr00t.rl.auto_open.tensor_fsm import TensorDoorFSM, PullTensorHistory
from gr00t.rl.auto_open.tensor_planning import TensorPlanningCoordinator
from gr00t.rl.scripts.doorman_auto_open import Stage
from gr00t.rl.robot_control.base_trajectory import BasePoseTrajectory


def test_initial_station_executes_supplied_route_without_inserting_a_retreat():
    fsm = TensorDoorFSM.__new__(TensorDoorFSM)
    fsm.Stage, fsm.device, fsm.pull_door = Stage, "cpu", True
    fsm.stage = torch.full((2,), int(Stage.STOW_ARM_AND_CLOSE_GRIPPER))
    fsm.stage_steps = torch.zeros(2, dtype=torch.int64)
    fsm.pull_base_entry_pose = torch.zeros(2, 3)
    fsm.pull_base_trajectory = BasePoseTrajectory(2, "cpu")
    fsm.dt = 0.02
    fsm.pull_station_xy = torch.zeros(2, 2)
    fsm.pull_station_yaw = torch.zeros(2)
    fsm.pull_initial_station_xy = torch.zeros(2, 2)
    fsm.pull_initial_station_yaw = torch.zeros(2)
    fsm.pull_gap_xy = torch.zeros(2, 2)
    fsm.pull_planned_frame_clearance = torch.zeros(2)
    fsm.pull_planned_wall_clearance = torch.zeros(2)
    fsm.pull_frame_clear_steps = torch.zeros(2, dtype=torch.int64)
    fsm.align_panel_arm_joint_target = torch.zeros(2, 6)
    fsm.env = SimpleNamespace(arm_joint_ids=torch.arange(6))
    fsm.reset_base_arrival = lambda rows, profile: None
    fsm.transition = lambda rows, stage: fsm.stage.__setitem__(rows, int(stage))
    root = torch.zeros(2, 13)
    root[:, :2] = torch.tensor([[1.0, 2.0], [3.0, 4.0]])
    root[0, 3] = 1.0
    root[1, 3:7] = torch.tensor([math.sqrt(0.5), 0.0, 0.0, math.sqrt(0.5)])
    rows = torch.arange(2)
    fsm.begin_move_to_gap_station({"root_states": root, "dof_pos": torch.zeros(2, 6)}, rows)
    target = torch.tensor([[2.0, 3.0], [4.0, 5.0]])
    route = torch.tensor([[[1., 3., 0.], [2., 3., 0.]],
                          [[4., 4., 0.], [4., 5., 0.]]])
    fsm.install_initial_pull_station(
        rows, target, torch.zeros(2), target, torch.ones(2), torch.ones(2), route=route
    )
    boundary = fsm.pull_base_trajectory.first_segment_end
    torch.testing.assert_close(fsm.pull_base_trajectory.poses[rows, boundary], route[:, 0])
    torch.testing.assert_close(fsm.pull_station_xy, target)
    assert fsm.pull_base_trajectory.length.min() > 2
    torch.testing.assert_close(
        fsm.pull_base_trajectory.poses[rows, fsm.pull_base_trajectory.length - 1, :2], target
    )


@pytest.mark.parametrize("side", [-1.0, 1.0])
def test_local_station_coordinates_include_wall_and_frame_origin(side):
    config = PullStationConfig()
    hinge = torch.tensor([[3.0, -2.0, 0.0]])
    normal, tangent = torch.tensor([[1.0, 0.0, 0.0]]), torch.tensor([[0.0, side]])
    xy, yaw, local = station_candidates(
        hinge,
        normal,
        tangent,
        torch.tensor([1.2]),
        torch.tensor([0.01]),
        torch.full((1, 2, 3), 0.5),
        config,
    )
    from gr00t.rl.auto_open.gap_stance_sampling import sample_gap_stances
    expected = sample_gap_stances(torch.tensor([0.5]))[0]
    torch.testing.assert_close(local[0, 0], expected)
    torch.testing.assert_close(
        xy[0, 0], torch.stack((3.01 + expected[0], -2.0 + side * (1.2 + expected[1])))
    )
    forward = torch.stack((yaw.cos(), yaw.sin()), -1)
    torch.testing.assert_close(
        forward[0, 0],
        torch.stack((torch.deg2rad(expected[2]).cos(), side * torch.deg2rad(expected[2]).sin())),
    )


def test_initial_station_random_stream_is_batch_independent_and_does_not_consume_pull_cycle():
    fsm = TensorDoorFSM.__new__(TensorDoorFSM)
    fsm.Stage = Stage
    fsm.pull_station_config = PullStationConfig()
    fsm.pull_station_seeds = torch.tensor([1700, 1701, 1702, 1703])
    fsm.stage_visit = torch.ones(4, max(int(s) for s in Stage) + 1, dtype=torch.int64)
    fsm.pull_cycle = torch.zeros(4, dtype=torch.int64)
    full = fsm.sample_initial_pull_stations(torch.arange(4))
    torch.testing.assert_close(
        full[[3, 1]], fsm.sample_initial_pull_stations(torch.tensor([3, 1])), atol=0, rtol=0
    )
    assert not torch.equal(full[0], full[1])
    assert not fsm.pull_cycle.any()


def test_clearance_uses_limbs_not_only_trunk():
    root = torch.tensor([[0.0, 0.0, 0.5, 1.0, 0.0, 0.0, 0.0]])
    bodies = root[:, None].expand(-1, 2, -1).clone()
    bodies[:, 1, 0] = -0.3
    wall, frame = station_clearances(
        root,
        bodies,
        torch.zeros(2, 1, 3),
        torch.arange(2),
        torch.tensor([[[0.35, 0.8]]]),
        torch.zeros(1, 1),
        torch.tensor([[1.0, 0.0, 0.0]]),
        torch.tensor([[0.0, 1.0]]),
        torch.zeros(1, 3),
        torch.zeros(1),
        torch.zeros(1),
    )
    torch.testing.assert_close(wall, torch.tensor([[0.05]]))
    torch.testing.assert_close(frame, torch.tensor([[0.8]]))


@pytest.mark.parametrize("use_forecast", [True, False])
@pytest.mark.parametrize("scene_safe", [True, False])
@pytest.mark.parametrize("route_safe", [True, False])
def test_coordinator_uses_offline_stances_without_manipulation_prechecks(
    monkeypatch, use_forecast, scene_safe, route_safe
):
    from gr00t.rl.auto_open import tensor_planning

    config = PullStationConfig(first_candidate_count=3)
    installs, failures, conditions = [], [], []
    fsm = SimpleNamespace(
        device="cpu",
        pull_station_config=config,
        env=SimpleNamespace(
            get_goal_reference_origin=lambda: torch.zeros(1, 3),
            get_goal_reference_quat=lambda: torch.tensor([[1.0, 0.0, 0.0, 0.0]]),
            get_goal_center_offset_local=lambda: torch.zeros(1, 3),
        ),
        pull_first_station_attempts=torch.zeros(1, dtype=torch.int64),
        hinge_world=torch.zeros(1, 3),
        door_normal=torch.tensor([[1.0, 0.0, 0.0]]),
        pull_free_direction=torch.tensor([[0.0, 1.0]]),
        pull_frame_edge=torch.full((1,), 1.2),
        pull_wall_front=torch.full((1,), .1),
        sample_initial_pull_stations=lambda rows: torch.full((1, 3, 3), 0.5),
        pull_motion_points=None,
        pull_motion_body_indices=None,
        pull_cycle_pose_grid=torch.zeros(27, 2),
        pull_hardware_z=torch.zeros(1, 2),
        pull_panel_config=SimpleNamespace(position_tolerance_m=0.004),
        # A left door rotates about negative world Z, but still queries +5deg.
        hinge_axis_sign=-torch.ones(1),
        hinge_idx=0,
        pull_free_edge=torch.ones(1),
        install_initial_pull_station=lambda rows, *args, **kwargs: installs.append(rows.clone()),
        pull_initial_station_history=PullTensorHistory(1),
        record_acceptance=lambda *args: conditions.append(args),
        fail=lambda rows, code: failures.append((rows.clone(), code)),
    )
    monkeypatch.setattr(
        tensor_planning, "station_clearances", lambda *args: (torch.full((1,3),.06), torch.full((1,3),.06))
    )
    def forbidden(*args,**kwargs):
        pytest.fail('station selection must not search insertion or pry feasibility')
    monkeypatch.setattr(tensor_planning,'first_insertion_residuals',forbidden,raising=False)
    planner = TensorPlanningCoordinator.__new__(TensorPlanningCoordinator)
    planner._pull_station_scene_clear = lambda fsm, state, rows, xy, yaw: torch.full(
        xy.shape[:2], scene_safe, dtype=torch.bool)
    planner._pull_station_routes = lambda fsm, state, rows, xy, yaw, feasible, selected: (
        torch.cat((xy[:, 1:2], yaw[:, 1:2, None]), -1),
        feasible.any(-1) & route_safe, selected)
    planner._plan_gap_insert=forbidden
    planner._plan_pull_open=forbidden
    planner._gap_prediction_model=forbidden
    planner.Stage, planner.pull_geometry, planner.arm_joint_ids, planner.joint_limits = (
        Stage,
        None,
        torch.arange(6),
        None,
    )
    planner.stats = dict(batches=0, requests=0, errors=0, labels={})
    planner.retract_scene = SimpleNamespace(update=lambda state: None)
    planner.plan_initial_pull_station(
        fsm,
        dict(
            root_states=torch.zeros(1, 13),
            robot_body_state_w=torch.zeros(1, 1, 13),
            door_joint_position=torch.full((1, 1), math.radians(5.)),
            dof_pos=torch.zeros(1, 6),
        ),
        torch.tensor([0]),
        **(
            dict(arrival_xy_error=torch.zeros(1, 2), arrival_yaw_error=torch.zeros(1))
            if use_forecast
            else {}
        ),
    )
    record = fsm.pull_initial_station_history[0][0]
    accepted = scene_safe and route_safe
    # Runtime must use the offline closed-panel edge, not the old frame/wall origin.
    assert record['sampling_origin_world_xy'] == [0., 1.]
    assert abs(record['sampling_start_angle_deg'] - 5.) < 1e-5
    local = torch.tensor(record['candidate_local_x_y_yaw_deg'])
    world = torch.tensor(record['candidate_xy_world_m'])
    torch.testing.assert_close(world, local[:, :2] + torch.tensor([0., 1.]))
    assert record["scene_collision_clear"] == [scene_safe] * 3
    assert record["selected_attempt"] == (0 if accepted else -1)
    assert record["manipulation_precheck_enabled"] is False
    assert "path_max_position_error_m" not in record
    assert "station_full_insertion_candidate_exists" not in conditions[0][2]
    assert installs[0].tolist() == ([0] if accepted else [])
    assert failures[0][0].tolist() == ([] if accepted else [0])
    assert failures[0][1] == 55


@pytest.mark.parametrize('device', ['cpu', 'cuda'])
def test_pull_station_reuses_robot_scene_collision_with_correct_scene_owners(device):
    if device == 'cuda' and not torch.cuda.is_available():
        pytest.skip('CUDA unavailable')
    from gr00t.rl.robot_control.scene_collision import BoxSceneCollision
    scene = BoxSceneCollision(
        torch.tensor([[[0., 0., .5]], [[2., 0., .5]]], device=device),
        torch.eye(3, device=device).expand(2, 1, 3, 3),
        torch.full((2, 1, 3), .1, device=device))
    updates = []
    scene.update = lambda state: updates.append(state)
    model = SimpleNamespace(
        local_boxes=lambda joints: (torch.zeros(2, 1, 3, device=device),
                                   torch.eye(3, device=device).expand(2, 1, 3, 3)),
        half=torch.full((1, 3), .1, device=device),
        nonfoot=torch.ones(1, dtype=torch.bool, device=device))
    from gr00t.rl.robot_control.base_trajectory import BaseTrajectoryConfig
    fsm = SimpleNamespace(env=SimpleNamespace(_shared_robot_collision_model=model), dt=.02,
                          pull_base_trajectory=SimpleNamespace(config=BaseTrajectoryConfig()))
    state = dict(root_states=torch.tensor([[0., 0., .5, 1., 0., 0., 0.]] * 2, device=device),
                 dof_pos=torch.zeros(2, 1, device=device))
    planner = TensorPlanningCoordinator.__new__(TensorPlanningCoordinator)
    planner.retract_scene = scene
    clear = planner._pull_station_scene_clear(
        fsm, state, torch.tensor([1, 0], device=device),
        torch.tensor([[[2., 0.], [3., 0.]], [[0., 0.], [1., 0.]]], device=device),
        torch.zeros(2, 2, device=device))
    assert clear.tolist() == [[False, True], [False, True]]
    assert updates == [state]
    rows = torch.tensor([1, 0], device=device)
    xy = torch.tensor([[[2., 0.], [3., 0.]], [[0., 0.], [1., 0.]]], device=device)
    routes, found, chosen = planner._pull_station_routes(
        fsm, state, rows, xy, torch.zeros(2, 2, device=device), clear,
        torch.ones(2, dtype=torch.long, device=device))
    # Scene 1 needs a detour around x=2; scene 0 starts inside an obstacle.
    assert found.tolist() == [True, False]
    assert chosen[0] == 1
    assert routes[0, :, 1].abs().max() > .2
    torch.testing.assert_close(routes[0, -1, :2], xy[0, 1])


def test_failure_reason_codes_are_unique():
    tree = ast.parse((Path(__file__).parents[1] / "auto_open/runtime.py").read_text())
    for node in ast.walk(tree):
        if isinstance(node, ast.Dict):
            codes = [
                key.value
                for key in node.keys
                if isinstance(key, ast.Constant) and type(key.value) is int
            ]
            assert len(codes) == len(set(codes))


def test_retry_reuses_station_entry_preserves_other_cycles_and_passes_measured_error():
    root = torch.zeros(2, 13)
    root[:, 3] = 1.0
    root[0, :2] = torch.tensor([0.42, 0.73])
    entries, plans = [], []
    fsm = SimpleNamespace(
        pull_cycle=torch.tensor([1, 3]),
        pull_station_xy=torch.tensor([[0.40, 0.79], [0.0, 0.0]]),
        pull_station_yaw=torch.zeros(2),
        begin_move_to_gap_station=lambda state, rows: entries.append(rows.tolist()),
    )
    planner = TensorPlanningCoordinator.__new__(TensorPlanningCoordinator)
    planner.plan_initial_pull_station = lambda fsm, state, rows, **kwargs: plans.append(kwargs)
    planner.retry_first_pull_station(fsm, dict(root_states=root), torch.tensor([0]))
    assert entries == [[0]]
    assert fsm.pull_cycle.tolist() == [0, 3]
    torch.testing.assert_close(plans[0]["arrival_xy_error"], torch.tensor([[0.02, -0.06]]))
    torch.testing.assert_close(plans[0]["arrival_yaw_error"], torch.zeros(1))


@pytest.mark.parametrize("inverse_dtype", [torch.float32, torch.float64])
def test_first_insertion_residuals_accept_mixed_runtime_and_inverse_precision(monkeypatch, inverse_dtype):
    from gr00t.rl.auto_open import first_pull_station as station
    from gr00t.rl.auto_open.panel_motion import PullPanelConfig
    cache = SimpleNamespace(max_samples=2, _sample=None, target_scene=None)
    for name in ("hinge_world", "door_normal", "tangent", "panel_width", "panel_center",
                 "panel_half_thickness", "hinge_axis_sign", "hinge_idx"):
        setattr(cache, name, torch.zeros(1, 3))
    roots = torch.zeros(1, 13); roots[:, 3] = 1
    state = dict(root_states=roots, dof_pos=torch.zeros(1, 6), door_joint_position=torch.zeros(1, 1))
    monkeypatch.setattr(station, "b2z1_gripper_pose_and_jacobian",
                        lambda p, q, joints: (p, torch.eye(3).expand(len(p), 3, 3), None))
    from gr00t.rl.auto_open import pull_insert_planning as insert
    from gr00t.rl.robot_control import pose_planning
    monkeypatch.setattr(insert, 'closed_geometry', lambda *args: (None, torch.zeros(2,3)))
    def geometry(cache, state, rows, samples, *args, **kwargs):
        p = torch.zeros(len(rows), 24, 3)
        q = torch.zeros(len(rows), 24, 4); q[..., 0] = 1
        return dict(feasible=torch.ones(len(rows),24,dtype=torch.bool),endpoint=p,orientation=q)
    monkeypatch.setattr(insert, 'insertion_targets', geometry)
    def inverse(position, orientation, **kwargs):
        error = torch.zeros(len(position), 3, dtype=inverse_dtype)
        error[:24,0]=.002;error[24:,0]=.005
        return SimpleNamespace(position_error=error, orientation_error=torch.zeros_like(error))
    monkeypatch.setattr(pose_planning, 'solve_pose_targets', inverse)
    safe, error, angle = station.first_insertion_residuals(
        cache, state, torch.tensor([0]), torch.zeros(1, 3, 2), torch.zeros(1, 3),
        torch.tensor([[True, True, False]]), torch.zeros(1, 2), torch.arange(6),
        torch.tensor([[-3., 3.]] * 6), torch.zeros(1), torch.zeros(1), torch.zeros(1, 2),
        PullPanelConfig())
    assert error.dtype == angle.dtype == torch.float64
    assert safe.flatten().tolist() == [True, False, False]
    assert error[0, :2, 0].tolist() == pytest.approx([.002, .005])
    assert torch.isinf(error[0, 2, 0])
