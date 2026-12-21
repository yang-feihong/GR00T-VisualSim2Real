"""Guard the online GPU planning boundary against host/row dispatch regressions."""

import ast
import inspect
import json
import textwrap
from types import SimpleNamespace

import pytest
import torch

from gr00t.rl.auto_open.tensor_planning import TensorPlanningCoordinator
from gr00t.rl.auto_open.tensor_stage_planning import GPUStagePlanningMixin
from gr00t.rl.auto_open.pull_entry_gpu import PullEntryGPU
from gr00t.rl.auto_open.tensor_fsm import PullTensorHistory


ONLINE_METHODS = [
    TensorPlanningCoordinator._inverse_pose_bank,
    TensorPlanningCoordinator.plan_pose_path,
    TensorPlanningCoordinator.plan_pull_insert,
    TensorPlanningCoordinator.plan_pull_open,
    TensorPlanningCoordinator.plan_initial_pull_station,
    TensorPlanningCoordinator._pull_station_scene_clear,
    TensorPlanningCoordinator._pull_station_routes,
    PullEntryGPU.plan,
] + [
    getattr(GPUStagePlanningMixin, name)
    for name in dir(GPUStagePlanningMixin)
    if name.startswith("plan_") or name in ("_stage_path", "_sample_gpu_retract")
]


@pytest.mark.parametrize("method", ONLINE_METHODS, ids=lambda method: method.__name__)
def test_online_planning_never_reads_device_values_on_host(method):
    tree = ast.parse(textwrap.dedent(inspect.getsource(method)))
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
            assert node.func.attr not in {"cpu", "numpy", "tolist", "item"}, (
                method.__name__,
                node.func.attr,
            )
        if isinstance(node, ast.Name):
            assert node.id not in {"np", "scipy"}
        if isinstance(node, ast.Attribute):
            assert node.attr != "controllers", method.__name__


def test_unobserved_candidate_diagnostics_export_as_json_null():
    history = PullTensorHistory(1)
    history.append_batch(
        torch.tensor([0]),
        {
            "errors": torch.tensor([[float("inf"), float("nan"), 0.002]]),
            "selected_attempt": torch.tensor([2]),
        },
    )
    record = history[0][0]
    assert record == {"errors": [None, None, pytest.approx(0.002)], "selected_attempt": 2}
    json.dumps(record, allow_nan=False)


@pytest.mark.parametrize("phase", [0,1,3])
@pytest.mark.parametrize("accepted", [False,True])
def test_all_insertion_cycles_share_goal_then_route_planner(phase,accepted):
    from gr00t.rl.scripts.doorman_auto_open import Stage
    planner=TensorPlanningCoordinator.__new__(TensorPlanningCoordinator)
    planner.Stage=Stage
    planner.stats=dict(batches=0,requests=0,errors=0,labels={})
    calls,installs,failures=[],[],[]
    def plan(fsm,state,rows,**kwargs):
        calls.append(kwargs['contact_panel'])
        p=torch.zeros(len(rows),2,3)
        q=torch.tensor([1.,0.,0.,0.]).expand(len(rows),2,4)
        return dict(valid=torch.full((len(rows),),accepted),candidate_feasible=torch.full((len(rows),2),accepted),
            positions=p,orientations=q,lengths=torch.full((len(rows),),2),contact_point=p[:,0],
            orientation=q[:,0],face_offset_local=p[:,0],endpoint=p[:,0],selected=torch.zeros_like(rows))
    planner._plan_gap_insert=plan
    fsm=SimpleNamespace(device='cpu',pull_cycle=torch.full((2,),phase),
        record_acceptance=lambda *args:None,record_pull_cycle=lambda *args:None,
        install_pull_insert_tensor=lambda rows,*args,**kwargs:installs.append(rows.tolist()),
        fail=lambda rows,code:failures.extend(rows.tolist()))
    planner.plan_pull_insert(fsm,{},torch.arange(2))
    assert calls==[phase>0]
    assert installs==[[0,1] if accepted else []]
    assert failures==([] if accepted else [0,1])
    assert fsm.pull_cycle.tolist()==[max(1,phase)]*2


@pytest.mark.parametrize("dtype", [torch.float64, torch.float32])
def test_routing_minkowski_boundary_agrees_with_convex_hull_reference(dtype):
    import numpy as np
    from scipy.spatial import ConvexHull
    from gr00t.rl.auto_open.pull_entry_gpu import _minkowski_polygon, _polygon_halfspaces, _free

    angles = torch.arange(257, dtype=torch.float64) * (2.0 * torch.pi / 257)
    polygon = torch.stack((angles.cos() * 0.07, angles.sin() * 0.035), -1)[None].to(dtype)
    rectangle = torch.tensor([[[0.1, 0.8], [0.14, 0.8], [0.14, 1.8], [0.1, 1.8]]], dtype=dtype)
    boundary = _minkowski_polygon(polygon, rectangle)
    obstacles = _polygon_halfspaces(boundary)
    combinations = (
        (rectangle.double()[:, :, None] - polygon.double()[:, None]).flatten(1, 2)[0].numpy()
    )
    oracle = ConvexHull(combinations)
    vertices = torch.from_numpy(combinations[oracle.vertices])[None]
    assert _free(vertices, [obstacles]).all()
    rng = np.random.default_rng(42)
    queries = rng.uniform([-0.1, 0.6], [0.4, 2.0], (2000, 2))
    expected = ~((queries @ oracle.equations[:, :2].T + oracle.equations[:, 2]) < -1.0e-8).all(1)
    assert np.array_equal(_free(torch.from_numpy(queries)[None], [obstacles])[0].numpy(), expected)


@pytest.mark.parametrize("capacity, expected", [(16, False), (128, True)])
def test_visibility_graph_does_not_confuse_waypoint_capacity_with_connectivity(
    monkeypatch, capacity, expected
):
    from gr00t.rl.auto_open import pull_entry_gpu as gpu

    x = torch.cat((torch.tensor([0.0, 64.0]), torch.arange(1.0, 64.0)))
    points = torch.stack((x, torch.zeros_like(x)), -1)[None]
    available = torch.ones(1, len(x), dtype=torch.bool)
    obstacles = gpu._Obstacles(
        torch.zeros(1, 1, 1, 2), torch.zeros(1, 1, 1), torch.ones(1, 1, 1, dtype=torch.bool)
    )
    monkeypatch.setattr(
        gpu, "_visible", lambda a, b, obstacles, **kwargs: (a[..., 0] - b[..., 0]).abs() <= 1.0
    )
    route, length, safe = gpu._solve_visibility(points, available, obstacles, capacity, 1024)
    assert safe.item() is expected
    if expected:
        assert length.item() == 65
        torch.testing.assert_close(route[0, :65, 0], torch.arange(65.0))


def test_entry_route_capacity_matches_physical_path_bank_capacity():
    from gr00t.rl.tests.test_auto_open_pull_entry_gpu import fixture

    cache, _, _ = fixture(max_samples=1024)
    assert cache.max_route_nodes == cache.max_samples == 1024


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
def test_pose_path_rejection_reduction_runs_on_cuda(monkeypatch):
    from gr00t.rl.auto_open import tensor_planning
    from gr00t.rl.robot_control import pose_planning
    from gr00t.rl.robot_control.motion_targets import PaddedPathBank
    from gr00t.rl.scripts.doorman_auto_open import Stage

    device = "cuda"
    planner = TensorPlanningCoordinator.__new__(TensorPlanningCoordinator)
    planner.Stage = Stage
    planner.arm_joint_ids = torch.arange(6, device=device)
    planner.joint_limits = torch.tensor([[-3.0, 3.0]] * 6, device=device)
    planner.path_diagnostics = []
    planner.stats = dict(batches=0, requests=0, errors=0, labels={})
    bank = PaddedPathBank(2, 4, device)
    quat = torch.tensor([1.0, 0.0, 0.0, 0.0], device=device).expand(2, 3, -1)
    bank.install_tensor(
        torch.arange(2, device=device),
        torch.zeros(2, 3, 3, device=device),
        quat,
        torch.full((2,), 3, device=device),
    )
    failed = []
    fsm = SimpleNamespace(
        device=device, env=None,
        pull_open_path=bank,
        stage=torch.full((2,), int(Stage.PRY_DOOR_OPEN), device=device),
        fail=lambda rows, code: failed.append(rows.clone()),
        record_acceptance=lambda *args: None,
    )

    def inverse(position, orientation, **kwargs):
        error = torch.zeros_like(position)
        error[-1, 0] = 0.02
        return SimpleNamespace(
            command_position_world=position,
            command_orientation_world_wxyz=orientation,
            position_error=error,
            orientation_error=torch.zeros_like(error),
            arm_joint_positions=torch.zeros(len(position), 6, device=device),
        )

    monkeypatch.setattr(pose_planning, "solve_pose_targets", inverse)
    root = torch.zeros(2, 13, device=device)
    root[:, 3] = 1.0
    planner.plan_pose_path(
        fsm,
        dict(root_states=root, dof_pos=torch.zeros(2, 6, device=device),
             ee_pos=bank.positions[:,0]+.1, ee_orn=bank.orientations[:,0],
             ee_goal_cart_world=bank.positions[:,0], ee_goal_orn_quat_world=bank.orientations[:,0]),
        torch.arange(2, device=device),
        bank_name="pull_open_path",
        prediction_tolerance=0.004,
    )
    assert torch.equal(failed[0], torch.tensor([1], device=device))
