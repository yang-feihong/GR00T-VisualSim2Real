"""Shared prediction rejects blocked endpoints and translation/rotation sweeps."""

from types import SimpleNamespace

import pytest
import torch

from gr00t.rl.robot_control.pose_collision import (
    RobotPoseCollision,
    plan_pose_routes,
    route_is_clear,
    sample_pose_routes,
)
from gr00t.rl.robot_control.scene_collision import BoxSceneCollision


def checker(obstacles, half=(0.2, 0.1, 0.1), count=1):
    center = torch.zeros(count, 1, 3)
    axes = torch.eye(3).reshape(1, 1, 3, 3).expand(count, -1, -1, -1)
    model = SimpleNamespace(
        local_boxes=lambda joints: (center, axes),
        half=torch.tensor([half]),
        nonfoot=torch.tensor([True]),
    )
    roots = torch.tensor([[0.0, 0.0, 0.5, 1.0, 0.0, 0.0, 0.0]]).expand(count, -1).clone()
    query = BoxSceneCollision(
        torch.tensor([p for p, _ in obstacles])[None].expand(count, -1, -1),
        torch.eye(3).expand(count, len(obstacles), 3, 3),
        torch.tensor([h for _, h in obstacles])[None].expand(count, -1, -1),
    )
    return RobotPoseCollision(model, roots, torch.zeros(count, 1), query)


def test_endpoint_clear_but_direct_route_blocked_and_detour_found():
    query = checker([((1.0, 0.0, 0.5), (0.08, 0.08, 0.2))])
    rows = torch.tensor([0])
    start, goal = torch.tensor([[0.0, 0.0, 0.0]]), torch.tensor([[2.0, 0.0, 0.0]])
    assert query.clear(rows, start).all() and query.clear(rows, goal).all()
    assert not route_is_clear(query, rows, start, goal[:, None]).any()
    route, valid, detail = plan_pose_routes(query, rows, start, goal)
    assert valid.all() and detail["route_variant"].item() >= 5
    assert route_is_clear(query, rows, start, route).all()


def test_float64_sample_is_checked_and_stored_in_state_dtype():
    query=checker([((10.,10.,.5),(.1,.1,.1))])
    goals,routes,valid,record=sample_pose_routes(query,torch.tensor([0]),torch.zeros(1,3),
        lambda rows,attempt:(torch.tensor([[.5,0.,0.]],dtype=torch.float64),{}))
    assert valid.item()
    assert goals.dtype==routes.dtype==record['requested_pose'].dtype==torch.float32


@pytest.mark.parametrize('bad', [float('nan'), float('inf'), -float('inf')])
def test_nonfinite_padded_waypoint_is_rejected(bad):
    query=checker([((10.,10.,.5),(.1,.1,.1))])
    waypoints=torch.tensor([[[.5,0.,0.],[.5,0.,0.]]])
    waypoints[0,1,0]=bad
    assert not route_is_clear(query,torch.tensor([0]),torch.zeros(1,3),waypoints).item()


def test_goal_forest_reaches_another_sample_when_first_goal_is_enclosed(monkeypatch):
    from gr00t.rl.robot_control.pose_collision import search_pose_routes
    query=checker([((.8,0.,.5),(.02,.22,.2)),((1.2,0.,.5),(.02,.22,.2)),
                   ((1.,-.2,.5),(.22,.02,.2)),((1.,.2,.5),(.22,.02,.2))],half=(.025,.025,.025))
    rows=torch.tensor([0]);start=torch.zeros(1,3)
    first=torch.tensor([[1.,0.,0.]])
    _,single=search_pose_routes(query,rows,start,first,max_nodes=32)
    assert not single.item()
    pool=torch.tensor([[[1.,0.,0.],[1.,1.,0.]]])
    route,valid=search_pose_routes(query,rows,start,first,max_nodes=32,goal_candidates=pool)
    assert valid.item()
    torch.testing.assert_close(route[:,-1],pool[:,1])
    assert route_is_clear(query,rows,start,route).item()
    from gr00t.rl.robot_control import pose_collision
    def no_local_route(checker,owners,start,goal):
        return goal[:,None].expand(-1,4,-1),torch.zeros(len(owners),dtype=torch.bool),{
            'endpoint_clear':checker.clear(owners,goal),'route_variant':torch.full((len(owners),),-1)}
    monkeypatch.setattr(pose_collision,'plan_pose_routes',no_local_route)
    def sample(pending,attempt):
        return pool[:,attempt],{'sample_id':torch.tensor([attempt])}
    selected,route,valid,record=sample_pose_routes(query,rows,start,sample,max_attempts=2)
    assert valid.item() and record['sample_id'].item()==1
    torch.testing.assert_close(selected,pool[:,1])
    torch.testing.assert_close(record['requested_pose'],selected)


def test_turn_sweep_blocked_despite_clear_endpoints():
    query = checker([((0.23, 0.23, 0.5), (0.015, 0.015, 0.2))], half=(0.32, 0.05, 0.1))
    rows = torch.tensor([0])
    start, goal = torch.tensor([[0.0, 0.0, 0.0]]), torch.tensor([[0.0, 0.0, torch.pi / 2]])
    assert query.clear(rows, start).all() and query.clear(rows, goal).all()
    assert not route_is_clear(query, rows, start, goal[:, None]).any()


def test_held_goal_padding_reuses_checked_vertex_without_skipping_initial_pose():
    query=checker([((10.,10.,.5),(.1,.1,.1))]);calls=[]
    original=query.obstacles.clear
    def observed(*args,**kwargs):
        calls.append(1)
        return original(*args,**kwargs)
    query.obstacles.clear=observed
    goal=torch.tensor([[[.5,0.,0.]]]).expand(-1,64,-1)
    assert route_is_clear(query,torch.tensor([0]),torch.zeros(1,3),goal).item()
    assert len(calls)==1
    blocked=checker([((0.,0.,.5),(.1,.1,.1))])
    assert not route_is_clear(blocked,torch.tensor([0]),torch.zeros(1,3),torch.zeros(1,64,3)).item()


def test_resampling_exhaustion_and_no_mutation():
    query = checker([((2.0, 0.0, 0.5), (0.2, 0.2, 0.2))])
    start = torch.zeros(1, 3)
    original = query.corners.clone()
    calls = []

    def sample(pending, attempt):
        calls.append(attempt)
        return torch.tensor([[2.0, 0.0, 0.0]]), {}

    _, routes, valid, metadata = sample_pose_routes(query, torch.tensor([0]), start, sample)
    assert not valid.any() and metadata["sampling_attempts"].item() == 50
    assert len(calls) == 50 and (routes == start[:, None]).all()
    assert torch.equal(original, query.corners)


def test_pending_rows_stop_after_first_valid_candidate():
    query = checker([((2.0, 0.0, 0.5), (0.2, 0.2, 0.2))], count=2)
    seen = []

    def sample(pending, attempt):
        seen.append(pending.tolist())
        goals = torch.zeros(len(pending), 3)
        goals[:, 0] = torch.where((pending == 1) & (attempt == 0), 2.0, 0.5)
        return goals, {"draw": torch.full((len(pending),), attempt)}

    _, _, valid, detail = sample_pose_routes(query, torch.arange(2), torch.zeros(2, 3), sample)
    assert valid.all() and seen == [[0, 1], [1]]
    assert detail["sampling_attempts"].tolist() == [1, 2]
    assert detail["draw"].tolist() == [0, 1]


def test_triangle_adapter_support_floor_and_wall():
    from gr00t.rl.robot_control.triangle_collision import TriangleCollision

    floor = torch.tensor([[[-3.0, -3.0, 0.0], [3.0, -3.0, 0.0], [0.0, 3.0, 0.0]]])
    geometry = TriangleCollision(floor, "cpu")
    corners = torch.tensor(
        [[[x, y, z] for x in (-0.1, 0.1) for y in (-0.1, 0.1) for z in (-0.01, 0.1)]]
    )
    assert not geometry.clear(corners, margin=0.0).all()
    assert geometry.clear(corners, margin=0.0, ground_z=torch.tensor([0.0])).all()
    assert not geometry.clear(corners, margin=0.0, ground_z=torch.tensor([-0.1])).all()


@pytest.mark.parametrize("normal", [(1.0, 0.0), (-1.0, 0.0), (0.0, 1.0), (0.0, -1.0)])
def test_hinge_side_sampling_limits(normal):
    from gr00t.rl.auto_open.control import approach_targets_gpu

    count = 1024
    normal = torch.tensor([normal]).expand(count, -1)
    tangent = torch.stack((-normal[:, 1], normal[:, 0]), -1)
    roots = torch.tensor([[0.0, 0.0, 0.5, 1.0, 0.0, 0.0, 0.0]]).expand(count, -1)
    state = {"root_states": roots, "ee_pos": roots[:, :3]}
    bounds = torch.tensor([[0.03, 0.03, 0.1]]).expand(count, -1)
    nominal = torch.zeros(count, 2)
    for sign in (-1.0, 1.0):
        hinge = tangent * sign
        xy, yaw, _, detail = approach_targets_gpu(
            state, nominal, normal, torch.arange(count), bounds, hinge_xy=hinge
        )
        towards = (xy * tangent).sum(-1) * sign
        assert towards.min() >= -0.030001 and towards.max() <= 0.200001
        assert towards.max() > 0.19 and towards.min() < -0.02
        repeat = approach_targets_gpu(
            state, nominal, normal, torch.arange(count), bounds, hinge_xy=hinge
        )
        assert torch.equal(xy, repeat[0]) and torch.equal(yaw, repeat[1])
        assert (detail["semantic_delta"][:, 0] >= 0).all()


def bind_approach_collision_fixture(env, controllers, state):
    """Give lightweight stage fixtures a real scene query and a small robot OBB."""
    from gr00t.rl.pick.scene_geometry import SceneGeometry

    count = len(controllers)
    center = torch.zeros(count, 1, 3)
    axes = torch.eye(3).expand(count, 1, 3, 3)
    env._shared_robot_collision_model = SimpleNamespace(
        local_boxes=lambda joints: (center, axes),
        half=torch.tensor([[0.05, 0.05, 0.05]]),
        nonfoot=torch.tensor([True]),
    )
    ground = SceneGeometry(
        torch.tensor([[100.0, 100.0, 0.0], [101.0, 100.0, 0.0], [100.0, 101.0, 0.0]]),
        torch.tensor([[0, 1, 2]]),
        device="cpu",
    )
    for controller in controllers:
        controller.geometry = ground


def test_approach_terminal_stops_without_requesting_pregrasp():
    from gr00t.rl.auto_open.tensor_fsm import TensorDoorFSM
    from gr00t.rl.scripts.doorman_auto_open import Stage

    fsm = TensorDoorFSM.__new__(TensorDoorFSM)
    fsm.Stage, fsm.device, fsm.terminal_stage = Stage, "cpu", Stage.APPROACH_HANDLE
    fsm.stage = torch.tensor([int(Stage.APPROACH_HANDLE)] * 2)
    fsm.stage_steps = torch.zeros(2, dtype=torch.int32)
    fsm.base_arrival_confirmed = torch.tensor([True, False])
    fsm.base_stability_confirmed = torch.ones(2, dtype=torch.bool)
    fsm.base_arrival_settle_steps = fsm.base_stability_steps = torch.ones(2)
    fsm.base_arrival_required_frames = torch.ones(2)
    fsm._terminal_physical_conditions = lambda state, rows: (torch.ones(2, dtype=torch.bool), {})
    fsm.record_acceptance = lambda *args, **kwargs: None
    state = {"root_states": torch.arange(26).float().reshape(2, 13), "dof_pos": torch.ones(2, 19),
             "door_body_state_w": torch.arange(78).float().reshape(2, 3, 13)}
    assert not len(fsm.advance_approach_handle(state))
    assert fsm.stage.tolist() == [int(Stage.SUCCESS), int(Stage.APPROACH_HANDLE)]
    torch.testing.assert_close(fsm.approach_completion_roots[0], state["root_states"][0])
    torch.testing.assert_close(fsm.approach_completion_door_bodies[0], state["door_body_state_w"][0])
    state["root_states"][:] = -1
    state["door_body_state_w"][:] = -1
    assert (fsm.approach_completion_roots[0] >= 0).all()
    assert (fsm.approach_completion_door_bodies[0] >= 0).all()


def test_prefix_success_never_enters_doorway_traversal():
    from gr00t.rl.auto_open.tensor_fsm import TensorDoorFSM
    from gr00t.rl.scripts.doorman_auto_open import Stage
    fsm = TensorDoorFSM.__new__(TensorDoorFSM)
    fsm.Stage = Stage
    fsm.terminal_stage = Stage.APPROACH_HANDLE
    fsm.stage = torch.tensor([int(Stage.SUCCESS)])
    # No traversal/pull fields exist: a prefix completion must return immediately.
    fsm.command_pass_through_doorway({}, None)


def test_installed_reference_matches_checked_route_and_stays_clear():
    from gr00t.rl.robot_control.base_trajectory import BasePoseTrajectory
    query = checker([((1., 0., .5), (.08, .08, .2))])
    rows = torch.tensor([0])
    start, goal = torch.zeros(1, 3), torch.tensor([[2., 0., 1.]])
    route, valid, _ = plan_pose_routes(query, rows, start, goal)
    assert valid.all()
    bank = BasePoseTrajectory(1, 'cpu')
    bank.install(rows, start, route, .02)
    length = int(bank.length[0])
    poses = bank.poses[0, :length]
    assert query.clear(torch.zeros(length, dtype=torch.long), poses).all()
    torch.testing.assert_close(poses[-1], goal[0])


def test_detour_timeout_allows_reference_to_finish_before_settling():
    from gr00t.rl.auto_open.tensor_fsm import TensorDoorFSM
    from gr00t.rl.scripts.doorman_auto_open import Stage
    fsm = TensorDoorFSM.__new__(TensorDoorFSM)
    fsm.Stage = Stage
    fsm.stage = torch.tensor([int(Stage.APPROACH_HANDLE)])
    fsm.stage_steps = torch.tensor([1200])
    fsm.stage_limits = torch.full((max(Stage)+1,), 1000)
    fsm.approach_trajectory = SimpleNamespace(length=torch.tensor([1500]))
    fsm.failure_from_stage = torch.zeros(1, dtype=torch.int16)
    fsm.failure_code = torch.zeros(1, dtype=torch.int16)
    assert not len(fsm.apply_timeouts())
    fsm.stage_steps[:] = 1751
    assert fsm.apply_timeouts().tolist() == [0]
    assert fsm.failure_code.item() == 100+int(Stage.APPROACH_HANDLE)


def test_mesh_queries_keep_each_scene_rigid_frame_separate():
    from gr00t.rl.robot_control.triangle_collision import TriangleCollision
    from gr00t.rl.robot_control.scene_collision import MeshSceneCollision
    wall = TriangleCollision(torch.tensor([[[0.,-2.,0.], [0.,2.,0.], [0.,0.,2.]]]), 'cpu')
    origins = torch.tensor([[5.,2.,0.], [8.,3.,0.]])
    q = torch.tensor([[2**-.5,0.,0.,2**-.5]]).expand(2,-1)
    scene = MeshSceneCollision([wall], torch.tensor([0,0]), origins, q)
    corners = torch.tensor([[[x,y,z] for x in (-.1,.1) for y in (-.1,.1) for z in (.4,.6)]])
    corners = (corners + torch.tensor([5.,2.,0.]))[None].expand(2,-1,-1,-1)
    assert scene.clear(torch.tensor([0,1]), corners, torch.zeros(3)).flatten().tolist() == [False,True]


def test_carried_basket_is_not_a_stationary_world_obstacle_for_base_route():
    from gr00t.rl.pick.approach_collision import scene_collision
    from gr00t.rl.pick.scene_geometry import SceneGeometry
    from gr00t.rl.pick.batched_geometry import BatchedSceneGeometry
    room = SceneGeometry(torch.tensor([[100.,100.,0.], [101.,100.,0.], [100.,101.,0.]]),
                         torch.tensor([[0,1,2]]), device='cpu')
    view = BatchedSceneGeometry.from_views([room])
    mounted = SimpleNamespace(nonrobot_geometry=view, components=(view, object()))
    query = scene_collision(mounted, torch.zeros(1))
    corners = torch.tensor([[[[x,y,z] for x in (-.1,.1) for y in (-.1,.1) for z in (.4,.6)]]])
    assert query.clear(torch.tensor([0]), corners, torch.zeros(3)).all()


def test_completion_door_boxes_use_frozen_body_pose_and_keep_static_frame():
    from types import SimpleNamespace
    from pxr import Usd, UsdGeom, UsdPhysics
    from gr00t.rl.auto_open.approach_planning import completion_door_boxes

    stage = Usd.Stage.CreateInMemory()
    UsdGeom.Xform.Define(stage, '/World/envs/env_0')
    UsdGeom.Xform.Define(stage, '/World/envs/env_0/door')
    body = UsdGeom.Xform.Define(stage, '/World/envs/env_0/door/door_panel')
    UsdPhysics.RigidBodyAPI.Apply(body.GetPrim())
    cube = UsdGeom.Cube.Define(stage, str(body.GetPath()) + '/collider')
    cube.CreateSizeAttr(.2)
    UsdPhysics.CollisionAPI.Apply(cube.GetPrim()).CreateCollisionEnabledAttr(True)
    frame = UsdGeom.Cube.Define(stage, '/World/envs/env_0/door/frame')
    frame.CreateSizeAttr(.4)
    UsdPhysics.CollisionAPI.Apply(frame.GetPrim()).CreateCollisionEnabledAttr(True)
    env = SimpleNamespace(sim=SimpleNamespace(stage=stage),
        scene=SimpleNamespace(env_origins=torch.tensor([[10., 0., 0.]])),
        door=SimpleNamespace(body_names=['door_panel'],
            prim_path_for_env=lambda row: '/World/envs/env_0/door'))
    poses = torch.tensor([[12., 3., 1., 1., 0., 0., 0.]])
    boxes = completion_door_boxes(env, 0, poses)
    assert boxes.shape == (2, 8, 3)
    torch.testing.assert_close(boxes[0].mean(0), torch.tensor([2., 3., 1.]))
    torch.testing.assert_close(boxes[1].mean(0), torch.zeros(3))


def test_completion_body_names_follow_the_actual_group_row():
    from types import SimpleNamespace
    from legged_gym.envs.manip_loco.grouped_articulation import GroupedArticulation
    from gr00t.rl.auto_open.approach_planning import _door_body_names
    left=SimpleNamespace(device='cpu',body_names=['root_left','door_panel'],
        root_physx_view=SimpleNamespace(prim_paths=['/World/envs/env_1/door_left/root','/World/envs/env_3/door_left/root']))
    right=SimpleNamespace(device='cpu',body_names=['root_right','door_panel'],
        root_physx_view=SimpleNamespace(prim_paths=['/World/envs/env_2/door_right/root','/World/envs/env_0/door_right/root']))
    door=GroupedArticulation([left,right],[(1,3),(0,2)],4)
    env=SimpleNamespace(door=door)
    assert _door_body_names(env,0)==right.body_names
    assert _door_body_names(env,3)==left.body_names


def test_authored_mesh_frame_keeps_opening_and_analytic_obstacles():
    from pxr import Usd, UsdGeom, UsdPhysics, Gf
    from gr00t.rl.robot_control.scene_collision import authored_subtree_collision
    stage = Usd.Stage.CreateInMemory()
    root = UsdGeom.Xform.Define(stage, '/door').GetPrim()
    # Both jambs in one mesh: its bounding box covers the free doorway.
    mesh = UsdGeom.Mesh.Define(stage, '/door/frame')
    mesh.CreatePointsAttr([(-1.,0.,0.),(-.8,0.,0.),(-.8,0.,2.),(-1.,0.,2.),
                          (.8,0.,0.),(1.,0.,0.),(1.,0.,2.),(.8,0.,2.)])
    mesh.CreateFaceVertexCountsAttr([4,4])
    mesh.CreateFaceVertexIndicesAttr(list(range(8)))
    UsdPhysics.CollisionAPI.Apply(mesh.GetPrim())
    cube = UsdGeom.Cube.Define(stage, '/door/handle')
    cube.CreateSizeAttr(.1)
    cube.AddTranslateOp().Set(Gf.Vec3d(.4,0.,1.))
    UsdPhysics.CollisionAPI.Apply(cube.GetPrim())
    disabled = UsdGeom.Cube.Define(stage, '/door/disabled')
    disabled.CreateSizeAttr(10.)
    UsdPhysics.CollisionAPI.Apply(disabled.GetPrim()).CreateCollisionEnabledAttr(False)
    query = authored_subtree_collision(stage, [root], torch.zeros(1,3))
    shape = torch.tensor([[x,y,z] for x in (-.04,.04) for y in (-.04,.04) for z in (-.04,.04)])
    corners = torch.stack([shape+torch.tensor(p) for p in [(0.,0.,1.),(.9,0.,1.),(.4,0.,1.)]])[None]
    assert query.clear(torch.tensor([0]), corners, torch.zeros(3)).tolist() == [[True,False,False]]


def test_blocked_start_skips_route_sweeps_without_accepting_goal():
    query = checker([((0.,0.,.5),(.3,.3,.3))])
    real_clear = query.clear
    queried = []
    def counted(rows, poses, **kwargs):
        queried.append(len(rows))
        return real_clear(rows, poses, **kwargs)
    query.clear = counted
    _, valid, detail = plan_pose_routes(query, torch.tensor([0]), torch.zeros(1,3), torch.tensor([[2.,0.,0.]]))
    assert detail['endpoint_clear'].item() and not valid.item()
    assert queried == [1,1]  # Endpoint and padded start only; no impossible sweeps.


def test_pose_tree_search_turns_at_corner_before_entering_narrow_corridor():
    from gr00t.rl.robot_control.pose_collision import search_pose_routes
    query = checker([((.4,-.45,.5),(1.,.05,.3)),
                     ((-.1,.35,.5),(.65,.05,.3)),
                     ((1.3,.6,.5),(.05,1.1,.3)),
                     ((.7,1.2,.5),(.05,.6,.3))], half=(.32,.09,.1))
    rows = torch.tensor([0])
    start = torch.tensor([[0.,0.,0.]])
    goal = torch.tensor([[1.,1.2,torch.pi/2]])
    _, fixed, _ = plan_pose_routes(query, rows, start, goal)
    assert not fixed.item()
    route, valid = search_pose_routes(query, rows, start, goal, max_nodes=384)
    assert valid.item()
    assert route_is_clear(query, rows, start, route).item()
    torch.testing.assert_close(route[:,-1],goal)
