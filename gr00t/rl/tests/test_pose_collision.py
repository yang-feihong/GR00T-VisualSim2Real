"""Shared prediction rejects blocked endpoints and translation/rotation sweeps."""

from types import SimpleNamespace

import pytest
import torch

from gr00t.rl.robot_control.precision import planning_tensor, command_tensor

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


def departure_checker(obstacles):
    from gr00t.rl.robot_control.pose_collision import approach_pose_collision_margin
    query = checker(obstacles)
    query.margin = approach_pose_collision_margin(query.height)
    assert query.allow_initial_contact  # Shared default, including door/pick approach.
    return query


def test_station_endpoint_uses_same_five_cm_padding_as_route():
    query = departure_checker([((.268, 0., .5), (.02, .02, .1))])
    rows, start = torch.tensor([0]), torch.zeros(1, 3)
    assert query.clear(rows, start).item()  # 48 mm: above 45, below 50.
    _, valid, detail = plan_pose_routes(query, rows, start, start)
    assert not detail['endpoint_clear'].item()
    assert not valid.item()


def test_initial_clearance_deficit_can_depart_and_keep_endpoint_strict():
    query = departure_checker([((-.2, 0., .5), (.02, .02, .1))])
    rows, start, goal = torch.tensor([0]), torch.zeros(1, 3), torch.tensor([[.3, 0., 0.]])
    assert not query.clear(rows, start, sampling_margin=.005).item()
    route, valid, _ = plan_pose_routes(query, rows, start, goal)
    assert valid.item()
    assert route_is_clear(query, rows, start, route).item()
    assert not route_is_clear(query, rows, start, start[:, None]).item()


def test_initial_contact_has_one_second_deadline():
    query = departure_checker([((0., 0., .5), (.1, .1, .1))])
    assert not route_is_clear(query, torch.tensor([0]), torch.zeros(1, 3),
                              torch.tensor([[[.6, 0., 0.]]])).item()


def test_departure_cannot_recontact_or_transfer_to_another_obstacle():
    query = departure_checker([((-.2, 0., .5), (.02, .02, .1))])
    rows, start = torch.tensor([0]), torch.zeros(1, 3)
    assert not route_is_clear(query, rows, start,
        torch.tensor([[[.1, 0., 0.], [0., 0., 0.], [.6, 0., 0.]]])).item()
    query = departure_checker([((-.2, 0., .5), (.02, .02, .1)),
                               ((.3, 0., .5), (.02, .02, .1))])
    assert not route_is_clear(query, rows, start, torch.tensor([[[.7, 0., 0.]]])).item()


def test_departure_deadline_does_not_restart_at_waypoints():
    query = departure_checker([((-.2, 0., .5), (.02, .02, .1))])
    points = [[x, 0., 0.] for x in [.01, -.01]*7 + [.3]]
    assert not route_is_clear(query, torch.tensor([0]), torch.zeros(1, 3),
                              torch.tensor([points])).item()


def test_virtual_search_node_cannot_inherit_initial_departure():
    query = departure_checker([((-.2, 0., .5), (.02, .02, .1))])
    assert not route_is_clear(query, torch.tensor([0]), torch.tensor([[.01, 0., 0.]]),
                              torch.tensor([[[.3, 0., 0.]]])).item()


def test_door_scene_preserves_departure_pairs_and_does_not_exempt_room_mesh():
    from gr00t.rl.auto_open.joint_grasp_scene import GraspScene
    query = departure_checker([((-.2, 0., .5), (.02, .02, .1))])
    boxes = query.obstacles
    scene = GraspScene.__new__(GraspScene)
    scene.body = torch.tensor([[[0., 0., 0., 1., 0., 0., 0.]]])
    scene.box_groups = [(0, boxes.centers, boxes.axes, boxes.half)]
    scene.mesh_groups, scene.room = [], None
    query.obstacles = scene
    args = (query, torch.tensor([0]), torch.zeros(1, 3), torch.tensor([[[.3, 0., 0.]]]))
    assert route_is_clear(*args).item()
    scene.room = SimpleNamespace(clear=lambda rows, corners, margin:
                                 torch.zeros(corners.shape[:-2], dtype=torch.bool))
    assert not route_is_clear(*args).item()


def test_endpoint_clear_but_direct_route_blocked_and_detour_found():
    query = checker([((1.0, 0.0, 0.5), (0.08, 0.08, 0.2))])
    rows = torch.tensor([0])
    start, goal = torch.tensor([[0.0, 0.0, 0.0]]), torch.tensor([[2.0, 0.0, 0.0]])
    assert query.clear(rows, start).all() and query.clear(rows, goal).all()
    assert not route_is_clear(query, rows, start, goal[:, None]).any()
    route, valid, detail = plan_pose_routes(query, rows, start, goal)
    assert valid.all() and detail["route_variant"].item() >= 5
    assert route_is_clear(query, rows, start, route).all()


def test_samples_are_checked_and_stored_in_shared_planning_precision():
    query=checker([((10.,10.,.5),(.1,.1,.1))])
    goals,routes,valid,record=sample_pose_routes(query,torch.tensor([0]),torch.zeros(1,3),
        lambda rows,attempt:(torch.tensor([[.5,0.,0.]],dtype=torch.float64),{}))
    assert valid.item()
    assert goals.dtype==routes.dtype==record['requested_pose'].dtype==torch.float64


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
    torch.testing.assert_close(route[:,-1],planning_tensor(pool[:,1]))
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
    torch.testing.assert_close(selected,planning_tensor(pool[:,1]))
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
    assert len(calls)==2  # Padded start classification, then the moving segment.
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




def bind_approach_collision_fixture(env, controllers, state):
    """Give lightweight stage fixtures a real scene query and a small robot OBB."""
    from gr00t.rl.scene.scene_geometry import SceneGeometry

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
    state['ee_pos']=torch.zeros(2,3)
    state['ee_orn']=torch.tensor([[1.,0.,0.,0.]]*2)
    fsm.coupled_approach_ee=SimpleNamespace(length=torch.ones(2,dtype=torch.long),
        positions=state['ee_pos'][:,None],orientations=state['ee_orn'][:,None])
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


def test_approach_fixed_budget_expires_even_if_detour_reference_is_unfinished():
    from gr00t.rl.auto_open.tensor_fsm import TensorDoorFSM
    from gr00t.rl.scripts.doorman_auto_open import Stage
    fsm = TensorDoorFSM.__new__(TensorDoorFSM)
    fsm.Stage = Stage
    fsm.stage = torch.tensor([int(Stage.APPROACH_HANDLE)])
    fsm.stage_steps = torch.tensor([999])
    fsm.stage_limits = torch.full((max(Stage)+1,), 1000)
    fsm.approach_trajectory = SimpleNamespace(length=torch.tensor([1500]))
    fsm.release_restore_path = SimpleNamespace(length=torch.zeros(1, dtype=torch.int64))
    fsm.release_restore_closure_delay = torch.zeros(1, dtype=torch.int64)
    fsm.failure_from_stage = torch.zeros(1, dtype=torch.int16)
    fsm.failure_code = torch.zeros(1, dtype=torch.int16)
    assert not len(fsm.apply_timeouts())
    fsm.stage_steps[:] = 1000
    assert fsm.apply_timeouts().tolist() == [0]
    assert fsm.failure_code.item() == 100+int(Stage.APPROACH_HANDLE)
    assert fsm.failure_from_stage.item() == int(Stage.APPROACH_HANDLE)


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
    from gr00t.rl.scene.scene_geometry import SceneGeometry
    from gr00t.rl.scene.batched_geometry import BatchedSceneGeometry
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


def test_explicit_strict_start_skips_route_sweeps_without_accepting_goal():
    query = checker([((0.,0.,.5),(.3,.3,.3))])
    query.allow_initial_contact = False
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
    torch.testing.assert_close(route[:,-1],planning_tensor(goal))


def test_composite_scene_preserves_initial_contact_identity():
    from gr00t.rl.robot_control.scene_collision import CompositeSceneCollision
    query = departure_checker([((-.2, 0., .5), (.02, .02, .1))])
    other = checker([((10., 0., .5), (.02, .02, .1))]).obstacles
    query.obstacles = CompositeSceneCollision([query.obstacles, other])
    args = (query, torch.tensor([0]), torch.zeros(1, 3), torch.tensor([[[.3, 0., 0.]]]))
    assert route_is_clear(*args).item()
    other.centers[0, 0, 0] = .3
    assert not route_is_clear(*args).item()


def test_sampled_motion_contact_history_has_deadline_and_no_recontact():
    from gr00t.rl.robot_control.path_acceptance import SceneContactDeparture
    signs = torch.tensor([[x,y,z] for x in (-1,1) for y in (-1,1) for z in (-1,1)])
    scene = BoxSceneCollision(torch.zeros(3,1,3), torch.eye(3).expand(3,1,3,3),
                              torch.full((3,1,3), .02))
    initial = signs[None,None]*.02
    departure = SceneContactDeparture(scene, torch.arange(3), initial.expand(3,-1,-1,-1),
                                      torch.zeros(3), 53)
    x = torch.full((3,53), .1); x[:,0] = 0.
    x[1,2] = 0.  # Separation at t=.02 permanently ends the exemption.
    x[2,:51] = 0.  # Still in the original pair at t=1s: rejected.
    rr,tt = torch.where(torch.ones_like(x, dtype=torch.bool))
    corners = initial.expand(len(rr),-1,-1,-1).clone()
    corners[:,:,:,0] += x[rr,tt,None,None]
    departure.observe(rr,tt,corners,torch.zeros(3),.02)
    assert departure.finish(torch.full((3,),53),.02).tolist() == [True,False,False]


def test_pick_mesh_adapter_retains_existing_object_instance_ids():
    from gr00t.rl.pick.approach_collision import scene_collision
    from gr00t.rl.scene.scene_geometry import static_scene_geometry
    from gr00t.rl.scene.batched_geometry import BatchedSceneGeometry
    from gr00t.rl.robot_control.path_acceptance import SceneContactDeparture
    points=torch.tensor([[x,y,z]for x in(0.,.2)for y,z in[(-.5,.1),(.5,.1),(.5,1.5)]])
    mesh=static_scene_geometry(points,torch.arange(6).reshape(2,3),'cpu',
                               labels=torch.tensor([1,1]),support_ids=torch.tensor([1,2]))
    scene=scene_collision(BatchedSceneGeometry.from_views([mesh]),torch.zeros(1))
    signs=torch.tensor([[x,y,z]for x in(-1,1)for y in(-1,1)for z in(-1,1)])
    initial=signs[None,None]*.02+torch.tensor([0.,0.,.8])
    history=SceneContactDeparture(scene,torch.tensor([0]),initial,torch.zeros(3),3)
    assert history.initial_pairs.tolist()==[[True,False,True]]
    moved=initial.expand(3,-1,-1,-1).clone();moved[:,:,:,0]+=torch.tensor([0.,.2,.3])[:,None,None]
    history.observe(torch.zeros(3,dtype=torch.long),torch.arange(3),moved,torch.zeros(3),.02)
    assert history.sample_acceptance(torch.tensor([3]),.02).tolist()==[[True,False,True]]


def test_contact_history_pair_chunks_preserve_reference_predicate():
    from gr00t.rl.robot_control.path_acceptance import SceneContactDeparture, contact_departure_mask
    generator = torch.Generator().manual_seed(137)
    n, ticks, count = 3, 70, 301
    initial_pairs = torch.rand(n, count, generator=generator) > .4
    full_pairs = torch.ones(n, ticks, count, dtype=torch.bool)
    full_pairs[:, :12] = initial_pairs[:, None]
    full_pairs[0, 30, 280] = False  # A separated pair may not recontact.
    full_pairs[1, :55, 2] = False  # Initial contact exceeds one second.
    strict = torch.ones(n, ticks, dtype=torch.bool)
    strict[2, 5] = False
    class Scene:
        def clear_pairs(self,rows,corners,margin):
            return initial_pairs[rows,None],torch.ones(len(rows),1,dtype=torch.bool)
    departure = SceneContactDeparture(Scene(),torch.arange(n),torch.zeros(n,1,8,3),0.,ticks)
    owner,sample = torch.where(torch.ones(n,ticks,dtype=torch.bool))
    departure.record(owner,sample,full_pairs[owner,sample],strict[owner,sample])
    lengths = torch.tensor([65, 60, 42])
    active = torch.arange(ticks)[None] < lengths[:, None]
    pairs = full_pairs.transpose(1, 2)
    gaps = torch.where(pairs, 1., -1.).flatten(0, 1)
    mask = active[:, None].expand_as(pairs).flatten(0, 1)
    expected = (~active | (departure.observed & strict))
    expected &= contact_departure_mask(gaps, mask, .02,
        allow_escape=(~initial_pairs).flatten()).reshape_as(pairs).all(1)
    expected[torch.arange(n), lengths-1] &= full_pairs[torch.arange(n), lengths-1].all(-1)
    torch.testing.assert_close(departure.sample_acceptance(lengths, .02), expected)
    assert departure.pairs.shape[-1] == int((~initial_pairs).sum(-1).max())

@pytest.mark.parametrize('device', ['cpu', 'cuda'])
def test_measured_departure_accepts_runtime_yaw_precision_without_renewing_contact(device):
    if device == 'cuda' and not torch.cuda.is_available():
        pytest.skip('CUDA unavailable')
    from gr00t.rl.robot_control.motion_math import _yaw_from_wxyz
    from gr00t.rl.robot_control.pose_collision import rotate_z
    # Actual failed pull seed 11: CUDA's float32 yaw differs from float64 by
    # 1.64e-7 rad, despite both being derived from the same measured quaternion.
    roots = torch.tensor([[0., 0., .5, .07760274410247803,
                           -.011343180201947689, .02014453522861004,
                           .996716320514679]], device=device)
    q = roots[:, 3:7]
    command = _yaw_from_wxyz(q)
    model = SimpleNamespace(local_boxes=lambda joints: (
        torch.zeros(1, 1, 3, device=device),
        torch.eye(3, device=device).reshape(1, 1, 3, 3)),
        half=torch.tensor([[.2,.1,.1]], device=device),
        nonfoot=torch.tensor([True], device=device))
    obstacle = BoxSceneCollision(
        torch.tensor([[[-.2,0.,.5]]], device=device),
        torch.eye(3, device=device).reshape(1,1,3,3),
        torch.tensor([[[.02,.02,.1]]], device=device))
    query = RobotPoseCollision(model, roots, torch.zeros(1,1,device=device), obstacle)
    # Axis-aligned test body isolates identity from physical roll/pitch/yaw.
    template = departure_checker([((-.2,0.,.5),(.02,.02,.1))])
    query.corners = rotate_z(template.corners.to(device), -command.double()[:,None,None])
    query.margin = template.margin.to(device)
    rows = torch.zeros(1, dtype=torch.long, device=device)
    start = torch.cat((roots[:,:2], command[:,None]), -1)
    goal = start.clone();goal[:,0] = .3
    assert not query.clear(rows,start,sampling_margin=.005).item()
    assert route_is_clear(query,rows,start,goal[:,None]).item()
    # A real move or turn is still a virtual node, not another departure.
    for column, offset in [(0,.01),(2,.001)]:
        virtual = start.clone();virtual[:,column] += offset
        assert not route_is_clear(query,rows,virtual,goal[:,None]).item()
    late = torch.cat((start[:,None],goal[:,None]),1)
    late[:,0,0] = -.1  # Increasing contact first consumes the one-second grace.
    assert not route_is_clear(query,rows,start,late).item()
    assert torch.equal(query.departure_yaw_command,command.double())


@pytest.mark.parametrize('device',['cpu','cuda'])
def test_sparse_initial_contacts_keep_full_room_history_predicate(device):
    if device=='cuda' and not torch.cuda.is_available():pytest.skip('CUDA unavailable')
    from gr00t.rl.robot_control.path_acceptance import SceneContactDeparture,contact_departure_mask
    n,ticks,count=4,70,10003
    initial=torch.ones(n,count,device=device,dtype=torch.bool)
    for row,width in enumerate((0,1,3,7)):initial[row,:width]=False
    class Scene:
        def clear_pairs(self,rows,corners,margin):
            return initial[rows,None],torch.ones(len(rows),1,device=device,dtype=torch.bool)
    rows=torch.arange(n,device=device)
    departure=SceneContactDeparture(Scene(),rows,torch.zeros(n,1,8,3,device=device),0.,ticks)
    full=initial[:,None].expand(-1,ticks,-1).clone();full[:,3:]=True
    full[0,9,9000]=False  # Newly introduced contact is never exempt.
    full[1,30,0]=False  # Separated initial contact may not return.
    full[2,:55,0]=False  # Grace deadline still applies.
    strict=torch.ones(n,ticks,device=device,dtype=torch.bool)
    owner,sample=torch.where(strict)
    departure.record(owner,sample,full[owner,sample],strict[owner,sample])
    active=torch.ones(n,ticks,device=device,dtype=torch.bool)
    transposed=full.transpose(1,2)
    expected=contact_departure_mask(torch.where(transposed,1.,-1.).flatten(0,1),
        active[:,None].expand_as(transposed).flatten(0,1),.02,
        allow_escape=(~initial).flatten()).reshape_as(transposed).all(1)
    expected[:,-1]&=full[:,-1].all(-1)
    assert torch.equal(departure.sample_acceptance(torch.full((n,),ticks,device=device),.02),expected)
    assert departure.pairs.shape==(n,ticks,7)
    assert departure.pairs.numel()*1000 < full.numel()


def test_compact_history_preserves_full_endpoint_check_for_zero_length_rows():
    from gr00t.rl.robot_control.path_acceptance import SceneContactDeparture
    class Scene:
        def clear_pairs(self,rows,corners,margin):
            return torch.ones(len(rows),1,9,dtype=torch.bool),torch.ones(len(rows),1,dtype=torch.bool)
    history=SceneContactDeparture(Scene(),torch.arange(2),torch.zeros(2,1,8,3),0.,3)
    pairs=torch.ones(2,9,dtype=torch.bool);pairs[0,4]=False
    history.record(torch.arange(2),torch.zeros(2,dtype=torch.long),pairs,torch.tensor([True,False]))
    # Preserve the original endpoint-pair predicate even for an inactive row;
    # an anonymous strict bit outside its active samples has no effect.
    assert history.sample_acceptance(torch.zeros(2,dtype=torch.long),.02).tolist()==[[False,True,True],[True,True,True]]


@pytest.mark.parametrize('device',['cpu','cuda'])
def test_departure_route_streams_large_pair_bank_with_same_contact_rules(device):
    if device=='cuda' and not torch.cuda.is_available():pytest.skip('CUDA unavailable')
    from gr00t.rl.robot_control.pose_collision import _departure_route_clear
    from gr00t.rl.robot_control.base_trajectory import BaseTrajectoryConfig
    class Checker:
        departure_config=BaseTrajectoryConfig()
        departure_dt=.02
        departure_start=torch.zeros(4,3,device=device,dtype=torch.float64)
        radius=torch.zeros(4,device=device,dtype=torch.float64)
        query_elements=[]
        def clear_pairs(self,rows,poses,**kwargs):
            pairs=torch.ones(len(rows),70003,device=device,dtype=torch.bool)
            x=poses[:,0]
            overlap=(((rows==0)|(rows==1))&(x<.1))|(((rows==1)|(rows==2))&(x>.19)&(x<.23))|(rows==3)
            pairs[:,0]=~overlap
            self.query_elements.append(pairs.numel())
            return pairs,torch.ones(len(rows),device=device,dtype=torch.bool)
        def clear(self,rows,poses,**kwargs):
            return torch.ones(len(rows),device=device,dtype=torch.bool)
    checker=Checker();rows=torch.arange(4,device=device)
    start=checker.departure_start.clone();waypoints=start[:,None].clone();waypoints[:,:,0]=.3
    assert _departure_route_clear(checker,rows,start,waypoints,.01).tolist()==[True,False,False,False]
    assert max(checker.query_elements)<=4194304
    # Virtual-node starts must not inherit the measured-start contacts.
    start[:,0]=.001
    assert not _departure_route_clear(checker,rows,start,waypoints,.01).any()
