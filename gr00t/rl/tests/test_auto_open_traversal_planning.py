import math
from types import SimpleNamespace
import pytest
import torch
from gr00t.rl.auto_open.traversal_planning import (
    crossing_clearance, traversal_candidates, choose_traversal_goal, plan_traversal,
)
from gr00t.rl.robot_control.pose_collision import rotate_z
from gr00t.rl.robot_control.base_trajectory import BaseTrajectoryConfig
from gr00t.rl.tests.test_pose_collision import checker


@pytest.mark.parametrize('gap,geometry_clear', [(.04, False), (.06, True)])
@pytest.mark.parametrize('supported', [False, True])
def test_traversal_distance_margin_keeps_five_cm_and_support(gap, geometry_clear, supported):
    from gr00t.rl.auto_open.joint_grasp_scene import GraspScene
    from gr00t.rl.auto_open.traversal_planning import SupportedScene
    signs = torch.tensor([[x, y, z] for x in (-1, 1) for y in (-1, 1)
                          for z in (-1, 1)], dtype=torch.float64)
    corners = rotate_z((signs*torch.tensor([.1, .1, .05]))[None, None],
                       torch.tensor([[[math.pi/4]]]))
    corners[..., 2] += .5
    scene = GraspScene.__new__(GraspScene)
    scene.room, scene.mesh_groups = None, []
    scene.body = torch.tensor([[[0., 0., 0., 1., 0., 0., 0.]]], dtype=torch.float64)
    center = torch.tensor([[[math.sqrt(2)*.1+gap+.02, 0., .5]]], dtype=torch.float64)
    scene.box_groups = [(0, center, torch.eye(3, dtype=torch.float64)[None, None],
                         torch.tensor([[[.02, 2., 2.]]], dtype=torch.float64))]
    support = lambda rows, feet: torch.full((len(rows),), supported, dtype=torch.bool)
    query = SupportedScene(scene, support, torch.tensor([True]), distance_margin=True)
    rows, margin = torch.tensor([0]), torch.tensor([.05, .05, .025], dtype=torch.float64)
    pairs, strict = query.clear_pairs(rows, corners, margin)
    assert pairs.shape == (1, 1, 1)
    assert pairs.item() == geometry_clear
    assert strict.item() == supported
    assert query.clear(rows, corners, margin).item() == (geometry_clear and supported)
    if geometry_clear:
        # The legacy projection inflates a rotated box's 5cm padding to10cm.
        assert not scene.clear(rows, corners, margin).item()


def test_small_bypass_fits_corridor_where_existing_coarse_detours_hit_jambs():
    from gr00t.rl.auto_open.traversal_planning import narrow_traversal_detours
    from gr00t.rl.robot_control.pose_collision import plan_pose_routes, route_is_clear
    query = checker([
        ((.5, .30, .5), (1., .05, .2)),
        ((.5, -.30, .5), (1., .05, .2)),
        ((.5, 0., .5), (.01, .01, .2)),
    ], half=(.02, .02, .1))
    rows = torch.tensor([0])
    start, goal = torch.tensor([[0., 0., 0.]]), torch.tensor([[1., 0., 0.]])
    _, coarse, _ = plan_pose_routes(query, rows, start, goal)
    assert not coarse.item()
    route, valid = narrow_traversal_detours(query, rows, start, goal)
    assert valid.item() and route_is_clear(query, rows, start, route).item()
    torch.testing.assert_close(route[:, -1], goal.to(route))
    assert route[0, :, 1].abs().amax() <= .05+1e-8


def test_small_bypass_keeps_closed_passage_rejected():
    from gr00t.rl.auto_open.traversal_planning import narrow_traversal_detours
    query = checker([((.5, 0., .5), (.05, 2., .2))], half=(.02, .02, .1))
    _, valid = narrow_traversal_detours(query, torch.tensor([0]),
        torch.tensor([[0., 0., 0.]]), torch.tensor([[1., 0., 0.]]))
    assert not valid.item()


def test_traversal_uses_small_bypass_after_existing_searches_fail(monkeypatch):
    import gr00t.rl.auto_open.traversal_planning as planning
    query = checker([
        ((.5, .30, .5), (1., .05, .2)),
        ((.5, -.30, .5), (1., .05, .2)),
        ((.5, 0., .5), (.01, .01, .2)),
    ], half=(.02, .02, .1))
    def exhausted(checker, rows, start, goal, **kwargs):
        return goal[:, None].expand(-1, 64, -1).clone(), torch.zeros(len(rows), dtype=torch.bool)
    monkeypatch.setattr(planning, 'search_pose_routes', exhausted)
    goal, route, valid, _ = planning.plan_traversal(query, query, torch.tensor([0]),
        torch.tensor([[0., 0., 0.]]), torch.tensor([[.75, 0., 0.]]),
        torch.tensor([[1., 0., 0.]]), torch.ones(1),
        torch.zeros(1, dtype=torch.bool), torch.tensor([127]))
    assert valid.item()
    assert route[0, :, 1].abs().amax() <= .05+1e-8
    torch.testing.assert_close(route[:, -1], goal)


def test_successful_existing_traversal_never_calls_small_bypass(monkeypatch):
    import gr00t.rl.auto_open.traversal_planning as planning
    def unexpected(*args, **kwargs):
        raise AssertionError('Existing successful paths must be retained')
    monkeypatch.setattr(planning, 'narrow_traversal_detours', unexpected)
    query = checker([((10., 10., .5), (.1, .1, .1))])
    _, _, valid, _ = planning.plan_traversal(query, query, torch.tensor([0]),
        torch.tensor([[-.4, 0., 0.]]), torch.zeros(1, 3),
        torch.tensor([[1., 0., 0.]]), torch.ones(1),
        torch.zeros(1, dtype=torch.bool), torch.tensor([1]))
    assert valid.item()


def test_rotated_entire_robot_and_extended_arm_clear_plane_by_ten_cm():
    points=torch.tensor([[[[-.45,-.2,0.],[-.45,.2,0.],[1.1,-.2,.5],[1.1,.2,.5]]]])
    origins=torch.tensor([[125.,-42.,0.]])
    for heading in (0.,.7,math.pi/2,math.pi):
        forward=torch.tensor([[math.cos(heading),math.sin(heading),0.]])
        goals,sides=traversal_candidates(points,origins,forward,torch.ones(1))
        cloud=rotate_z(points[:,None].expand(-1,len(sides),-1,-1,-1),goals[:,:,None,None,2])
        cloud[...,:2]+=goals[:,:,None,None,:2]
        n=len(sides)
        clearance=crossing_clearance(cloud.reshape(n,1,4,3),origins.expand(n,-1),forward.expand(n,-1))
        assert (clearance>=.1-1e-8).all()
        # A fixed rear-X shortcut would miss the arm when the robot turns.
        assert goals[0,-1,0].isfinite()


def test_push_uses_only_away_side_and_pull_uses_seeded_choice_of_two_sides():
    count=128;sides=torch.tensor([0,1,-1]);feasible=torch.tensor([[False,True,True]]).expand(count,-1)
    seeds=torch.arange(count);away=-torch.ones(count)
    choice,ok=choose_traversal_goal(feasible,sides,away,torch.zeros(count,dtype=torch.bool),seeds)
    assert ok.all() and (choice==2).all()
    pull=torch.ones(count,dtype=torch.bool)
    choice,ok=choose_traversal_goal(feasible,sides,away,pull,seeds)
    assert ok.all() and set(choice.tolist())=={1,2}
    again,_=choose_traversal_goal(feasible,sides,away,pull,seeds)
    assert torch.equal(choice,again)
    feasible=feasible.clone();feasible[:,1]=False
    choice,ok=choose_traversal_goal(feasible,sides,away,pull,seeds)
    assert ok.all() and (choice==2).all()
    _,ok=choose_traversal_goal(feasible,sides,torch.ones(count),
                              torch.zeros(count,dtype=torch.bool),seeds)
    assert not ok.any()  # A push must not fall back to the panel side.


def test_clear_straight_is_preferred_over_both_turns():
    choice,valid=choose_traversal_goal(torch.ones(4,3,dtype=torch.bool),torch.tensor([0,1,-1]),
        torch.ones(4),torch.ones(4,dtype=torch.bool),torch.arange(4))
    assert valid.all() and (choice==0).all()


def test_goal_then_navigation_uses_shared_collision_planner():
    query=checker([((10.,10.,.5),(.1,.1,.1))])
    query.margin=torch.tensor([.045,.045,.025])
    middle=checker([((10.,10.,.5),(.1,.1,.1))]);middle.margin=torch.tensor([.05,.05,.025])
    goal,routes,valid,details=plan_traversal(query,middle,torch.tensor([0]),
        torch.tensor([[-.4,0.,0.]]),torch.zeros(1,3),torch.tensor([[1.,0.,0.]]),
        torch.ones(1),torch.zeros(1,dtype=torch.bool),torch.tensor([1]))
    assert valid.item() and goal[0,1]==0 and goal[0,2]==0
    assert goal[0,0]-.2>=.1
    torch.testing.assert_close(routes[:,-1],goal)


def test_acceptance_uses_actual_arm_and_feet_and_has_no_ten_cm_threshold():
    from gr00t.rl.auto_open.tensor_fsm import TensorDoorFSM
    fsm=TensorDoorFSM.__new__(TensorDoorFSM)
    fsm.through_collision_body_indices=torch.tensor([0,1]);fsm.through_collision_points=torch.zeros(2,8,3)
    fsm.through_plane_origin=torch.zeros(1,3);fsm.door_forward=torch.tensor([[1.,0.,0.]])
    states=torch.zeros(1,2,13);states[:,:,3]=1.;states[0,:,0]=torch.tensor([.2,.01])
    rows=torch.tensor([0]);state={'robot_body_state_w':states}
    assert abs(float(fsm._tail_clearance(state,rows))-.01)<1e-6
    states[0,1,0]=-.01
    assert fsm._tail_clearance(state,rows)<0


def test_push_navigation_detours_on_the_away_side_of_a_blocked_corridor():
    obstacles=[((.05, 0., .5), (.05, .05, .2))]
    query=checker(obstacles); query.margin=torch.tensor([.045, .045, .025])
    middle=checker(obstacles); middle.margin=torch.tensor([.05, .05, .025])
    goal,route,valid,_=plan_traversal(query,middle,torch.tensor([0]),
        torch.tensor([[-.5,0.,0.]]),torch.zeros(1,3),torch.tensor([[1.,0.,0.]]),
        torch.ones(1),torch.zeros(1,dtype=torch.bool),torch.tensor([1]))
    assert valid.item() and goal[0,1]==0
    assert route[0,:,1].max()>.2 and (route[0,:,1]>=0).all()


def test_native_floor_support_rejects_empty_space_and_handles_translated_envs(tmp_path):
    from pxr import Usd,UsdGeom,UsdPhysics
    from gr00t.rl.vlnverse_doors.room_geometry import NativeFloorSupport
    path=tmp_path/'floor.usda';stage=Usd.Stage.CreateNew(str(path))
    stage.SetDefaultPrim(stage.DefinePrim('/Root','Xform'))
    mesh=UsdGeom.Mesh.Define(stage,'/Root/Meshes/floor/floor_0000')
    mesh.CreatePointsAttr([(-2.,-2.,0.),(2.,-2.,0.),(2.,2.,0.),(-2.,2.,0.)])
    mesh.CreateFaceVertexCountsAttr([3,3]);mesh.CreateFaceVertexIndicesAttr([0,1,2,0,2,3])
    UsdPhysics.CollisionAPI.Apply(mesh.GetPrim()).CreateCollisionEnabledAttr(True)
    stage.GetRootLayer().Save()
    previous=torch.get_default_dtype()
    try:
        torch.set_default_dtype(torch.float64)
        records=[{'source_usd':str(path),'center':[0.,0.,0.]}]*2
        support=NativeFloorSupport(records,torch.tensor([[0.,0.,0.],[10.,20.,0.]]),'cpu')
        support.prepare(torch.tensor([0,1]))
        feet=torch.zeros(2,4,8,3);feet[0,:,:,0]=3.;feet[1,:,:,0]=10.;feet[1,:,:,1]=20.
        assert support(torch.tensor([0,1]),feet).tolist()==[False,True]
        assert len(support.geometries)==1
    finally:
        torch.set_default_dtype(previous)


@pytest.mark.parametrize('pull', [False, True])
def test_runtime_coordinator_installs_joint_and_body_on_the_same_certified_clock(pull):
    from gr00t.rl.auto_open.tensor_planning import TensorPlanningCoordinator
    from gr00t.rl.tests.test_coupled_traversal import fixture
    from gr00t.rl.robot_control.base_trajectory import BasePoseTrajectory
    env, state, scene, target, _ = fixture()
    scene.centers[:] = torch.tensor([[[10.,10.,.8],[11.,10.,.8]]])
    scene.update = lambda state: None
    state['root_states'][:, 0] = -.6
    state['door_joint_position'] = torch.zeros(1, 1)
    failures=[]
    fsm=SimpleNamespace(env=env,through_lateral_offset=torch.zeros(1),passage_lateral_direction=torch.ones(1),
        doorway_projection=SimpleNamespace(passage_offset=lambda *args:args[2],robot_lower=torch.zeros(1),robot_upper=torch.zeros(1)),
        passage_frame_room=torch.ones(1),passage_sampling_radius=torch.ones(1),hinge_idx=0,
        middle_arm_joint_target=target,door_forward=torch.tensor([[1.,0.,0.]]),
        initial_door_root=torch.zeros(1,3),hinge_world=torch.tensor([[0.,-1.,0.]]),
        through_plane_origin=torch.zeros(1,3),pull_door=pull,through_seeds=torch.tensor([7]),
        through_command_xy=torch.zeros(1,2),through_command_yaw=torch.zeros(1),room_traversal_depth=torch.zeros(1),
        through_retracted_joint_target=torch.zeros(1,6),through_trajectory=BasePoseTrajectory(1,'cpu'),
        dt=.02,fail=lambda rows,code:failures.extend(rows.tolist()))
    planner=TensorPlanningCoordinator.__new__(TensorPlanningCoordinator)
    planner.retract_scene=scene;planner.arm_joint_ids=env.arm_joint_ids;planner.path_diagnostics=[]
    planner.plan_doorway_traversal(fsm,state,torch.tensor([0]))
    assert not failures
    length=int(fsm.through_trajectory.length[0])
    assert length>1 and fsm.through_trajectory.poses[0,1,0]>-.6
    torch.testing.assert_close(fsm.through_arm_joint_commands[0,0],env.arm_joint_safety_targets[0])
    torch.testing.assert_close(fsm.through_arm_joint_commands[0,length-1],target[0])
    assert planner.path_diagnostics[-1][2]['coupled_arm_route_valid'].item()


def test_traversal_inherits_contact_without_losing_support_or_push_side_checks():
    from gr00t.rl.auto_open.traversal_planning import SupportedScene, _PassageSide
    from gr00t.rl.robot_control.pose_collision import route_is_clear
    from gr00t.rl.tests.test_pose_collision import departure_checker
    query = departure_checker([((-.2, 0., .5), (.02, .02, .1))])
    rows, start = torch.tensor([0]), torch.zeros(1, 3)
    supported = [True]
    query.obstacles = SupportedScene(query.obstacles,
        lambda rows, feet: torch.full((len(rows),), supported[0], dtype=torch.bool),
        torch.tensor([True]))
    wrapped = _PassageSide(query, rows, torch.zeros(1, 3),
        torch.tensor([[1., 0., 0.]]), torch.ones(1), torch.tensor([False]), None)
    # The wrapper retains actual collider pairs, allowing departure before 1s.
    assert route_is_clear(wrapped, rows, start, torch.tensor([[[.3, 0., 0.]]])).item()
    # Neither a forbidden push side nor missing ground support is a contact.
    assert not route_is_clear(wrapped, rows, start, torch.tensor([[[.3, -.1, 0.]]])).item()
    supported[0] = False
    assert not route_is_clear(wrapped, rows, start, torch.tensor([[[.3, 0., 0.]]])).item()


def test_runtime_traversal_uses_exact_real_start_when_cuda_yaw_rounds_differently(monkeypatch):
    from types import SimpleNamespace
    import gr00t.rl.auto_open.tensor_planning as planning
    from gr00t.rl.robot_control.scene_collision import BoxSceneCollision
    # Captured seed1 root quaternion and CUDA float32 yaw from the failed run.
    # Emulate that CUDA scalar on CPU; the collision checker computes float64.
    monkeypatch.setattr(planning, '_yaw_from_wxyz',
        lambda q: q.new_full(q.shape[:-1],3.1136491298675537))
    scene=BoxSceneCollision(torch.tensor([[[.2,0.,.5]]]),torch.eye(3)[None,None],
                            torch.tensor([[[.02,.02,.1]]]))
    scene.update=lambda state:None
    model=SimpleNamespace(local_boxes=lambda joints:(torch.zeros(1,1,3),torch.eye(3)[None,None]),
        half=torch.tensor([[.2,.1,.1]]),nonfoot=torch.tensor([True]))
    env=SimpleNamespace(_shared_robot_collision_model=model)
    state=dict(root_states=torch.tensor([[0.,0.,.5,-.014006908051669598,-.0019749244675040245,
        .017002206295728683,-.9997553825378418]]),dof_pos=torch.zeros(1,1),door_joint_position=torch.zeros(1,1))
    import gr00t.rl.auto_open.coupled_approach as coupling
    import gr00t.rl.auto_open.coupled_traversal as arm_planning
    from gr00t.rl.robot_control.base_trajectory import BasePoseTrajectory
    monkeypatch.setattr(coupling,'arm_mask',lambda model,env:torch.zeros(1,dtype=torch.bool))
    class ArmAcceptance:
        def __init__(self,env,state,target,scene,capacity=4096):
            self.timeline=BasePoseTrajectory(1,'cpu',capacity=capacity)
            self.commands=torch.zeros(1,capacity,1);self.origin=torch.zeros(1,1);self.report={}
        def __call__(self,rows,goal,route):
            from gr00t.rl.robot_control.pose_collision import RobotPoseCollision
            start=RobotPoseCollision.from_env(env,state,scene).departure_start[rows]
            self.timeline.install(rows,start,route,.02)
            return torch.ones(len(rows),dtype=torch.bool)
    monkeypatch.setattr(arm_planning,'CoupledTraversalAcceptance',ArmAcceptance)
    installed=[];failures=[]
    fsm=SimpleNamespace(env=env,through_lateral_offset=torch.zeros(1),passage_lateral_direction=torch.ones(1),
        doorway_projection=SimpleNamespace(passage_offset=lambda *args:args[2],robot_lower=torch.zeros(1),robot_upper=torch.zeros(1)),
        passage_frame_room=torch.ones(1),passage_sampling_radius=torch.ones(1),hinge_idx=0,
        middle_arm_joint_target=torch.zeros(1,1),door_forward=torch.tensor([[-1.,0.,0.]]),
        initial_door_root=torch.zeros(1,3),hinge_world=torch.tensor([[0.,1.,0.]]),
        through_plane_origin=torch.zeros(1,3),pull_door=False,through_seeds=torch.tensor([1]),
        through_command_xy=torch.zeros(1,2),through_command_yaw=torch.zeros(1),room_traversal_depth=torch.zeros(1),
        through_retracted_joint_target=torch.zeros(1,1),through_trajectory=BasePoseTrajectory(1,'cpu'),dt=.02,
        fail=lambda rows,code:failures.extend(rows.tolist()))
    planner=planning.TensorPlanningCoordinator.__new__(planning.TensorPlanningCoordinator)
    planner.retract_scene=scene;planner.arm_joint_ids=torch.tensor([0]);planner.path_diagnostics=[]
    from gr00t.rl.robot_control.pose_collision import RobotPoseCollision
    query=RobotPoseCollision.from_env(env,state,scene)
    old_start=torch.tensor([[0.,0.,3.1136491298675537]],dtype=torch.float64)
    assert (old_start-query.departure_start).abs().max()>1e-7
    assert not query.clear(torch.tensor([0]),query.departure_start,sampling_margin=.005).item()
    from gr00t.rl.robot_control.pose_collision import plan_pose_routes
    old_goal=old_start.clone();old_goal[:,0]=-.3
    assert not plan_pose_routes(query,torch.tensor([0]),old_start,old_goal)[1].item()
    assert plan_pose_routes(query,torch.tensor([0]),query.departure_start,old_goal)[1].item()
    planner.plan_doorway_traversal(fsm,state,torch.tensor([0]))
    assert not failures
    torch.testing.assert_close(fsm.through_trajectory.poses[:,0].double(),query.departure_start,atol=1e-7,rtol=0)
