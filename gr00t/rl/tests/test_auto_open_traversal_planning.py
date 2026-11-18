import math
from types import SimpleNamespace
import torch
from gr00t.rl.auto_open.traversal_planning import (
    crossing_clearance, traversal_candidates, choose_traversal_goal, plan_traversal,
)
from gr00t.rl.robot_control.pose_collision import rotate_z
from gr00t.rl.tests.test_pose_collision import checker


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
    assert fsm._through_tail_threshold(rows)==0.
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


def test_runtime_coordinator_publishes_checked_middle_goal_and_installs_navigation():
    from gr00t.rl.auto_open.tensor_planning import TensorPlanningCoordinator
    from gr00t.rl.robot_control.pose_collision import RobotPoseCollision
    for pull in (False, True):
        scene = checker([((10., 10., .5), (.1, .1, .1))]).obstacles
        scene.update = lambda state: None
        # Middle extends the rear envelope by 30cm relative to the current arm.
        def local_boxes(joints):
            center = torch.zeros(len(joints), 1, 3)
            center[:, 0, 0] = -joints[:, 0]
            return center, torch.eye(3).expand(len(joints), 1, 3, 3)
        model = SimpleNamespace(local_boxes=local_boxes, half=torch.tensor([[.2, .1, .1]]),
                                nonfoot=torch.tensor([True]))
        env = SimpleNamespace(_shared_robot_collision_model=model)
        state = dict(root_states=torch.tensor([[-.6, 0., .5, 1., 0., 0., 0.]]),
                     dof_pos=torch.zeros(1, 1), door_joint_position=torch.zeros(1, 1))
        installed = []
        failures = []
        fsm = SimpleNamespace(
            env=env, through_lateral_offset=torch.zeros(1), passage_lateral_direction=torch.ones(1),
            doorway_projection=SimpleNamespace(passage_offset=lambda *args: args[2],
                robot_lower=torch.zeros(1), robot_upper=torch.zeros(1)),
            passage_frame_room=torch.ones(1), passage_sampling_radius=torch.ones(1), hinge_idx=0,
            middle_arm_joint_target=torch.tensor([[.3]]), door_forward=torch.tensor([[1., 0., 0.]]),
            initial_door_root=torch.zeros(1, 3), hinge_world=torch.tensor([[0., -1., 0.]]),
            through_plane_origin=torch.zeros(1, 3), pull_door=pull, through_seeds=torch.tensor([7]),
            through_command_xy=torch.zeros(1, 2), through_command_yaw=torch.zeros(1),
            room_traversal_depth=torch.zeros(1), through_retracted_joint_target=torch.zeros(1, 1),
            through_trajectory=SimpleNamespace(install=lambda *args: installed.append(args)),
            dt=.02, fail=lambda rows, code: failures.extend(rows.tolist()))
        planner = TensorPlanningCoordinator.__new__(TensorPlanningCoordinator)
        planner.retract_scene=scene; planner.arm_joint_ids=torch.tensor([0]); planner.path_diagnostics=[]
        planner.plan_doorway_traversal(fsm, state, torch.tensor([0]))
        assert not failures and len(installed)==1
        goal=torch.cat((fsm.through_command_xy, fsm.through_command_yaw[:, None]), -1)
        assert goal[0, 0] >= .60
        torch.testing.assert_close(installed[0][2][:, -1].float(), goal)
        middle_state={**state, 'dof_pos':fsm.middle_arm_joint_target}
        middle=RobotPoseCollision.from_env(env, middle_state, scene)
        corners=rotate_z(middle.corners, goal[:, None, None, 2])
        corners+=torch.cat((goal[:, :2], middle.height[:, None]), -1)[:, None, None]
        assert (crossing_clearance(corners, fsm.through_plane_origin, fsm.door_forward)>=.10).all()
