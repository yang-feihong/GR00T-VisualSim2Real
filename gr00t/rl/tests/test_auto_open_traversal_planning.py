"""Doorway task invariants, independent of a particular search algorithm."""
import math
import torch
from gr00t.rl.auto_open.traversal_planning import crossing_clearance,traversal_candidates,passage_side_allowed
from gr00t.rl.robot_control.pose_collision import rotate_z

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


def test_push_side_rule_is_applied_to_every_pose_but_pull_may_use_both_sides():
    task=dict(plane=torch.zeros(2,3),forward=torch.tensor([[1.,0.,0.]]*2),
              away=torch.ones(2),offset=torch.zeros(2),pull=torch.tensor([False,True]))
    poses=torch.tensor([[[-.1,-1.,0.],[.1,-1.,0.],[.1,1.,0.]]]*2)
    result=passage_side_allowed(poses,torch.arange(2),task)
    assert result.tolist()==[[True,False,True],[True,True,True]]


def test_exit_goal_bank_has_straight_and_both_turning_families():
    corners=torch.tensor([[[[x,y,z]for x in(-.5,.5)for y in(-.2,.2)for z in(0.,.5)]]])
    goals,sides=traversal_candidates(corners,torch.zeros(1,3),torch.tensor([[1.,0.,0.]]),torch.ones(1))
    assert goals.shape==(1,47,3)
    assert (sides==0).sum()==7 and (sides==1).sum()==20 and (sides==-1).sum()==20


def test_runtime_installs_the_certified_joint_and_base_clock_without_resampling(monkeypatch):
    from types import SimpleNamespace as NS
    from gr00t.rl.auto_open import traversal_planning
    from gr00t.rl.auto_open.joint_trajectory import JointPlan
    from gr00t.rl.auto_open.tensor_planning import TensorPlanningCoordinator
    from gr00t.rl.robot_control.base_trajectory import BasePoseTrajectory
    rows=torch.tensor([2,0]);capacity=32
    planned=BasePoseTrajectory(2,'cpu',capacity=capacity)
    planned.poses[0,:,0]=torch.linspace(0,1,capacity)
    planned.velocities[0,:,0]=.25;planned.length[:]=capacity
    commands=torch.arange(2*capacity*6,dtype=torch.float32).reshape(2,capacity,6)/1000
    result=JointPlan(planned,commands,torch.tensor([True,False]),planned.poses[:,-1].clone(),
                     dict(endpoint_available=torch.tensor([True,True])))
    calls=[]
    def solve(*args,**kwargs):
        calls.append((args,kwargs));return result
    monkeypatch.setattr(traversal_planning,'plan_traversal',solve)
    env=NS(arm_joint_ids=torch.arange(6),arm_joint_safety_targets=torch.zeros(3,6),
           scene=NS(env_origins=torch.zeros(3,3)))
    projection=NS(robot_lower=torch.zeros(3),robot_upper=torch.zeros(3),
                  passage_offset=lambda angle,owners,old,*args:old)
    fsm=NS(env=env,num_envs=3,through_lateral_offset=torch.zeros(3),
        passage_lateral_direction=torch.ones(3),doorway_projection=projection,
        passage_frame_room=torch.zeros(3),passage_sampling_radius=torch.ones(3),hinge_idx=0,
        door_forward=torch.tensor([[1.,0.,0.]]*3),initial_door_root=torch.zeros(3,3),
        hinge_world=torch.ones(3,3),through_plane_origin=torch.zeros(3,3),pull_door=True,
        middle_arm_joint_target=torch.zeros(3,6),through_trajectory=BasePoseTrajectory(3,'cpu',capacity=capacity),
        through_retracted_joint_target=torch.zeros(3,6),through_command_xy=torch.zeros(3,2),
        through_command_yaw=torch.zeros(3),room_traversal_depth=torch.zeros(3))
    failures=[];fsm.fail=lambda owners,code:failures.extend((int(r),code)for r in owners)
    planner=TensorPlanningCoordinator.__new__(TensorPlanningCoordinator)
    planner.retract_scene=NS(update=lambda state:None);planner.arm_joint_ids=env.arm_joint_ids
    planner.path_diagnostics=[]
    state=dict(door_joint_position=torch.zeros(3,1),root_states=torch.zeros(3,13))
    planner.plan_doorway_traversal(fsm,state,rows)
    assert len(calls)==1
    torch.testing.assert_close(fsm.through_trajectory.poses[2],planned.poses[0])
    torch.testing.assert_close(fsm.through_trajectory.velocities[2],planned.velocities[0])
    torch.testing.assert_close(fsm.through_arm_joint_commands[2],commands[0])
    assert fsm.through_trajectory.length[2]==capacity
    assert fsm.through_trajectory.length[0]==0 and failures==[(0,58)]


def test_runtime_goal_publication_reserve_preserves_the_original_task_boundary(monkeypatch):
    from types import SimpleNamespace as NS
    from gr00t.rl.auto_open import traversal_planning as planning,joint_trajectory
    corners=torch.tensor([[[[x,y,z]for x in(-.5,.5)for y in(-.2,.2)for z in(0.,.5)]]]*2)
    monkeypatch.setattr(planning.RobotPoseCollision,'from_env',lambda *args,**kwargs:NS(corners=corners))
    captured={}
    def request(*args,**kwargs):
        captured['goals']=args[4];captured['task']=kwargs['task'];return NS()
    monkeypatch.setattr(joint_trajectory,'make_request',request)
    monkeypatch.setattr(joint_trajectory,'plan_joint_routes',lambda request:NS(report={}))
    env=NS(arm_joint_ids=torch.arange(6));state=dict(root_states=torch.zeros(2,13),dof_pos=torch.zeros(2,6))
    planning.plan_traversal(env,state,torch.arange(2),None,torch.zeros(2,3),torch.tensor([[1.,0.,0.]]*2),
        torch.tensor([1.,-1.]),torch.zeros(2,dtype=torch.bool),target=torch.zeros(2,6),
        lateral_offset=torch.zeros(2),ground_z=torch.zeros(2))
    torch.testing.assert_close(captured['goals'][:,0,1],torch.tensor([.001,-.001],dtype=torch.float64))
    assert torch.equal(captured['task']['offset'],torch.zeros(2))
