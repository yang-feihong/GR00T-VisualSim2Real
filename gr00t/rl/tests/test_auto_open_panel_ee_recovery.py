"""Joint preparation must preserve Cartesian continuity and certified dispatch."""
from types import SimpleNamespace
import torch
from gr00t.rl.auto_open.panel_ee_recovery import _joint_references, recover_ee_goals
from gr00t.rl.auto_open.tensor_fsm import TensorDoorFSM
from gr00t.rl.robot_control.motion_targets import PaddedPathBank


def test_joint_reference_speed_endpoint_and_capacity_are_explicit():
    start=torch.tensor([[0.,.4,-.6,.1,0.,0.]],dtype=torch.float64)
    goal=torch.tensor([[1.,.8,-1.,.2,.1,0.]],dtype=torch.float64)
    middle=start.clone();middle[:,1]=1.5
    speed=torch.tensor([[.9,.45,.9,.9,.9,.9]],dtype=torch.float64)
    commands,length,_=_joint_references(start,goal,middle,384,speed,.02)
    assert (length<=384).all()
    torch.testing.assert_close(commands[:,:,0],start.float()[:,None].expand(-1,2,-1))
    torch.testing.assert_close(commands[:,:,-1],goal.float()[:,None].expand(-1,2,-1))
    assert ((commands[:,:,1:]-commands[:,:,:-1]).abs()<=speed[:,None,None]*.02+1e-7).all()
    _,overflow,_=_joint_references(start,goal,middle,8,speed,.02)
    assert (overflow>8).all()


def test_endpoint_recovery_never_reanchors_an_active_ee_stage():
    rows=torch.tensor([0]);original=torch.zeros(1,2,dtype=torch.bool)
    result=recover_ee_goals(SimpleNamespace(),SimpleNamespace(),
        {'arm_joint_control_mask':torch.tensor([False])},rows,
        {'geometry_valid':torch.ones_like(original)},original)
    assert result is original
    assert recover_ee_goals(SimpleNamespace(),SimpleNamespace(),
        {'arm_joint_control_mask':torch.tensor([False])},rows,
        {'geometry_valid':torch.ones_like(original)},original,force=True) is original


def test_recovery_publishes_ee_only_then_requests_normal_replan():
    fsm=TensorDoorFSM.__new__(TensorDoorFSM)
    fsm.device='cpu';fsm.Stage=SimpleNamespace(MOVE_TO_PANEL_STANDOFF=1)
    fsm.stage=torch.tensor([1]);fsm.stage_steps=torch.zeros(1,dtype=torch.int32)
    fsm.mask=lambda stage:torch.tensor([True])
    fsm.panel_contact_plan_valid=torch.tensor([True])
    fsm.panel_ee_recovery_valid=torch.tensor([True])
    fsm.panel_ee_recovery_settle=torch.zeros(1,dtype=torch.int32)
    fsm.panel_ee_recovery_goal=torch.full((1,6),.1)
    fsm.env=SimpleNamespace(arm_joint_ids=torch.arange(6))
    fsm.panel_arrival_path=PaddedPathBank(1,4,'cpu')
    p=torch.zeros(1,2,3);q=torch.tensor([[[1.,0.,0.,0.]]]).expand(1,2,4)
    fsm.panel_arrival_path.install_tensor(torch.tensor([0]),p,q,torch.tensor([2]))
    fsm.ee_command_world=torch.full((1,3),7.)
    fsm.ee_orientation_command=torch.tensor([[1.,0.,0.,0.]])
    fsm.q_closed=torch.zeros(1)
    fsm._base_hold_command=lambda *args:None
    sent=[]
    def unexpected(*args):raise AssertionError('Arbitrary joint command during EE recovery')
    fsm.arm_joint_target=unexpected
    fsm.arm_pose_target=lambda rows,p,q,buffers:sent.append((p.clone(),q.clone()))
    fsm.gripper_target=lambda *args:None
    fsm.control_joint_speed=lambda *args:torch.zeros(1,6)
    state={'dof_pos':torch.full((1,6),.1)}
    for _ in range(10):
        fsm.command_move_to_panel_standoff(state,None)
        assert not len(fsm.advance_move_to_panel_standoff(state,torch.zeros(1)))
    assert len(sent)==10
    assert not fsm.panel_contact_plan_valid.any()
    assert not fsm.panel_ee_recovery_valid.any()
    assert fsm.panel_arrival_path.length.item()==0
    torch.testing.assert_close(fsm.ee_command_world,torch.full((1,3),7.))
    assert fsm.contact_plan_requests().tolist()==[0]


def test_extended_waypoint_routes_keep_sample_count_and_held_endpoints():
    from gr00t.rl.auto_open.panel_ee_recovery import _references_from_vertices
    vertices=torch.zeros(2,3,5,6,dtype=torch.float64)
    vertices[:,:,1,1]=.3
    vertices[:,:,2,0]=.4
    vertices[:,:,3,4]=.2
    vertices[:,:,4,:]=.1
    speed=torch.ones(2,6,dtype=torch.float64)*.9
    commands,length,returned=_references_from_vertices(vertices,384,speed,.02)
    assert commands.shape==(2,3,384,6)
    torch.testing.assert_close(returned,vertices)
    torch.testing.assert_close(commands[:,:,-1],vertices[:,:,-1].float())
    assert ((commands[:,:,1:]-commands[:,:,:-1]).abs()<=.0180001).all()
    for row in range(2):
        for route in range(3):
            torch.testing.assert_close(commands[row,route,length[row,route]-1],vertices[row,route,-1].float())


def test_recovered_endpoint_uses_shared_position_and_path_joint_standards(monkeypatch):
    # A 2mm endpoint error is legal under the existing shared4mm standard.
    # The fallback must not silently tighten that to0.1mm and discard it.
    from gr00t.rl.robot_control import pose_planning
    from gr00t.rl.auto_open import panel_ee_recovery
    error=[.002]
    def solve(position,orientation,**kwargs):
        joints=torch.zeros(len(position),6,dtype=torch.float64);joints[:,0]=2.97
        return SimpleNamespace(arm_joint_positions=joints,
            position_error=torch.tensor([[error[0],0.,0.]],dtype=torch.float64).expand(len(position),-1))
    def fk(position,orientation,joints):
        return position,torch.eye(3,dtype=torch.float64)[None].expand(len(joints),-1,-1),None
    monkeypatch.setattr(pose_planning,'solve_pose_targets',solve)
    monkeypatch.setattr(panel_ee_recovery,'b2z1_gripper_pose_and_jacobian',fk)
    planner=SimpleNamespace(joint_limits=torch.tensor([[-3.,3.]]*6,dtype=torch.float64),
        arm_joint_ids=torch.arange(6),path_diagnostics=[])
    state=dict(arm_joint_control_mask=torch.tensor([True]),root_states=torch.tensor([[0.,0.,0.,1.,0.,0.,0.]]),dof_pos=torch.zeros(1,6))
    targets=torch.tensor([[[.5,0.,1.]]],dtype=torch.float64)
    bank=dict(targets=targets.clone(),quats=torch.tensor([[[1.,0.,0.,0.]]],dtype=torch.float64),geometry_valid=torch.tensor([[True]]))
    rows=torch.tensor([0]);original=torch.tensor([[False]])
    assert recover_ee_goals(planner,SimpleNamespace(),state,rows,bank,original).item()
    torch.testing.assert_close(bank['targets'],targets)
    fresh={k:v for k,v in bank.items()if not k.startswith('joint_arrival_')}
    assert recover_ee_goals(planner,SimpleNamespace(),state,rows,fresh,torch.tensor([[True]]),force=True).item()
    assert fresh['ee_recovery_mask'].item()
    error[0]=.006
    assert not recover_ee_goals(planner,SimpleNamespace(),state,rows,bank,original).item()


def test_certified_preparation_budget_is_bounded_and_visit_local():
    fsm=TensorDoorFSM.__new__(TensorDoorFSM)
    fsm.Stage=SimpleNamespace(MOVE_TO_PANEL_STANDOFF=1,APPROACH_HANDLE=2,SUCCESS=3,FAILURE=4,
        STOW_ARM_AND_CLOSE_GRIPPER=5,STOW_ARM_AFTER_PULL=6,STOW_ARM_AFTER_PUSH=7)
    fsm.stage=torch.ones(5,dtype=torch.long)
    fsm.stage_limits=torch.tensor([0,400,1000,0,0,500,500,500])
    fsm.stage_steps=torch.tensor([400,786,787,400,400])
    fsm.panel_ee_recovery_budget=torch.tensor([387,387,387,0,387])
    fsm.panel_ee_recovery_visit=torch.tensor([1,1,1,-1,1])
    fsm.stage_visit=torch.zeros(5,8,dtype=torch.int32);fsm.stage_visit[:,1]=torch.tensor([1,1,1,1,2])
    fsm.release_restore_path=SimpleNamespace(length=torch.zeros(5,dtype=torch.int32))
    failed=[]
    fsm.fail=lambda rows,code:failed.append((rows.tolist(),code))
    assert fsm.apply_timeouts().tolist()==[2,3,4]
    assert failed==[([2,3,4],101)]


def _arrival_contact_fixture(monkeypatch, obstacles=(0.,), *, goal=.15):
    from gr00t.rl.robot_control.scene_collision import BoxSceneCollision
    from gr00t.rl.auto_open import panel_ee_recovery as module
    from gr00t.rl.tests.test_gripper_transit_geometry import model as hand_model
    dtype=torch.float64
    def fk(position,orientation,joints):
        p=position.clone();p[:,0]+=joints[:,0]
        return p,torch.eye(3,dtype=dtype)[None].expand(len(joints),-1,-1),None
    monkeypatch.setattr(module,'b2z1_gripper_pose_and_jacobian',fk)
    # Isolate departure history from kinematics. EE realization has independent
    # real-model tests; this fixture deliberately models a linear one-axis robot.
    from gr00t.rl.auto_open import ee_avoidance
    def cartesian(state,rows,guide,lengths,limits,dt,env,capacity):
        p=guide.new_zeros(len(rows),capacity,3);p[...,0]=guide[...,0]
        q=guide.new_zeros(len(rows),capacity,4);q[...,0]=1
        return p,q,guide,lengths,torch.ones(len(rows),dtype=torch.bool)
    monkeypatch.setattr(ee_avoidance,'fixed_base_guide',cartesian)

    def boxes(joints):
        center=torch.zeros(len(joints),1,3,dtype=dtype);center[:,0,0]=joints[:,0]
        return center,torch.eye(3,dtype=dtype)[None,None].expand(len(joints),1,-1,-1)
    robot=SimpleNamespace(gripper_parts=torch.tensor([False]),
        half=torch.full((1,3),.005,dtype=dtype),local_boxes=boxes,
        joint_motion_radii=torch.full((6,),.1,dtype=dtype))
    start=torch.zeros(1,6);start[:,0]=.005
    env=SimpleNamespace(_shared_robot_collision_model=robot,
        arm_joint_safety_targets=start.clone(),teleop_arm_joint_limited_targets=start.clone(),
        teleop_arm_joint_speed_limits=torch.ones(6),arm_joint_target_speed_limit=1.,
        get_invariant_goal_reference_origin=lambda:torch.zeros(1,3))
    centers=torch.zeros(1,len(obstacles),3,dtype=dtype);centers[0,:,0]=torch.tensor(obstacles)
    room=BoxSceneCollision(centers,torch.eye(3,dtype=dtype)[None,None].expand(1,len(obstacles),-1,-1),
        torch.full_like(centers,.001))
    scene=SimpleNamespace(room=room,mesh_groups=[],box_groups=[],
        moving_with_panel=torch.zeros(1,1,dtype=torch.bool),update=lambda state:None)
    planner=SimpleNamespace(retract_scene=scene,joint_grasp_model=hand_model(),
        joint_limits=torch.tensor([[-3.,3.]]*6,dtype=dtype),arm_joint_ids=torch.arange(6))
    fsm=SimpleNamespace(env=env,panel_arrival_path=SimpleNamespace(capacity=200),dt=.02,
        q_closed=torch.zeros(1),middle_arm_joint_target=start.clone())
    state=dict(dof_pos=start.clone(),root_states=torch.tensor([[0.,0.,0.,1.,0.,0.,0.]],dtype=dtype))
    goals=torch.zeros(1,6,dtype=dtype);goals[:,0]=goal
    return module,planner,fsm,state,torch.tensor([0]),goals


def test_joint_arrival_from_panel_contact_uses_shared_departure_without_dagger(monkeypatch):
    module,planner,fsm,state,rows,goals=_arrival_contact_fixture(monkeypatch)
    result=module.certify_ee_recoveries(planner,fsm,state,rows,goals)
    assert result[4].item()


def test_joint_arrival_start_exemption_does_not_waive_new_obstacle(monkeypatch):
    module,planner,fsm,state,rows,goals=_arrival_contact_fixture(monkeypatch,(0.,.08))
    assert not module.certify_ee_recoveries(planner,fsm,state,rows,goals)[4].item()


def test_joint_arrival_start_exemption_requires_clear_endpoint(monkeypatch):
    module,planner,fsm,state,rows,goals=_arrival_contact_fixture(monkeypatch,goal=.04)
    assert not module.certify_ee_recoveries(planner,fsm,state,rows,goals)[4].item()


def test_joint_arrival_start_exemption_never_renews_after_separation(monkeypatch):
    module,planner,fsm,state,rows,goals=_arrival_contact_fixture(monkeypatch)
    vertices=goals.new_zeros(1,1,4,6)
    vertices[0,0,:,0]=goals.new_tensor([.005,.15,.005,.15])
    assert not module.certify_ee_recoveries(planner,fsm,state,rows,goals,waypoints=vertices)[4].item()


def test_joint_arrival_contact_grace_has_a_physical_time_limit(monkeypatch):
    module,planner,fsm,state,rows,goals=_arrival_contact_fixture(monkeypatch)
    fsm.env.teleop_arm_joint_speed_limits.fill_(.05)
    assert not module.certify_ee_recoveries(planner,fsm,state,rows,goals)[4].item()


def test_joint_arrival_distance_pairs_preserve_existing_obstacle_filters():
    from gr00t.rl.auto_open.joint_arrival_scene import JointArrivalScene
    from gr00t.rl.tests.test_gripper_transit_geometry import model
    m=model();corners=m.fixed_box_corners[None].expand(2,-1,-1,-1)
    roots=torch.zeros(2,1,13,dtype=torch.float64);roots[:,:,3]=1
    centers=torch.zeros(2,1,3,dtype=torch.float64)
    axes=torch.eye(3,dtype=torch.float64)[None,None].expand(2,1,-1,-1)
    half=torch.full_like(centers,.001)
    source=SimpleNamespace(room=None,mesh_groups=[],box_groups=[(0,centers,axes,half)],
        moving_with_panel=torch.tensor([[True],[False]]),body=roots)
    scene=JointArrivalScene(source);rows=torch.tensor([0,1]);margin=torch.full((3,),.003)
    pairs,strict=scene.clear_pairs(rows,corners,margin)
    expected=scene.clear(rows,corners,margin)
    torch.testing.assert_close(strict & pairs.all(-1),expected)
    assert expected[:,0].tolist()==[True,False]
